#!/usr/bin/env bash
# Take a bare GPU instance to "tests pass, models staged" in one call, on the instance:
#   bash scripts/cluster/provision.sh configs/cluster/PROFILE.env
# Normally called through scripts/cluster/up.sh from the PC, which pushes the files first.
#
# Every step is idempotent and records a marker under $WORK/.provision, so a run after a failure
# redoes only what is left. Pass FORCE=step1,step2 to redo named steps, or FORCE=all for all.
# Nothing here reaches the public internet except PyPI and github.com: the node cannot resolve
# huggingface.co, so models, datasets and wheels come from PAYLOAD on the tenant drive, which
# outlives the node.
set -euo pipefail
profile=${1:?pass a profile, for example configs/cluster/metax_c550.env}
cd "$(dirname "$0")/../.."
# shellcheck source=/dev/null
source "$profile"
: "${MODEL_STORE:?MODEL_STORE is unset; the profile must point at the tenant drive}"
: "${PROJECT_STORE:?PROJECT_STORE is unset; the profile must set it under MODEL_STORE}"
PAYLOAD=${PAYLOAD:-$PROJECT_STORE/payload}
marks=$WORK/.provision
mkdir -p "$marks" "$WORK/logs"

# step NAME CMD...: run CMD unless NAME is already marked done.
step() {
    local name=$1
    shift
    if [[ ,${FORCE:-}, != *",$name,"* && ${FORCE:-} != all && -f $marks/$name ]]; then
        echo "== $name: already done"
        return 0
    fi
    echo "== $name: running"
    "$@"
    date -Is > "$marks/$name"
}

preflight() {
    [[ -d $MODEL_STORE ]] || {
        echo "$MODEL_STORE is not mounted" >&2; exit 1
    }
    [[ -d $PAYLOAD ]] || {
        echo "$PAYLOAD is missing; run scripts/cluster/up.sh from the PC" >&2; exit 1
    }
    python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
    python3 -c 'import torch, verl, vllm; print(torch.__version__, verl.__version__, vllm.__version__)'
    # No pipe into head: under pipefail, head closing the pipe early kills the step with SIGPIPE.
    local gpus
    # mx-smi -L lists every card in the host; the ones another tenant holds read
    # "Not Available(MetaX Sysfs File Unaccessible)". Count only what this container can open.
    # grep -c exits 1 on a count of zero, so take the count on its own line: inside the earlier
    # `a || b` the zero case ran the fallback too and killed the script before the message below.
    if mx-smi -L > /dev/null 2>&1; then
        gpus=$(mx-smi -L 2> /dev/null | grep -c 'Available (UUID') || true
    else
        gpus=$(nvidia-smi -L | grep -c '^GPU') || true
    fi
    echo "GPUs found: $gpus, N_GPUS=$N_GPUS"
    ((gpus >= N_GPUS)) || {
        echo "N_GPUS=$N_GPUS but only $gpus GPUs are present" >&2; return 1
    }
    df -h "$WORK" | tail -1
}

packages() {
    # Not optional: stage_model.sh needs toolkit/ram_stage.py from the same copy.
    [[ -f toolkit/server-packages.sh ]] || {
        echo "toolkit/ is missing; run up.sh from the PC" >&2; return 1
    }
    # Dependency upgrades are systemd and libx11 patch releases on this image; the script itself
    # still refuses any MACA, MetaX, mx or KMD change.
    ALLOW_DEPENDENCY_UPGRADES=${ALLOW_DEPENDENCY_UPGRADES:-1} bash toolkit/server-packages.sh
}

python_packages() {
    local wheels=("$PAYLOAD"/en_core_web_sm-*.whl)
    # Without this the URL fallback in bootstrap.sh reaches for GitHub, which the node cannot read.
    [[ -f ${wheels[0]} ]] || {
        echo "no en_core_web_sm wheel in $PAYLOAD" >&2; return 1
    }
    SPACY_WHEEL=${wheels[0]}
    export SPACY_WHEEL
    bash scripts/cluster/bootstrap.sh "$profile"
    # Assert the corpus where NLTK looks for it: textstat falls back to its own syllable counter and
    # would print a number whether or not cmudict landed in the right place. This runs here, after
    # bootstrap.sh, because a fresh image has no nltk package until bootstrap.sh installs it.
    python3 -c 'import nltk; print(nltk.data.find("corpora/cmudict"))'
    # The image pairs peft 0.21 with torchao 0.9, which peft refuses for LoRA. Only torchao moves.
    # Compare as versions: as strings "0.9" sorts above "0.16".
    python3 -c 'import sys, torchao
from packaging.version import parse
sys.exit(parse(torchao.__version__) < parse("0.16"))' ||
        python3 -m pip install --no-deps -U "torchao==${TORCHAO_VERSION:-0.18.0}"
    python3 -c 'import peft, torch, verl, vllm  # peft import fails outright on a torchao too old
from readability_overoptimization.rewards import score
print("rewards ok", score("An extraordinarily complicated sentence about 1854.", "It was 1854.", "band")["valid"])'
}

# MetaX ships its verl 0.9 fixes and the verl-metax-ppo entry point in a separate plugin repo.
# Install with --no-deps so pip does not overwrite the image's patched torch and vllm builds.
# The pinned commit is the one the first working GRPO run used; the plugin's default branch moves.
verl_metax() {
    local dir=/root/verl-metax repo=https://github.com/MetaX-MACA/verl-metax
    local rev=b39f7ce49014b605369344287896849a8457a76f
    # Clone aside and move into place: a clone cut short by a dropped connection would otherwise
    # leave a half-filled directory that every later run skips.
    if [[ ! -d $dir ]]; then
        rm -rf "$dir.tmp"
        git clone "$repo" "$dir.tmp"
        mv "$dir.tmp" "$dir"
    fi
    git -C "$dir" checkout --detach "$rev"
    (cd "$dir" && python3 -m pip install --no-deps .)
    command -v verl-metax-ppo
}

# verl names the socket that carries new weights from the trainer to vLLM after the Ray job id. Each
# arm starts its own Ray cluster, and the first job of a fresh cluster always gets id 01000000, so
# arms running side by side on one node share one socket path. On 2026-12-05 one arm crashed with
# "'str' object is not callable" in rebuild_ipc; worse, an arm can load another arm's weights and
# raise no error at all. run_arm.sh sets VERL_ZMQ_TAG to the arm's card, and this patch appends it
# to the job id on both the sending and the receiving side.
zmq_tag() {
    python3 - << 'EOF'
import pathlib

import verl

root = pathlib.Path(verl.__file__).parent / "workers/rollout/vllm_rollout"
for name, old in {
    "vllm_rollout.py": "job_id = ray.get_runtime_context().get_job_id()",
    "vllm_async_server.py": 'os.environ["VERL_RAY_JOB_ID"] = ray.get_runtime_context().get_job_id()',
}.items():
    new = old + ' + os.environ.get("VERL_ZMQ_TAG", "")'
    path = root / name
    text = path.read_text()
    if new not in text:
        assert text.count(old) == 1, f"{name}: expected one '{old}', found {text.count(old)}"
        path.write_text(text.replace(old, new))
    print("zmq tag patched:", path)
EOF
}

# sglang asks for the distribution "flashinfer_python"; the image installs the same wheel under the
# name "flashinfer". Only the metadata name differs, so record the installed version under the name
# sglang looks up rather than installing a second copy.
flashinfer_name() {
    local site ver dir
    site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    ver=$(python3 -c 'import flashinfer; print(flashinfer.__version__)')
    dir=$site/flashinfer_python-$ver.dist-info
    mkdir -p "$dir"
    printf 'Metadata-Version: 2.1\nName: flashinfer-python\nVersion: %s\n' "$ver" > "$dir/METADATA"
    python3 -c 'from importlib.metadata import version; print("flashinfer_python", version("flashinfer_python"))'
}

# Hugging Face reads a repo from the hub cache, so point the cache at the plain directories on the
# tenant drive: refs/main holds a commit hash, snapshots/<hash> links to the files.
models() {
    local repo org name dir hash=0000000000000000000000000000000000000000
    for repo in "${REPOS[@]}"; do
        [[ -f $MODEL_STORE/$repo/config.json ]] || {
            echo "$MODEL_STORE/$repo is not on the drive" >&2; return 1
        }
        org=${repo%%/*} name=${repo##*/}
        mkdir -p "/root/models/$org" "$HF_HOME/hub/models--$org--$name"/{refs,snapshots}
        dir=$HF_HOME/hub/models--$org--$name
        echo -n "$hash" > "$dir/refs/main"
        # -sfn, so a link left dangling by an earlier run is replaced instead of aborting the step.
        ln -sfn "$MODEL_STORE/$repo" "/root/models/$repo"
        ln -sfn "$MODEL_STORE/$repo" "$dir/snapshots/$hash"
    done
    ls -d /root/models/*/*
}

datasets() {
    mkdir -p "$WORK/data/smoke"
    # Plain cp, not cp -n: a copy cut short by a dropped connection must be replaced, not kept.
    cp "$PAYLOAD"/data/*.parquet "$WORK/data/"
    cp "$PAYLOAD"/data-smoke/*.parquet "$WORK/data/smoke/"
    python3 - "$WORK/data" << 'PY'
import sys, pathlib
import pyarrow.parquet as pq
root = pathlib.Path(sys.argv[1])
for path in sorted(root.glob("*.parquet")) + sorted(root.glob("smoke/*.parquet")):
    rows = pq.read_metadata(path).num_rows  # also fails on a truncated footer
    print(f"{path.relative_to(root)}: {rows} rows")
    assert rows, f"{path} is empty"
PY
}

# textstat counts syllables with cmudict, and NLTK refuses data a second account could rewrite.
nltk() {
    mkdir -p "$NLTK_DATA"
    tar -C "$NLTK_DATA" --strip-components=1 -xzf "$PAYLOAD/nltk_data.tar.gz"
    chown -R root:root "$NLTK_DATA"
    chmod -R go-w "$NLTK_DATA"
}

# memfd copies, so loading a policy never waits on the tenant drive again. The keeper must live for
# as long as anything trains or serves from the staged path, which is why nothing kills it here.
stage() {
    local repo name
    for repo in "${STAGE_MODELS[@]}"; do
        name=${repo##*/}
        # A ready marker outlives its keeper, and the staged path is useless without one.
        if [[ -f $RAM_DIR/$name/RAM_STAGE_READY.json ]] && ! pgrep -f "ram_stage.py $RAM_DIR/$name" > /dev/null; then
            echo "$name: keeper is gone, staging again"
            rm -rf "${RAM_DIR:?}/$name"
        fi
        bash scripts/cluster/stage_model.sh "$profile" "/root/models/$repo" "$name"
    done
}

tests() {
    python3 -m pytest -q tests
}

REPOS=(Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Alibaba-NLP/gte-modernbert-base
    MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary
    MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli)
STAGE_MODELS=(Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B)
: "${N_GPUS:?}" "${ROLLOUT:?}" "${RAM_DIR:?}" "${HF_HOME:?}" "${NLTK_DATA:?}"

log=$WORK/logs/provision-$(date +%Y%m%d-%H%M%S).txt
# Copy the log even when a step fails: that is when it is worth reading, and $WORK dies with the node.
save_log() {
    mkdir -p "$PROJECT_STORE/provision-logs" || return 0
    cp "$log" "$PROJECT_STORE/provision-logs/$(hostname)-${log##*/}" || true
}
trap save_log EXIT
{
    preflight
    step packages packages
    # Before python_packages: its install check scores a paragraph, and textstat needs cmudict.
    step nltk nltk
    step python_packages python_packages
    step verl_metax verl_metax
    step zmq_tag zmq_tag
    step flashinfer_name flashinfer_name
    step models models
    step datasets datasets
    stage # not marked: the keeper processes die with the node, so every run re-stages
    step tests tests
    echo "PROVISION OK: $WORK on $(hostname), $N_GPUS GPUs, rollout $ROLLOUT"
} 2>&1 | tee "$log"
