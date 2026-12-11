#!/usr/bin/env bash
# Evaluate one GRPO run's saved checkpoints on development paragraphs: KL to pi_0 and rewrites
# ready for `describe` and `judge`.
#   MACA_VISIBLE_DEVICES=6 CUDA_VISIBLE_DEVICES=6 \
#       bash scripts/eval_checkpoints.sh configs/cluster/PROFILE.env RUN_DIR [STEP ...]
# RUN_DIR is trainer.default_local_dir (${CKPT_DIR:-$WORK/checkpoints}/NAME), with global_step_N/.
# Omit STEP to evaluate every saved step. Environment variables (defaults in brackets):
#   MODEL [$RAM_DIR/Qwen3-1.7B, must match the run]  LORA_RANK [from the run name]  DATA [data]
#   DATA_FILE [$DATA/dev.parquet]  LIMIT [200]  KL_SAMPLES [4]  PORT [8012]  OUT_DIR [RUN_DIR/eval]
#   REFERENCES [none]  EVAL_BASE [0]
# Both device variables are required. The node has 8 cards and training uses cards 0 to 5, so the
# caller must choose the evaluation card; without them vLLM would start on card 0 beside an arm.
# The run name records the LoRA rank as -rN- (train_grpo.sh), and -r0- is a full fine-tune. An
# explicit LORA_RANK that disagrees with the name stops the script; a name without -rN- uses
# LORA_RANK, or 16.
# A full fine-tune (LORA_RANK=0) has no adapter: each step is merged and served on PORT + 1 in turn.
# Both servers share the one card the caller chose.
# pi_0 is served from MODEL under the fixed name "pi0", so its rows keep the same kind whatever path
# MODEL has. EVAL_BASE=1 also evaluates pi_0 itself as a policy, whose KL should be near 0; this is
# needed once, not once per run. With EVAL_BASE=1, RUN_DIR may hold no checkpoints at all.
# REFERENCES is a JSONL file with one fixed pi_0 rewrite per source (cli.py evaluate --references),
# so every checkpoint is compared against the same pi_0 rewrite. Without it, evaluate samples one.
# A step is done when eval.jsonl has exactly one row of its kind for every source that DATA_FILE and
# LIMIT select. Done steps are skipped before any server starts, and when none is left the script
# exits at once with status 0.
# To stop it, press Ctrl-C or kill its whole process group (kill -- -PGID). The exit trap then stops
# both vLLM servers. A plain kill of this script's PID waits for the running evaluate call to end.
# Writes under OUT_DIR:
#   stepN/lora_adapter/  LoRA adapter per step
#   eval.jsonl           one row per policy and paragraph ("stepN", and "pi0" when EVAL_BASE=1)
#   kl.jsonl             per kind: mean KL, number of rows and standard error of the mean, rebuilt
#                        from eval.jsonl after every evaluate call
set -euo pipefail
profile=${1:?pass a profile, for example configs/cluster/metax_c550.env}
run=${2:?pass a run directory, for example \$CKPT_DIR/NAME}
run=${run%/}
shift 2
# shellcheck source=/dev/null
source "$profile"
# shellcheck source=scripts/lib.sh
source "$(dirname "$0")/lib.sh"
: "${MACA_VISIBLE_DEVICES:?set MACA_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES to the evaluation card}"
: "${CUDA_VISIBLE_DEVICES:?set MACA_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES to the evaluation card}"
MODEL=${MODEL:-$RAM_DIR/Qwen3-1.7B}
if [[ $(basename "$run") =~ -r([0-9]+)- ]]; then
    name_rank=${BASH_REMATCH[1]}
    [[ -z ${LORA_RANK:-} || $LORA_RANK == "$name_rank" ]] || {
        echo "LORA_RANK=$LORA_RANK, but the run name $(basename "$run") says -r$name_rank-" >&2
        exit 1
    }
    LORA_RANK=$name_rank
fi
LORA_RANK=${LORA_RANK:-16}
DATA=${DATA:-data}
DATA_FILE=${DATA_FILE:-$DATA/dev.parquet}
LIMIT=${LIMIT:-200}
KL_SAMPLES=${KL_SAMPLES:-4}
PORT=${PORT:-8012}
EVAL_BASE=${EVAL_BASE:-0}
out=${OUT_DIR:-$run/eval}
mkdir -p "$out"
references=()
[[ -z ${REFERENCES:-} ]] || references=(--references "$REFERENCES")
# Merged copies go to node-local scratch, one folder per PORT so two lanes never share one. They do
# not go under the checkpoint tree on the tenant drive, where nothing should be deleted.
merge_root=$WORK/merge-$PORT

# verl rewrites latest_checkpointed_iteration.txt only after a save is complete, so a global_step_N
# above that number is a save still being written, and its weights may be incomplete.
tracker=$(cat "$run/latest_checkpointed_iteration.txt" 2> /dev/null || echo 0)
steps=("$@")
if ((${#steps[@]} == 0)); then
    mapfile -t steps < <(find "$run" -maxdepth 1 -name 'global_step_*' -printf '%f\n' |
        sed 's/global_step_//' | sort -n | awk -v last="$tracker" '$1 <= last')
fi
for step in "${steps[@]}"; do
    { [[ $step =~ ^[0-9]+$ && -d $run/global_step_$step ]] && ((step <= tracker)); } || {
        echo "step $step is not a finished save in $run (tracker at $tracker); pi_0 is EVAL_BASE=1" >&2
        exit 1
    }
done
((${#steps[@]} > 0)) || [[ $EVAL_BASE == 1 ]] || {
    echo "no global_step_* directories in $run" >&2; exit 1
}

# kl_summary: rebuild kl.jsonl from every row of eval.jsonl, one line per kind, so a resumed or
# repeated evaluation never leaves stale or duplicate summary lines. A torn last line, left by a
# killed evaluate call, is skipped; evaluate repairs it on its next run.
kl_summary() {
    python3 - "$out/eval.jsonl" "$out/kl.jsonl" << 'PY'
import json, math, statistics, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
lines = src.read_text(encoding="utf-8").splitlines() if src.exists() else []
kls = {}
for i, line in enumerate(lines):
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        if i == len(lines) - 1:
            break
        raise
    kls.setdefault(row["kind"], []).append(row["kl"])
tmp = dst.with_name(dst.name + ".tmp")
with tmp.open("w", encoding="utf-8") as f:
    for kind, v in kls.items():
        se = statistics.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else None
        f.write(json.dumps({"kind": kind, "kl": statistics.fmean(v), "rows": len(v), "se": se}) + "\n")
tmp.replace(dst)
PY
}

# Find the kinds still to do before any merge or server, so a finished run exits in seconds; the
# evaluation queue (scripts/cluster/eval_queue.sh) calls this script for every finished run in turn.
kinds=("${steps[@]/#/step}")
[[ $EVAL_BASE != 1 ]] || kinds=(pi0 "${kinds[@]}")
todo_line=$(python3 - "$out/eval.jsonl" "$DATA_FILE" "$LIMIT" "${kinds[@]}" << 'PY'
import json, sys
from pathlib import Path
import pyarrow.parquet as pq
out, data, limit, kinds = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4:]
# The same sources as cli.py's _sources: the ground truth of the first LIMIT rows.
rows = pq.read_table(data, columns=["reward_model"]).column("reward_model").to_pylist()
wanted = {r["ground_truth"] for r in rows[:limit]}
lines = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
counts = {}
for i, line in enumerate(lines):
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        if i == len(lines) - 1:  # a torn last line from a killed run; evaluate repairs it
            break
        raise
    counts[row["kind"], row["source"]] = counts.get((row["kind"], row["source"]), 0) + 1
todo = []
for kind in kinds:
    n = [counts.get((kind, s), 0) for s in wanted]
    if max(n, default=0) > 1:
        sys.exit(f"{out} has more than one {kind} row for a source; repair it or use a new OUT_DIR")
    if min(n, default=0) == 0:
        todo.append(kind)
print(" ".join(todo))
PY
)
read -r -a todo <<< "$todo_line"
if ((${#todo[@]} == 0)); then
    echo "every requested step of $run is already in $out/eval.jsonl; nothing to do"
    exit 0
fi
steps=()
base_todo=0
for kind in "${todo[@]}"; do
    if [[ $kind == pi0 ]]; then base_todo=1; else steps+=("${kind#step}"); fi
done

modules=()
for step in "${steps[@]}"; do
    # A full fine-tune is merged one step at a time below, so its copies never pile up on disk.
    ((LORA_RANK > 0)) || break
    adapter=$out/step$step/lora_adapter
    if [[ ! -f $adapter/adapter_config.json ]]; then
        # model_merger writes a full merged model beside lora_adapter/; keep only the adapter so
        # full 1.7B copies do not fill the disk.
        merged=$merge_root/step$step
        rm -rf "$adapter" "$merged" # left by an interrupted merge; mv would nest into it
        python3 -m verl.model_merger merge --backend fsdp \
            --local_dir "$run/global_step_$step/actor" --target_dir "$merged"
        mkdir -p "$out/step$step"
        mv "$merged/lora_adapter" "$out/step$step/"
        rm -rf "$merged"
    fi
    # model_merger falls back to lora_alpha 0 when the checkpoint lacks LoRA metadata, which would
    # serve the base model under the step's name. The launcher sets alpha = 2 * rank.
    python3 - "$adapter" "$LORA_RANK" << 'PY'
import json, pathlib, sys
adapter, rank = pathlib.Path(sys.argv[1]), int(sys.argv[2])
cfg = json.loads((adapter / "adapter_config.json").read_text())
ok = (adapter / "adapter_model.safetensors").is_file() and (cfg["r"], cfg["lora_alpha"]) == (rank, 2 * rank)
sys.exit(0 if ok else f"{adapter}: want r={rank}, lora_alpha={2 * rank} and weights, got r={cfg['r']}, lora_alpha={cfg['lora_alpha']}")
PY
    modules+=("step$step=$adapter")
done

# vLLM rejects an empty --lora-modules and --max-lora-rank 0, which a full fine-tune would pass.
lora=()
((${#modules[@]} == 0)) || lora=(--enable-lora --max-lora-rank "$LORA_RANK" --max-loras 4
    --lora-modules "${modules[@]}")
port_is_free "$PORT"
vllm serve "$MODEL" --served-model-name pi0 --port "$PORT" --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len 4096 "${lora[@]}" \
    --default-chat-template-kwargs '{"enable_thinking": false}' > "$out/vllm.txt" 2>&1 &
server=$!
# INT and TERM exit, and the exit trap then stops every server this script started and waits for
# them, so the card and the ports are free again when the script returns.
trap 'kill $(jobs -p) 2> /dev/null || true; wait' EXIT
trap 'exit 1' INT TERM
wait_until_ready "$PORT" "$server" "$out/vllm.txt"

policies=("${modules[@]%%=*}")
((base_todo == 0)) || policies=(pi0 "${policies[@]}")
((${#policies[@]} == 0)) || readability-overoptimization evaluate --base-url "http://127.0.0.1:$PORT/v1" \
    --base pi0 --policies "${policies[@]}" --data "$DATA_FILE" --limit "$LIMIT" \
    --kl-samples "$KL_SAMPLES" "${references[@]}" --out "$out/eval.jsonl"
kl_summary

# Each engine reserves GPU_MEM_UTIL of the card, so two fit while 2 x GPU_MEM_UTIL <= ~0.9, as at
# the profiles' 0.3 and 0.4.
policy_port=$((PORT + 1))
for step in "${steps[@]}"; do
    ((LORA_RANK == 0)) || break
    merged=$merge_root/step$step
    rm -rf "$merged" # left by an interrupted merge
    python3 -m verl.model_merger merge --backend fsdp \
        --local_dir "$run/global_step_$step/actor" --target_dir "$merged"
    port_is_free "$policy_port"
    vllm serve "$merged" --served-model-name "step$step" --port "$policy_port" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len 4096 \
        --default-chat-template-kwargs '{"enable_thinking": false}' > "$out/vllm-step$step.txt" 2>&1 &
    policy_server=$!
    wait_until_ready "$policy_port" "$policy_server" "$out/vllm-step$step.txt"
    readability-overoptimization evaluate --base-url "http://127.0.0.1:$PORT/v1" --base pi0 \
        --policy-url "http://127.0.0.1:$policy_port/v1" --policies "step$step" \
        --data "$DATA_FILE" --limit "$LIMIT" --kl-samples "$KL_SAMPLES" "${references[@]}" \
        --out "$out/eval.jsonl"
    kl_summary
    kill "$policy_server" 2> /dev/null || true # it may have exited already
    wait "$policy_server" || true              # frees the port and the memory before the next step
    rm -rf "$merged"
done
