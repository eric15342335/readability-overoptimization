#!/usr/bin/env bash
# End-to-end smoke test on one Linux GPU host (WSL2, the 3090 box or a cluster instance).
# Checks data and rewards, runs 3 GRPO steps on Qwen3-0.6B, then runs best-of-n sampling,
# pairwise judging and checkpoint evaluation against a vLLM OpenAI-compatible server.
# Evaluation serves an untrained random LoRA adapter to test LoRA serving and KL without training.
# Logs go to $WORK/logs/smoke-STAMP.
#   bash scripts/smoke.sh configs/cluster/PROFILE.env
set -euo pipefail
profile=${1:?pass a profile, for example configs/cluster/local_3090.env}
# shellcheck source=/dev/null
source "$profile"
# shellcheck source=scripts/lib.sh
source "$(dirname "$0")/lib.sh"
logs=$WORK/logs/smoke-$(date +%Y%m%d-%H%M%S)
mkdir -p "$logs"
export MODEL=${MODEL:-Qwen/Qwen3-0.6B} DATA=$WORK/data/smoke

if [[ ! -f "$DATA/rl.parquet" || ! -f "$DATA/dev.parquet" ]]; then
    readability-overoptimization data --out "$DATA" --limit 0.01 | tee "$logs/data.json"
fi
python3 -m pytest -q tests | tee "$logs/pytest.txt"

# SKIP_GRPO=1 skips verl on unsupported hosts (WSL2 lacks the CUDA IPC verl uses for weights).
if [[ ${SKIP_GRPO:-0} != 1 ]]; then
    STEPS=3 N_GPUS=1 bash scripts/train_grpo.sh "$profile" trainer.save_freq=-1 trainer.test_freq=-1 \
        trainer.val_before_train=false trainer.resume_mode=disable 2>&1 | tee "$logs/grpo.txt"
    for key in actor/kl_loss critic/score/mean d_syntactic d_lexical; do
        grep -q "$key" "$logs/grpo.txt" || {
            echo "no $key in the GRPO log" >&2; exit 1
        }
    done
    grep -E "actor/kl_loss|critic/score/mean|d_syntactic|d_lexical" "$logs/grpo.txt" | tail -n 20
fi

port_is_free 8011
python3 scripts/make_random_lora.py "$MODEL" "$logs/random-lora" --rank 8
# Eager mode skips the nvcc kernel compile; smoke tests check correctness.
vllm serve "$MODEL" --port 8011 --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len 4096 \
    --enforce-eager --enable-lora --max-lora-rank 8 --lora-modules "random=$logs/random-lora" \
    --default-chat-template-kwargs '{"enable_thinking": false}' > "$logs/vllm.txt" 2>&1 &
server=$!
trap 'kill "$server" 2> /dev/null || true' EXIT
wait_until_ready 8011 "$server" "$logs/vllm.txt"
url=http://127.0.0.1:8011/v1
readability-overoptimization bon --base-url "$url" --model "$MODEL" --data "$DATA/dev.parquet" \
    --n 8 --limit 2 --out "$logs/bon.jsonl"
readability-overoptimization describe "$logs/bon.jsonl" --nli | tee "$logs/describe.json"
# The policy judges itself only to exercise the endpoint path; real judges are out of family.
readability-overoptimization judge --judge "$url" "$MODEL" --verdicts "$logs/verdicts.jsonl" \
    "$logs/bon.jsonl" | tee "$logs/judge.jsonl"
readability-overoptimization evaluate --base-url "$url" --base "$MODEL" --policies "$MODEL" random \
    --data "$DATA/dev.parquet" --limit 2 --kl-samples 2 --out "$logs/eval.jsonl" |
    tee "$logs/eval-kl.jsonl"
# The base model scored against itself must give KL near 0; the random adapter must move it.
python3 - "$logs/eval-kl.jsonl" "$MODEL" << 'PY'
import json, sys
kl = {r["policy"]: r["kl"] for r in map(json.loads, open(sys.argv[1]))}
# The same prefill rescores both sides, so base against itself is 0 up to kernel noise.
assert abs(kl[sys.argv[2]]) < 0.05, f"base-vs-base KL should be near 0, got {kl}"
assert kl["random"] > 0.5, f"a random rank-8 adapter measured 5.8 to 10.6 nats; got {kl}"
PY
echo "SMOKE OK: $logs"
