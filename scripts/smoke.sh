#!/usr/bin/env bash
# End-to-end smoke test on one Linux GPU host (WSL2, the 3090 box or a cluster instance):
# data and rewards, a 3-step GRPO run with Qwen3-0.6B, then best-of-n sampling and pairwise
# judging against a vLLM OpenAI-compatible server. Logs go to $WORK/logs/smoke-STAMP.
#   bash scripts/smoke.sh configs/cluster/PROFILE.env
set -euo pipefail
profile=$1
# shellcheck source=/dev/null
source "$profile"
logs=$WORK/logs/smoke-$(date +%Y%m%d-%H%M%S)
mkdir -p "$logs"
export MODEL=${MODEL:-Qwen/Qwen3-0.6B} DATA=$WORK/data/smoke

readability-overoptimization data --out "$DATA" --limit 0.01 | tee "$logs/data.json"
python3 -m pytest -q tests | tee "$logs/pytest.txt"

# SKIP_GRPO=1 skips verl on hosts that cannot run it (WSL2 lacks the CUDA IPC verl uses for weights).
if [[ ${SKIP_GRPO:-0} != 1 ]]; then
STEPS=3 N_GPUS=1 bash scripts/train_grpo.sh "$profile" trainer.save_freq=-1 trainer.test_freq=-1 \
    trainer.val_before_train=false trainer.resume_mode=disable 2>&1 | tee "$logs/grpo.txt"
for key in actor/kl_loss critic/score/mean d_syntactic d_lexical; do
    grep -q "$key" "$logs/grpo.txt" || { echo "no $key in the GRPO log" >&2; exit 1; }
done
grep -E "actor/kl_loss|critic/score/mean|d_syntactic|d_lexical" "$logs/grpo.txt" | tail -n 20
fi

if curl -sf http://127.0.0.1:8011/health > /dev/null; then
    echo "port 8011 already serves something; stop it first" >&2
    exit 1
fi
# Eager mode: a smoke test needs correctness, not speed, and skips the nvcc kernel compile.
vllm serve "$MODEL" --port 8011 --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len 4096 \
    --enforce-eager \
    --default-chat-template-kwargs '{"enable_thinking": false}' > "$logs/vllm.txt" 2>&1 &
server=$!
trap 'kill "$server" 2> /dev/null || true' EXIT
deadline=$((SECONDS + 1200))
until curl -sf http://127.0.0.1:8011/health > /dev/null; do
    kill -0 "$server" 2> /dev/null || { echo "vllm exited; see $logs/vllm.txt" >&2; exit 1; }
    ((SECONDS < deadline)) || { echo "vllm not ready after 20 min; see $logs/vllm.txt" >&2; exit 1; }
    sleep 5
done
url=http://127.0.0.1:8011/v1
readability-overoptimization bon --base-url "$url" --model "$MODEL" --data "$DATA/dev.parquet" \
    --n 8 --limit 2 --out "$logs/bon.jsonl"
readability-overoptimization describe "$logs/bon.jsonl" --nli | tee "$logs/describe.json"
# The policy judges itself here only to exercise the endpoint path; real judges are out-of-family.
readability-overoptimization judge --base-url "$url" --model "$MODEL" "$logs/bon.jsonl" \
    | tee "$logs/judge.jsonl"
echo "SMOKE OK: $logs"
