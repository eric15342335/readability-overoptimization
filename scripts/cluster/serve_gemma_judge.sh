#!/usr/bin/env bash
# Serve the Gemma judge for the LLM-judge reward arm (REWARD_FN=compute_judge_score in
# src/readability_overoptimization/rewards.py) behind an OpenAI-compatible endpoint, on spare
# cards of the training node, and print the JUDGE_URL / JUDGE_MODEL that run_arm.sh and
# scripts/train_grpo.sh expect.
#   bash scripts/cluster/serve_gemma_judge.sh PROFILE GPU_IDS [PORT]
# GPU_IDS is a comma-separated list of card indices, for example 5,6; tensor-parallel-size is set
# to however many ids are given. PORT defaults to 8000.
#
# The two LLM-judge training runs (REWARD_FN=compute_judge_score, kind unbounded, GUARDS=0, seeds
# 1 and 2, 300 steps: report/sections/a-record.tex) served Gemma on spare cards of the same MetaX
# C550 node that trained them, but the exact serve command was never written down, and the node
# was deleted days later. report/sections/a-record.tex itself leaves GEMMA_URL and GEMMA_MODEL as
# placeholders there ("our serve command was not recorded"). What is confirmed, from the report
# and train_grpo.sh, and used below:
#   - model: google/gemma-4-26B-A4B-it (ModelScope); \gemmajudge macro in report/macros.tex
#   - the served name's basename must end in gemma-4-26B-A4B-it, so train_grpo.sh's run-name
#     suffix ($(basename "$JUDGE_MODEL")) matches the recorded run names
#   - JUDGE_URL must end in /v1, and JUDGE_MODEL is the served name (scripts/train_grpo.sh)
# GPU_IDS, PORT, MAX_MODEL_LEN and GPU_MEM_UTIL_JUDGE below are not recorded; where marked so they
# are vLLM's own defaults, not the historical settings.
#
# Detach it, or the server dies with the ssh session:
#   setsid nohup bash scripts/cluster/serve_gemma_judge.sh configs/cluster/metax_c550.env 5,6 \
#       > logs/serve-gemma.log 2>&1 < /dev/null &
# Stop it with the whole process group, so the vLLM server stops too: kill -- -PID
set -euo pipefail
profile=${1:?pass a profile, for example configs/cluster/metax_c550.env}
gpu_ids=${2:?pass comma-separated card indices, for example 5,6 (not recorded; pick spare cards)}
port=${3:-${PORT:-8000}} # vLLM's own default port; not recorded
cd "$(dirname "$0")/../.."
# shellcheck source=/dev/null
source "$profile"
# shellcheck source=scripts/lib.sh
source scripts/lib.sh

MODEL=${MODEL:-$MODEL_STORE/google/gemma-4-26B-A4B-it} # path not recorded; follows the
# $MODEL_STORE/<repo> convention other models use (provision.sh)
SERVED_NAME=${SERVED_NAME:-gemma-4-26B-A4B-it}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}              # not recorded; vLLM default (from the model config)
GPU_MEM_UTIL_JUDGE=${GPU_MEM_UTIL_JUDGE:-0.9} # not recorded; vLLM default

IFS=',' read -ra ids <<< "$gpu_ids"
tp=${#ids[@]}
export MACA_VISIBLE_DEVICES=$gpu_ids CUDA_VISIBLE_DEVICES=$gpu_ids

mkdir -p "$WORK/logs"
log=$WORK/logs/serve-gemma-$port.log
port_is_free "$port"
maxlen=()
[[ -z $MAX_MODEL_LEN ]] || maxlen=(--max-model-len "$MAX_MODEL_LEN")
vllm serve "$MODEL" --served-model-name "$SERVED_NAME" --port "$port" \
    --tensor-parallel-size "$tp" --gpu-memory-utilization "$GPU_MEM_UTIL_JUDGE" \
    "${maxlen[@]}" > "$log" 2>&1 &
server=$!
trap 'kill $server 2> /dev/null || true; wait "$server" 2> /dev/null || true' EXIT
trap 'exit 1' INT TERM
wait_until_ready "$port" "$server" "$log"

echo "JUDGE_URL=http://127.0.0.1:$port/v1"
echo "JUDGE_MODEL=$SERVED_NAME"
wait "$server"
