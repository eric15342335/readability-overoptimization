#!/usr/bin/env bash
# Serve the Gemma judge for the LLM-judge reward runs and print the JUDGE_URL and JUDGE_MODEL.
#   setsid nohup bash scripts/cluster/serve_gemma_judge.sh PROFILE GPU_IDS [PORT] \
#       > logs/serve-gemma.log 2>&1 < /dev/null &
# See docs/cluster.md#serve-the-gemma-judge: the original serve command was not recorded.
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
