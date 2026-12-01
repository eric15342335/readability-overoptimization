#!/usr/bin/env bash
# Sample from the untrained policy on one device, for a baseline or a best-of-n curve:
#   bash scripts/cluster/sample_pi0.sh PROFILE <device> <port> <data.parquet> <n> <limit|-> <out.jsonl>
# It serves the staged weights with vLLM directly, not through verl: pi_0 needs no trainer.
#
# The three baselines in the results came from exactly these calls, with $R as $RESULTS_DIR:
#   <dev> 8100 data/dev.parquet  1    -  $R/pi0-dev-n1.jsonl     then: describe --nli, for the table
#   <dev> 8103 data/test.parquet 1    -  $R/pi0-test-n1.jsonl
#   <dev> 8102 data/dev.parquet  1024 50 $R/bon-dev-n1024.jsonl  reward against KL, 50 paragraphs
# A separate port per device, so several of these can share a node.
set -uo pipefail
profile=${1:?pass a profile, for example configs/cluster/metax_c550.env}
device=${2:?pass a device index}
port=${3:?pass a port, for example 8100}
data=${4:?pass a parquet file, for example data/dev.parquet}
n=${5:?pass the samples per paragraph, for example 1}
limit=${6:?pass a paragraph limit, or - for all}
out=${7:?pass an output .jsonl path}
cd "$(dirname "$0")/../.."
# shellcheck source=/dev/null
source "$profile"
mkdir -p "$(dirname "$out")" "$WORK/logs"
export MACA_VISIBLE_DEVICES=$device CUDA_VISIBLE_DEVICES=$device
python3 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL:-$RAM_DIR/Qwen3-1.7B}" --served-model-name pi0 \
    --port "$port" --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len 1024 \
    > "$WORK/logs/server-$port.log" 2>&1 &
server=$!
# The engine takes about 40 s on one card, longer when several start at once; 150 tries is 12 min.
for _ in $(seq 1 150); do
    curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null && break
    sleep 5
done
if ! curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null; then
    echo "server on port $port never became ready; see $WORK/logs/server-$port.log" >&2
    kill "$server"
    exit 1
fi
args=(--base-url "http://127.0.0.1:$port/v1" --model pi0 --data "$data" --n "$n" --out "$out")
[ "$limit" = - ] || args+=(--limit "$limit")
readability-overoptimization bon "${args[@]}"
status=$?
kill "$server"
exit "$status"
