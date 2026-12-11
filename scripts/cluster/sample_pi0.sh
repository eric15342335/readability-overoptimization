#!/usr/bin/env bash
# Sample from the starting model (pi_0) on one card, for a baseline or a best-of-n curve.
#   bash scripts/cluster/sample_pi0.sh PROFILE <device> <port> <data.parquet> <n> <limit|-> \
#       </absolute/out.jsonl>
# See docs/cluster.md#sample-the-starting-model for the recorded baseline calls and GPU_MEM_UTIL.
set -euo pipefail
profile=${1:?pass a profile, for example configs/cluster/metax_c550.env}
device=${2:?pass a device index}
port=${3:?pass a port, for example 8100}
data=${4:?pass a parquet file, for example data/dev.parquet}
n=${5:?pass the samples per paragraph, for example 1}
limit=${6:?pass a paragraph limit, or - for all}
out=${7:?pass an output .jsonl path}
# The script changes into the repository, so a relative path would land under /root, which dies.
[[ $out == /* ]] || {
    echo "pass an absolute output path, for example \$RESULTS_DIR/x.jsonl, not $out" >&2; exit 1
}
cd "$(dirname "$0")/../.." || exit 1
# shellcheck source=/dev/null
source "$profile"
# shellcheck source=scripts/lib.sh
source scripts/lib.sh
mkdir -p "$(dirname "$out")" "$WORK/logs"
export MACA_VISIBLE_DEVICES=$device CUDA_VISIBLE_DEVICES=$device
python3 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL:-$RAM_DIR/Qwen3-1.7B}" --served-model-name pi0 \
    --port "$port" --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len 1024 \
    > "$WORK/logs/server-$port.log" 2>&1 &
server=$!
# INT and TERM exit, and the exit trap then stops the server and waits until it has released the
# card and the port.
trap 'kill "$server" 2> /dev/null || true; wait "$server" || true' EXIT
trap 'exit 1' INT TERM
wait_until_ready "$port" "$server" "$WORK/logs/server-$port.log" || exit 1
args=(--base-url "http://127.0.0.1:$port/v1" --model pi0 --data "$data" --n "$n" --out "$out")
[[ $limit == - ]] || args+=(--limit "$limit")
readability-overoptimization bon "${args[@]}"
