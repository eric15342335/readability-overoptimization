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
# <out.jsonl> must be an absolute path, for example under $RESULTS_DIR on the tenant drive. The
# script changes into the repository first, so a relative path would land under /root, which dies
# with the instance.
# GPU_MEM_UTIL comes from the caller's environment, else from the profile (0.3, its share when the
# card is shared). Pass GPU_MEM_UTIL=0.8 when this job has the card to itself.
# The exit trap stops the server when the script ends, fails, gets Ctrl-C, or its process group is
# killed (kill -- -PGID). A plain kill of the script's PID waits for the running bon call to end.
set -uo pipefail
profile=${1:?pass a profile, for example configs/cluster/metax_c550.env}
device=${2:?pass a device index}
port=${3:?pass a port, for example 8100}
data=${4:?pass a parquet file, for example data/dev.parquet}
n=${5:?pass the samples per paragraph, for example 1}
limit=${6:?pass a paragraph limit, or - for all}
out=${7:?pass an output .jsonl path}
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
trap 'kill "$server" 2> /dev/null; wait "$server"' EXIT
trap 'exit 1' INT TERM
# The engine takes about 40 s on one card, longer when several start at once; wait_until_ready
# allows 20 minutes. It asks without a proxy: the image's http_proxy also catches 127.0.0.1, so
# plain curl never reached the server.
wait_until_ready "$port" "$server" "$WORK/logs/server-$port.log" || exit 1
args=(--base-url "http://127.0.0.1:$port/v1" --model pi0 --data "$data" --n "$n" --out "$out")
[[ $limit == - ]] || args+=(--limit "$limit")
readability-overoptimization bon "${args[@]}"
