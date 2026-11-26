# Shared shell helpers. Source it, do not run it:  source scripts/lib.sh
# shellcheck shell=bash

# wait_until_ready PORT PID LOG: block until the vLLM server on PORT answers /health. Fails if the
# server process PID exits first or if it is not ready after 20 minutes; LOG is named in the error.
wait_until_ready() {
    local port=$1 pid=$2 log=$3 deadline=$((SECONDS + 1200))
    until curl -sf "http://127.0.0.1:$port/health" > /dev/null; do
        kill -0 "$pid" 2> /dev/null || { echo "vllm exited; see $log" >&2; return 1; }
        ((SECONDS < deadline)) || { echo "vllm not ready after 20 min; see $log" >&2; return 1; }
        sleep 5
    done
}

# port_is_free PORT: fail with a message if something already answers on PORT.
port_is_free() {
    if curl -sf "http://127.0.0.1:$1/health" > /dev/null; then
        echo "port $1 already serves something; stop it first" >&2
        return 1
    fi
}
