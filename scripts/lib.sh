# Shared shell helpers. Source it, do not run it:  source scripts/lib.sh
# shellcheck shell=bash

# health_ok PORT: succeed when the server on PORT answers /health. Uses Python, not curl, because
# the MetaX verl image ships no curl.
health_ok() {
    # An explicit empty proxy handler: urllib otherwise sends even 127.0.0.1 through http_proxy.
    python3 -c 'import sys, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
opener.open(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=5)' "$1" 2> /dev/null
}

# wait_until_ready PORT PID LOG: block until the vLLM server on PORT answers /health. Fails if the
# server process PID exits first or if it is not ready after 20 minutes; LOG is named in the error.
wait_until_ready() {
    local port=$1 pid=$2 log=$3 deadline=$((SECONDS + 1200))
    until health_ok "$port"; do
        kill -0 "$pid" 2> /dev/null || {
            echo "vllm exited; see $log" >&2; return 1
        }
        ((SECONDS < deadline)) || {
            echo "vllm not ready after 20 min; see $log" >&2; return 1
        }
        sleep 5
    done
}

# port_is_free PORT: fail with a message if anything holds PORT, healthy or still starting up.
port_is_free() {
    if command -v ss > /dev/null && ss -ltnH "sport = :$1" | grep -q .; then
        echo "port $1 is already bound; stop what holds it first" >&2
        return 1
    fi
    if health_ok "$1"; then
        echo "port $1 already serves something; stop it first" >&2
        return 1
    fi
}
