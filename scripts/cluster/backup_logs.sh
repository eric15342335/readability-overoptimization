#!/usr/bin/env bash
# Mirror training logs to the tenant drive every five minutes.
#   setsid nohup bash scripts/cluster/backup_logs.sh configs/cluster/PROFILE.env > /dev/null 2>&1 &
# See docs/cluster.md#keep-the-logs.
set -euo pipefail
profile=${1:?pass a profile, for example configs/cluster/metax_c550.env}
cd "$(dirname "$0")/../.."
# shellcheck source=/dev/null
source "$profile"
: "${PROJECT_STORE:?PROJECT_STORE is unset; the profile must set it under MODEL_STORE}"
# The hostname keeps a replacement instance from overwriting this one's logs.
dest=$PROJECT_STORE/logs/$(hostname)
mkdir -p "$dest"
while true; do
    # -u so a growing log is recopied and a finished one is not; no match yet is not an error.
    cp -pu "$WORK"/logs/*.log "$WORK"/sweep-status.txt "$dest/" 2> /dev/null || true
    date -Is > "$dest/.last-sync"
    sleep 300
done
