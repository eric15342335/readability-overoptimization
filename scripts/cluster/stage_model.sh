#!/usr/bin/env bash
# Stage a model in RAM with the toolkit's ram_stage.py, wait until it is ready, print the RAM path.
#   bash scripts/cluster/stage_model.sh configs/cluster/PROFILE.env SOURCE_DIR NAME
# See docs/cluster.md#stage-a-model-in-ram; the RAM holder must outlive every user of the copy.
set -euo pipefail
# shellcheck source=/dev/null
source "${1:?pass a profile, for example configs/cluster/metax_c550.env}"
: "${RAM_DIR:?RAM_DIR is empty in $1; this script is for cluster profiles}"
src=${2:?pass the source directory, for example /root/models/Qwen/Qwen3-1.7B}
name=${3:?pass a name for the RAM copy, for example Qwen3-1.7B}
dest=$RAM_DIR/$name
if [[ -f $dest/RAM_STAGE_READY.json ]]; then
    echo "Reusing $dest; check that its keeper is alive: pgrep -af ram_stage.py" >&2
    echo "$dest"
    exit 0
fi
mkdir -p "$WORK/logs" "$RAM_DIR"
setsid nohup python3 "$WORK/toolkit/ram_stage.py" "$dest" --source "$src" \
    > "$WORK/logs/stage-$name.log" 2>&1 < /dev/null &
keeper=$!
until [[ -f $dest/RAM_STAGE_READY.json ]]; do
    kill -0 "$keeper" 2> /dev/null || {
        echo "ram_stage.py exited; see $WORK/logs/stage-$name.log" >&2; exit 1
    }
    sleep 10
done
echo "$dest"
