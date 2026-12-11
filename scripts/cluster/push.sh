#!/usr/bin/env bash
# Copy this repository plus the toolkit's RAM stager and apt helper to a GPU instance (Git Bash).
#   PORT=<ssh-port> TOOLKIT=<toolkit folder> scripts/cluster/push.sh
# See docs/cluster.md#update-the-code-on-a-node.
set -euo pipefail
: "${PORT:?set PORT to the instance SSH port}"
: "${TOOLKIT:?set TOOLKIT to the cluster toolkit folder, whose lib/ holds xfer.sh}"
repo=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT # only the archive this script created
git -C "$repo" ls-files -co --exclude-standard | tar -C "$repo" -czf "$tmp/readability.tar.gz" -T -
export PORT
"$TOOLKIT/lib/xfer.sh" push "$tmp/readability.tar.gz" /root/readability/readability.tar.gz --replace
for f in ram_stage.py server-packages.sh; do
    "$TOOLKIT/lib/xfer.sh" push "$repo/scripts/cluster/toolkit/$f" "/root/readability/toolkit/$f" --replace
done
echo "Next, on the server: cd /root/readability && tar -xzf readability.tar.gz"
echo "  (the package is editable; run scripts/cluster/bootstrap.sh only if the dependencies changed)"
