#!/usr/bin/env bash
# Bring an instance up from the PC: copy the repo, seed the tenant drive once, run provision.sh.
#   PORT=<ssh-port> scripts/cluster/up.sh   (Git Bash; safe to run again)
# See docs/cluster.md#bring-up-a-node for HOST, PROFILE, PAYLOAD_SRC, TOOLKIT, RESEED, FORCE, SSH.
set -euo pipefail
: "${PORT:?set PORT to the instance SSH port}"
# The SSH gateway is private, so it lives in the git-ignored .env (.env.example lists it).
env_file=$(dirname "$0")/../../.env
if [[ -f $env_file ]]; then
    set -a
    # shellcheck source=/dev/null
    source "$env_file"
    set +a
fi
HOST=${HOST:-root@${CLUSTER_SSH_HOST:?set CLUSTER_SSH_HOST in .env (see .env.example)}}
PROFILE=${PROFILE:-configs/cluster/metax_c550.env}
PAYLOAD_SRC=${PAYLOAD_SRC:-.scratch} # the large files git does not track
# TOOLKIT (optional) names a toolkit checkout whose lib/ replaces the copy in scripts/cluster/toolkit.
LIB=${TOOLKIT:+$TOOLKIT/lib}
LIB=${LIB:-scripts/cluster/toolkit}
repo=$(git rev-parse --show-toplevel)
cd "$repo"
# One definition of WORK, read from the profile the instance will use.
# shellcheck source=/dev/null
WORK=$(
    source "$PROFILE" > /dev/null 2>&1
    echo "$WORK"
)
# Git's ssh, not Windows', so it can reach the ssh-agent socket that holds the key.
ssh=${SSH:-ssh}
remote=("$ssh" -o StrictHostKeyChecking=accept-new -o ClearAllForwardings=yes -o BatchMode=yes
    -p "$PORT" "$HOST")
"${remote[@]}" true || {
    echo "cannot reach $HOST on port $PORT" >&2; exit 1
}

echo "== repo -> $HOST:$WORK"
# -z and --null, because this tree sits under a non-ASCII path and git quotes such names otherwise.
git ls-files -coz --exclude-standard | tar --null -T - -czf - |
    "${remote[@]}" "mkdir -p '$WORK' && tar -C '$WORK' -xzf -"

# server-packages.sh and ram_stage.py come from the cluster toolkit; provision.sh needs both.
[[ -f $LIB/server-packages.sh && -f $LIB/ram_stage.py ]] ||
    {
        echo "no server-packages.sh and ram_stage.py in $LIB" >&2; exit 1
    }
tar -C "$LIB" -czf - server-packages.sh ram_stage.py |
    "${remote[@]}" "mkdir -p '$WORK/toolkit' && tar -C '$WORK/toolkit' -xzf -"

echo "== payload -> tenant drive (first instance only)"
"${remote[@]}" "source '$WORK/$PROFILE' && test -d \"\$MODEL_STORE\"" ||
    {
        echo "MODEL_STORE in $PROFILE is not a folder on the instance; set it there" >&2; exit 1
    }
# .seeded is written last, so a transfer cut short does not look complete. RESEED=1 redoes it.
if [[ ${RESEED:-0} != 1 ]] && "${remote[@]}" "source '$WORK/$PROFILE' && test -f \$PAYLOAD/.seeded"; then
    echo "   already seeded"
else
    # cd, not tar -C: the shell expands the wheel glob where it stands, not in tar's directory.
    (cd "$PAYLOAD_SRC" && tar -czf - data data-smoke nltk_data.tar.gz en_core_web_sm-*.whl) |
        "${remote[@]}" "source '$WORK/$PROFILE' && mkdir -p \$PAYLOAD && tar -C \$PAYLOAD -xzf - &&
            test -s \$PAYLOAD/nltk_data.tar.gz && test -s \$PAYLOAD/data/rl.parquet &&
            ls \$PAYLOAD/en_core_web_sm-*.whl > /dev/null && date -Is > \$PAYLOAD/.seeded && ls \$PAYLOAD"
fi

echo "== provision"
"${remote[@]}" "cd '$WORK' && FORCE='${FORCE:-}' bash scripts/cluster/provision.sh '$PROFILE'"
