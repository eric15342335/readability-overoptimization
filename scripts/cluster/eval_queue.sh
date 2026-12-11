#!/usr/bin/env bash
# One evaluation lane: evaluate finished training runs' checkpoints on one card until none is left.
#   CKPT_DIR=/absolute/checkpoint/root setsid nohup bash scripts/cluster/eval_queue.sh \
#       PROFILE <card> <port> <plan | N> >> logs/eval-queue-<card>.log 2>&1 < /dev/null &
# See docs/cluster.md#evaluation-lanes-eval_queuesh for the steps, status file and how to stop it.
set -uo pipefail # no -e: one failed run must not stop the lane
profile=${1:?pass a profile, for example configs/cluster/metax_c550.env}
card=${2:?pass a card index, for example 6}
port=${3:?pass a port, for example 8012}
spec=${4:?pass the steps: plan, or a number N for every N steps}
# Read before the profile on purpose: the profile's default CKPT_DIR holds old pilot checkpoints.
ckpt_root=${CKPT_DIR:?set CKPT_DIR to the checkpoint root, for example \$PROJECT_STORE/checkpoints/sweep-v1}
[[ $ckpt_root == /* ]] || {
    echo "CKPT_DIR must be an absolute path, not $ckpt_root" >&2; exit 1
}
[[ $spec == plan || $spec =~ ^[1-9][0-9]*$ ]] || {
    echo "steps must be plan or a number, not $spec" >&2; exit 1
}
cd "$(dirname "$0")/../.." || exit 1
# shellcheck source=/dev/null
source "$profile"
STEPS=${STEPS:-300}
# eval_checkpoints.sh refuses to start without both variables, so no lane can land on a training card.
export MACA_VISIBLE_DEVICES=$card CUDA_VISIBLE_DEVICES=$card PORT=$port
# Each run writes into its own RUN_DIR/eval, and pi_0 itself is evaluated once by hand, not once per
# run, so these two must not leak in from the caller's shell. REFERENCES, LIMIT and DATA_FILE do
# pass through to eval_checkpoints.sh.
unset OUT_DIR
export EVAL_BASE=0
status_file=$WORK/eval-status-$card.txt
mkdir -p "$WORK/logs" "$WORK/eval-locks"

declare -A state fails
current=idle
# write_status: replace the status file in one step, so a reader never sees half of it.
write_status() {
    {
        echo "pid $$, card $card, port $port, steps $spec, root $ckpt_root"
        echo "updated $(date -Is): $current"
        for name in "${!state[@]}"; do echo "$name: ${state[$name]}"; done | sort
    } > "$status_file.tmp"
    mv "$status_file.tmp" "$status_file"
}

# steps_for NAME: print the checkpoint steps to evaluate for one run, one per line.
steps_for() {
    local every=$spec
    if [[ $spec == plan ]]; then # the run plan's choice (task_plan.md step 3.7)
        every=30
        [[ $1 == unbounded-g0-kl0-s1-* || $1 == band-g0-kl0-s1-* ]] && every=10
    fi
    seq "$every" "$every" "$STEPS"
}

while true; do
    work_left=0
    for run in "$ckpt_root"/*/; do
        run=${run%/}
        name=$(basename "$run")
        tracker=$(cat "$run/latest_checkpointed_iteration.txt" 2> /dev/null || echo 0)
        # Only finished runs: a run still training would be evaluated with steps it has not saved.
        { [[ $tracker =~ ^[0-9]+$ ]] && ((tracker >= STEPS)); } || continue
        ((${fails[$name]:-0} < 3)) || continue
        mapfile -t steps < <(steps_for "$name")
        # With no step named, eval_checkpoints.sh would evaluate every saved step, so skip instead.
        ((${#steps[@]} > 0)) || continue
        current="evaluating $name since $(date -Is)"
        write_status
        # flock -n gives up at once with status 75 when another lane holds this run's lock. The
        # lock is held for as long as eval_checkpoints.sh runs and is freed when it exits.
        flock -n -E 75 "$WORK/eval-locks/$name.lock" \
            bash scripts/eval_checkpoints.sh "$profile" "$run" "${steps[@]}" \
            >> "$WORK/logs/eval-$name.log" 2>&1 < /dev/null
        rc=$?
        if ((rc == 0)); then
            state[$name]="done ($(date -Is))"
        elif ((rc == 75)); then
            state[$name]="another lane is evaluating it"
        else
            tries=$((${fails[$name]:-0} + 1))
            fails[$name]=$tries
            if ((tries < 3)); then
                state[$name]="failed with status $rc, attempt $tries of 3; see logs/eval-$name.log"
                work_left=1
            else
                state[$name]="gave up after 3 failures; see logs/eval-$name.log"
            fi
        fi
        current=idle
        write_status
    done
    # A run that another lane holds is that lane's work, so it does not keep this lane alive.
    # The pattern is anchored to the interpreter, so it does not match an ssh shell whose command
    # line merely mentions the file (AGENTS.md).
    if ((work_left == 0)) && ! pgrep -f "^[^ ]*python3? [^ ]*sweep_queue\.py" > /dev/null; then
        current="exited: no work left and no training queue running"
        write_status
        exit 0
    fi
    current="sleeping 5 minutes since $(date -Is)"
    write_status
    sleep 300
done
