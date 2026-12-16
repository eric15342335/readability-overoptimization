"""Tests for the sweep queue's decisions: the job list, step parsing, stalls, exits and skips.

The process layer (launching, killpg, flock) is POSIX-only and is checked on the node.
"""

# pylint: disable=missing-function-docstring  # test names say what they check
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import sweep_queue as sq

JOB_LIST = Path(__file__).parents[1] / "configs" / "cluster" / "sweep.txt"


def _run(**kw: object) -> sq.Run:
    run = sq.Run(sq.Job("unbounded", "1", "0", "0"), Path("/ckpt/checkpoints/unbounded-g0"))
    for k, v in kw.items():
        setattr(run, k, v)
    return run


def test_job_list_has_the_26_jobs_in_priority_order() -> None:
    jobs = [
        (j.kind, int(j.seed), int(j.guards), j.kl_coef) for j in sq.parse_jobs(JOB_LIST.read_text())
    ]
    base = [(k, s, 0, "0") for s in range(1, 6) for k in ("unbounded", "band")]
    guards = [("unbounded", 1, g, "0") for g in (1, 2, 3, 4)]
    kl = [
        (k, s, 0, c)
        for s in (1, 2)
        for c in ("0.005", "0.02", "0.05")
        for k in ("unbounded", "band")
    ]
    assert jobs == base + guards + kl
    assert len(set(jobs)) == 26


def test_parse_jobs_skips_comments_and_rejects_short_lines() -> None:
    assert sq.parse_jobs("# c\n\nband 2 0 0.02  # note\n") == [sq.Job("band", "2", "0", "0.02")]
    with pytest.raises(ValueError, match="kind seed"):
        sq.parse_jobs("band 2 0\n")


def test_training_steps_ignore_the_validation_line_before_training() -> None:
    log = (
        b"(TaskRunner pid=7) step:90 - val-core/dev/reward/mean@1:1.5 - val-aux/x:2\n"
        b"Training Progress:  30%|###  | 90/300 [00:00<?, ?it/s]\r"
        b"(TaskRunner pid=7) step:91 - actor/pg_loss:0.1 - training/global_step:91 - x:0\n"
        b"(TaskRunner pid=7) step:92 - actor/pg_loss:0.2 - training/global_step:92 - x:0\n"
    )
    assert sq.training_steps(log) == [91, 92]


def test_new_steps_reads_only_complete_lines_once(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    log.write_bytes(b"old step:5 - training/global_step:5\nstep:6 - training/global_st")
    run = _run(offset=len(b"old step:5 - training/global_step:5\n"))
    assert sq.new_steps(run, log) == []
    with log.open("ab") as f:
        f.write(b"ep:6\nstep:7 - training/global_step:7\n")
    assert sq.new_steps(run, log) == [6, 7]
    assert sq.new_steps(run, log) == []


def test_checkpoint_step_reads_verls_tracker(tmp_path: Path) -> None:
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    assert sq.checkpoint_step(tmp_path) == 0
    tracker.write_text("300")
    assert sq.checkpoint_step(tmp_path) == 0  # dangling: no global_step_300 to resume from
    (tmp_path / "global_step_300").mkdir()
    assert sq.checkpoint_step(tmp_path) == 300
    tracker.write_text("30O")
    assert sq.checkpoint_step(tmp_path) == 0


def test_stall_uses_the_grace_period_until_the_first_step() -> None:
    run = _run(started=0.0)
    assert not sq.stalled(run, 44 * 60, stall_s=20 * 60, grace_s=45 * 60)
    assert sq.stalled(run, 46 * 60, stall_s=20 * 60, grace_s=45 * 60)
    run.progressed = 40 * 60
    assert not sq.stalled(run, 59 * 60, stall_s=20 * 60, grace_s=45 * 60)
    assert sq.stalled(run, 61 * 60, stall_s=20 * 60, grace_s=45 * 60)


def test_stalls_and_failed_exits_share_three_tries() -> None:
    run = _run(state="running", device=1, step=91)
    assert sq.after_attempt(run, "stalled", 90, 300)
    assert (run.state, run.device, run.tries) == ("pending", None, 1)
    assert sq.after_attempt(run, "exited 0", 90, 300)  # a clean exit that trained nothing is bad
    assert sq.after_attempt(run, "exited 1", 90, 300)
    assert (run.state, run.tries) == ("gave up", 3)
    assert run.reason == "try 3: exited 1 after step 91 without reaching STEPS"


def test_checkpoints_at_steps_mean_done_however_the_attempt_ended() -> None:
    run = _run(state="running", device=0, step=300)
    assert not sq.after_attempt(run, "exited 0", 300, 300)
    assert (run.state, run.tries, run.reason) == ("done", 0, "exited 0 after the final step")
    run = _run(state="running", device=0, step=299)
    assert not sq.after_attempt(run, "stalled", 300, 300)
    assert (run.state, run.reason) == ("done", "final checkpoint saved, final step not logged")


def test_device_retires_after_three_stepless_bad_attempts_or_survivors() -> None:
    bad = 0
    for _ in range(2):
        bad, why = sq.device_verdict(bad, was_bad=True, logged_step=False, emptied=True)
        assert why == ""
    assert sq.device_verdict(bad, was_bad=True, logged_step=True, emptied=True) == (0, "")
    assert sq.device_verdict(bad, was_bad=False, logged_step=False, emptied=True) == (2, "")
    bad, why = sq.device_verdict(bad, was_bad=True, logged_step=False, emptied=True)
    assert (bad, why) == (3, "3 attempts in a row failed before any training step")
    assert sq.device_verdict(0, was_bad=False, logged_step=True, emptied=False)[1] != ""


def test_status_text_lists_every_job_and_retired_device() -> None:
    runs = [
        _run(state="running", device=2, step=17),
        _run(state="gave up", reason="try 3: stalled"),
    ]
    lines = sq.status_text(runs, 0.0, {1: "a killed job left processes behind"}).splitlines()
    assert len(lines) == 5
    assert lines[2].split()[:5] == ["unbounded-g0", "running", "2", "17", "0"]
    assert lines[3].endswith("try 3: stalled")
    assert lines[4] == "device 1 retired: a killed job left processes behind"


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc and kills by session")
def test_kill_group_kills_a_child_that_left_the_job_process_group() -> None:
    # Ray moves its workers into process groups of their own; kill_group must still reach them.
    if sys.platform == "win32":  # lets mypy on Windows skip the POSIX-only calls below
        pytest.skip("POSIX only")
    child = "import os, time; os.setpgid(0, 0); time.sleep(60)"
    proc = subprocess.Popen(  # pylint: disable=consider-using-with  # kill_group ends it
        ["bash", "-c", f"{sys.executable} -c '{child}' & wait"], start_new_session=True
    )
    deadline = time.monotonic() + 10
    moved: list[int] = []
    while time.monotonic() < deadline:
        # pylint: disable-next=no-member,useless-suppression  # os.getpgid is POSIX only
        moved = [p for p in sq.session_pids(proc.pid) if os.getpgid(p) != proc.pid]
        if moved:
            break
        time.sleep(0.1)
    assert moved, "the child never moved to a process group of its own"
    assert sq.kill_group(proc)
    assert not sq.session_pids(proc.pid)
