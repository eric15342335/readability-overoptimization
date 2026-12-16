"""Run the sweep's GRPO jobs on one node, at most SLOTS at a time, with nobody watching.

On the instance, from /root/readability, after sourcing the profile:
    setsid nohup python3 scripts/cluster/sweep_queue.py configs/cluster/metax_c550.env \
        configs/cluster/sweep.txt >> logs/sweep.log 2>&1 < /dev/null &
Check on it:
    cat sweep-status.txt; tail logs/sweep.log

The laptop is off while this runs, so the queue lives on the node in its own session and needs
nothing from the PC. Each job is scripts/cluster/run_arm.sh on its own device; a job whose
checkpoints already reach STEPS is skipped, because relaunching it would "succeed" without training
(AGENTS.md). Each job's output is appended to $WORK/logs/<checkpoint dir>-<run name>.log, so a
relaunch resumes the same log, and backup_logs.sh, which the queue keeps running, copies those logs
to the tenant drive. sweep.log, the queue's own record of launches, stalls and give-ups, is copied
with them.

A job is stalled when its log shows no new training step for STALL_MIN minutes (default 20), or
none at all for GRACE_MIN minutes after launch (default 45), since loading the model and the first
validation pass come before step 1. Log activity alone is not progress: a run once kept writing
lines for 12 minutes without completing a step. A stalled job is killed and relaunched, and
resumes from its last checkpoint. After 3 bad attempts, stalls and failed exits counted together,
the queue gives up on it, records why in the status file, and moves on. SLOTS defaults to 3, the
most runs verified to fit in host RAM at once.

A device is retired, and never used again, when a killed job leaves processes behind on it or when
3 attempts in a row on it fail before any training step. Either points at the card rather than the
job. With no device left the queue lets running jobs finish and exits.

Stopping the queue (kill <pid>) stops its jobs too. If it is killed with -9 they keep running, and a
new queue refuses to start while any verl trainer is alive, so two runs never share a checkpoint
directory.

Check run before the real sweep, 10 steps of the first three jobs. It needs its own CKPT_DIR: the
run name leaves out STEPS, so a 10-step check would otherwise put its checkpoints under the real
run's name, and the real run would resume from step 10. The log names include the checkpoint
directory for the same reason.
    grep -m3 '^[a-z]' configs/cluster/sweep.txt > sweep-check.txt
    CKPT_DIR=$PROJECT_STORE/checkpoints-check STEPS=10 setsid nohup python3 \
        scripts/cluster/sweep_queue.py configs/cluster/metax_c550.env sweep-check.txt \
        >> logs/sweep.log 2>&1 < /dev/null &
When it exits, all three should be done; started again, it should skip all three at once.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

MAX_TRIES = 3
POLL_S = 60
# verl's console logger prints "step:N - key:value - ..." for every logged dict. The validation
# before step 1 is logged that way too, at the restored step, so count only the per-step training
# metrics, which carry training/global_step (verl 0.9.0 ray_trainer.fit, utils/logger).
STEP = re.compile(rb"training/global_step:(\d+)")


@dataclass(frozen=True)
class Job:
    """One line of the job list: the arm settings run_arm.sh takes."""

    kind: str
    seed: str
    guards: str
    kl_coef: str


@dataclass
class Run:  # pylint: disable=too-many-instance-attributes  # one flat record per job
    """What the queue knows about one job.

    ``started`` and ``progressed`` are time.monotonic() values; ``progressed`` is None until the
    current attempt logs a training step.
    """

    job: Job
    ckpt_dir: Path
    state: str = "pending"  # pending, running, done, gave up or stopped
    step: int | None = None
    tries: int = 0
    reason: str = ""
    device: int | None = None
    started: float = 0.0
    progressed: float | None = None
    offset: int = 0


def parse_jobs(text: str) -> list[Job]:
    """Read the job list, in order, skipping blank lines and # comments."""
    jobs = []
    for line in text.splitlines():
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        if len(fields) != 4:
            raise ValueError(f"want 'kind seed guards kl_coef', got {line!r}")
        jobs.append(Job(*fields))
    return jobs


def training_steps(log: bytes) -> list[int]:
    """Return the training step numbers in a piece of a verl console log, in order."""
    return [int(m) for m in STEP.findall(log)]


def checkpoint_step(ckpt_dir: Path) -> int:
    """Return the last step verl saved in ckpt_dir, or 0.

    verl rewrites the tracker after every save, including the one it always makes at the final step
    (ray_trainer._save_checkpoint and fit in verl 0.9.0). The step counts only if its global_step_N
    directory is there too, since that is what verl resumes from.
    """
    try:
        step = int((ckpt_dir / "latest_checkpointed_iteration.txt").read_text().strip())
        return step if (ckpt_dir / f"global_step_{step}").is_dir() else 0
    except (OSError, ValueError):
        return 0


def stalled(run: Run, now: float, stall_s: float, grace_s: float) -> bool:
    """Tell whether a running job has gone too long without a new training step."""
    if run.progressed is None:
        return now - run.started > grace_s
    return now - run.progressed > stall_s


def after_attempt(run: Run, how: str, ckpt: int, steps: int) -> bool:
    """Record how a job's attempt ended ("stalled", "exited 1") and return whether it was bad.

    Checkpoints at STEPS mean done, however the attempt ended. Otherwise a stall or any exit, a
    clean one included, uses up one of the MAX_TRIES tries.
    """
    run.device = None
    if ckpt >= steps:
        run.state = "done"
        if run.step == steps:
            run.reason = f"{how} after the final step"
        else:
            run.reason = "final checkpoint saved, final step not logged"
        return False
    run.tries += 1
    why = f"try {run.tries}: {how} after step {run.step} without reaching STEPS"
    if run.tries >= MAX_TRIES:
        run.state, run.reason = "gave up", why
    else:
        run.state, run.reason = "pending", f"{why}, relaunching"
    return True


def device_verdict(bad: int, was_bad: bool, logged_step: bool, emptied: bool) -> tuple[int, str]:
    """Update a device's count of bad attempts in a row that logged no training step.

    Return the new count and why the device should be retired, or "" to keep using it.
    """
    if not emptied:
        return bad, "a killed job left processes behind"
    if logged_step:
        bad = 0
    elif was_bad:
        bad += 1
    if bad >= MAX_TRIES:
        return bad, f"{bad} attempts in a row failed before any training step"
    return bad, ""


def status_text(runs: list[Run], now: float, retired: dict[int, str]) -> str:
    """Format the status file, one row per job, then any retired devices."""
    rows = [f"sweep_queue status at {datetime.fromtimestamp(now).isoformat(timespec='seconds')}"]
    rows.append(f"{'run':<64} {'state':<8} {'dev':>3} {'step':>4} {'tries':>5}  reason")
    for r in runs:
        dev = "-" if r.device is None else str(r.device)
        step = "-" if r.step is None else str(r.step)
        rows.append(
            f"{r.ckpt_dir.name:<64} {r.state:<8} {dev:>3} {step:>4} {r.tries:>5}  {r.reason}"
        )
    rows += [f"device {d} retired: {why}" for d, why in sorted(retired.items())]
    return "\n".join(rows) + "\n"


# Everything below starts and kills processes. It is POSIX-only and is checked on the node.


def say(msg: str) -> None:
    """Write one line to the queue's own log."""
    print(f"{datetime.now().isoformat(timespec='seconds')} {msg}", flush=True)


def job_env(job: Job, steps: int) -> dict[str, str]:
    """Return the environment run_arm.sh reads the arm settings from."""
    env = {k: v for k, v in os.environ.items() if k != "PRINT_CKPT_DIR"}
    # Unbuffered, so step lines reach the log when they happen and the stall clock reads them.
    env |= {"GUARDS": job.guards, "KL_COEF": job.kl_coef, "STEPS": str(steps)}
    return env | {"PYTHONUNBUFFERED": "1"}


def arm_command(profile: str, device: int, job: Job) -> list[str]:
    """Return the run_arm.sh command line for one job."""
    return ["bash", "scripts/cluster/run_arm.sh", profile, str(device), job.kind, job.seed]


def ckpt_dir_of(profile: str, job: Job, steps: int) -> Path:
    """Return the job's checkpoint directory, whose last part is the run name.

    train_grpo.sh builds the name from the arm settings, and a copy of that formula here would
    drift from it silently. Asking train_grpo.sh, through run_arm.sh's defaults, keeps one source.
    """
    probe = subprocess.run(
        arm_command(profile, 0, job),
        env={**job_env(job, steps), "PRINT_CKPT_DIR": "1"},
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode:
        raise RuntimeError(f"PRINT_CKPT_DIR=1 run_arm.sh failed for {job}: {probe.stderr.strip()}")
    return Path(probe.stdout.strip().splitlines()[-1])


def profile_values(profile: str, *names: str) -> list[str]:
    """Read values the profile sets by sourcing it, as the shell scripts do."""
    script = 'source "$1"; shift; for n; do printf "%s\\n" "${!n}"; done'
    out = subprocess.run(
        ["bash", "-c", script, "_", profile, *names], check=True, capture_output=True, text=True
    ).stdout
    return out.splitlines()


def running(pattern: str) -> bool:
    """Tell whether a process whose command line matches pattern is alive (pgrep skips itself)."""
    return (
        subprocess.run(["pgrep", "-f", pattern], capture_output=True, check=False).returncode == 0
    )


def launch(run: Run, profile: str, device: int, log: Path, steps: int) -> subprocess.Popen[bytes]:
    """Start one job in a session of its own, appending to its log."""
    with log.open("ab") as f:
        f.write(f"\n=== sweep_queue: launch on device {device} at {datetime.now()} ===\n".encode())
        f.flush()
        run.offset = f.tell()
        # start_new_session makes the job the leader of a new session, so a stall can be killed
        # by session (kill_group) without touching the other jobs.
        proc = subprocess.Popen(  # pylint: disable=consider-using-with  # kill_group ends it
            arm_command(profile, device, run.job),
            env=job_env(run.job, steps),
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    run.state, run.device, run.started, run.progressed = "running", device, time.monotonic(), None
    return proc


def new_steps(run: Run, log: Path) -> list[int]:
    """Return the training steps logged since the last look.

    It stops at the last complete line, so a line still being written is read whole next time.
    """
    with log.open("rb") as f:
        f.seek(run.offset)
        chunk = f.read()
    end = chunk.rfind(b"\n") + 1
    run.offset += end
    return training_steps(chunk[:end])


def session_pids(sid: int) -> list[int]:
    """Return the live processes of a session; zombies are left out, since they hold nothing."""
    pids = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError, ValueError, IndexError):
            # After the command name in parentheses: state, ppid, pgrp, session.
            fields = stat.read_text().rsplit(")", 1)[1].split()
            if int(fields[3]) == sid and fields[0] != "Z":
                pids.append(int(stat.parent.name))
    return pids


def kill_group(proc: subprocess.Popen[bytes]) -> bool:
    """Kill every process of a job's session and wait for it to empty; return whether it did.

    Each verl run starts its own local Ray cluster. Ray moves its workers (ray::TaskRunnerV1.run,
    ray::IDLE and others) into process groups of their own, so killing the job's process group
    missed them: in the stall test of 2026-12-05 the trainer's workers survived the kill, and one
    kept training and saved a checkpoint into the folder that the relaunched job resumed from. They
    stay in the job's session, so the whole session is killed instead.
    """
    if sys.platform == "win32":  # lets mypy on Windows skip the POSIX-only calls below
        raise SystemExit("sweep_queue.py runs on the Linux node only")
    for sig in (signal.SIGTERM, signal.SIGKILL):  # pylint: disable=no-member,useless-suppression  # POSIX only
        for _ in range(30):
            proc.poll()  # reap the leader, or its zombie keeps the group alive
            pids = session_pids(proc.pid)
            if not pids:
                return True
            for pid in pids:  # every round, so a process started meanwhile is caught too
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, sig)
            time.sleep(2)
    return False


def survivors(sid: int) -> str:
    """List the processes still in a session."""
    pids = ",".join(map(str, session_pids(sid))) or "0"
    out = subprocess.run(
        ["ps", "-o", "pid=,stat=,args=", "-p", pids], capture_output=True, text=True, check=False
    )
    return out.stdout.strip().replace("\n", "; ")


@dataclass(frozen=True)
class Settings:
    """The queue's settings, fixed when it starts."""

    profile: str
    work: Path
    slots: int
    steps: int
    stall_s: float
    grace_s: float

    @property
    def logs(self) -> Path:
        """Return the folder of the job logs."""
        return self.work / "logs"


class Queue:
    """The jobs, their processes and the devices, while the queue runs."""

    def __init__(self, cfg: Settings, runs: list[Run]) -> None:
        """Start with no job launched and no device retired."""
        self.cfg = cfg
        self.runs = runs
        self.procs: dict[int, subprocess.Popen[bytes]] = {}
        self.bad = dict.fromkeys(range(cfg.slots), 0)
        self.retired: dict[int, str] = {}
        self.stop: list[int] = []

    def log_of(self, r: Run) -> Path:
        """Return the log a job's attempts append to."""
        return self.cfg.logs / f"{r.ckpt_dir.parent.name}-{r.ckpt_dir.name}.log"

    def keep_backup(self) -> None:
        """Start backup_logs.sh unless it is running."""
        if not running("scripts/cluster/backup_logs.sh"):
            with (self.cfg.logs / "backup.log").open("ab") as f:
                # pylint: disable-next=consider-using-with  # left running in its own session
                subprocess.Popen(
                    ["bash", "scripts/cluster/backup_logs.sh", self.cfg.profile],
                    stdin=subprocess.DEVNULL,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            say("started backup_logs.sh")

    def end_attempt(self, i: int, r: Run, how: str) -> None:
        """Kill a job's session, record how its attempt ended, and retire its device if need be."""
        device = r.device
        assert device is not None
        emptied = kill_group(self.procs[i])  # also clears what a finished job left on its device
        if not emptied:
            say(f"device {device}: processes survived SIGKILL: {survivors(self.procs[i].pid)}")
        self.procs.pop(i)
        was_bad = after_attempt(r, how, checkpoint_step(r.ckpt_dir), self.cfg.steps)
        say(f"{r.ckpt_dir.name}: {r.state}, {r.reason}")
        logged_step = r.progressed is not None
        self.bad[device], why = device_verdict(self.bad[device], was_bad, logged_step, emptied)
        if why:
            self.retired[device] = why
            say(f"device {device} retired: {why}")

    def work_left(self) -> bool:
        """Tell whether a job is running, or pending with a device left to run it."""
        usable = len(self.retired) < self.cfg.slots
        return any(r.state == "running" or (r.state == "pending" and usable) for r in self.runs)

    def write_status(self) -> None:
        """Replace the status file in one step, so a reader never sees half of it."""
        status = self.cfg.work / "sweep-status.txt"
        status.with_suffix(".tmp").write_text(
            status_text(self.runs, time.time(), self.retired), "utf-8"
        )
        status.with_suffix(".tmp").replace(status)

    def check_running(self) -> None:
        """Read the new steps of every running job, and end the attempts that exited or stalled."""
        for i, r in enumerate(self.runs):
            if r.state != "running":
                continue
            code = self.procs[i].poll()  # before reading the log, so its last lines are read
            found = new_steps(r, self.log_of(r))
            now = time.monotonic()
            if found:
                r.step, r.progressed = found[-1], now
            if code is not None:
                self.end_attempt(i, r, f"exited {code}")
            elif stalled(r, now, self.cfg.stall_s, self.cfg.grace_s):
                self.end_attempt(i, r, "stalled")

    def launch_pending(self) -> None:
        """Skip the pending jobs whose checkpoints reach STEPS; launch the rest on free devices."""
        busy = {r.device for r in self.runs}
        free = [d for d in range(self.cfg.slots) if d not in self.retired and d not in busy]
        for i, r in enumerate(self.runs):
            if self.stop or r.state != "pending":
                continue
            ckpt = checkpoint_step(r.ckpt_dir)
            if ckpt >= self.cfg.steps:
                r.state, r.reason = "done", "checkpoints already reach STEPS, skipped"
                say(f"{r.ckpt_dir.name}: {r.reason}")
                continue
            if not free:
                continue
            device = free.pop(0)
            self.procs[i] = launch(r, self.cfg.profile, device, self.log_of(r), self.cfg.steps)
            start = f"resuming from checkpoint step {ckpt}" if ckpt else "from scratch"
            say(f"{r.ckpt_dir.name}: launched on device {device}, {start}, log {self.log_of(r)}")

    def run(self) -> int:
        """Poll the jobs until no work is left or a stop signal comes, then shut down."""
        root = self.runs[0].ckpt_dir.parent
        free_gb = shutil.disk_usage(next(p for p in (root, *root.parents) if p.exists())).free / 1e9
        cfg = self.cfg
        say(
            f"{len(self.runs)} jobs, {cfg.slots} slots, STEPS={cfg.steps}, under {root}, "
            f"{free_gb:.0f} GB free"
        )
        while not self.stop and self.work_left():
            try:
                self.keep_backup()
                self.check_running()
                self.launch_pending()
                self.write_status()
            # one bad pass must not take down healthy jobs
            except Exception:  # noqa: BLE001  # pylint: disable=broad-exception-caught
                say(f"error in this pass, carrying on:\n{traceback.format_exc()}")
            # A sleep of one second at a time, so a stop signal is acted on at once.
            for _ in range(POLL_S if self.work_left() else 0):
                if self.stop:
                    break
                time.sleep(1)
        return self.shut_down()

    def shut_down(self) -> int:
        """Kill the jobs still running, write the final status, and return the exit code."""
        if self.stop:
            say(f"stopping on signal {self.stop[0]}; killing {len(self.procs)} running jobs")
        for i in list(self.procs):
            r = self.runs[i]
            if not kill_group(self.procs[i]):
                say(
                    f"device {r.device}: processes survived SIGKILL: {survivors(self.procs[i].pid)}"
                )
            self.procs.pop(i)
            r.state, r.device, r.reason = "stopped", None, "queue stopped"
        all_retired = len(self.retired) == self.cfg.slots
        for r in self.runs:
            if r.state == "pending" and all_retired:
                r.reason = "not run: every device is retired"
        self.write_status()
        left = [r for r in self.runs if r.state != "done"]
        if all_retired:
            say("every device is retired; see sweep-status.txt")
        say(f"finished: {len(self.runs) - len(left)} done, {len(left)} not done")
        return 1 if left else 0


def main() -> int:
    """Run every job in the list to the end or until the queue gives up on it."""
    if sys.platform == "win32":  # lets mypy on Windows skip the POSIX-only calls below
        raise SystemExit("sweep_queue.py runs on the Linux node only")
    # POSIX only; the decision logic above is tested on Windows
    import fcntl  # noqa: PLC0415  # pylint: disable=import-outside-toplevel,import-error,useless-suppression

    profile, job_list = sys.argv[1:3]
    # Paths on the command line are relative to the repository, as in run_arm.sh.
    os.chdir(Path(__file__).resolve().parents[2])
    slots = int(os.environ.get("SLOTS", "3"))
    steps = int(os.environ.get("STEPS", "300"))
    stall_s = 60 * float(os.environ.get("STALL_MIN", "20"))
    grace_s = 60 * float(os.environ.get("GRACE_MIN", "45"))
    work, ram_dir = (Path(v) for v in profile_values(profile, "WORK", "RAM_DIR"))
    cfg = Settings(profile, work, slots, steps, stall_s, grace_s)
    cfg.logs.mkdir(parents=True, exist_ok=True)

    # no with block: the lock is held until the queue exits
    lock = (work / "sweep.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        say(f"another sweep_queue holds {work / 'sweep.lock'}; not starting")
        return 1
    if running("trainer.experiment_name=|scripts/train_grpo.sh"):
        say("a verl trainer is already alive; stop it first, or two runs could share a device")
        return 1
    model = Path(os.environ.get("MODEL") or ram_dir / "Qwen3-1.7B")  # what run_arm.sh loads
    if not (model / "RAM_STAGE_READY.json").is_file() or not running(f"ram_stage.py {model}"):
        say(f"{model} is not staged with a live keeper; run provision.sh first")
        return 1

    jobs = parse_jobs(Path(job_list).read_text(encoding="utf-8"))
    queue = Queue(cfg, [Run(job, ckpt_dir_of(profile, job, steps)) for job in jobs])
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, _frame: queue.stop.append(signum))
    return queue.run()


if __name__ == "__main__":
    sys.exit(main())
