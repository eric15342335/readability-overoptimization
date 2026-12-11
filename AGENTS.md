# Notes for agents working on this repository

You are the owner and long-term maintainer of this repo, and the design is up to you.

## Start here

The state of the work lives in `.planning/2026-11-22-fkgl-overoptimization/`: read the
"5-Question Reboot Check" table at the top of `progress.md` first, then `task_plan.md` and
`findings.md`. Put scratch files (review prompts and reports, pulled data) in `.scratch/`, which git
ignores. How to run each shell script, and why it works the way it does, is in `docs/cluster.md`;
the script headers only give the usage and point there.

The course project rules and grading rubric are at https://baojian.github.io/llm-26-fall/index.html#project
(the proposal requirements and compute policy are in `docs/project-candidates.html` on the same
site). A local copy of the course site is in `../llm-26-fall/`. The final report is six pages in
the ACL template, due 2026-12-30, and the rubric says a useful negative result can receive full
credit when the experiment and analysis are sound.

Words used below:

- A *training run* (also called an *arm* in older notes) is one reward setting and one seed, on one GPU.
- A *GPU* is also called a card in the scripts. A *node* or *instance* is one rented cluster machine.
- *The starting model* (pi_0) is the model before any training.
- `docs/glossary.md` explains the other project words and says which of them are part of file names.
- The *tenant drive* is the network drive under `/inspire/store/...` (`$MODEL_STORE` in the
  profile). It keeps models, checkpoints and results after an instance is stopped; `/root` does not.
- The *profile* is `configs/cluster/metax_c550.env`, the file of environment settings for the node.
- A *RAM holder process* (called a *keeper* in older notes) is the `ram_stage.py` process that holds
  a model's weights in RAM.

## Commands on the PC

```
uv sync
uv run pytest
uv run ruff check src scripts tests report && uv run ruff format --check src scripts tests report
uv run mypy && uv run pylint src scripts tests report && uv run pyscn check src scripts tests report
cd report && perl -I ~/perl5/lib/perl5 "$LOCALAPPDATA/Programs/MiKTeX/scripts/latexindent/latexindent.pl" -k -s -l .latexindent.yaml -g /dev/null *.tex sections/*.tex  # LaTeX format check in Git Bash; -w -c "$TEMP" instead of -k rewrites; needs YAML::Tiny, File::HomeDir, File::Which from CPAN in ~/perl5/lib/perl5
uv run shellcheck -x scripts/*.sh scripts/cluster/*.sh && uv run shfmt -d -i 4 -ci -sr scripts/*.sh scripts/cluster/*.sh
```

## Never

- Never commit `.env` or print the judge key. `.env` is git-ignored.
- Never run `uv sync` or an unconstrained `pip install` on a cluster instance. The image ships
  vendor builds of torch, vLLM and verl that pip would replace. Install there only through
  `provision.sh` or `bootstrap.sh`. For one extra package, use
  `python3 -m pip install -c $WORK/.provision/vendor-constraints.txt PACKAGE` (the constraints file
  pins every version the image ships) or `--no-deps`.

## Judging on the PC

The judges run on a separate self-hosted machine (8 MetaX C550, SGLang, W8A8 INT8), not on the
training node; the PC reaches them through the OpenAI-compatible endpoint in `.env`. `scripts/judge.sh REWRITES.jsonl` judges a rewrites file
from the PC against the judge endpoint that `.env` describes; `.env.example` lists the variables (the
key, the base URL, the model names, and the concurrency cap). The endpoint's operator allows at most 8 calls
at once, or 24 from 00:00 to 09:59 China Standard Time, so run one `judge.sh` at a time. The verdicts land beside the input as
`REWRITES.verdicts.jsonl`, where `analyze` and `fit` find them.

## Running commands on a cluster instance

Use the helper script, not a hand-written `ssh` line: `.\scripts\cluster\ssh.ps1 <port> "<command>"`.
It picks up Git's ssh-agent socket and turns off the port forwarding that `~/.ssh/config` sets for
this host, which otherwise fails once a second session holds the forwarded port.

Non-interactive SSH drops the container's environment. The scripts load the profile themselves,
which restores the conda and MACA paths; `ssh.ps1` does not, so start an ad-hoc command with
`cd /root/readability && source configs/cluster/metax_c550.env && ...`.

`pkill -f` on the instance matches the SSH command line itself, so a pattern like `pytest` kills the
very shell that ran it. Anchor the pattern (`pkill -f "^python3 -m pytest"`).

Start long jobs detached, or they die with the SSH session. The docstring of
`scripts/cluster/sweep_queue.py` (training sweeps) and `docs/cluster.md` (checkpoint scoring and
the other scripts) give their launch commands; one training run by hand looks like this:
`cd /root/readability && setsid nohup bash scripts/cluster/run_arm.sh configs/cluster/metax_c550.env 0 unbounded 1 > logs/arm.log 2>&1 < /dev/null &`.
If the SSH call still does not return, end it on the PC; the detached job keeps running.

## Bring up an instance

From Git Bash on the PC, run `PORT=<port> scripts/cluster/up.sh`. It copies this repository to the
instance, seeds the tenant drive the first time, and then runs `scripts/cluster/provision.sh`
there. Every step is safe to run again, and `FORCE=step1,step2` redoes the named steps. The steps
of `provision.sh` (install without touching the vendor builds, raise torchao, install the
`verl-metax` plugin, patch the weight-sync socket name, link the models into the Hugging Face cache,
stage the policies in RAM) are listed in `docs/cluster.md#what-provisionsh-does`. Do not repeat
these steps by hand.

To update only the code later, run `up.sh` again, or run
`PORT=<port> TOOLKIT=<toolkit folder> scripts/cluster/push.sh` and then
`cd /root/readability && tar -xzf readability.tar.gz` on the instance.

A policy staged in RAM lives only as long as its RAM holder, so never kill a RAM holder while anything
trains or serves from it. RAM holders do not survive a restart of the instance. After a restart, run
`up.sh` again: its stage step finds each dead RAM holder, deletes the stale copy and stages again. Do not
call `stage_model.sh` alone first, because it trusts the stale `RAM_STAGE_READY.json` marker that the
restart leaves behind.

## The vLLM rollout on this image

The node cannot reach `huggingface.co` or GitHub release downloads, though PyPI and the GitHub
website answer. Without `HF_HUB_OFFLINE=1` every model load waits for minutes on network timeouts.
The profile exports it.

The full history of the rollout hang is in `findings.md` ("GRPO on the C550"). The rules:

- `ROLLOUT=vllm` needs `MACA_MPS_MODE=1`, which the profile sets. verl starts vLLM as a second
  process on the GPU the trainer already holds, and without the flag the GPU refuses to be
  shared. The log shows no error: weights load, the KV cache (the memory vLLM reserves for its
  attention state) is reserved, then one thread runs at 100% CPU with the GPU at 0%. The MetaX plugin
  sets `VLLM_ENGINE_READY_TIMEOUT_S=7200`; the profile lowers it to 1800, so an engine that never
  becomes ready fails after 30 minutes. A hang after the engine is ready is not caught.
- Setting `actor_rollout_ref.rollout.mode=sync` does not avoid the problem. The comment in verl's
  own `rollout.yaml` still advertises it, but verl 0.9 raises `Rollout mode 'sync' has been removed`.
- These were tested and did not cause the hang, so do not spend time on them: dirty GPU state,
  cudagraph modes, eager mode, the compile cache, flashinfer metadata, the proxy, NCCL transports,
  the number of GPUs, sleep mode on or off, and sglang as an alternative engine.
- The container has no `CAP_SYS_PTRACE`, so py-spy and gdb cannot read a stack. Read
  `/proc/<pid>/stat` fields 14 and 15 twice a few seconds apart instead: CPU time that climbs means
  the process is busy in a loop, and CPU time that stands still means a real deadlock.

## Training runs on one node must not share a weight-sync socket

verl passes new weights from the trainer to vLLM through a ZeroMQ socket named after the Ray job id,
and the first job of every fresh Ray cluster gets the same id. Without a fix, all training runs on a node
share one socket path, and a training run can load another training run's weights without any error. The `zmq_tag`
step of `provision.sh` and the `VERL_ZMQ_TAG` setting in `run_arm.sh` give each GPU its own path;
`docs/cluster.md#weight-sync-socket-patch` explains the patch. To check it on a running node,
`ls /tmp/rl-colocate-zmq-*` during a weight sync should show one path per GPU.

## Relaunching a run does nothing if its checkpoints are still there

verl resumes from the last checkpoint in `trainer.default_local_dir`, and `train_grpo.sh` derives
that path from the training-run settings alone. So rerunning a training run whose checkpoints already reach `STEPS`
can show `Training Progress: 100%|3/3 [00:00<?, ?it/s]`, log validation metrics at the restored
step, run no actor update, and report success. Before trusting a sweep run, check that its log has
new step numbers for actor updates, not just any metrics. To see the directory a training run will resume
from, run it with `PRINT_CKPT_DIR=1` and the training run's own `CKPT_DIR`, `GUARDS` and `KL_COEF`:
`PRINT_CKPT_DIR=1 bash scripts/cluster/run_arm.sh configs/cluster/metax_c550.env <card> <kind> <seed>`.
It prints the path and exits. Do not call `train_grpo.sh` directly for this: it defaults to a LoRA
rank of 16 instead of the training runs' 0, and the rank is part of the path. `STEPS` is not part of the path.
