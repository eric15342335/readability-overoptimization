# Notes for agents working on this repository

You are the owner and long-term maintainer of this repo, and the design is up to you.

## Judging on the PC

The judges are not served on the cluster. `scripts/judge.sh REWRITES.jsonl` judges a rewrites file
from the PC against the judge API that `.env` describes; `.env.example` lists the variables (the
key, the base URL, the model names, and the concurrency cap). `.env` is git-ignored: never commit it
and never print the key. The API owner allows at most 8 calls at once, so run one `judge.sh` at a
time. The verdicts land beside the input as `REWRITES.verdicts.jsonl`, where `analyze` and `fit`
find them.

## Running commands on a cluster instance

Use the scaffold, not a hand-written `ssh` line: `.\scripts\cluster\ssh.ps1 <port> "<command>"`. It
picks up Git's ssh-agent socket and turns off the port forwarding that `~/.ssh/config` sets for this
host, which otherwise fails once a second session holds the forwarded port.

Push files with `PORT=<port> scripts/cluster/push.sh` from Git Bash.

`pkill -f` on the instance matches the SSH command line itself, so a pattern like `pytest` kills the
very shell that ran it. Anchor the pattern (`pkill -f "^python3 -m pytest"`).

## MetaX C550 instance, verl image

The image is `metax-verl-0.9.0-maca3.8.0.9-torch2.10-py312-ubuntu24.04-amd64`. Four facts about it
cost a session each to find:

- Non-interactive SSH drops the container's environment. Every command sources
  `configs/cluster/metax_c550.env` first, which restores the conda and MACA paths.
- The node cannot reach `huggingface.co` or GitHub release downloads, though PyPI and the GitHub
  website answer. Without `HF_HUB_OFFLINE=1` any model load blocks for minutes on TCP timeouts.
  The profile exports it.
- Its own `datasets 5.0.1` wants `fsspec <= 2026.6.0` while the image ships `fsspec 2026.9.0`, so pip
  cannot resolve our extras as a whole. `bootstrap.sh` installs the third-party packages first, then
  this package with `--no-deps`.
- It pairs `peft 0.21.0` with `torchao 0.9.0`, and peft refuses any torchao below 0.16 for LoRA.
  `pip install --no-deps -U torchao==0.18.0` fixes it without touching anything else.

Models live on the tenant drive under
`/inspire/store/tenant_*/global_public/eric15342335`. The code
loads the embedder and the NLI model by Hugging Face repo id, so each needs a hub-cache shim:
`models--ORG--NAME/refs/main` holding a hash, and `snapshots/<hash>` symlinked to the store directory.

Stage policy weights into RAM with `scripts/cluster/stage_model.sh` and point `MODEL` at the staged
path. The keeper process must stay alive for as long as anything serves or trains from it.

## The vLLM rollout hang, and what fixed it

`ROLLOUT=vllm` works, but only with the environment `configs/cluster/metax_c550.env` now sets. The
one that mattered is `MACA_MPS_MODE=1`: verl launches vLLM as an HTTP service inside Ray actors
(`vLLMHttpServer.launch_server` -> spawn -> `VLLM::EngineCore` -> `VLLM::Worker`), which puts a
second process on the device the trainer already holds, and without that flag the device refuses to
be shared. The symptom gives nothing away: weights load, KV cache is reserved, then one worker
thread burns 100% CPU with the GPU at 0% and nothing is ever logged. The MetaX plugin sets
`VLLM_ENGINE_READY_TIMEOUT_S=7200`, so it looks like an infinite hang rather than an error.

Also required, all now in the profile: the `verl-metax` plugin package and its `verl-metax-ppo`
entry point (`provision.sh` installs it, pinned to one commit), `VERL_USE_EXTERNAL_PLUGINS=metax`,
and the padding and checkpointing flags in `VERL_EXTRA` (the FSDP offload flags are gone since the
rollout reserves 0.3 of the card; the profile says how to add them back). Ruled out along the way,
so do not spend time there: dirty GPU state, cudagraph modes, eager mode, the compile cache,
flashinfer metadata, the proxy, NCCL transports, GPU count, sleep mode either way, and sglang as an
alternative engine.

vLLM itself is fine: `python3 -m vllm.entrypoints.openai.api_server` on one card serves in about 40
seconds and generates. The fault is verl's async launcher, not the engine or the driver.

`actor_rollout_ref.rollout.mode=sync` is not a way out. The comment in verl's own `rollout.yaml`
still advertises it, but verl 0.9 raises `Rollout mode 'sync' has been removed`.

Diagnosis notes for next time: the container has no `CAP_SYS_PTRACE`, so py-spy and gdb cannot read
a stack. Use `/proc/<pid>/stat` fields 14 and 15 twice a few seconds apart instead: CPU that climbs
means a spin, CPU that stands still means a real deadlock.

## Arms on one node must not share a weight-sync socket

verl passes new weights from the trainer to vLLM through a ZeroMQ socket named
`/tmp/rl-colocate-zmq-<Ray job id>-replica-0-rank-0.sock`. Every arm starts its own Ray cluster, and
the first job of a fresh Ray cluster always gets the job id `01000000`, so all arms on a node used
the same path. On 2026-12-05, with four arms running, one crashed in `rebuild_ipc` with
`TypeError: 'str' object is not callable`. The quieter failure is worse: an arm can receive
another arm's weights and generate from the wrong policy without any error. Any results from arms
that ran side by side before this fix, including the 2026-12-01 pilot sweep, may be mixed this way.

The fix: `provision.sh`'s `zmq_tag` step patches verl to append `$VERL_ZMQ_TAG` to the job id on
both sides, and `run_arm.sh` sets `VERL_ZMQ_TAG=-card<device>`. To check it on a running node,
`ls /tmp/rl-colocate-zmq-*` during a weight sync should show one path per card.

## Relaunching a run does nothing if its checkpoints are still there

verl resumes from the last checkpoint in `trainer.default_local_dir`, and `train_grpo.sh` derives
that path from the arm settings alone. So rerunning an arm whose checkpoints already reach `STEPS`
can show `Training Progress: 100%|3/3 [00:00<?, ?it/s]`, log validation metrics at the restored
step, run no actor update, and report success. Before trusting a sweep run, check that its log has
new step numbers for actor updates, not just any metrics.
