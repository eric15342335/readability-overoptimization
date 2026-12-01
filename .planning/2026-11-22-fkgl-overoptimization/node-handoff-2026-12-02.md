# Node handoff, 2026-12-02 05:15 +0800

The C550 instance `grpo-metax--<instance-id>` is being shut down. Everything below is on
the tenant drive under `$PROJECT_STORE`
(`/inspire/store/tenant_*/global_public/eric15342335/readability-overoptimization`)
unless it says otherwise. The node itself holds nothing that is not either there or in this repo.

## Where the sweep got to

Three arms ran concurrently, full fine-tuning, `GUARDS=0 KL_COEF=0 LORA_RANK=0 STEPS=300`.
`verl` resumes from the highest `global_step_*` in `$CKPT_DIR/<arm>`, so relaunching each arm with
the same settings continues it. Steps between the last checkpoint and the shutdown are recomputed.

| arm | reached | checkpoints on the drive |
|---|---|---|
| `unbounded-g0-kl0-s1-Qwen3-1.7B-r0-data-compute_score` | step 144 | 25 50 60 90 120 |
| `band-g0-kl0-s1-Qwen3-1.7B-r0-data-compute_score` | step 91 | 25 50 60 90 |
| `unbounded-g0-kl0-s2-Qwen3-1.7B-r0-data-compute_score` | step 124 | 30 60 90 120 |

Relaunch each with `scripts/cluster/run_arm.sh PROFILE <device> <kind> <seed>`, detached with
`setsid nohup`. Start `scripts/cluster/backup_logs.sh` at the same time or the per-step metrics live
only on the new node.

Still unstarted: the `band` seed 2 arm, and the guard arms (`GUARDS=4`) that the design calls for.

## Open problem: band seed 1 stalled

From about 05:00 it stopped completing steps while still writing `TransferQueueController` lines, and
had not passed step 91 twelve minutes later. It was not deadlocked: its `WorkerDict` was using 1.6
cores throughout, sampled from `/proc/<pid>/stat` fields 14 and 15 six seconds apart. The other two
arms kept a steady 21.2 and 14.8 s/step across the same period, so it is specific to that run.
Unresolved. Two untested explanations: a validation pass (`test_freq=5`, and ten `val-aux` blocks had
been written) running long, or contention on the drive while all three arms wrote 21 GB checkpoints
around steps 90 to 120. Watch for it on the next node; a stalled arm looks healthy in `mx-smi`.

## Config changed today, and what is still unverified

`configs/cluster/metax_c550.env` now sets `GPU_MEM_UTIL=0.3` and no longer offloads parameters or
optimizer state to host RAM. Reasoning is in the file. **The backward pass has not been tested at
this setting.** A 2-step smoke run reached `actor and ref model engine initialized` with 32.5 GB
resident on the card, which proves the optimizer is on-device, and was then killed before step 1
because host RAM had reached 652 GB of the 664 GB at which Ray kills workers. First thing to do on a
fresh, empty node: run those 2 steps to completion before launching a sweep on it.

If it does not fit, revert `GPU_MEM_UTIL` to 0.6 and add back
`actor.fsdp_config.param_offload`, `actor.fsdp_config.optimizer_offload`,
`ref.fsdp_config.param_offload`.

## Concurrency: what is actually known

- Four concurrent arms **with the old offload config** put host RAM at 668 GB against a 664 GB Ray
  kill line, completed **zero steps in 18 minutes** (all four progress bars read `?it/s`), and Ray
  then killed three of them.
- Three arms with that config ran fine at 509 GB.
- Nothing measured says three is faster than four. Four never produced a step time.
- Per-run host RAM is about 150-170 GB and is mostly Ray and the engine processes, not the policy:
  dropping `reward.num_workers` from 9 to 2 changed it very little (a run so configured still freed
  144 GB when killed). There is no cheap win there.
- Whether four fits now that offload is off is untested, and is the other thing worth measuring on a
  fresh node. Watch `/sys/fs/cgroup/memory.current` against `memory.max`, not `free`, which reports
  the host's 2 TB rather than the container's 699 GB.

## Results already banked

In `$PROJECT_STORE/results`, each with a `.settings.json` beside it:

- `pi0-dev-n1.jsonl` (200 rows) and `pi0-dev-n1-describe.txt` — the pi_0 baseline table
- `pi0-test-n1.jsonl` (300 rows)
- `bon-dev-n1024.jsonl` — best-of-n reward against KL, 50 paragraphs

All three are reproducible with `scripts/cluster/sample_pi0.sh`, whose header records the exact
arguments each one came from.

## Also on the drive

- `logs/<hostname>/` — every training log, 43 files, including the four `*-crash-0434.log` from the
  four-way memory failure
- `node-scripts/` — the 25 scripts that lived in `/root`, kept verbatim. Two were brought into the
  repo as `run_arm.sh` and `backup_logs.sh`; a third became `sample_pi0.sh`. The rest are dead ends
  from the vLLM hang investigation and are kept only so nothing is silently lost
- `analysis/` — the results explainer, the commit plan, the handoff brief, the two subagent prompts
- `checkpoints/`, `payload/`, `provision-logs/`
- `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (841 MB, outside `$PROJECT_STORE`,
  beside the other model repos) — the 3-class NLI model for threshold calibration. Note it is
  3-class (entailment / neutral / contradiction) where the xsmall model in use is 2-class, so
  `nli.py`'s `THRESHOLD = 0.5` has to be recalibrated rather than carried over.

## Never run against a real checkpoint

- `scripts/eval_checkpoints.sh` and the `verl.model_merger` conversion it needs. Checkpoints now
  exist, so this is testable and is a Phase 3 gate item.
- The 1536-token generation probe. Every `unbounded` generation hits the 384-token cap
  (`clip_ratio = 1.0`), so that arm's compression of 3.03 measures the cap divided by source length
  rather than length inflation, and its FKGL of -2.62 and reward of +17.18 describe truncated text.
  The probe: take `unbounded` at `global_step_50`, rewrite the 200 dev paragraphs with the cap at
  1536, and count how many reach it. Nearly all reaching it means 384 only chooses where to cut, so
  keep it and cite the check; most stopping short means 384 was hiding real behaviour and everything,
  best-of-n included, has to move to 1536 to stay comparable.
  Raising the cap costs little memory: 1536 tokens x 64 sequences x 114688 bytes is 10.5 GiB.
- The length guard cannot be hit by the cap, but not by as wide a margin as it first looked.
  `compression` is a **word** ratio while the cap is in **tokens**: the longest `rl.parquet` source
  is 168 words, so the guard's 1.5x ceiling is 252 words, about 323 tokens at the 1.28 tokens per
  word measured on this data. That is under 384, but the guard is a penalty rather than a hard stop,
  so an untrained policy in a guard arm can still produce truncated output. Report `truncation_rate`
  for every arm.

## Reaching the next node

`xfer.sh` now picks Git's `ssh` whenever `SSH_AUTH_SOCK` is not a Windows named pipe. Without that,
Windows OpenSSH opens the agent socket as an ordinary file, writes the agent request into it, and
every client afterwards fails with `Bad file descriptor` — which cost three agents today. The fix
lives in the separate toolkit repo, not here.

## Read before launching anything: four findings about the uncommitted truncation work

A batch of changes arrived in the working tree late in the session — truncated responses scoring as
invalid in `rewards.py`, best-of-n refusing to pick a truncated sample, a new
`EosNaiveRewardManager`, a learning rate split by LoRA rank, `SAVE_FREQ=10`, and
`save_contents=[model,extra]`. **All 56 tests pass on the node.** They cannot be run on the laptop:
NLTK's path guard rejects `C:\Users\<user>\AppData\Roaming\nltk_data` and 12 of them already failed
that way before these edits, so a laptop test run proves nothing either way.

Four things in that batch need a decision before a sweep is launched from it:

1. **`actor.kl_loss_type=low_var_kl+` will crash every run.** verl accepts `kl`, `k1`, `abs`, `mse`,
   `k2`, `low_var_kl`, `k3` and `full`; the dispatch in `verl/trainer/ppo/core_algos.py` ends in
   `raise NotImplementedError`, and `low_var_kl+` appears nowhere in verl. With `use_kl_loss=true`
   this is hit every step. The band seed 1 arm restarted at 05:16 is unaffected only because it
   launched before this file reached the node.
2. **The experiment name now contains `-lr${LR}`, so no existing checkpoint will be found.** The
   three arms on the drive are named `...-r0-data-compute_score`; the new script derives
   `...-r0-lr1e-6-data-compute_score`. `trainer.default_local_dir` is built from that name, so a
   relaunch starts from step 0 and the 90 to 192 steps already on the drive are orphaned rather than
   resumed. Either rename the checkpoint directories or keep the old name format for these arms.
3. **`eval_checkpoints.sh` now refuses full fine-tuning runs**, and every arm so far is
   `LORA_RANK=0`. The new guard exits when the merged checkpoint has no `lora_adapter/`, with the
   reason that `evaluate` needs the policy and pi_0 served together, which a full model cannot do.
   Nothing can currently evaluate the checkpoints we have. Resolve this before more full
   fine-tuning: either the sweep moves to LoRA, or evaluation gets a path that serves two full
   models.
4. **`save_contents=[model,extra]` drops optimizer state, so a resumed run restarts Adam from
   zero.** The comment in `train_grpo.sh` says so plainly. It makes each save 6.8 GB instead of 21,
   which is what makes `SAVE_FREQ=10` affordable, but on an instance that dies as often as this one
   the moment estimates get reset repeatedly mid-trajectory. That belongs in the methods section if
   it stays.

Also note `trainer.val_before_train=False` was removed from the profile, so validation now runs
before training on every launch, including every resume.

`SAVE_FREQ=10` with three concurrent arms writes about 6.8 GB every 210 s each, roughly 100 MB/s of
the drive's ~500 MB/s. That is comfortable, but it was 21 GB per save before `save_contents` changed;
the two edits only work together.
