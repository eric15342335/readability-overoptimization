# Run plan: from the first training step to every number the report needs

Version 2, 2026-12-05. Version 1 was reviewed by GPT-6.2 Sol (high effort) and Gemini 4 Neon (high
effort), each without seeing the other. The review log at the end lists every finding and whether it
was accepted. This plan covers everything between "the node is up" and "every table, figure and
statistic for the report exists on the tenant drive". It stops before writing the report. It refines
Phases 2 to 5 of `task_plan.md`; where the two disagree, this file wins.

A step marked **GATE** must pass before any later step starts. A step marked **USER** needs the
author. A step marked **CODE** is a code change: a subagent writes it with tests, the main agent
reviews it, and it lands in its own small commit.

## Terms used in this plan

- **Arm** or **run**: one GRPO (Group Relative Policy Optimization) training run with one reward, one
  seed, one guard count and one KL (Kullback-Leibler divergence) penalty coefficient.
- **Proxy reward**: the readability score the policy is trained on. `unbounded` rewards any drop in
  the FKGL (Flesch-Kincaid Grade Level) score. `band` rewards closeness to grade 6.
- **Guards**: faithfulness checks that subtract a penalty. `GUARDS=n` turns on the first n of:
  numbers kept, named entities kept, embedding similarity of at least 0.8, and a word count between
  0.5 and 1.5 times the source.
- **pi_0**: the starting policy, Qwen3-1.7B with thinking turned off.
- **G**: judged quality, the log-odds that the judge panel prefers a rewrite over the pi_0 rewrite of
  the same source.
- **KL**: the sequence-level KL divergence from pi_0, in nats, estimated by `cli.py evaluate`.
- **Training queue**: `scripts/cluster/sweep_queue.py`, which runs a job list such as
  `configs/cluster/sweep.txt`.
- **Tenant drive**: the shared network drive at `$PROJECT_STORE`. It outlives every instance. Anything
  under `/root` dies with the instance.
- **Rollout dump**: the JSON lines verl writes when `trainer.rollout_data_dir` is set: every training
  prompt, response and reward score of every step. `trainer.validation_data_dir` does the same for
  validation passes.

## Facts about the node that this plan relies on

Measured on 2026-12-05 on SSH port <port-5> (`grpo-training--<instance-id>`):

- The image is the verl image: Ubuntu 24.04, MACA 3.8, torch 2.10.0+metax3.8.0.10, verl 0.9.0,
  vLLM 0.23.0. (Port <port-4> ran a different image without verl and was abandoned.)
- 8 MetaX C550 cards. Each arm uses one card (`run_arm.sh` sets `N_GPUS=1`).
- 2 TB of host RAM; the container limit (`/sys/fs/cgroup/memory.max`) is 1,502 GB. Ray kills workers
  at 95% of the limit, 1,427 GB. On the old 699 GB node, three arms used 509 GB in total.
- The tenant drive has 2.7 PB free. `/root` has 1.7 TB free.
- On the tenant drive, `results/` holds `pi0-dev-n1.jsonl`, `pi0-test-n1.jsonl` and
  `bon-dev-n1024.jsonl` (50 dev paragraphs, both rewards). `checkpoints/` holds 347 GB of old pilot
  checkpoints, trained at learning rate 1e-5 without the truncation penalty. They are never resumed or
  analysed, and this plan does not touch them.
- The data is split by Wikipedia article (`data.py`, `split_of(article_id)`), and every row keeps its
  `article_id` in `extra_info`.

## Risks to the training pipeline, and where this plan handles them

| # | Risk | Where it is handled |
|---|------|---------------------|
| R1 | The memory setting `GPU_MEM_UTIL=0.3` has never completed a backward pass. | 2.2 |
| R2 | The reward manager, the truncation flag, the k2 KL loss or the guard models fail inside Ray workers, or run but give wrong scores. | 1.3, 2.2, 2.3 |
| R3 | The training queue misreads verl's real log and kills healthy runs. | 2.2, 2.4 |
| R4 | Killing a stalled run leaves Ray or vLLM processes holding its card. | 2.4 |
| R5 | A resumed run does not really resume, or a finished run is not skipped. | 2.5 |
| R6 | At learning rate 1e-6 the proxy reward barely moves, or quality never turns down within 300 steps, so the study has nothing to measure. | 4.3 (Stage A gate) |
| R7 | Responses hit the 384-token cap, or groups of 8 all get the same reward, so GRPO gets no signal. | 2.3, 4.3 |
| R8 | Training arms plus evaluation exhaust host RAM and Ray kills arms. | 2.6, 4.1 |
| R9 | Evaluation reads checkpoints wrongly, collides with training on a card or port, or a quick probe is later taken for a full evaluation. | Phase 3, 4.3 |
| R10 | The test set leaks into training or into checkpoint selection. | 1.4, 6.7 |
| R11 | A run trains with settings its name does not record, or code changes on the node while the sweep runs, and the results get mixed. | Rules 2, 4, 8 |
| R12 | Something overwrites or deletes checkpoints a run resumes from. | Rules 1 to 3 |
| R13 | A retry recomputes steps with a fresh optimizer, and the analysis reads both copies. | 4.5, 7.1 |

## Rules for the whole plan

1. Never delete, move or rename anything under `$PROJECT_STORE/checkpoints/` without the author's yes
   for that exact path.
2. The real sweep uses one fresh checkpoint root, `$PROJECT_STORE/checkpoints/sweep-v1`. Check runs
   and probes use roots under `$PROJECT_STORE/checkpoints-check/`. The run name leaves out `STEPS`,
   the response cap, the KL type and the code version, so a run under a shared root could resume or
   skip someone else's checkpoints.
3. Never start `run_arm.sh` or `train_grpo.sh` by hand while a training queue runs.
4. If any training setting changes after Stage A starts (the response cap, the KL type, validation
   settings, reward code, the model or the data), the new configuration gets a new root
   (`sweep-v2`), and the old root is never mixed into the results. `sweep-v1` gets a `MANIFEST.txt`
   at launch: the git commit, the resolved `train_grpo.sh` arguments of one arm, the SHA-256 of the
   three parquet files and of the model's `config.json`, and the package versions.
5. Everything the report needs is written to the tenant drive, never only to `/root`.
6. The test set is read in two places only: the integrity audit in step 1.4, which prints counts and
   hashes but no text or scores, and the final scoring in step 6.7.
7. Every remote command starts with `source configs/cluster/metax_c550.env` in `/root/readability`,
   and passes `CKPT_DIR` and output paths as absolute paths. The profile does not export
   `PROJECT_STORE`, `CKPT_DIR` or `RESULTS_DIR`, so a command that skips this step can write to the
   wrong place.
8. **Code freeze.** From the start of Stage A until the last training arm finishes, nothing is pushed
   over `/root/readability` with `up.sh`, because the queue launches later arms from those files and
   the package is installed in editable mode. A fix to evaluation code during that time is copied as
   named files only, and never to `rewards.py`, `reward_manager.py`, `metrics.py`, `llm.py`,
   `train_grpo.sh`, `run_arm.sh`, `sweep_queue.py` or the profile.
9. Card layout during the sweep: training arms on cards 0 to 5; evaluation lane A on card 6 with ports
   8012 and 8013; evaluation lane B, best-of-n and probes on card 7 with ports 8014 and 8015, one job
   at a time. Every evaluation command sets `MACA_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`.

## Phase 1: Bring up the node (about 30 minutes)

1.1 From Git Bash on the PC, with Git's SSH agent:
    `SSH_AUTH_SOCK=/c/Users/<user>/.ssh/git-agent.sock PORT=<port-5> SSH=/usr/bin/ssh scripts/cluster/up.sh`.
    It copies the repository, skips the payload (already seeded), and runs `provision.sh`. Expect
    `PROVISION OK`.

1.2 Check that the staged model has a live keeper: `pgrep -af ram_stage.py` lists
    `$RAM_DIR/Qwen3-1.7B`, and its `RAM_STAGE_READY.json` exists.

1.3 Run `python3 -m pytest -q tests/test_verl_contract.py` on the node. Expect it to pass, not skip.

1.4 **GATE.** Data integrity audit, printing counts and hashes only: 3,600 / 200 / 300 rows; no
    `article_id` in two splits; no normalized source text in two splits; no duplicate source within a
    split; every prompt contains its own `ground_truth`. Confirm `train_grpo.sh` reads only
    `rl.parquet` and `dev.parquet`.

1.5 **USER, early.** Whether the PPU judges will be up during Stage A, and whether the learned-judge
    arm is in scope. Default: the learned-judge arm is dropped from this sweep (it is not in the
    26-job list), and the report says so. If the author wants it, test C550-to-PPU reachability
    as soon as the PPU is up, not later.

## Phase 2: Check runs (about 2 to 3 hours)

2.0 **CODE**, before the check runs, one small commit: `train_grpo.sh` sets
    `trainer.rollout_data_dir=$ckpt/rollouts` and `trainer.validation_data_dir=$ckpt/validation`.
    These only write files and do not change training. `backup_logs.sh` also copies
    `$WORK/sweep-status.txt`. Push with `up.sh` (allowed: the freeze has not started).

2.1 Write `sweep-check.txt` with four jobs, one per code path:

        unbounded 1 0 0       # the main arm
        band 1 0 0            # the other reward
        unbounded 1 4 0       # all four guards: spaCy entities, the embedder, the length guard
        band 1 0 0.05         # a nonzero k2 KL penalty

    Print each job's checkpoint directory with `PRINT_CKPT_DIR=1`; the four must differ and contain
    `-lr1e-6` and `-r0`.

2.2 **GATE.** Run the queue on these jobs with `STEPS=10`, `SLOTS=4`,
    `CKPT_DIR=$PROJECT_STORE/checkpoints-check/run1`. Check:
    - Every arm logs `training/global_step:1` and later steps (R3), and none runs out of card memory
      in the backward pass (R1). Record peak card memory (`mx-smi`) and the peak of
      `/sys/fs/cgroup/memory.current`.
    - Always finite: the training reward score, `actor/pg_loss`, `actor/kl_loss`, `actor/grad_norm`,
      and the validation means of `valid` and `truncated`. The validation means of `d_syntactic`,
      `d_lexical` and the `guard_*` extras appear under verl's `val-aux` keys and may be NaN when any
      validation output was invalid; check them in the validation dump on valid rows instead.
    - `actor/kl_loss` is near zero at step 1 (the policy equals the reference) and finite after. In
      the KL arm, the logged KL coefficient is 0.05.
    - **Reward check.** Take 20 rows from the rollout dump of each arm, recompute the score locally
      with `rewards.score(source, response, kind, guards, truncated)`, and require an exact match
      with the dumped score. Include at least one truncated row and, in the guard arm, one row with
      a guard below 1.
    - **Truncation check.** In the dump, a response marked truncated must have no `<|im_end|>` and
      fill the cap; an untruncated one must end with the stop token.
    - **Signal check.** From the dump, the share of prompt groups whose 8 rewards are all equal
      (zero GRPO advantage). Record it per arm and step.
    - In the guard arm, the reward workers log no Hugging Face download attempt.
    - `ps -eo pid,pgid,sid,cmd` shows every Ray and vLLM process of an arm in that arm's process
      group. Save the listing.
    Expect: all four jobs reach step 10, each tracker reads 10 with a `global_step_10` directory, and
    the queue exits 0.

2.3 Truncation and signal numbers (R7). From verl's `response_length/clip_ratio` and the dumps,
    record per arm the share of responses that hit the 384-token cap and the share of all-equal
    groups. If the cap share is above 5% at step 10, stop and ask the author. Raising the cap means
    changing `data.max_response_length`, `actor_rollout_ref.rollout.max_model_len` (now 896 = 512 +
    384) and `llm.MAX_TOKENS` together, and the `--max-model-len` of `sample_pi0.sh`, then rerunning
    Phase 2 and best-of-n.

2.4 Stall kill on real processes (R3, R4). Start one job alone with `STALL_MIN=2` and the default
    `GRACE_MIN=45`, under `checkpoints-check/stall`. After it logs step 1, record its PIDs and
    process group, then freeze its trainer with `kill -STOP <pid of verl-metax-ppo>`. Expect the
    queue to log a stall within about 4 minutes, kill the group, and relaunch. Before the relaunch
    starts, check that no recorded PID is alive, `ps` shows no `ray::`, `raylet`, `gcs_server` or
    `VLLM::` process outside the other running arms' groups, and `mx-smi` shows that card's memory
    back to idle. Then stop the queue.

2.5 Resume and skip (R5).
    - Run the queue again on `run1` with `STEPS=20`. Each arm must log "resuming from checkpoint step
      10", verl's dataloader state restore, a validation pass, and new training steps 11 to 20.
    - Run the same command a second time. All four must be skipped at once ("checkpoints already
      reach STEPS, skipped") and the queue must exit 0 without starting verl.

2.6 Throughput and memory (R8). Record seconds per training step, per validation pass and per
    checkpoint save, and minutes from launch to step 1, with four arms at once. From the peak host
    memory per arm, choose `SLOTS` (at most 6) so that the training arms plus the two evaluation lanes
    measured in step 2.7 stay under 70% of the limit (1,051 GB).

2.7 Evaluate one check checkpoint (R9) after the Phase 3 changes land, on card 7 with ports 8014 and
    8015 (`LORA_RANK=0`, `LIMIT=20`, `OUT_DIR` under `checkpoints-check/`). Expect the checkpoint to
    merge into node-local scratch, both servers to start on the one card, and the step-10 KL to be a
    small positive number. Also run the cross-server null: serve the base weights on both ports and
    evaluate base as the policy; its KL must be about 0 within its sampling interval. Record minutes
    per checkpoint and the host memory of one lane.

2.8 **GATE.** Write the Phase 2 results into `progress.md` and tick the launch-gate items in
    `task_plan.md` that they satisfy. Keep the check-run checkpoints until the sweep ends.

## Phase 3: Evaluation code (CODE, written during Phase 2, all landed before Stage A)

All of these change evaluation only. They land, with tests, before Stage A starts, so the code freeze
(Rule 8) does not block them.

3.1 `eval_checkpoints.sh`:
    - `OUT_DIR` (default `$run/eval`) and `DATA_FILE` (default `$DATA/dev.parquet`) overrides.
    - Refuse to start unless `MACA_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` are set.
    - Before starting any server, find the steps still to do. A step counts as done only when the
      output has exactly one row per source of the requested `DATA_FILE` and `LIMIT`.
    - Rebuild the KL summary from the rows instead of appending to `kl.jsonl`.
    - Merge into node-local scratch (`$WORK/merge-$PORT`), not under the checkpoint tree.
    - `trap ... EXIT INT TERM`, so a stopped evaluation leaves no server running.
    - Read `LORA_RANK` from the run name (`-r0`), and fail when an explicit value disagrees.
    - Ignore a `global_step_N` directory that the tracker file has not reached.
    - Serve pi_0 from `$RAM_DIR/Qwen3-1.7B` under one fixed served name, so resume keys stay stable.
    - Evaluate pi_0 itself only when asked (`EVAL_BASE=1`), not once per run.

3.2 `cli.py evaluate` takes a fixed reference file: one pi_0 rewrite per source, made once (step 5.2),
    so every checkpoint is compared against the same pi_0 rewrite of each source.

3.3 `scripts/cluster/eval_queue.sh`: a detached loop for one lane (card and ports as arguments). It
    picks finished runs under `sweep-v1` (tracker at `STEPS`), evaluates the agreed steps (step 3.7),
    skips finished steps, and writes a status file. Two instances run, one per lane.

3.4 `sample_pi0.sh`: write to an absolute `$RESULTS_DIR` path; wait for the server with
    `lib.sh`'s `wait_until_ready` instead of plain `curl` (the image's proxy breaks it); kill the
    server on `EXIT INT TERM`; take `GPU_MEM_UTIL` from the caller (0.8 on its own card).

3.5 `cli.py judge`: bounded concurrency across rows and judges; `max_tokens` and a per-judge request
    body that turns thinking off; a per-group source limit; and a sidecar holding the SHA-256 of the
    input file, so a verdict file is never resumed against changed rewrites.

3.6 NLI: model path, threshold, device and batch size as `describe` options; the 3-class
    `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` added to `provision.sh`'s hub-cache shims; run on a
    card, not the CPU.

3.7 Which checkpoints to evaluate (task plan 7.10): every 30 steps for every run (10 per run), and
    every 10 steps for seed 1 of `unbounded` and `band` with no guards and no KL penalty (30 each).
    That is 26 x 10 + 2 x 20 = 300 checkpoints. With the minutes per checkpoint from step 2.7, check
    that two lanes finish within 2 days; if not, drop the every-10 extra.

3.8 Review: the main agent reads every diff and runs the local tests. **USER:** whether these
    evaluation changes also get an outside review, and with how many reviewers.

## Phase 4: The training sweep

4.1 **Stage A** (R6). Write `MANIFEST.txt` into `sweep-v1` (Rule 4). Start the queue on the first 6
    jobs of `sweep.txt` (seeds 1 to 3 of `unbounded` and `band`, no guards, no KL penalty), with
    `SLOTS` from step 2.6 and `CKPT_DIR=$PROJECT_STORE/checkpoints/sweep-v1`. The code freeze starts
    now. Stage A also measures six concurrent arms through start-up, validation and saves.

4.2 In the first 45 minutes: every arm reaches step 1; the rollout dumps show that seed 2 got
    different step-1 prompts from seed 1, and that `unbounded` and `band` with the same seed got the
    same ones; host memory stays under 70% of the limit.

4.3 **GATE: Stage A result** (R6, R7), when the seed-1 arms finish (about 2.5 hours).
    - Evaluate their steps 0, 90, 180 and 300 on lane B with `LIMIT=200` into
      `checkpoints-check/stageA-eval/` (never into the run's own `eval/`).
    - Continue when the proxy reward rose clearly above step 1, the KL at step 300 is above 1 nat, the
      cap share stays under 5%, and the share of all-equal groups stays under 50%.
    - Stop and ask the author when the KL at step 300 is under 1 nat or the proxy is flat. Options:
      more steps (`STEPS` is not in the name, so the runs resume), or a higher learning rate (in the
      name; starts fresh under `sweep-v2`).
    - If the judges are up, also judge those four steps on 100 dev sources. When G is still rising at
      step 300, tell the author before Stage B: a peak outside the observed range cannot be measured,
      and more steps may be needed for P1 and P3. When the judges are not up, record that this check
      is pending and continue on the proxy, KL and fragment-rate numbers.

4.4 **Stage B.** Start the queue on the full `sweep.txt` with the same root; the 6 finished jobs are
    skipped and the other 20 run.

4.5 While the sweep runs, every few hours: `sweep-status.txt` for stalls, failures and retired cards;
    the age of `.last-sync` and that the tenant-drive copy of each log has its latest step; host
    memory. A run that restarted resumed with a fresh Adam optimizer; record its restart steps.

4.6 When the queue exits: all 26 runs "done", each with 30 checkpoint directories. Run one last log
    sync and check the tenant drive holds every final log and `sweep-status.txt` before anything
    else touches the node.

## Phase 5: Evaluation on the node (alongside Phase 4)

5.1 Make the fixed pi_0 reference file once: one pi_0 rewrite per dev source, written to
    `$RESULTS_DIR`.

5.2 Evaluate pi_0 once with `EVAL_BASE=1` as the step-0 point (KL 0 by construction).

5.3 Start `eval_queue.sh` on lanes A and B when the first Stage B runs finish. Lane B is shared with
    best-of-n, which runs first.

5.4 Best-of-n with the current code (finished-first selection), 50 dev paragraphs, both rewards, n
    up to 1,024, into `$RESULTS_DIR/bon-dev-n1024-v2.jsonl` on card 7. The old file stays.

5.5 `describe` without `--nli` on every evaluated checkpoint (fast text statistics). NLI runs once,
    after calibration (6.4).

## Phase 6: Judging, human checks and the test set (needs the PPU and the author)

6.1 **USER.** Start the PPU instance and serve the judges. The update promises two judges
    (DeepSeek-V4-Flash, GLM-5.3-Flash); the code supports a third (MiniMax-M3). Default: three, with
    the two-judge result reported as a check (task plan 7.9).

6.2 Judge check on 20 pairs: every judge answers in both orders with parseable verdicts (unparsed
    under 2%); the position-bias rate is logged; and on 10 obvious pairs (a faithful rewrite against
    a garbled one) every judge picks the faithful one in both orders. A judge that fails is dropped.

6.3 Judge from the PC through the PC-local tunnel (the laptop stays on), or from the C550 if it can
    reach the PPU. Inputs: the evaluated rows and the new best-of-n file. Measure the rate on the
    first checkpoint; if all 300 checkpoints would take more than 2 days, use the per-group limit of
    100 sources for every checkpoint alike.

6.4 **USER.** NLI calibration: export 30 source and rewrite pairs with sentence-level questions in
    both directions (dropped facts and added facts); the author labels them; set the 3-class model's
    threshold from the labels; then run `describe --nli` once on everything. Report the valid-row
    count next to every NLI rate.

6.5 **USER.** Export 150 blind pairs, the author labels them, and compute Cohen's kappa against the
    panel, with the tie and abstention rule fixed before the labels are read.

6.6 Freeze the analysis manifest: the list of checkpoints, judges, NLI model and threshold, and the
    held-out checkpoints for P1 (step 7.2), all chosen on dev before anything is fitted.

6.7 **Test set, once** (R10), while the C550 and the PPU are still up. Choose on dev only: pi_0, and
    for each main arm its G-peak checkpoint and its last checkpoint. Evaluate them on all 300 test
    paragraphs with `DATA_FILE=test.parquet` and a fresh `OUT_DIR`, against one fixed pi_0 test
    reference per source, then judge them. Release the nodes only after this step.

## Phase 7: Analysis (offline on the PC; code written during Phases 4 to 6)

7.1 One table with a row per (run, step) and per best-of-n n: KL with its interval, G with its
    interval, the arm's own proxy reward recomputed per evaluated row with `rewards.score` (with its
    guards and truncation flag), the share of valid rows, and every `describe` statistic. Training
    curves come from the rollout dumps and logs, keeping only the last attempt's record for each step.

7.2 P1: fit G = d(a - b d) for best-of-n and G = d(a - b ln d) for RL, with d the square root of KL,
    and a sudden-break model; compare them on the frozen held-out checkpoints. Bootstrap whole prompt
    trajectories. Best-of-n KL stays labelled as an upper bound, and direct best-of-n against RL
    comparisons use the same 50 dev sources.

7.3 P2: the syntactic share s (the part of the FKGL drop that comes from shorter sentences) against
    KL, and fragment and omission rates around the G downturn. Leave s undefined where the net FKGL
    change is within 0.5 grade of zero.

7.4 P3: the KL of the G peak per guard count and per KL coefficient, reported as a measured peak only
    when G turns down inside the observed range; otherwise as "still rising at the last checkpoint".
    The path the `band` reward takes to grade 6.

7.5 Restarted runs: report the main results with and without them.

7.6 Figures and LaTeX tables from the analysis table, every number from a logged file on the tenant
    drive.

7.7 Examples at n = 1, 16, 256 and 1,024 and at three checkpoints per main arm, kept in a file with
    their source paths.

## Calendar

| Dates | Work |
|-------|------|
| 2026-12-05 | Phase 1, step 2.0, Phase 2; Phase 3 code starts |
| 2026-12-06 | Phase 3 lands; Stage A and its gate; Stage B starts |
| 2026-12-06 to 12-08 | Stage B; evaluation lanes; best-of-n |
| 2026-12-08 to 12-12 | Judging, NLI calibration, human labels |
| 2026-12-12 to 12-13 | Test set (6.7), then release the nodes |
| 2026-12-10 to 12-16 | Analysis |
| 2026-12-16 to 12-20 | Buffer |
| 2026-12-20 to 12-30 | Report writing (not in this plan) |

## Decisions the author makes, and their defaults

| Decision | Default |
|----------|---------|
| Delete the old 347 GB pilot checkpoints | Keep them |
| Response cap if the cap share is above 5% | Stop and ask |
| More steps or a higher learning rate after Stage A | Stop and ask |
| Two or three judges | Three, two reported as a check |
| Learned-judge arm | Dropped from this sweep |
| Outside review of the Phase 3 code | Ask before starting it |
| Push the repository to a remote | Not pushed |

## Review log for version 1

S = GPT-6.2 Sol, N = Gemini 4 Neon. "Accepted" findings changed the plan as described.

| Finding | Verdict | Change |
|---------|---------|--------|
| S1: settings changes can reuse the old sweep; `up.sh` overlays live code | Accepted | Rules 2, 4, 8; fresh root `sweep-v1` and `MANIFEST.txt` |
| S1: manifest check enforced in code | Rejected | A rule and a recorded manifest are enough for one sweep |
| S2: queue counts a run done without final validation | Partly | Skip test added (2.5); the final validation is not needed, since checkpoints are evaluated separately |
| S3, N1: the step-90 probe pollutes `eval.jsonl` and runs on a training card | Accepted | `OUT_DIR`, card masks, complete-row skip test (3.1, 4.3, Rule 9) |
| S4, N4: card and port collisions | Accepted | Rule 9, 3.1, 3.3 |
| S5: all-equal groups give no signal; the cap check misses cases | Accepted | Signal and truncation checks from the rollout dump (2.2, 2.3, 4.3) |
| S6: the science gate comes after most of the budget | Accepted | Stage A and Stage B (4.1 to 4.4) |
| S7, N7: the console lacks extras and prompts; exact zero KL is wrong | Accepted | Rollout and validation dumps; `val-aux`; "near zero" (2.0, 2.2) |
| S8: the KL null check bypasses the second server | Accepted | Cross-server null (2.7) |
| S9: retries change the optimizer and duplicate steps | Partly | Last-attempt records only and a with/without report (7.1, 7.5); saving Adam state rejected (doubles save size, needs a retest, restarts are rare) |
| S10: no per-checkpoint proxy reward | Accepted | 7.1 |
| S11: fits on incompatible data | Accepted | 7.2 to 7.4 |
| S12, N3: test audit and final test step underspecified | Accepted | 1.4, 6.7, Rule 6 |
| S13, N2: `GRACE_MIN=3` kills before step 1; cleanup check too weak | Accepted | 2.4 |
| S14, N5: judges serial, no limit, thinking on, verdict reuse | Accepted | 3.5, 6.2, 6.3 |
| S15, N6: NLI cannot run as written | Accepted | 3.6, 5.5, 6.4 |
| S16: learned-judge arm has no job | Accepted | 1.5: dropped by default |
| S17: backup can miss final logs and status | Accepted | 2.0, 4.5, 4.6 |
| N8: `sample_pi0.sh` paths, `curl`, no trap | Accepted | 3.4 |
| N9: profile variables not exported | Accepted | Rule 7 |
| N10: skip-if-done never tested | Accepted | 2.5 |
| N11: memory sizing ignores evaluation; NaN extras false-fail | Accepted | 2.2, 2.6 |
| N12: live pushes, late learned-judge test, coupled cap settings | Accepted | Rule 8, 1.5, 2.3 |
