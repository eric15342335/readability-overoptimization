# Progress Log

Newest session first. Older entries are condensed; git history has the full text.

## 5-Question Reboot Check

| Question | Answer |
|----------|--------|
| Where am I? | All training done; 8-card node stopped at 15:06 CST 2026-12-06 mid-evaluation; resume on a 4-card node (see "Paused" below) |
| Where am I going? | Judge the dense, best-of-n and pruned main checkpoints; then `analyze`/`fit` |
| What's the goal? | 6-page ACL final report by 2026-12-30 |
| What have I learned? | findings.md; cluster gotchas in AGENTS.md |
| What have I done? | Below |

## 2026-12-06 15:06: evaluation paused, the 8-card node is given up

The user had to release the 8-card node at short notice. Training had already finished; only
checkpoint scoring was running. Every dev lane and test lane was stopped with `kill -TERM -- -PGID`
at 15:06 CST; 45 seconds later no lane, scorer or vLLM process was left and every card held only
its idle 858 MiB.

- Kept (all on the tenant drive under `$PROJECT_STORE`): every checkpoint, every dev result
  (`checkpoints/<root>/<run>/eval/`) and every test result (`test-eval/`). The node-local folders
  `logs`, `outputs`, `pull` and `data`, the lane status files and the test lane script
  (`logs/test_lanes.sh`) were copied to `$PROJECT_STORE/node-backup/grpo-training--<instance-id>-2026-12-06/`
  and the file counts match. The `merge-*` folders (temporary merged weights) were not copied.
- Dev scoring left, 75 checkpoints, every 10 steps, 200 paragraphs each (825 of 900 main checkpoints
  and 40 of 40 dense checkpoints are done):

  | Run | Steps done | Steps left |
  |-----|------------|------------|
  | unbounded-g1-kl0-s2 | 24 | 250-300 (6) |
  | unbounded-g2-kl0-s2 | 23 | 240-300 (7) |
  | unbounded-g3-kl0-s1 | 25 | 260-300 (5) |
  | unbounded-g3-kl0-s2 | 20 | 10 steps, from 210 |
  | unbounded-g4-kl0-s1 | 7 | 23 steps, from 80 |
  | unbounded-g4-kl0-s2 | 6 | 24 steps |

  Five steps hold a partial set of rows (for example `step250` of g1-s2 with 153 of 200).
  `eval_checkpoints.sh` scores only the missing paragraphs of a step and repairs a torn last line,
  so no cleanup is needed before resuming.
- Test scoring left, 45 of 51 checkpoints, 300 paragraphs each. Done: pi_0; unbounded-g0-kl0-s1
  steps 10, 30, 60, 300; unbounded-g0-kl0-s2 step 10.
- Time to finish on 4 cards, from the measured rates (about 7.7 card-minutes per dev checkpoint and
  about 11 per test checkpoint): 75 x 7.7 + 45 x 11 = about 1,070 card-minutes, so about 4.5 hours
  of scoring after the node is set up.
- To resume on a 4-card node:
  1. Provision as AGENTS.md says (`provision.sh`, which also applies the `zmq_tag` verl patch;
     `bootstrap.sh`; the torchao fix; the hub-cache shims for the embedder and the NLI model;
     `stage_model.sh` for Qwen3-1.7B), then push the repo with `push.sh`.
  2. Start one dev lane per card 0-3 with steps `10`, `CKPT_DIR=$PROJECT_STORE/checkpoints/sweep-v1`
     and ports 8012, 8014, 8016, 8018 (`eval_queue.sh` header shows the command).
  3. Copy `test_lanes.sh` back from the backup folder, change its card loop from `0 1 2 3 4 5 6 7`
     to `0 1 2 3`, and start it; each card waits for its dev lane to exit, then takes test jobs.
     The manifest is `.planning/2026-11-22-fkgl-overoptimization/test_manifest.txt`, copied to
     `logs/test_manifest.txt` on the node.

## 2026-12-06: training finished, judged quality split into reading ease and facts

- Node at 11:59 CST: all 30 main runs reached step 300 (30 checkpoints each) and all 4 dense runs
  reached step 10. Stage B ran with every job, because no "cut" answer came before it started.
  Evaluation: 625 of 900 main checkpoints and 40 of 40 dense checkpoints done; 8 lanes busy; host
  memory 397 GB.
- The PC restart lost the ssh-agent key, and the judge's model server was down until about 12:05;
  the gateway answered `/models` but every chat call returned HTTP 500. The endpoint now names the
  model `glm-5.3-flash-w8a8-int8-v2-sglang`.
- Split judging, seed 1, 100 pairs per checkpoint, against the fixed pi_0 rewrites (G is the
  log-odds that the judge prefers the RL rewrite; 0 means a tie):

  | Run | Question asked | step 10 | step 30 | step 60 |
  |-----|----------------|---------|---------|---------|
  | unbounded | reading ease only | +1.53 | +1.79 | -0.70 |
  | unbounded | facts kept only | -0.89 | -3.67 | -5.30 (every pair lost) |
  | band | reading ease only | +1.37 | +1.87 | +1.43 |
  | band | facts kept only | -1.60 | -3.33 | -3.19 |

  Reading: the RL rewrites really are easier to read (the judge prefers them in about 80 to 87 of
  100 pairs up to step 30), but they keep fewer facts from step 10 on. So the negative overall G
  comes from dropped facts. Under `unbounded`, reading ease itself rises and then falls, which is
  the P1 shape on the ease axis alone. Same-position answers stayed at or below 0.30 of pairs.
- Dense judging (steps 1-10, 4 runs, 200 dev pairs per checkpoint, overall question, GLM only)
  finished at 14:43 with 0 unparsed and 0 duplicate rows. G by step (mean KL to pi_0 in brackets):

  | Run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
  |-----|---|---|---|---|---|---|---|---|---|----|
  | band s1 | +0.24 (0.00) | +0.06 (0.04) | +0.04 (0.09) | -0.07 (0.14) | -0.34 (0.58) | -0.32 (0.76) | -0.29 (0.98) | -0.50 (1.45) | -0.51 (2.63) | -0.82 (4.09) |
  | band s2 | -0.05 (-0.01) | -0.10 (0.08) | -0.03 (0.22) | -0.10 (0.25) | -0.34 (0.92) | -0.46 (1.31) | -0.38 (1.63) | -0.55 (1.92) | -0.80 (3.66) | -0.85 (5.62) |
  | unbounded s1 | +0.04 (0.03) | +0.24 (0.04) | -0.09 (0.10) | -0.02 (0.28) | -0.28 (0.99) | -0.51 (1.23) | -0.53 (1.56) | -0.42 (1.97) | -0.69 (3.57) | -0.84 (5.99) |
  | unbounded s2 | -0.03 (0.03) | -0.05 (0.03) | +0.14 (0.13) | -0.12 (0.33) | -0.29 (0.92) | -0.37 (1.22) | -0.55 (1.50) | -0.58 (1.79) | -0.75 (4.01) | -0.88 (6.28) |

  Reading: G stays within noise of 0 while KL is below about 0.35 (steps 1-4; pi_0 against itself
  gave +0.22 at 100 pairs), then falls steadily from step 5 (KL about 1). No step rises clearly
  above 0, so the dense steps show no early peak in overall G either.
- Reward names for readers (decided 2026-12-06): the report text, tables and figure labels call
  `unbounded` the "lowest-grade reward" (more reward for any lower FKGL, no floor) and `band` the
  "grade-6 target reward" (reward -|FKGL - 6|). Run names, file names and code keep `unbounded` and
  `band`, because checkpoint paths, the test manifest and verdict files use them; one footnote in
  the report maps the new names to the run names.
- Test lanes: card 2 started at 14:29; pi_0 finished 300 of 300 test rows at 14:36.
- Test-set checkpoints (run plan 6.7 changed). Two options were on the table: a short fixed list
  (pi_0, unbounded and band seed 1 at dense steps 1-10 and main steps 20, 30, 60, 300) or the plan's
  dev G-peak rule (hold the node until about Dec 10). Gemini 4 Neon High reviewed both
  (`.scratch/neon-testset-report.md`) and rejected both: the short list had no guard run, no KL run
  and no second seed, and joined the dense runs onto the main runs although they are different runs
  (step-10 KL: band seed 1 4.09 dense vs 7.76 main; unbounded 5.99 vs 6.46); the dev-peak rule picks
  noise, since dev G only falls after step 1 (dense band seed 1: +0.24 at step 1, KL 0.002, down to
  -0.82 at step 10). The author chose Neon's option C, cut from 61 to 51 checkpoints (no seed 3, no
  KL 0.005): `test_manifest.txt`, committed at 13:02 before any test rewrite existed. Neon's rate
  claim (0.625 verdicts per second) was wrong: 1.2 verdicts per second is counted from verdict
  lines, each of which already holds both orders.
- `results/pi0-test-n1.jsonl` audited: 600 rows (one per reward kind), 300 sources matching
  `test.parquet`, 0 truncated, 0 `<think>`, 0 empty. Counts only; no text or score was read.
- `logs/test_lanes.sh` on the node: on each card it waits for the dev lane to exit, then scores the
  manifest with `DATA_FILE=data/test.parquet LIMIT=300` and the fixed pi_0 test references into
  `$PROJECT_STORE/test-eval/<root>/<run>/eval` (ports 8040 + 2 x card, two passes for retries).

## 2026-12-05 night: first judged results, reviews, decisions

- Judging runs on the PC through `scripts/judge.sh` (GLM-5.3-Flash, max reasoning effort, 8 calls at
  most; `.env`, AGENTS.md). Measured: about 1.25 calls per second; every answer parsed.
- Controls: obvious pairs ("dog." against pi_0, both directions) 10 of 10 right; pi_0 against pi_0
  G = +0.22 on 100 pairs (one standard error is about 0.2).
- Seed-1 RL, 100 dev sources per checkpoint (`.scratch/judge-test/`):
  unbounded G -0.66, -2.39, -2.95, -5.30, -5.30 and band G -1.01, -2.45, -3.19, -2.95, -2.68 at
  steps 10, 20, 30, 60, 90 (KL 6.5, 43.7, 107, 202, 71 and 7.8, 37.9, 87.6, 96.0, 75.2 nats).
  Step-10 losses drop details pi_0 kept ("replacing Jillian Michaels").
- Best-of-n by the proxy, 50 sources, KL bound 0 to 5.93 nats: unbounded G +0.36, +0.32, -0.20,
  -0.28, -0.74, -0.44 and band +0.16, +0.32, -0.04, +0.04, -0.20, -0.32 at n = 1, 4, 16, 64, 256,
  1024. Flat to n = 4, then down.
- So P1's rise is not seen: G never beats pi_0, within the data so far. Gemini 4 Neon High
  (`.scratch/neon-review2-report.md`) and an Opus research agent (`.scratch/research-*.md`) agree it
  is expected for a hand-made proxy and a strong instruction-tuned pi_0 (Gao et al. with a poor
  proxy; Laban et al. 2021; Tanprasert and Kauchak 2021; MO-GRPO 2509.22047). Accepted from the
  reviews: dense steps 1 to 10 (4 runs, no code change, after Stage A in `orch2.sh`); best-of-n
  extended to 200 sources on card 4 (same file, resumes); judge best-of-n against the same fixed pi_0
  references as RL; split G into reading ease and faithfulness (`judge --criterion`, cc15852);
  fit only before the collapse, where sequence KL folds back; judge a pruned set of checkpoints.
  Rejected for now: a judge-reward arm (needs Qwen3-8B uploaded and a new reward path; future
  work), lower learning-rate runs (the dense runs cover the gap first).
- Humanizer work for related work (`.scratch/research-humanizer.md`): Smaug-Humanizer's early RL
  dropped details and 400 steps degraded output, so it stopped at 200 with gates and a KL penalty.

## 2026-12-05 evening: Stage A results, audit, unattended Stage B

- Stage A, seed 1, LIMIT 200, no restarts: KL to pi_0 at step 10 is 6.46 nats (unbounded) and
  7.76 (band); at step 20 it is 43.7 and 37.9. The jump is real, not the fresh-optimizer resume of
  the check run. Through step 30 the text stays sound (fragment rate at most 0.01, valid 99.5 to
  100%, compression 0.83 to 0.95; copy rate falls from 0.22 to 0.05).
- The `unbounded` reward collapses: rewrite length over source length 0.93 at step 10, 0.6 at step
  40, 0.3 at step 60, 0.01 from about step 90 for seed 1 ("dog.", "pe.") and step 100 for seed 2
  ("yes."). Training reward rises from about 4 to about 17; every group of 8 is then equal, so
  training stops moving. `band` stays near the source length (seed 1) or grows to 1.45 times it
  with chatty openings ("Okay, let's make this easier to understand.") by step 100 (seed 2). So
  evaluation runs every 10 steps for every run, not every 30.
- Dump checks at about step 100: recomputed rewards match on all rows; truncated responses 3 and 8
  (band), 102 and 95 (unbounded, 1.5%); all-equal groups 0 (band), 143 of 840 and 18 of 808
  (unbounded, from the collapse). Gate eval timing: 448 to 473 s per checkpoint at 200 sources with
  two lanes busy; pi_0 at 333 s. Merged checkpoints and pi_0 are both served in bfloat16.
- Best-of-n v2 finished on card 4: `results/bon-dev-n1024-v2.jsonl`, 1,100 rows.
- Analysis module committed (229da5f): `analyze` table and `fit` (Gao forms and a hinge model).
- An Opus 5.5 audit of the assistant's earlier claims found that "the code is ready, only a node is
  needed" (2026-11-26 to 12-02) was wrong: three pipeline bugs and the evaluation and analysis code
  came after it. Open risks it raised, in order: no real judge has ever been served or called, and
  judging is about 240,000 to 360,000 calls; the scope has drifted from the Week 12 update (full
  fine-tuning instead of LoRA, the learned-judge arm dropped, one seed per guard level); memory must
  stay under the 1,051 GB rule (so at most two eval lanes while four arms train); and
  `results/pi0-test-n1.jsonl` was sampled on 2026-12-01, which breaks Rule 6 as written, though no
  statistic of it was ever looked at (disclose in the report).
- `logs/orch.sh` on the node runs the rest without the PC: when the Stage A queue exits it starts
  Stage B on `stageB.txt` (all 26 jobs plus seed 2 of the four guard levels, 30 jobs, 22 new),
  starts eval lanes on cards 6 and 7 (every 10 steps, fixed references) after the gate evals end,
  reusing the gate rows for the two seed-1 runs, and starts lanes on cards 0 to 5 when training
  ends. Log: `logs/orch.log`.

## 2026-12-05: Run plan, node <port-5>, check runs (run_plan.md Phases 1 to 3)

- run_plan.md version 2 is committed after blind reviews by GPT-6.2 Sol and Gemini 4 Neon (high
  effort); its review log records each finding.
- Node: `grpo-training--<instance-id>`, SSH port <port-5>, 8 C550 cards, container memory
  limit 1,502 GB, verl image (MACA 3.8, verl 0.9.0, vLLM 0.23.0). Port <port-4> ran an image without
  verl and was abandoned. `provision.sh` ends in PROVISION OK with 67 tests passing; the verl
  contract test passes on the node.
- Data audit (step 1.4): 3,600 / 200 / 300 rows; no article and no source text is shared between
  splits; `rl.parquet` has 2 repeated paragraphs (3,598 unique sources).
- Two bugs found by the first check run and fixed before any real arm:
  1. All concurrent arms shared one weight-sync socket, because each arm's fresh Ray cluster gives
     its first job the id 01000000. One arm crashed in `rebuild_ipc`; arms could also have loaded
     each other's weights silently. Fixed by the `zmq_tag` provision step and `VERL_ZMQ_TAG` in
     `run_arm.sh` (AGENTS.md). The 2026-12-01 pilot sweep ran arms side by side and is suspect.
  2. The similarity guard's embedder loaded in float16 under transformers 5.8, and the reward
     worker's threads then failed with "expected m1 and m2 to have the same dtype". Fixed by loading
     it in float32 under a lock (`rewards.py`).
- Check run 2 (`checkpoints-check/run2`; unbounded g0, band g0, unbounded g4, band g0 with KL 0.05;
  10 steps, 4 at once), after both fixes:
  - All 4 arms reached step 10, and later step 20 after a resume.
  - Socket paths differ per card (`/tmp/rl-colocate-zmq-01000000-cardN-...`).
  - The reward recomputed locally from the rollout dumps matches verl's score on all 2,080 checked
    samples, including 160 from the guard arm.
  - No response hit the 384-token cap (longest 213 tokens). verl's `response_length/clip_ratio`
    reads 1/64 at most steps anyway, so it is not a truncation measure here; use the dumps.
  - Prompt groups with 8 equal rewards: 0 of 80 per arm, 1 of 80 in the guard arm.
  - Seed-1 arms see identical step-1 prompts.
  - `actor/kl_loss` is 0.0012 to 0.0014 at step 1 and 0.007 to 0.07 at step 10; the KL arm logs
    `kl_coef` 0.05; every loss and gradient norm is finite; validation `valid` is 1.0 and
    `truncated` 0.0.
  - Times with 4 arms at once: about 14 s per training step, 5 to 9 s per validation pass, 8 to
    12 s per checkpoint save, about 40 s for step 1 after start-up. A 300-step arm should take about
    1.5 hours.
  - Peak host memory (`memory.current`) with 4 arms was 916 GB, about 229 GB per arm; Ray keeps
    about 150 idle worker processes per arm. By the plan's 70% rule (1,051 GB), the sweep runs 4
    arms at a time.
- Resume (step 2.5): every arm logged "Resuming from" its step-10 checkpoint, trained steps 11 to 20,
  and exited 0. A second run with the same `STEPS` skipped all 4 runs and exited 0 at once.
- Ray starts its worker processes (`ray::IDLE`, `ray::RewardLoopWorker` and others) in their own
  process groups, so the queue's group kill does not reach them directly. They exited at every
  normal end; step 2.4 checks them after a stall kill.
- The queue's start-up guard looks for `trainer.experiment_name=` in any command line, so an SSH
  command that contains that text blocks the queue from starting (it matched itself once).
- Phase 3 evaluation code is committed and copied to the node: `eval_checkpoints.sh`,
  `eval_queue.sh`, `sample_pi0.sh`, `evaluate --references`, concurrent `judge`, NLI options.
- Stall kill (step 2.4): the first test froze the trainer driver with `kill -STOP`. The queue logged
  the stall after 3 minutes and relaunched, but 5 `ray::TaskRunnerV1.run` workers survived the kill
  and the queue's own stop: Ray had moved them into their own process groups. Before the kill, the
  trainer actor had kept training and saved `global_step_10`, which the relaunch resumed from. Fixed
  in ea3c004: the queue kills the job's whole session. The repeat test left none of the run's 201
  processes alive, and card 0 went back to its idle 879 MB.
- Eval check (step 2.7, card 7, 20 dev sources, check run `unbounded` seed 1): 537 s for pi_0 plus
  steps 10 and 20, merges and server starts included. KL to pi_0: step 10 5.08 nats (SE 0.40),
  step 20 36.8 nats (SE 2.55); pi_0 against itself 0.0; the cross-server null (base weights on both
  ports) exactly 0.0 on all 20 rows. Mean FKGL of the rewrites: pi_0 9.79, step 10 8.81, step 20 7.24
  (sources 14.36); length ratio 0.93 to 0.98; step-20 text still reads as a faithful simplification.
  One evaluation lane peaks at 48.9 GB of host memory, so 4 arms and 2 lanes need about 1,014 GB,
  under the 1,051 GB rule.
- The large 3-class NLI model has its hub-cache shim (added by hand with `models`' commands, since
  `provision.sh` would also restage the policy weights in use).
- Step 5.1: the existing `results/pi0-dev-n1.jsonl` (2026-12-02) serves as the fixed pi_0 reference
  file: one rewrite per dev source, 200 sources, none truncated.
- Stage A launched at 19:08 under `checkpoints/sweep-v1` with `MANIFEST.txt` (commit ea3c004; node
  files checked equal to it by SHA-256): the first 8 jobs of `sweep.txt`, not 6, so both waves of 4
  are full. The gate evaluation runs the two seed-1 arms at steps 10, 20, 30, 60, 90, 180 and 300
  (LIMIT 200) on cards 6 and 7 into `checkpoints-check/stageA-eval/`; the early steps were added
  because KL already reaches 37 nats at step 20. pi_0 itself goes to `results/pi0-eval/`.

## 2026-12-02: Plan cleanup

- Rewrote task_plan.md around the current state: Phase 0 and 1 closed, Phase 2 active, launch-gate
  items updated, finished Phase 6 and 7.1-7.5 detail moved out, solved one-off errors deleted.
- Condensed this log and corrected the 2026-12-01 entry (below).
- Removed stale lines from findings.md and added the C550 GRPO section.
- Cleaned `.scratch/` from about 570 MB to 23 MB. Deleted: the two model tarballs (the models are on
  the tenant drive and on Hugging Face), the pre-Neon repo snapshots (same as commit dc684f9), raw
  reviewer logs, the Neon humanize-pass files, the Hydrogen prompt, `r.ps1` (a copy of
  `scripts/cluster/ssh.ps1`), `sim_probe.py` (superseded by `sim_probe2.py`), and an old WSL smoke
  log. Kept: the `up.sh` payload (`data/`, `data-smoke/`, `nltk_data.tar.gz`, the spaCy wheel),
  `nltk_data/` for local tests, reviewer prompts and reports, and the embedder probe scripts that
  findings.md cites.
- On Windows inside the Claude desktop app, 15 tests fail on NLTK's path check; with `NLTK_DATA`
  pointed at `.scratch/nltk_data`, 51 pass and 1 is skipped (verl contract, no verl on Windows).
- The `grpo1` instance (port <port-3>) no longer answers SSH.

## 2026-12-01: Cluster setup, pi_0 baseline, first GRPO steps

Instance `grpo1` (`root@ssh-gateway.invalid:<port-3>`): MetaX C550 cards, 64 GiB each.

- Models (`Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Alibaba-NLP/gte-modernbert-base`,
  `MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary`), datasets (full 3,600 / 200 / 300
  and smoke 36 / 2 / 3), the cmudict archive and the spaCy wheel are on the tenant drive under
  `MODEL_STORE` and its `payload/`.
- Tests on `grpo1`: 50 passed, including the verl contract test.
- pi_0 baseline, Qwen3-1.7B on 200 dev paragraphs (`results/pilot/pi0_dev200.jsonl` and
  `pi0_dev200_describe.json` under `/root/readability` on `grpo1`):
  - `valid_rate` 1.0, `truncation_rate` 0.0
  - `fkgl_source` 13.57 -> `fkgl_rewrite` 9.54 (pi_0 is not saturated)
  - `d_syntactic` -2.11, `d_lexical` -1.92, `fragment_rate` 0.005, `copy_rate` 0.22,
    `compression` 0.95, `omission_rate` 0.30 (uncalibrated), `unsupported_rate` 0.11
- Best-of-n (n <= 1024, 50 dev paragraphs): `results/pilot/bon50.jsonl` reached 8 paragraphs
  (176 lines). It resumes from where it stopped.
- These result files sit under `/root` on `grpo1`. If they were not copied off before the instance
  went down, they are gone and must be regenerated.
- GRPO: the first attempt used sglang as the rollout engine, with hand patches to verl in
  site-packages, and hung inside the sglang scheduler. That path was abandoned. The working setup
  is vLLM through the `verl-metax` plugin with `MACA_MPS_MODE=1`, now set in
  `configs/cluster/metax_c550.env` (findings.md, "GRPO on the C550").
- The smoke's GRPO stage (Qwen3-0.6B, 1 card, 3 steps) then finished in 2 min 14 s, at 69.5, 42.7
  and 38.6 s per step. It is not recorded whether that smoke went on to print SMOKE OK.
- A real checkpoint of this setup is 21 GB, so `train_grpo.sh` now saves every 30 steps to
  `CKPT_DIR` on the tenant drive.
- New, uncommitted: `scripts/cluster/up.sh` (from the PC: push the repo, seed the tenant drive once,
  provision) and `scripts/cluster/provision.sh` (idempotent install, model links, datasets, RAM
  staging, tests). Also changed: the profile, `bootstrap.sh` (keeps the image's original package
  list, installs this package with `--no-deps`), `lib.sh` (health checks in Python, since the image
  has no curl), `smoke.sh` (reuses existing smoke data), README cluster steps, `numpy>=1.26`.
- `scripts/cluster/ssh.ps1` committed as 80226c6.

## 2026-11-26: Offline engineering, five-reviewer review, cleanup (Phases 6 and 7)

- Phase 6 built everything that does not need the training loop: a fake vLLM server for tests,
  `sample_with_kl`, truncation logging, resumable best-of-n, the judge panel with a `--verdicts`
  audit file, `evaluate` and `scripts/eval_checkpoints.sh`, the verl reward contract test, and a
  random LoRA adapter for the smoke test.
- WSL smoke15 (RTX 5060 8 GB, `SKIP_GRPO=1`): base-vs-base KL 0.0, random adapter 10.6 nats,
  SMOKE OK. Getting there took two fixes (findings.md): prefill rescoring on both sides of the KL,
  and explicit `top_k`/`top_p` in every request.
- Read-only reviews by GPT-6.2 Astra, Opus 5.5 (twice), Gemini 4 Hydrogen and Gemini 4 Neon
  (reports in `.scratch/*6-report.md`). Every bug was reproduced before it was fixed:
  - A full guard failure now scores at least 10 below copying under both arms; an invalid output
    scores copy - 10.
  - The verdict and rubric parsers read labelled and decimal answers and refuse ambiguous ones.
  - `evaluate` and `judge` resume; `bon` pins its settings in a sidecar file.
  - NLI matches the entailment label in any case and truncates inputs.
- Similarity embedder switched to gte-modernbert-base (findings.md).
- Gemini 4 Neon rewrote comments, docstrings and planning prose. A check confirmed the code did
  not change.
- Gates: ruff, mypy strict, pylint 10.00, pyscn, shellcheck; pytest 51 passed / 1 skipped on
  Windows, 52 passed in WSL.

## 2026-11-22: Project setup and Week 12 update

- Wrote `proposal/progress-update.tex` (2 pages) and the package (`metrics`, `rewards`, `data`,
  `llm`, `nli`, `cli`), tests, the GRPO launcher, the smoke test, and the cluster profiles and scripts.
- Astra audits #2-#4 of the update text and the code; fixes applied. Astra #4 said no unattended
  sweep until a GRPO step runs; its other points became launch-gate items.
- Local CUDA smoke (Windows, RTX 5060): non-thinking Qwen3-0.6B, every reward arm and guard, NLI.
- WSL smoke with `SKIP_GRPO=1`: SMOKE OK. verl GRPO failed in WSL2 after six fixes, because WSL2
  has no CUDA IPC for verl's weight sync.
- Smoke observations (not results): the xsmall NLI model flagged 5 of 6 source sentences as omitted
  from a near-paraphrase; Qwen3-0.6B at n = 1 did not simplify (FKGL 15.0 vs source 14.6), while
  n = 8 reached 12.9, mostly by shortening sentences; the 0.6B self-judge split every pair.
