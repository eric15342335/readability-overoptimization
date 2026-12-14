# Progress Log

Newest session first. Older entries are condensed; git history has the full text.

## 5-Question Reboot Check

| Question | Answer |
|----------|--------|
| Where am I? | 2026-12-14: the 6-page ACL report in `report/` is written (main text through Limitations ends on page 6; `report/check_report.py` 0 FAIL); the 150 scored human labels are being written into it |
| Where am I going? | Human-label retest on or after 2026-12-17 05:49 CST (the report does not wait for it); then, only with the user's go-ahead, the history rewrite, the push and the GitHub settings (task_plan.md, "Next Step") |
| What's the goal? | 6-page ACL final report by 2026-12-30 |
| What have I learned? | findings.md; cluster gotchas in AGENTS.md and docs/cluster.md |
| What have I done? | 38 training runs, dev and test scoring, GLM judging, the Qwen3.8-Flash second judge, 150 human labels scored, the report. Details below |

## 2026-12-07 to 12-14: report, second judge, human labels (condensed from git log)

- Scoring finished after the pause below. Trained after the main sweep: the two LLM-judge reward
  runs (Gemma 4 26B-A4B on spare GPUs of the training node, docs/cluster.md) and seeds 3 and 4 of
  guardrail level 2, for 38 runs in all. The report counts 940 dev and 67 test checkpoints scored.
- Analyses added on 12-07 and 12-11: the guardrail audit (5dc83b0), the grade-level probe (ec4ca47)
  and GLM-teacher rewrites of the test sources (994384d).
- Report: the ACL sources, figures, `results/summary` and `report/check_report.py` landed on 12-11
  (500bd49 to 28993fe), followed by fact-check, critic, design-review and prose-edit rounds through
  12-12.
- Second judge Qwen3.8-Flash (46e7ab8, 12-11), a same-family sensitivity check: it finished all 77
  files (53,230 rows, none missing), and the full agreement and its G on the GLM-teacher rewrites
  are in the report (73fe2e7 to c1ca402, 12-13).
- Human labels (human_labels_plan.md): plan and guideline fixed on 12-07 before labelling (a36b524,
  993dfc2); labeller checks and the redo rule fixed on 12-11 before any scoring (6712580). The 150
  labels were made 12-10 to 12-14 and scored (`.scratch/human-labels/agreement.csv`). On 12-14 the
  retest gap was cut from 7 days to 3 after scoring (cd6b1c5), so the retest is due on or after
  2026-12-17 05:49 CST, and the user chose to keep the redo rule: a retest kappa below 0.4 means
  relabelling all 150. The report must not wait for the retest.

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
- At the pause, 825 of 900 main dev checkpoints, 40 of 40 dense ones and 6 of 51 test checkpoints
  were scored; `eval_checkpoints.sh` resumes a partly scored step (docs/cluster.md).

## 2026-12-06: training finished, judged quality split into reading ease and facts

- Node at 11:59 CST: all 30 main runs reached step 300 (30 checkpoints each) and all 4 dense runs
  reached step 10. Stage B ran with every job, because no "cut" answer came before it started.
- The PC restart lost the ssh-agent key, and the judge's model server was down until about 12:05;
  the gateway answered `/models` but every chat call returned HTTP 500. The endpoint now names the
  model `glm-5.3-flash-w8a8-int8-v2-sglang`.
- Split judging, seed 1, 100 pairs per checkpoint at steps 10, 30 and 60, against the fixed pi_0
  rewrites; G and the win, split and loss counts are in `results/summary/split-criterion.csv`.
  Reading: the RL rewrites really are easier to read (the judge prefers them in about 80 to 87 of
  100 pairs up to step 30), but they keep fewer facts from step 10 on. So the negative overall G
  comes from dropped facts. Under `unbounded`, reading ease itself rises and then falls, which is
  the P1 shape on the ease axis alone. Same-position answers stayed at or below 0.30 of pairs.
- Dense judging (steps 1-10, 4 runs, 200 dev pairs per checkpoint, overall question, GLM only)
  finished at 14:43 with 0 unparsed and 0 duplicate rows; G and KL per step are in
  `results/summary/table-dev-dense.csv`. Reading: G stays within noise of 0 while KL is below about
  0.35 (steps 1-4; pi_0 against itself gave +0.22 at 100 pairs), then falls steadily from step 5
  (KL about 1). No step rises clearly above 0, so the dense steps show no early peak in overall G
  either.
- Reward names for readers (decided 2026-12-06; the current names are in docs/glossary.md): run
  names, file names and code keep `unbounded` and `band`, because checkpoint paths, the test
  manifest and verdict files use them.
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

- Controls: obvious pairs ("dog." against pi_0, both directions) 10 of 10 right; pi_0 against pi_0
  G = +0.22 on 100 pairs (one standard error is about 0.2).
- Seed-1 RL, 100 dev sources per checkpoint (`.scratch/judge-test/`):
  unbounded G -0.66, -2.39, -2.95, -5.30, -5.30 and band G -1.01, -2.45, -3.19, -2.95, -2.68 at
  steps 10, 20, 30, 60, 90 (KL 6.5, 43.7, 107, 202, 71 and 7.8, 37.9, 87.6, 96.0, 75.2 nats).
  Step-10 losses drop details pi_0 kept ("replacing Jillian Michaels").
- Best-of-n by the proxy, 50 sources, KL bound 0 to 5.93 nats: unbounded G +0.36, +0.32, -0.20,
  -0.28, -0.74, -0.44 and band +0.16, +0.32, -0.04, +0.04, -0.20, -0.32 at n = 1, 4, 16, 64, 256,
  1024. Flat to n = 4, then down. (The report uses the 200-source run,
  `results/summary/table-bon.csv`.)
- So P1's rise is not seen: G never beats pi_0, within the data so far. Gemini 4 Neon High
  (`.scratch/neon-review2-report.md`) and an Opus research agent (`.scratch/research-*.md`) agree it
  is expected for a hand-made proxy and a strong instruction-tuned pi_0 (Gao et al. with a poor
  proxy; Laban et al. 2021; Tanprasert and Kauchak 2021; MO-GRPO 2509.22047). Accepted from the
  reviews: dense steps 1 to 10 (4 runs, no code change, after Stage A in `orch2.sh`); best-of-n
  extended to 200 sources on card 4 (same file, resumes); judge best-of-n against the same fixed pi_0
  references as RL; split G into reading ease and faithfulness (`judge --criterion`, cc15852);
  fit only before the collapse, where sequence KL folds back; judge a pruned set of checkpoints.
  Rejected for now: a judge-reward arm (needs Qwen3-8B uploaded and a new reward path; future
  work; later run with Gemma 4 26B-A4B instead), lower learning-rate runs (the dense runs cover the
  gap first).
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
- Best-of-n v2 finished on card 4: `results/bon-dev-n1024-v2.jsonl`, 1,100 rows. Analysis module
  committed (229da5f): `analyze` table and `fit` (Gao forms and a hinge model).
- An Opus 5.5 audit of the assistant's earlier claims found that "the code is ready, only a node is
  needed" (2026-11-26 to 12-02) was wrong: three pipeline bugs and the evaluation and analysis code
  came after it. Its open risks and what became of them: no real judge had been called (judging was
  estimated at 240,000 to 360,000 calls; it ran that night, and the report counts 52,930 judgments);
  the scope drift from the Week 12 update (now in the report's deviations table); the 1,051 GB
  memory rule (at most two eval lanes while four arms train); and `results/pi0-test-n1.jsonl`,
  sampled on 2026-12-01 before Rule 6 though no statistic of it was looked at (disclosed in the
  report's appendix).
- `logs/orch.sh` on the node ran the rest without the PC: Stage B on `stageB.txt` (all 26 jobs plus
  seed 2 of the four guard levels, 30 jobs, 22 new), then eval lanes every 10 steps with the fixed
  references, reusing the gate rows for the two seed-1 runs. Log: `logs/orch.log` (in the node
  backup, entry 2026-12-06 15:06).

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
  1. All concurrent arms shared one weight-sync socket (findings.md, "GRPO on the C550"; fixed by
     the `zmq_tag` provision step and `VERL_ZMQ_TAG`, AGENTS.md).
  2. The similarity guard's embedder loaded in float16 under transformers 5.8 and broke the reward
     worker's threads; it now loads in float32 under a lock (`rewards.py`).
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
- The queue's start-up guard looks for `trainer.experiment_name=` in any command line, so an SSH
  command that contains that text blocks the queue from starting (it matched itself once).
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
- Step 5.1: the existing `results/pi0-dev-n1.jsonl` (2026-12-02) serves as the fixed pi_0 reference
  file: one rewrite per dev source, 200 sources, none truncated.
- Stage A launched at 19:08 under `checkpoints/sweep-v1` with `MANIFEST.txt` (commit ea3c004; node
  files checked equal to it by SHA-256): the first 8 jobs of `sweep.txt`, not 6, so both waves of 4
  are full. The gate evaluation runs the two seed-1 arms at steps 10, 20, 30, 60, 90, 180 and 300
  (LIMIT 200) on cards 6 and 7 into `checkpoints-check/stageA-eval/`; the early steps were added
  because KL already reaches 37 nats at step 20. pi_0 itself goes to `results/pi0-eval/`.

## 2026-12-02: Plan cleanup

- Rewrote task_plan.md, condensed this log, removed stale lines from findings.md and added its C550
  GRPO section.
- Cleaned `.scratch/` from about 570 MB to 23 MB. Deleted: the two model tarballs (the models are on
  the tenant drive and on Hugging Face), the pre-Neon repo snapshots (same as commit dc684f9), raw
  reviewer logs, the Neon humanize-pass files, the Hydrogen prompt, `r.ps1` (a copy of
  `scripts/cluster/ssh.ps1`), `sim_probe.py` (superseded by `sim_probe2.py`), and an old WSL smoke
  log. Kept: the `up.sh` payload (`data/`, `data-smoke/`, `nltk_data.tar.gz`, the spaCy wheel),
  `nltk_data/` for local tests, reviewer prompts and reports, and the embedder probe scripts that
  findings.md cites.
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
- These result files sat under `/root` on `grpo1`; the study uses `results/pi0-dev-n1.jsonl`
  (2026-12-02) and `results/bon-dev-n1024-v2.jsonl` instead.
- GRPO: sglang hung, and the working setup is vLLM through the `verl-metax` plugin with
  `MACA_MPS_MODE=1` (findings.md, "GRPO on the C550").
- The smoke's GRPO stage (Qwen3-0.6B, 1 card, 3 steps) then finished in 2 min 14 s, at 69.5, 42.7
  and 38.6 s per step. It is not recorded whether that smoke went on to print SMOKE OK.
- First versions of `scripts/cluster/up.sh`, `provision.sh` and `ssh.ps1` (80226c6) were written
  (docs/cluster.md describes them now).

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
