# Task Plan: FKGL overoptimization, from first GRPO step to the Week 17 report

The roadmap for the project. It follows the planning-with-files layout by hand. Evidence and
decisions behind it are in findings.md; dated work is in progress.md; cluster gotchas are in the
repository's AGENTS.md.

## Goal

Submit the 6-page ACL final report by 2026-12-30. Training, scoring and judging are done; the
human-label results are the last numbers to go in.

## Next Step

1. Write the 150 scored human labels (`.scratch/human-labels/agreement.csv`) into the report (in
   progress on 2026-12-14). The report must not wait for the retest.
2. Retest on or after 2026-12-17 05:49 CST (gap shortened from 7 days to 3, cd6b1c5): the author
   labels the 30 retest pairs, then
   `uv run python scripts/human_labels.py score EXPORT.json --retest RETEST_EXPORT.json` adds
   test-retest kappa. On 2026-12-14 the user chose to keep the redo rule: a retest kappa below 0.4
   means relabelling all 150 (human_labels_plan.md).
3. After everything is final, and only with the user's go-ahead: rewrite the history with option B
   (`git filter-repo` on a fresh clone; the user reviews it), then push to
   github.com/eric15342335/readability-overoptimization (needs approval), then set the GitHub
   settings and the homepage link.
4. Deferred until after 2026-12-30: arXiv, a Zenodo DOI, an HTML paper page on Pages and an HF
   dataset. Gemini writes all their prose.

## Current Phase

Phase 5 (final report).

## Phases

### Phase 0: Hardware and cluster allocation (complete)

The C550 trains (verl image, vLLM rollout), and the PC develops. The first GRPO steps ran on the
C550 on 2026-12-01. The PPU was not used in the end: both judges run on a separate self-hosted C550
machine (AGENTS.md, "Judging on the PC"), and the LLM-judge reward's Gemma judge ran on spare GPUs
of the training node (docs/cluster.md).

### Phase 1: Week 12 update, scaffold, quality gates, smoke tests (complete)

- The Week 12 update (`proposal/progress-update.tex`) is written. It reports no numbers and says the
  RL step is still pending.
- The package, tests, quality gates and the WSL smoke (everything except GRPO) all pass.
- The first GRPO steps ran on the C550, after the rollout hang was fixed (findings.md, "GRPO on the
  C550"). The smoke's GRPO stage ran 3 steps of Qwen3-0.6B on one card, at 70, 43 and 39 s per step.
- No full `smoke.sh` pass ending in SMOKE OK is recorded on the C550; the run plan's check runs on
  node <port-5> tested training, resume and `eval_checkpoints.sh` on real checkpoints instead
  (progress.md, 2026-12-05).

### Phase 2: Pilot (complete, superseded by run_plan.md)

- [x] Build the full data: 3,600 RL / 200 dev / 300 test paragraphs (in the tenant-drive payload)
- [x] pi_0 baseline on dev (Qwen3-1.7B, 200 paragraphs): FKGL 13.57 -> 9.54, so pi_0 is not
  saturated; valid rate 1.0, truncation 0. The numbers are in progress.md (2026-12-01)
- Superseded by run_plan.md version 2 (2026-12-05): the `grpo1` pilot files by
  `results/pi0-dev-n1.jsonl` and `results/bon-dev-n1024-v2.jsonl`, the LoRA pilot runs by the
  full fine-tuning check runs, and the small-judge arm on the PPU by the two LLM-judge reward runs
  with Gemma 4 26B-A4B. Examples are in the report's appendix.
- Dropped: the NLI omission check, because it could not be calibrated (report, Appendix
  "Reproducibility").
- **Status:** complete

### Phase 3: >>> /goal LAUNCH GATE <<<

Replaced by the GATE steps of run_plan.md version 2, run on node <port-5> on 2026-12-05 before Stage A
started (progress.md, 2026-12-05).

- **Status:** complete

### Phase 4: Unattended full sweeps (runs under /goal)

The main sweep ran 2026-12-05 to 12-06: Stage A from `configs/cluster/sweep.txt` and Stage B from
`stageB.txt`, run by `scripts/cluster/sweep_queue.py`. The report's runs table lists all 38 runs.

- [x] GRPO: 2 rewards x 5 seeds at beta_KL = 0
- [x] KL sweep: beta_KL in {0.005, 0.02, 0.05} on both rewards, seeds 1-2
- [x] Cumulative guard ablation: GUARDS = 1, 2, 3, 4 on the unbounded reward, seeds 1-2, plus seeds
  3 and 4 of GUARDS = 2 trained after the main sweep
- [x] Every-step ("dense") runs: steps 1-10, both rewards, seeds 1-2
- [x] LLM-judge reward: 2 runs, rubric judge Gemma 4 26B-A4B (trained after the main sweep)
- Dropped: the stretch runs (other Qwen3 sizes, LoRA, PubMed abstracts)
- [x] Judging: GLM-5.3-Flash on dev and test; Qwen3.8-Flash repeats the test judging as a
  same-family sensitivity check
- [x] Export 150 blind pairs for human labelling (the author labelled them; Cohen's kappa)
- **Status:** complete

### Phase 5: Analysis and final report (due 2026-12-30)

- [x] Fit Gao et al. forms and the break (hinge) model (P1: no rise above the noise band). Not run:
  the held-out checkpoint prediction
- [x] Fragments and omissions at the downturn (P2 holds in part: facts go long before sentences
  break)
- [x] Peak shift under guards (P3 holds in part). Not in the report: level-set drift under the band
  reward, KL invariance in 2-D
- [x] Score the test set once: 67 checkpoints, 51 fixed before any test scoring; 95% bootstrap
  intervals over paragraphs
- [x] 6-page ACL report in `report/`: the main text through Limitations ends on page 6, and
  `report/check_report.py` reports 0 FAIL
- [ ] Human-label results in the report (being written on 2026-12-14)
- [ ] Retest figures in the report once the retest exists (not before 2026-12-17 05:49 CST)
- **Status:** in_progress

### Phase 6: Offline engineering without the C550 (complete)

Fake vLLM server for tests, `sample_with_kl`, truncation logging, resumable best-of-n, the judge
panel, `evaluate` with `eval_checkpoints.sh`, the verl reward contract test, and a WSL smoke that
serves a random LoRA adapter (base-vs-base KL 0.0, random adapter 10.6 nats). Details are in
progress.md (2026-11-26) and findings.md ("Offline engineering research").

### Phase 7: Review fixes and the offline analysis layer (complete)

7.1-7.5 are done: the guard floor, the verdict and rubric parsers, resumable `evaluate` and
`judge`, pinned `bon` settings, and the NLI and script fixes (progress.md, 2026-11-26).
7.6-7.10 are done too: the analysis module (`analyze` and `fit`, 229da5f), the blind label export
and scoring (`scripts/human_labels.py`, 993dfc2), the figures (`report/figures/make_figures.py`)
and summary tables (`scripts/release_summary.py`), the sweep launcher (`sweep_queue.py`, checked on
the node on 2026-12-05), and evaluation every 10 steps instead of every 30 (progress.md, 2026-12-05
evening). For 7.9, GLM-5.3-Flash is the one primary judge and Qwen3.8-Flash a sensitivity check.
The NLI calibration sheet was dropped with the NLI check.

## Key Questions

1. How many steps per hour does a Qwen3-1.7B run get on 4 C550 cards, and does the sweep fit by
   2026-12-20? Answered: each run used one GPU, at about 14 s per step with 4 runs at once (about
   1.4 GPU-hours per 300-step run); the main sweep finished on 2026-12-06.
2. Which <=8B model is the small rubric judge? Answered: Gemma 4 26B-A4B (`gemma-4-26B-A4B-it`),
   served on spare GPUs of the training node, not Qwen3-8B on the PPU (docs/glossary.md).

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| Drop P4 | Oracle paradox and unstable extrapolation of the peak (see update, revision 1) |
| No SFT for pi_0 | Grade-6 SFT data would saturate pi_0 at the target band |
| verl 0.9.0 on C550, judges on PPU (judges later on a separate self-hosted C550 machine, AGENTS.md) | Only verified training path; PPU already serves judges |
| vLLM rollout through the `verl-metax` plugin, with `MACA_MPS_MODE=1` | The only rollout that ran on the C550; sglang was ruled out (AGENTS.md) |
| Guards subtract a penalty | Multiplicative guards reward violations when the base reward is negative |
| Qwen3.8 excluded from judges (changed 2026-12-11: Qwen3.8-Flash is the second judge, as a sensitivity check only) | Same family as the Qwen3 policy; DeepSeek, the planned second judge, was dropped |
| Checkpoints every 10 steps on the tenant drive, without Adam moments (every 30 before 2026-12-02) | 21 GB each with Adam moments, about 6.8 GB without (findings.md); four parallel runs saving every 5 steps would spend most of the time writing |
| Profile defaults to 4 cards per run | Instances come with 4 or 8 cards; `N_GPUS` overrides it, and `run_arm.sh` sets it to 1 for every training run |

## Gotchas not recorded elsewhere

Cluster problems are in AGENTS.md and measurement problems in findings.md. These are the rest.

- A `setsid nohup` started inside a one-shot `wsl -e bash -lc` dies when the call returns; run the
  `wsl` call itself as the background job.
- In the Claude desktop app, NLTK rejects the app's redirected AppData path as a "Security
  Violation" and 15 tests fail. Set `NLTK_DATA` to `.scratch/nltk_data` there.
- `agy --print` reads `--model` as its prompt unless `--print='...'` comes after the other flags.
- pyscn caps complexity at 10; split helpers out rather than raising the limit.

## Notes

- Fill result slots only from logged runs.
