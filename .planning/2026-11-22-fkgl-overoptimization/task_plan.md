# Task Plan: FKGL overoptimization, from first GRPO step to the Week 17 report

The roadmap for the project. It follows the planning-with-files layout by hand. Evidence and
decisions behind it are in findings.md; dated work is in progress.md; cluster gotchas are in the
repository's AGENTS.md.

## Goal

Run the pilot, pass the launch gate, run the full sweeps unattended by 2026-12-20, and submit the
6-page ACL final report by 2026-12-30.

## Next Step

1. Boot a C550 instance and run `PORT=<port> scripts/cluster/up.sh` from Git Bash on the PC.
2. Run the full smoke (`bash scripts/smoke.sh configs/cluster/metax_c550.env`) and keep its log on
   the tenant drive. It checks that each training metric reaches the log and that
   `eval_checkpoints.sh` works.
3. Time one 30-step Qwen3-1.7B run on 4 cards with a saved checkpoint, then evaluate that checkpoint.
   That gives the throughput the sweep calendar depends on (Phase 3).

While no instance is up, build the analysis module (7.6) against synthetic rows.

## Current Phase

Phase 2 (pilot), with Phase 7 offline work in parallel.

## Phases

### Phase 0: Hardware and cluster allocation (complete)

The C550 trains (verl image, vLLM rollout), the PPU serves judges, and the PC develops. The first
GRPO steps ran on the C550 on 2026-12-01. Whether the PPU can host the judges is still open; it is
checked in Phase 2.

### Phase 1: Week 12 update, scaffold, quality gates, smoke tests (complete)

- The Week 12 update (`proposal/progress-update.tex`) is written. It reports no numbers and says the
  RL step is still pending.
- The package, tests, quality gates and the WSL smoke (everything except GRPO) all pass.
- The first GRPO steps ran on the C550, after the rollout hang was fixed (findings.md, "GRPO on the
  C550"). The smoke's GRPO stage ran 3 steps of Qwen3-0.6B on one card, at 70, 43 and 39 s per step.
- Not yet shown: a full `smoke.sh` pass on the C550 that ends in SMOKE OK, with `eval_checkpoints.sh`
  on a real FSDP checkpoint.

### Phase 2: Pilot

- [x] Build the full data: 3,600 RL / 200 dev / 300 test paragraphs (in the tenant-drive payload)
- [x] pi_0 baseline on dev (Qwen3-1.7B, 200 paragraphs): FKGL 13.57 -> 9.54, so pi_0 is not
  saturated; valid rate 1.0, truncation 0. The numbers are in progress.md (2026-12-01)
- [ ] Copy pilot outputs to the tenant drive. `pi0_dev200*.json*` and `bon50.jsonl` were written
  under `/root/readability/results/pilot/` on `grpo1`, which dies with the instance
- [ ] Calibrate the NLI omission threshold on 30 hand-checked pairs. The pi_0 omission rate of 0.30
  is not usable until then, and the xsmall model over-flags, so try a larger checkpoint too
- [ ] Best-of-n up to n = 1024 on 50 dev paragraphs, both rewards (8 of 50 paragraphs were done on
  `grpo1`); judge with one PPU judge; plot G and s against the KL bound
- [ ] Syntactic share s at n = 1 (Gemini review)
- [ ] One GRPO run per reward (Qwen3-1.7B, LoRA 16, 1 seed) with checkpoints saved
- [ ] Small-judge arm: one short run with a <=8B rubric judge on the PPU
- [ ] Read examples at n = 1, 16, 256, 1024 and at 3 GRPO checkpoints
- **Status:** in_progress

### Phase 3: >>> /goal LAUNCH GATE <<<

Type `/goal` only when every box below is checked. Each one is a failure that would waste an
unattended multi-day sweep.

- [ ] A full-length pilot GRPO run finishes without OOM or NaN; checkpoint save and resume tested once
- [ ] Throughput measured: steps per hour per run on the C550 (4-card runs), judge pairs per hour on
  the PPU. Known so far: 39-70 s per step for Qwen3-0.6B on one card
- [ ] The sweep fits the calendar: (runs x steps / measured rate) + judging <= 2026-12-20, which leaves
  10 days for writing
- [ ] The smoke log shows finite reward, `actor/kl_loss`, `d_syntactic` and `d_lexical` (Astra #4:
  reward extras may not reach the training summary)
- [ ] `llm.sample_with_kl` on one GRPO run rises with verl's `actor/kl_loss`. They measure different
  things (sequence KL from samples vs token-mean low_var_kl), so only the trend has to agree
- [ ] NLI omission threshold calibrated (Phase 2)
- [ ] All panel judges answer in both orders with parseable verdicts on 20 pairs; position-bias rate
  logged. Judge parse failures and unreadable rubric answers (`rubric_parsed`) both under 2%
- [ ] The learned-judge reward reaches its PPU judge from a C550 reward worker (the PPU tunnel is
  PC-local) and its throughput is measured
- [ ] A different seed gives different samples, and the reward hook loads inside Ray workers with a
  non-default arm
- [ ] The run name covers every override that changes results, so `trainer.resume_mode=auto` cannot
  resume the wrong run. A relaunch over finished checkpoints exits at once with no metrics
  (AGENTS.md), so the sweep launcher must skip finished runs and flag runs that logged no new steps
- [ ] BoN at n = 1,024: one request for 1,025 completions works on the server, and a restart appends
  without overwriting
- [ ] `bootstrap.sh` vendor check catches a vendor build rebuilt at the same version (pip freeze
  does not)
- [ ] Scope cut agreed with the user: drop stretch arms first; judge 8-10 checkpoints per run
- [ ] Astra adversarial review of the sweep plan and scripts passed
- [x] Disk: checkpoints go to `CKPT_DIR` on the tenant drive (21 GB each, saved every 30 steps), not
  to `/root`, which dies with the instance
- [x] Instance restarts: `up.sh` + `provision.sh` rebuild a fresh instance from the tenant drive and
  re-stage the RAM models on every run, so nothing depends on a particular instance or SSH port
- **Status:** pending

### Phase 4: Unattended full sweeps (runs under /goal)

The first three items are the 26 jobs in `configs/cluster/sweep.txt`, in priority order, run by
`scripts/cluster/sweep_queue.py`.

- [ ] GRPO: 2 rewards x 5 seeds at beta_KL = 0
- [ ] KL sweep: beta_KL in {0.005, 0.02, 0.05} on both rewards, seeds 1-2
- [ ] Cumulative guard ablation: GUARDS = 1, 2, 3, 4 on the unbounded reward (proposal and update P3)
- [ ] Learned-judge arm vs R_guard at matched rollouts
- [ ] Stretch, only if Phase 3 throughput allows: Qwen3 0.6B to 14B, full fine-tuning vs LoRA,
  PubMed abstracts
- [ ] Out-of-family panel judging of every saved checkpoint on dev; NLI and fragment checks
- [ ] Export 150 blind pairs for human labelling (the author labels them; Cohen's kappa)
- **Status:** pending

### Phase 5: Analysis and final report (due 2026-12-30)

- [ ] Fit Gao et al. forms and the break model; held-out checkpoint prediction (P1)
- [ ] Syntactic share s against KL, fragments and omissions at the downturn (P2)
- [ ] Peak shift under guards; level-set drift under the band reward (P3); KL invariance in 2-D
- [ ] Score the test set once; paired bootstrap intervals (`scipy.stats.bootstrap`, paired)
- [ ] 6-page ACL report, Astra review, humanizer pass
- **Status:** pending

### Phase 6: Offline engineering without the C550 (complete)

Fake vLLM server for tests, `sample_with_kl`, truncation logging, resumable best-of-n, the judge
panel, `evaluate` with `eval_checkpoints.sh`, the verl reward contract test, and a WSL smoke that
serves a random LoRA adapter (base-vs-base KL 0.0, random adapter 10.6 nats). Details are in
progress.md (2026-11-26) and findings.md ("Offline engineering research").

### Phase 7: Review fixes and the offline analysis layer

7.1-7.5 are done: the guard floor, the verdict and rubric parsers, resumable `evaluate` and
`judge`, pinned `bon` settings, and the NLI and script fixes (progress.md, 2026-11-26).

- [ ] 7.6 Analysis module: one table across runs, Gao BoN/RL fits and a break model with held-out
  checkpoint error (P1), syntactic share s, prompt bootstrap intervals
- [ ] 7.7 Blind 150-pair export, label import and Cohen's kappa; NLI calibration sheet
- [ ] 7.8 Figures and LaTeX tables from the analysis table; sweep launcher with skip-if-done
  (launcher done: `scripts/cluster/sweep_queue.py` over `configs/cluster/sweep.txt`, checked
  locally against a fake verl; its 10-step check run on the node is still to do)
- [ ] 7.9 Settle where the plan and the Week 12 update disagree: 2 judges (update) vs a 3-judge panel
  (code and this plan); G smoothing; the post-P4 test-set comparison; the guarded arm and P3
- [ ] 7.10 Decide whether 10 checkpoints per run (every 30 of 300 steps) are enough points for the
  P1 fits. `test_freq=5` validation only logs the proxy reward on dev, not judge quality or KL
- **Status:** in_progress

## Key Questions

1. How many steps per hour does a Qwen3-1.7B run get on 4 C550 cards, and does the sweep fit by
   2026-12-20? (Phase 3)
2. Which <=8B model is the small rubric judge? Default: Qwen3-8B non-thinking on the PPU.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| Drop P4 | Oracle paradox and unstable extrapolation of the peak (see update, revision 1) |
| No SFT for pi_0 | Grade-6 SFT data would saturate pi_0 at the target band |
| verl 0.9.0 on C550, judges on PPU | Only verified training path; PPU already serves judges |
| vLLM rollout through the `verl-metax` plugin, with `MACA_MPS_MODE=1` | The only rollout that ran on the C550; sglang was ruled out (AGENTS.md) |
| Guards subtract a penalty | Multiplicative guards reward violations when the base reward is negative |
| Qwen3.8 excluded from judges | Same family as the Qwen3 policy |
| Checkpoints every 30 steps on the tenant drive | 21 GB each; four parallel runs saving every 5 steps would spend most of the time writing |
| Profile defaults to 4 cards per run | Instances come with 4 or 8 cards; `N_GPUS` overrides it |

## Gotchas not recorded elsewhere

Cluster problems are in AGENTS.md and measurement problems in findings.md. These are the rest.

- Python `write_text` on Windows writes CRLF. `.gitattributes` forces LF for `*.sh` and `*.env`;
  for other files, write bytes.
- verl GRPO cannot run in WSL2: there is no CUDA IPC for verl's weight sync. Use `SKIP_GRPO=1` there.
- A `setsid nohup` started inside a one-shot `wsl -e bash -lc` dies when the call returns; run the
  `wsl` call itself as the background job.
- In the Claude desktop app, NLTK rejects the app's redirected AppData path as a "Security
  Violation" and 15 tests fail. Set `NLTK_DATA` to `.scratch/nltk_data` there.
- `agy --print` reads `--model` as its prompt unless `--print='...'` comes after the other flags.
- pyscn caps complexity at 10; split helpers out rather than raising the limit.

## Notes

- Fill result slots only from logged runs.
- Personal files live under `/root/` and die with the instance; anything to keep goes to the tenant
  drive (`MODEL_STORE` in the profile). Never touch `/inspire/store/project/<project>/public/`.
