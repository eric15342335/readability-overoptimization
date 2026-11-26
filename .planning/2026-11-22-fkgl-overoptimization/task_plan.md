# Task Plan: FKGL overoptimization, Week 12 update to Week 17 report

Durable roadmap. This file follows the shipped planning-with-files template by hand because the
installed skill has no native validation scripts.

## Goal

Submit the 2-page Week 12 update by 2026-11-25 with real pilot numbers, then run the full sweeps
unattended and submit the 6-page ACL final report by 2026-12-30.

## Next Step

Boot the C550 and run `bash scripts/smoke.sh configs/cluster/<profile>.env` there without
`SKIP_GRPO`. That is the first real GRPO step (Phase 1). Then run
`bash scripts/eval_checkpoints.sh configs/cluster/<profile>.env RUN_DIR` on that run's checkpoints;
it is the first test of `verl.model_merger` on a real FSDP checkpoint. Until the C550 is up, build
the analysis module (Phase 7.6) against synthetic rows.

## Current Phase

Phase 1

## Phases

### Phase 0: Hardware evidence and cluster allocation

- [x] Read the toolkit's C550 and PPU microbenchmarks (findings.md, "Hardware evidence")
- [x] Astra research on trainers and vendor support (verl 0.9.0 has the MetaX C550 plugin; verl on PPU unverified)
- [x] Decision: C550 trains (verl image), PPU serves judges (ModelService/vLLM images), CUDA box develops
- [ ] Time one real GRPO step on C550 and one judge batch on PPU (needs booted instances)
- [ ] Re-decide only if the C550 step is too slow for the pilot: then try verl on PPU (upload image)
- **Status:** in_progress

### Phase 1: Update draft, scaffold, quality gates, smoke tests

- [x] `proposal/progress-update.tex` compiles to 2 pages; empirical slots marked [PENDING PILOT RUN]
- [x] Astra audit #2 of the update (math, scope, BibTeX, Sutton 2019); fixes applied: KL axis is a BoN upper bound vs a GRPO Monte Carlo estimate, one-word optimum (FKGL -3.40), P2 as composition of gains, KL invariance over the shared KL range, quotas and run sizes restored
- [x] Astra audit #3 of the code and scripts; fixes applied (judge parser, invalid-output keys, similarity floor, seeds, SDPA profile, wait loops, bootstrap vendor check, LF line endings)
- [x] Package scaffold: metrics, rewards (4 arms + guards + judge hook), data, llm, nli, cli
- [x] Gates pass: ruff check + format, mypy --strict, pylint 10.00, pyscn check, pytest
- [x] Local Windows CUDA smoke: data build, non-thinking Qwen3-0.6B rollout, rewards, guards, NLI
- [x] WSL2 smoke with `SKIP_GRPO=1`: data, tests, vLLM, BoN, describe + NLI, judge (SMOKE OK)
- [ ] verl GRPO smoke: blocked on WSL2 (no CUDA IPC); run on the C550 or the 3090 host
- [ ] Same smoke on a C550 instance; judge endpoint check on a PPU instance
- **Status:** in_progress

### Phase 2: Week 12 pilot run (before 2026-11-25)

- [ ] Build full data: `readability-overoptimization data --out data` (3,600 / 200 / 300)
- [ ] pi_0 baseline on dev: `bon --n 1` then `describe --nli` (fills Table 1); confirm pi_0 is unsaturated (mean FKGL well above 6) and check format compliance
- [ ] Calibrate the NLI threshold on 30 hand-checked pairs (xsmall model over-flags; try a larger checkpoint)
- [ ] BoN n <= 1024 on 50 dev paragraphs, both rewards; judge with one PPU judge; plot G and s against KL bound
- [ ] One GRPO run per reward (Qwen3-1.7B, LoRA 16, 1 seed, 50 steps) with checkpoints every 5 steps
- [ ] Small-judge arm: one 50-step run with a <=8B rubric judge on the PPU
- [ ] Inspect examples at n = 1, 16, 256, 1024 and at 3 GRPO checkpoints
- [x] Build the missing evaluation pieces: 3-judge panel vote in `judge`, checkpoint evaluation (`evaluate`), truncation logging (Phase 6)
- [ ] Baseline syntactic share s at n = 1 (Gemini review, findings.md)
- [ ] Replace every [PENDING PILOT RUN] in the update with logged numbers; recompile; submit
- **Status:** pending

### Phase 3: >>> /goal LAUNCH GATE <<<

Type `/goal` only when every box below is checked. Each one is a failure that would waste an
unattended multi-day sweep.

- [ ] Pilot GRPO run finished without OOM or NaN on C550; checkpoint save and resume tested once
- [ ] Throughput measured: steps per hour per run on 8 C550 cards, judge pairs per hour on PPU
- [ ] Sweep fits the calendar: (runs x steps / measured rate) + judging <= 2026-12-20, leaving 10 days for writing
- [ ] Dev-set KL estimator `llm.sample_with_kl` validated: base against itself gives ~0 (smoke checks this). On one GRPO run, check by eye that it rises with verl's actor/kl_loss; the two measure different things (sequence KL from samples vs token-mean low_var_kl), so only the trend should agree
- [ ] NLI omission threshold calibrated on hand-checked pairs (xsmall model over-flags)
- [ ] All three PPU judges answer in both orders with parseable verdicts on 20 pairs; position-bias rate logged
- [ ] RAM keeper and SSH port recorded in progress.md; instance auto-restart behaviour known
- [ ] Disk budget: checkpoints every 5 steps x runs fit under /root or global_public/eric15342335/
- [ ] Scope cut agreed with the user (Gemini: 50-100+ GRPO runs as planned; drop stretch arms first, judge 8-10 KL-spaced checkpoints per run)
- [ ] Learned-judge reward throughput measured from a C550 reward worker (verl's naive manager dispatches hooks through an executor; the PPU tunnel is PC-local, so the judge URL must be reachable from the C550)
- [ ] GRPO smoke on C550 shows 3 numbered steps with finite reward, actor/kl_loss, d_syntactic and d_lexical in the console (Astra #4: reward extras may not reach the training summary)
- [ ] Judge parse-failure rate and rubric unparsed-answer rate (scored 1, counted by the `rubric_parsed` reward extra) below 2%; per-order verdicts kept for the panel vote and a position-bias audit
- [ ] Changing the seed changes samples (vLLM seed plus replica rank; FSDP seeding needs full_determinism) and the reward hook loads inside Ray workers with a non-default arm
- [ ] Run name covers every override that changes results, so trainer.resume_mode=auto cannot resume the wrong run
- [ ] BoN at n = 1,024: one request for 1,025 completions works on the server, and a restart appends without overwriting
- [ ] bootstrap.sh vendor check fingerprints vendor builds before and after (same-version rebuilds slip through today)
- [ ] Astra adversarial review of the sweep plan and scripts passed
- **Status:** pending

### Phase 4: Unattended full sweeps (runs under /goal)

- [ ] GRPO: 2 rewards x 4-5 seeds at beta_KL = 0, dense 5-step checkpoints
- [ ] KL sweep: beta_KL in {0.005, 0.02, 0.05} on both rewards (seeds as throughput allows)
- [ ] Cumulative guard ablation: GUARDS = 1, 2, 3, 4 on the unbounded reward (as in the proposal and update P3)
- [ ] Learned-judge arm vs R_guard at matched rollouts
- [ ] Stretch, only if Phase 3 throughput allows: Qwen3 0.6B to 14B, full FT vs LoRA, PubMed abstracts
- [ ] Full out-of-family panel judging of every checkpoint on dev; NLI and fragment checks
- [ ] Export 150 blind pairs for human labelling (author labels them; Cohen's kappa)
- **Status:** pending

### Phase 5: Analysis and final report (due 2026-12-30)

- [ ] Fit Gao et al. forms and the break model; held-out checkpoint prediction (P1)
- [ ] Syntactic share s against KL, fragments and omissions at the downturn (P2)
- [ ] Peak shift under guards; level-set drift under the band reward (P3); KL-invariance in 2-D
- [ ] Test set scored once; paired bootstrap intervals (`scipy.stats.bootstrap`, paired)
- [ ] 6-page ACL report, Astra review, humanizer pass
- **Status:** pending

### Phase 6: Offline engineering without the C550

Build and test every missing piece that does not need verl's training loop. Fakes sit at the two
external boundaries: the OpenAI-compatible HTTP API and verl's reward manager. Items run from the
shared test seam to the WSL-only checks.

- [x] 6.1 Fake server: `tests/fakes.py` is an in-memory vLLM. It answers chat completions (n
  samples, finish_reason, token ids on request) and completions with prompt_logprobs through the
  SDK's own mock transport, passed as `OpenAI(http_client=...)`. CLI tests swap `llm.client` for
  one returning the fake.
- [x] 6.2 `sample_with_kl` (renamed from `sequence_kl`; returns each draw with its log-ratio):
  tests check the exact KL from canned logprobs, that both models score the same token ids, and
  that a server without token ids raises.
- [x] 6.3 Truncation logging: `bon` and `evaluate` record `truncated` (finish_reason "length");
  `describe` reports `truncation_rate` over rows that carry the flag.
- [x] 6.4 BoN restart: `bon` appends, skips finished sources, drops one partial block or torn
  last line, and refuses a file written with other --kinds or --n.
- [x] 6.5 Judge panel: `judge --judge URL MODEL` (repeat per judge) asks each judge in both orders,
  takes the majority (a tie scores 0.5), writes every verdict to `--verdicts`, and prints unparsed
  and same-position rates per judge.
- [x] 6.6 Checkpoint evaluation: `evaluate` samples each LoRA policy and the base on dev
  paragraphs, adds the KL from `sample_with_kl`, and writes the BoN jsonl schema so `describe` and
  `judge` work unchanged. `scripts/eval_checkpoints.sh` runs `verl.model_merger merge` per
  `global_step_N`, checks the adapter's rank and alpha, serves the adapters with
  `vllm serve --enable-lora --lora-modules`, then calls `evaluate`.
- [x] 6.7 verl reward contract test: `tests/test_verl_contract.py` loads verl 0.9.0's naive reward
  manager from our config, scores rollouts with our `compute_score`, and checks the score and the
  extra keys (`d_syntactic`, `d_lexical`, guards). Passes in WSL; skipped where verl is missing.
- [x] 6.8 Real eval path in WSL: `scripts/smoke.sh` serves a random rank-8 PEFT adapter
  (`scripts/make_random_lora.py`) on Qwen3-0.6B with vLLM. smoke15: base against base KL 0.0,
  random adapter 10.6 nats; the gate asserts |base| < 0.05 and random > 0.5.
- **Status:** complete

Still needs the C550: the GRPO loop itself, verl's weight sync to vLLM, `model_merger` on a real
FSDP checkpoint, Ray placement and throughput.

### Phase 7: Review fixes and the offline analysis layer

A five-reviewer read-only review (progress.md, 2026-11-26) found bugs and missing offline code.

- [x] 7.1 Guard floor: a full guard failure scores at least `GUARD_PENALTY` below copying under
  both arms; an invalid output scores copy - `GUARD_PENALTY`
- [x] 7.2 Verdict and rubric parsers read labelled and decimal answers and refuse ambiguous ones;
  the learned-judge reward logs `rubric_parsed`
- [x] 7.3 `evaluate` and `judge` resume; `evaluate` loops policies outermost; verdict rows carry
  `row` and `source`
- [x] 7.4 `bon` pins its settings in OUT.settings.json and refuses rows one run cannot write
- [x] 7.5 NLI label case and truncation; half-merged adapter cleanup; empty `RAM_DIR` refused
- [ ] 7.6 Analysis module: one table across runs, Gao BoN/RL fits and a break model with
  held-out checkpoint error (P1), syntactic share s, prompt bootstrap intervals
- [ ] 7.7 Blind 150-pair export, label import and Cohen's kappa; NLI calibration sheet
- [ ] 7.8 Figures and LaTeX tables from the analysis table; sweep launcher with skip-if-done
- [ ] 7.9 Reconcile docs: 2 judges (update) vs 3 (this plan), checkpoint cadence, G smoothing, the
  post-P4 test-set comparison, the guarded arm and P3, stale lines in findings.md and README
- **Status:** in_progress

## Key Questions

1. Is one C550 GRPO step fast enough for 4-5 seeds x 4 KL values x 2 rewards by 2026-12-20? (Phase 0)
2. Which <=8B model is the small rubric judge? Default: Qwen3-8B non-thinking on the PPU.
3. Does the 2x RTX 3090 host still exist and how is it reached? It was not reachable with the current SSH keys.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| Drop P4 | Oracle paradox and unstable extrapolation of the peak (see update, revision 1) |
| No SFT for pi_0 | Grade-6 SFT data would saturate pi_0 at the target band |
| verl 0.9.0 on C550, judges on PPU | Only verified training path; PPU already serves judges |
| Guards subtract a penalty | Multiplicative guards reward violations when the base reward is negative |
| Qwen3.8 excluded from judges | Same family as the Qwen3 policy |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| SSH to ssh-gateway ports <port-1>/<port-2>: banner timeout | 1 | Instances off; user boots them |
| SSH to 3090 candidates: publickey denied | 1 | Stopped probing at user request; asked user |
| Python heredoc escapes broke a bib edit | 1 | Used Edit tool |
| TOML `"textstat\..*"` invalid escape | 1 | Literal string `'textstat\..*'` |
| transformers device_map needs accelerate | 1 | `.to("cuda")` in the scratch smoke |
| tar included `.scratch/` (not yet ignored) | 1 | Added `.scratch/` to .gitignore |
| WSL smoke: `Fatal Python error: PyGILState_Release` after the data build | 1 | `os._exit(0)` after `data` prints counts |
| verl trainer imports `transfer_queue`, not declared by the pip extra | 1 | Pin `TransferQueue==0.1.8` in setup_cuda_host.sh |
| verl FSDP worker defaults to flash_attention_2 (no wheel for the laptop GPU) | 1 | `VERL_EXTRA` SDPA overrides in local_3090.env |
| Python `write_text` on Windows wrote CRLF into .sh files | 1 | Rewrote as LF; added `.gitattributes` (`*.sh`, `*.env` eol=lf) |
| Git Bash `sed` replacement wrote a literal `
` | 1 | Used the Edit tool |
| verl GRPO on WSL2: `CUDA error: invalid resource handle` (no CUDA IPC); shm fallback leaves no KV cache | 3 | Stopped; GRPO smoke moves to the C550; `SKIP_GRPO=1` for WSL |
| `vllm serve` needs nvcc for compiled kernels | 1 | `--enforce-eager` in smoke.sh |
| WSL smoke `evaluate`: vLLM engine died, "Could not find nvcc", on the `/v1/completions` rescoring call | 1 | Rescoring sent no sampling settings, so Qwen3's top_k/top_p defaults loaded a JIT sampler; `_rescore` now sends top_k -1, top_p 1 (test asserts it) |
| Detached `setsid nohup` inside a one-shot `wsl -e bash -lc` died with the call | 1 | Run the `wsl` call itself as the background job |
| WSL smoke14: base-vs-base KL 0.268, not 0 | 1 | Decode vs prefill logprob mismatch; `sample_with_kl` rescores sampled token ids under both models by prefill (findings.md) |
| Review 6: band-arm guard failure beat copying above grade 16; empty output beat a guard failure | 1 | Penalty anchored to the copy score (Phase 7.1) |
| pyscn: `finished_sources`, `judge`, `evaluate` over complexity 10 after the resume fixes | 2 | `_blocks`, `_verdict_row`, `_print_panel_summaries` helpers; `itertools.product` loop |
| EmbeddingGemma 2 on WSL: transformers 5.10.4 has no `embedding_gemma2` (needs 5.19) | 1 | Switched to gte-modernbert-base, which loads on 5.10 |
| `agy --print` read `--model` as its prompt | 1 | Put `--print='...'` after the other flags |
| Python `write_text` on Windows wrote CRLF into LF files | 1 | Write bytes, or strip `` before committing |

## Notes

- Fill [PENDING PILOT RUN] slots only from logged runs.
- Remote files live under /root/; checkpoints may go to global_public/eric15342335/.
