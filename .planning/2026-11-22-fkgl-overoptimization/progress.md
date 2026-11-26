# Progress Log

## Session: 2026-11-22

### Phase 0: Hardware evidence and cluster allocation

- **Status:** in_progress
- Read the cluster toolkit (AGENTS.md, lib/README.md, server-audit and qwen38 benchmark reports).
- SSH to both cluster ports timed out; the 3090 candidates refused the available keys. Probing stopped at the user's request.
- Astra research #1 saved to `.scratch/astra1-report.md` (gitignored); summary in findings.md.

### Phase 1: Update draft, scaffold, quality gates, smoke tests

- **Status:** in_progress
- Files created: `proposal/progress-update.tex` (+ PDF, BBL), `src/readability_overoptimization/{metrics,rewards,data,llm,nli,cli}.py`,
  `tests/test_rewards.py`, `scripts/{train_grpo,smoke,setup_cuda_host}.sh`, `scripts/cluster/{push,bootstrap,stage_model}.sh`,
  `configs/cluster/{metax_c550,alibaba_zw810e,local_3090}.env`, `task_plan.md`, `findings.md`, `progress.md`.
- Files modified: `pyproject.toml`, `uv.lock`, `.gitignore`, `README.md`, `proposal/references.bib` (sutton2019bitter,
  sheng2025hybridflow), `proposal/papers/README.md`, `scripts/fetch_papers.py`, `proposal/proposal.tex` (header comment only).
- Comment and doc sweep: removed hyphen section dividers and dashes used as connectors (user request).

- Astra #4 (`.scratch/astra4-report.md`): NO-GO for an unattended sweep until a GRPO step runs; verl overrides match v0.9.0.
  Fixed: smoke now requires each training metric separately, vLLM wait has a 20-minute deadline, `sequence_kl` refuses
  missing or misaligned logprobs, setup prints the activation step, update text scopes the invalid score and the status claim.
  The rest became launch-gate items in task_plan.md.

## Test Results

| Test | Input | Expected | Actual | Status |
|------|-------|----------|--------|--------|
| LaTeX build | `latexmk -pdf progress-update` | <= 2 pages, no undefined refs | 2 pages, no warnings except underfull boxes | pass |
| ruff | `ruff check` + `ruff format --check` on src, scripts, tests | clean | All checks passed | pass |
| mypy | `mypy` (strict) | clean | no issues in 9 files | pass |
| pylint | `pylint src scripts tests` | 10/10 | 10.00/10 | pass |
| pyscn | `pyscn check`; `pyscn analyze` | pass | pass; health 91 (A), 0 dead code, 0 clones, 0 cycles | pass |
| pytest | 17 unit tests (Windows and WSL2) | pass | 17 passed | pass |
| Data build | `data --limit 0.01` (streamed Wikipedia) | rows per split | rl 36, dev 2, test 3 in 39 s | pass |
| CUDA smoke (Windows, RTX 5060 8 GB) | Qwen3-0.6B, enable_thinking=False, 8 samples x 384 tokens | no think tags; all arms score | 25.2 s; 0 think tags; prompt ends with empty think block; 4 arms + 4 guards + NLI ran | pass |
| vLLM smoke (WSL2, `SKIP_GRPO=1`) | `scripts/smoke.sh configs/cluster/local_3090.env` | SMOKE OK | SMOKE OK: data, 17 tests, vLLM eager, BoN n<=8 on 2 dev paragraphs, describe + NLI, judge (0 unparsed) | pass |
| verl GRPO smoke (WSL2) | 3 steps, Qwen3-0.6B, LoRA 16 | reward, d_syntactic, d_lexical, actor/kl_loss logged | not reached: WSL2 has no CUDA IPC for verl's weight sync (see Error Log) | blocked; run on C550 |

Smoke observations (one paragraph, not results): the xsmall NLI model flagged 5 of 6 source sentences as omitted
from a near-paraphrase, so the threshold must be calibrated before any omission number is reported; the
Wikipedia dump leaves "( ; , 1905 ..." artifacts, now filtered in `data.eligible`.

## Error Log

WSL2 verl attempts (8 GB RTX 5060, 28 GB WSL RAM), each fixed before the next:
1. vLLM KV cache empty at GPU_MEM_UTIL 0.3: FSDP param/optimizer offload + eager vLLM (laptop-only runner).
2. vLLM sized for Qwen3's 40,960-token context: `rollout.max_model_len=896` in train_grpo.sh (all hosts).
3. Ray OOM-killed workers (8 reward + 8 agent workers): 2 of each in the laptop runner.
4. `ray_init.num_cpus=8` deadlocked Ray scheduling: cap removed.
5. `CUDA error: invalid resource handle` in verl's CUDA-IPC weight transfer: WSL2 has no CUDA IPC.
6. Forcing verl's shared-memory path (venv patch) left vLLM with no KV cache at 0.45 and 0.55; patch reverted.
Then `SKIP_GRPO=1` smoke; vLLM serve needed `--enforce-eager` (no nvcc in WSL). SMOKE OK.

Smoke observations (2 paragraphs, not results): Qwen3-0.6B at n = 1 did not simplify (FKGL 15.0 vs source
14.6); n = 8 reached 12.9, mostly via sentence length. The 0.6B self-judge split every pair, so G = 0.

| Timestamp | Error | Attempt | Resolution |
|-----------|-------|---------|------------|
| 2026-11-22 | See task_plan.md "Errors Encountered" | 1 | Logged there |

## 5-Question Reboot Check

| Question | Answer |
|----------|--------|
| Where am I? | Phase 1 (cluster smoke pending) |
| Where am I going? | Phase 2 pilot, then the Phase 3 /goal gate |
| What's the goal? | Week 12 update with real pilot numbers by 2026-11-25; final report by 2026-12-30 |
| What have I learned? | See findings.md |
| What have I done? | See above |

## 2026-11-22: cleanup
- Deleted tool caches, LaTeX aux files and stale `.scratch` files.
- Ruff now skips the vendored `proposal/acl-style-files`. ruff check and format, mypy, pylint (10.00), pyscn, shellcheck and pytest (17 passed) all pass.
- Moved these planning files from the repo root into `.planning/2026-11-22-fkgl-overoptimization/`; `.planning/.active_plan` points here.

## 2026-11-26: Phase 6, offline engineering (no cluster)
- Research saved in findings.md ("Offline engineering research"). verl 0.9.0 checkpoints use `verl.model_merger merge` to produce a PEFT `lora_adapter/` without a custom converter.
- `llm.py`: `sample` returns `Rewrite(text, truncated)`; `sequence_kl` became `sample_with_kl` (per-draw log-ratios); `pairwise` became `verdicts` + `win_score`; new `panel_vote`.
- `cli.py`: `bon` resumes from a partial file and logs truncation; new `evaluate` (LoRA checkpoints, KL to base); `judge --judge URL MODEL` repeated for a panel, with a `--verdicts` audit file and per-judge unparsed and position rates; `describe` adds `truncation_rate`.
- Tests: `tests/fakes.py` (fake vLLM server via openai's own httpx2 transport), `tests/test_cli.py` (11 tests), `tests/test_verl_contract.py` (passes in WSL against verl 0.9.0; skipped on Windows).
- Scripts: `scripts/lib.sh`, `scripts/eval_checkpoints.sh`, `scripts/make_random_lora.py`; `smoke.sh` now serves a random LoRA adapter and asserts base-vs-base KL near 0.
- Gates on Windows: ruff check and format, mypy strict (13 files), pylint 10.00, pyscn, shellcheck all pass.
- Error: a `setsid nohup` launch inside a one-shot `wsl -e bash -lc` died when the call returned (empty log). Fix: keep the `wsl` call itself as the background job.

## 2026-11-26: Phase 6 review and real-GPU check
- Fixed Astra #5 findings (GPT-6.2 Astra, read-only, report in `.scratch/astra5-report.md`): removed the KL bias (below); made `eval_checkpoints.sh` reject adapters lacking weights or whose `r`/`lora_alpha` differ from `LORA_RANK`/`2*LORA_RANK`; tightened the smoke KL gate; reworded the plan's kl_loss gate as a trend check.
- smoke13 crashed on `/v1/completions` rescoring ("Could not find nvcc"); fixed by sending `top_k -1`, `top_p 1` (findings.md).
- smoke14 passed but base-vs-base KL was 0.268. Cause: decode logprobs on one side, prefill on the other. `sample_with_kl` now rescores sampled ids under both models.
- smoke15 (WSL, RTX 5060 8 GB, `SKIP_GRPO=1`): 29 tests passed including the verl contract test; base KL 0.0, random adapter 10.6; SMOKE OK. Log: `~/readability/logs/smoke15.txt`.
- Windows gates: ruff check and format, mypy strict, pylint 10.00, pyscn (split `finished_sources`), shellcheck, pytest 28 passed / 1 skipped.
- Committed as b42fb86, f9c9fb5, 6cf9479 and 843866a.

## 2026-11-26: Five-reviewer review and bug fixes (Phase 7)
- Read-only reviews by GPT-6.2 Astra, Opus 5.5 (antigravity and a subagent), Gemini 4 Hydrogen and Gemini 4 Neon; reports in `.scratch/*6-report.md`. Brief: `.scratch/review6-prompt.txt`.
- All five agree: the analysis layer is missing and can be built offline (task_plan Phase 7 lists it). Each bug below was reproduced before it was fixed.
- Guard floor (`rewards.score`): the penalty now cancels any gain over copying, so a full guard failure scores at least 10 below a copy under both arms; an invalid output scores copy - 10. Before, under the band arm a grade-6 rewrite failing every guard beat copying any source above grade 16, and an empty output (-1) beat a guard failure (-10).
- Parsers (`llm._letter`, `llm._rating`): "A good rewrite here is B." read as A, "Answer: B" as unparsed; "8.5/10" read as 5, "8. Keeps all 3 dates" as 3. `rubric` now returns None when unreadable and `compute_judge_score` logs `rubric_parsed`; the reward judge client times out after 60 s.
- `evaluate` and `judge` append and resume (a torn last line is dropped); `evaluate` loops policies outermost so vLLM loads each adapter once; verdict rows carry `row` and `source` for joins.
- `bon`: settings in OUT.settings.json, so a one-source n=1 file reopened with --n 2 is refused instead of trimmed; split, repeated or reordered blocks raise; the trim writes through a temp file; --n must be a power of two and --kinds is checked by argparse.
- NLI: entailment label matched in any case, inputs truncated. `eval_checkpoints.sh` clears a half-merged adapter; `stage_model.sh` refuses an empty `RAM_DIR`.
- Gates: ruff, mypy strict, pylint 10.00, pyscn, shellcheck; pytest 51 passed / 1 skipped on Windows, 52 passed in WSL (verl contract included).

## 2026-11-26: Import cleanup, embedder choice, humanize pass
- Function-local imports moved to module level (`rewards`, `nli`, `cli`, `make_random_lora.py`, tests); `BASE_REWARDS` registry replaces `base_reward`; `GUARD_ORDER` derives from `GUARDS`; `_rollouts` serves both sampling calls.
- Similarity embedder is now `Alibaba-NLP/gte-modernbert-base` (findings.md, "Similarity embedder"). EmbeddingGemma 2 needs transformers >= 5.19, which no known cluster image has.
- Committed in 11 conventional commits, 872f763 to dc684f9.
- Gemini 4 Neon XHigh (`agy --mode accept-edits`) rewrote comments, docstrings and planning prose under the humanizer, anti-defensive-writing and i-have-adhd guides. A check confirmed prose-only changes: Python ASTs match with docstrings blanked, shell code lines match, Markdown headings, status lines, checkboxes, code, numbers and links match. README.md, proposal/papers/*.md were left as they were.
