# Progress Log

Newest session first. Older entries are condensed; git history has the full text.

## 5-Question Reboot Check

| Question | Answer |
|----------|--------|
| Where am I? | Phase 2 (pilot). GRPO runs on the C550; the cluster work is not committed yet |
| Where am I going? | Pilot runs, then the Phase 3 /goal gate, then unattended sweeps by 2026-12-20 |
| What's the goal? | 6-page ACL final report by 2026-12-30 |
| What have I learned? | findings.md; cluster gotchas in AGENTS.md |
| What have I done? | Below |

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
