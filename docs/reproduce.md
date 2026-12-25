# Reproduce

The `results/summary/` directory holds the per-checkpoint summary tables (dev, test, and best-of-n), curve fits, judge agreement, and probe results, and one command rebuilds the report's figures from it. A few reported values appear only in the report and are absent from `results/summary/`: the two noise bands, the example rewrites and their per-paragraph numbers (quoted in the report's appendix and the README example card), and two small judge-check values. Full reruns split between a PC and a GPU node.

| Task | Where it runs | Requires |
| :--- | :--- | :--- |
| Tests, lint, figures, PDF, docs | PC | `uv`, released summary tables, TeX for PDF |
| Dataset splits, text statistics | PC | Internet for `data`, local rewrites file for `describe` |
| Pairwise judging | PC | OpenAI-compatible judge endpoint in `.env` |
| Training, best-of-n, scoring, small-model probe | GPU node | Container and GPU node; see [cluster.md](cluster.md) |
| Summary aggregation and guardrail audit | Local only with raw files | Raw rewrites and judge verdicts from the [v1.1 release](https://github.com/eric15342335/readability-overoptimization/releases/tag/v1.1) |

## 1. Clone and install

Python `>=3.12,<3.13` and `uv` are required. The ACL style files the report needs are tracked in `report/`; the `proposal/acl-style-files` submodule is an upstream copy that no build needs.

```bash
git clone https://github.com/eric15342335/readability-overoptimization.git
```

```bash
cd readability-overoptimization
```

!!! warning "PyTorch is installed even without a GPU"
    Running `uv sync` installs both `dev` and `local-gpu`, which pulls PyTorch because `rewards.py` imports `torch` and `sentence_transformers` at module level and the tests import `rewards`. On Linux, PyTorch comes from the CPU wheel index; on Windows, from the CUDA 12.8 index.

Install the default environment for tests, figures, and CLI commands.

```bash
uv sync
```

Without PyTorch, `uv run --only-group dev` runs ruff, `pyscn`, `shellcheck`, `shfmt` and `report/figures/make_figures.py` in an environment with only the `dev` group. A plain `uv run` after `uv sync --only-group dev` syncs the default groups again, and so installs PyTorch, unless `UV_NO_SYNC=1` is set. `mypy`, `pylint` and the tests need the full `uv sync`, so `poe check` and `poe test` do too.

```bash
uv run --only-group dev ruff check src scripts tests report
```

Pre-download the NLTK `cmudict` corpus needed by `textstat` so offline runs do not stall on first use.

```bash
uv run python -m nltk.downloader -d "$HOME/nltk_data" cmudict
```

## 2. Run tests and static checks

Run the pytest suite; the `verl` contract test skips automatically when `verl` is not installed.

```bash
uv run poe test
```

Run linting, formatting checks, `mypy`, `pylint`, and `pyscn` together through `poe`.

```bash
uv run poe check
```

Tracked shell scripts outside the toolkit are checked in CI with `shellcheck` and `shfmt -i 4 -ci -sr -d`.

## 3. Rebuild figures, report PDF, and docs

Regenerate the report figures directly from the released tables.

```bash
uv run python report/figures/make_figures.py
```

Compile the report PDF with a local TeX distribution.

```bash
uv run poe report
```

Run the report layout checks.

```bash
uv run --only-group dev python report/check_report.py
```

Rebuild the README images in `docs/assets/`: PNG copies of the figures, the report's first page, the example card, the hero and the social preview. Run it after the two steps above, because it reads `report/figures/fig*.pdf` and `report/main.pdf`. It needs Bun, Google Chrome, and a TeX install with `latexmk` (plus the `sourcesanspro`, `inconsolata` and `tcolorbox` packages).

```bash
uv run poe images
```

Preview the documentation site locally.

```bash
uv run poe docs
```

Build the static documentation site into `site/`.

```bash
uv run --isolated --only-group docs zensical build --clean
```

## 4. Run PC CLI workflows and judging

Run a smoke test of Wikipedia split generation using 1 percent of the dump; this requires internet access.

```bash
uv run readability-overoptimization data --limit 0.01
```

Compute text statistics on a local JSONL file containing `source` and `rewrite` fields, replacing `<INPUT_JSONL>` with the path to your file.

```bash
uv run readability-overoptimization describe <INPUT_JSONL>
```

To judge rewrites from a PC against a judge endpoint, copy `.env.example` to `.env` and set `JUDGE_API_KEY`, `JUDGE_BASE_URL` and `JUDGE_MODELS`. `JUDGE_MAX_CONCURRENCY` caps parallel calls, and `judgectl` changes the cap of a run in progress.

Run pairwise judging in both presentation orders, replacing `<REWRITES_JSONL>` with the path to your rewrites file; verdicts are written beside it with a `.verdicts.jsonl` suffix. `judge.sh` is a bash script, so on Windows run it from Git Bash.

```bash
scripts/judge.sh <REWRITES_JSONL>
```

## 5. GPU-node runs and raw data

GRPO training via `scripts/train_grpo.sh`, best-of-n sampling via `bon`, policy evaluation via `evaluate`, checkpoint scoring, and small-model grade probes require GPU hardware and OpenAI-compatible serving; follow [the GPU-node runbook](cluster.md).

The raw rewrites, judge verdicts, and training logs are in `raw-data.zip` on the [v1.1 release](https://github.com/eric15342335/readability-overoptimization/releases/tag/v1.1), not in the repository. Model checkpoints are not released. Commands that consume raw outputs, namely `analyze`, `fit`, `scripts/release_summary.py`, and `scripts/guard_audit.py`, only run with those files in place. Inspect every table behind the reported numbers via `results/summary/README.md`.
