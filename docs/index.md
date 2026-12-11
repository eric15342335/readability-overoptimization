# Readability over-optimization

When does optimizing a readability formula (FKGL) stop helping readers? Individual project for CS40008.01 NLP and LLMs, Fall 2026.

!!! note "Draft notes"
    This page is a point-form placeholder. The prose will be rewritten later.

## What the project is

This project trains a language model with GRPO to rewrite Wikipedia paragraphs at a lower reading grade, using the Flesch-Kincaid Grade Level (FKGL) as the reward. It compares two reward types: the FKGL-reduction reward (`unbounded`) and the grade-6 target reward (`band`), with and without guardrails (`GUARDS`). The study measures when the formula keeps improving while an independent LLM judge stops preferring the rewrites over those of the starting model (pi_0). Training runs on a rented MetaX C550 cluster. Judging runs from the PC against a self-hosted judge endpoint.

## Read the results

- Final report (ACL format, PDF): [`report/main.pdf`](https://github.com/eric15342335/readability-overoptimization/blob/main/report/main.pdf)
- Project words and the plain names used in documents: [Glossary](glossary.md)

## Quick start

Install the light dependencies and quality tools, then run the tests:

```bash
uv sync
uv run pytest
```

Run the same quality checks that CI runs:

```bash
uv run ruff check src scripts tests report
uv run ruff format --check src scripts tests report
uv run mypy
uv run pylint src scripts tests report
uv run pyscn check src scripts tests report
```

Install optional CUDA workstation extras (torch, transformers, sentence-transformers):

```bash
uv sync --group local-gpu
```

Build the report PDF (needs a TeX distribution with `latexmk`):

```bash
cd report
latexmk -pdf main
```

Preview this documentation site locally:

```bash
uv run --group docs zensical serve
```

## Repository layout

| Path | Contents |
| --- | --- |
| `src/readability_overoptimization/` | Metrics, reward types, data splits, sampling and judging, CLI |
| `scripts/` | GRPO training, smoke test, checkpoint scoring, judging from the PC |
| `scripts/cluster/` | Bring-up, provisioning, and sweep queues for the cluster instance |
| `configs/cluster/` | Environment profiles for the training and judge nodes |
| `report/` | Final report sources, figures, and regression checks |
| `tests/` | Unit tests and GPU-free fakes for the OpenAI-compatible server |

## More

- [Cluster and shell scripts](cluster.md): how to run every script, with reasons and caveats
- [README](https://github.com/eric15342335/readability-overoptimization/blob/main/README.md): layout and cluster run steps
- [AGENTS.md](https://github.com/eric15342335/readability-overoptimization/blob/main/AGENTS.md): rules for working on the cluster instance and vLLM rollout
