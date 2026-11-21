# When Does Optimizing a Readability Formula Stop Helping Readers?

Individual project, CS40008.01 NLP and LLMs, Fall 2026.

## Layout

- `proposal/` — one-page proposal (`proposal.tex`, `references.bib`, built `proposal.pdf`) and the ACL style files.
  Build inside that folder: `pdflatex proposal && bibtex proposal && pdflatex proposal && pdflatex proposal`.
- `proposal/papers/` — full text of every reference, indexed in its `README.md`.
- `scripts/fetch_papers.py` — re-downloads anything missing from `proposal/papers/`.
- `src/readability_overoptimization/` — project code (uv package, Python 3.12).

## Setup

```
uv sync
uv run python scripts/fetch_papers.py
```
