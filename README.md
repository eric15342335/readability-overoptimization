# When Does Optimizing a Readability Formula Stop Helping Readers?

Individual project, CS40008.01 NLP and LLMs, Fall 2026.

Current plan and status: [task_plan.md](.planning/2026-11-22-fkgl-overoptimization/task_plan.md). Evidence and decisions: [findings.md](.planning/2026-11-22-fkgl-overoptimization/findings.md). Session log: [progress.md](.planning/2026-11-22-fkgl-overoptimization/progress.md).

## Layout

| Path | Contents |
| --- | --- |
| `proposal/` | Proposal (`proposal.tex`), Week 12 update (`progress-update.tex`), `references.bib`, built PDFs, ACL style files |
| `proposal/papers/` | Full text of every reference, indexed in its `README.md`; restore with `scripts/fetch_papers.py` |
| `src/readability_overoptimization/` | `metrics.py` FKGL terms, fragments, copying; `rewards.py` reward arms and verl hooks; `data.py` Wikipedia splits; `llm.py` sampling and judging; `nli.py` omission checks; `cli.py` |
| `scripts/train_grpo.sh` | One verl 0.9 GRPO run; the arm is chosen by environment variables |
| `scripts/smoke.sh` | End-to-end Linux GPU smoke test: data, 3 GRPO steps, best-of-n, judging |
| `scripts/setup_cuda_host.sh` | verl and vLLM environment for a CUDA host (3090 box or WSL2) |
| `scripts/cluster/` | Push to an instance, install into a vendor image, stage a checkpoint in RAM |
| `configs/cluster/` | Profiles: `metax_c550.env` (training), `alibaba_zw810e.env` (judges), `local_3090.env` (development) |
| `tests/` | Unit tests for metrics, rewards, the data split and judge arithmetic |

## Build the PDFs

In `proposal/`: `latexmk -pdf progress-update` (or `proposal`).

## Develop on Windows or Linux

```
uv sync                       # light dependencies and the quality tools
uv sync --group local-gpu     # adds CUDA torch, transformers, sentence-transformers
uv run pytest
uv run ruff check src scripts tests && uv run ruff format --check src scripts tests
uv run mypy && uv run pylint src scripts tests && uv run pyscn check src scripts tests
```

## Run on a cluster instance

1. On the PC, in Git Bash: `PORT=<ssh-port> scripts/cluster/push.sh`.
2. On the server: `cd /root/readability && tar -xzf readability.tar.gz`.
3. Install into the image without replacing its torch, vLLM or verl: `bash scripts/cluster/bootstrap.sh configs/cluster/metax_c550.env`.
4. Smoke test: `bash scripts/smoke.sh configs/cluster/metax_c550.env`.
5. Training run, for example: `KIND=band GUARDS=2 SEED=3 bash scripts/train_grpo.sh configs/cluster/metax_c550.env`.

The RAM stager and transfer tool come from the cluster toolkit (`zju-connect-windows-amd64/lib/`) and are called in place, not copied into this repository.
