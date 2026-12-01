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
| `scripts/smoke.sh` | End-to-end Linux GPU smoke test: data, 3 GRPO steps, best-of-n, judging, LoRA checkpoint evaluation; `SKIP_GRPO=1` skips training (WSL2) |
| `scripts/eval_checkpoints.sh` | KL to pi_0 and judge-ready rewrites for every saved checkpoint of one GRPO run |
| `scripts/lib.sh` | Shared shell helpers (wait for a vLLM server) |
| `scripts/make_random_lora.py` | Untrained random LoRA adapter, used by the smoke test |
| `scripts/setup_cuda_host.sh` | verl and vLLM environment for a CUDA host (3090 box or WSL2) |
| `scripts/cluster/` | Push to an instance, install into a vendor image, stage a checkpoint in RAM |
| `configs/cluster/` | Profiles: `metax_c550.env` (training), `alibaba_zw810e.env` (judges), `local_3090.env` (development) |
| `tests/` | Unit tests; `fakes.py` is an in-memory OpenAI-compatible server, so sampling, KL, best-of-n, evaluation and judging run without a GPU; `test_verl_contract.py` runs only where verl is installed |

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

1. On the PC, in Git Bash: `PORT=<ssh-port> scripts/cluster/push.sh` (if using Git's ssh-agent, pass `SSH=/usr/bin/ssh`).
2. On the server: `cd /root/readability && tar -xzf readability.tar.gz`.
3. Install into the image without replacing its torch, vLLM or verl: `bash scripts/cluster/bootstrap.sh configs/cluster/metax_c550.env`.
   - On the MetaX C550 image, if `apt` proposes minor `systemd`/`libx11` dependency upgrades, re-run with `ALLOW_DEPENDENCY_UPGRADES=1` after checking the list.
   - If `github.com` or `huggingface.co` is unreachable from the node: push `en_core_web_sm-3.8.0-py3-none-any.whl` and prebuilt `data/` via `xfer.sh`, install `spacy>=3.8 textstat>=0.7.10 sentence-transformers>=5.0` under `/tmp/vendor-constraints.txt` + `pip install --no-deps -e .` (avoids the image's pre-existing `datasets 5.0.1`/`fsspec 2026.9.0` conflict), and upgrade `torchao>=0.16.0` with `--no-deps` (fixes `peft 0.21.0` vs `torchao 0.9.0`).
   - Pre-cached models (`Qwen/Qwen3-0.6B`, `Alibaba-NLP/gte-modernbert-base`, `MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary`) are also saved under `MODEL_STORE` on the tenant network drive; copy or symlink them into `/root/models/` and `/root/.cache/huggingface/hub/` and run with `HF_HUB_OFFLINE=1`.
4. Smoke test: `MODEL=/root/models/Qwen/Qwen3-0.6B HF_HUB_OFFLINE=1 bash scripts/smoke.sh configs/cluster/metax_c550.env`.
5. Training run, for example: `MODEL=/root/models/Qwen/Qwen3-1.7B HF_HUB_OFFLINE=1 KIND=band GUARDS=2 SEED=3 bash scripts/train_grpo.sh configs/cluster/metax_c550.env`.
6. Evaluate its checkpoints: `bash scripts/eval_checkpoints.sh configs/cluster/metax_c550.env $WORK/checkpoints/RUN_NAME`, then `readability-overoptimization judge --judge URL MODEL --verdicts verdicts.jsonl RUN_DIR/eval/eval.jsonl` (repeat `--judge` once per panel judge).

The RAM stager and transfer tool come from the cluster toolkit (`zju-connect-windows-amd64/lib/`) and are called in place, not copied into this repository.
