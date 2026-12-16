# When Does Optimizing a Readability Formula Stop Helping Readers?

Individual project for CS40008.01 NLP and LLMs, Fall 2026.

Current plan and status: [task_plan.md](.planning/2026-11-22-fkgl-overoptimization/task_plan.md). Evidence and decisions: [findings.md](.planning/2026-11-22-fkgl-overoptimization/findings.md). Session log: [progress.md](.planning/2026-11-22-fkgl-overoptimization/progress.md).

## Layout

| Path | Contents |
| --- | --- |
| `proposal/` | Proposal (`proposal.tex`), Week 12 update (`progress-update.tex`), `references.bib`, built PDFs, and ACL style files |
| `proposal/papers/` | Full text of every reference, indexed in its `README.md`. Restore with `scripts/fetch_papers.py`. |
| `src/readability_overoptimization/` | `metrics.py` (FKGL terms, fragments, copying), `rewards.py` (reward types and verl hooks), `data.py` (Wikipedia splits), `llm.py` (sampling and judging), `nli.py` (omission checks), and `cli.py` |
| `scripts/train_grpo.sh` | One verl 0.9 GRPO run. Environment variables choose the training run. |
| `scripts/smoke.sh` | End-to-end Linux GPU smoke test: data, 3 GRPO steps, best-of-n, judging, and LoRA checkpoint evaluation. `SKIP_GRPO=1` skips training (WSL2). |
| `scripts/eval_checkpoints.sh` | KL to the starting model (pi_0) and judge-ready rewrites for every saved checkpoint of one GRPO run |
| `scripts/lib.sh` | Shared shell helpers (wait for a vLLM server) |
| `scripts/make_random_lora.py` | Untrained random LoRA adapter used by the smoke test |
| `scripts/setup_cuda_host.sh` | verl and vLLM environment for a CUDA host (3090 box or WSL2) |
| `scripts/cluster/` | `up.sh` brings an instance up from the PC and runs `provision.sh` there. `ssh.ps1` runs a command on the instance. `push.sh` copies the code. `run_arm.sh` starts one training run. `sweep_queue.py` and `eval_queue.sh` run the training sweep and checkpoint scoring. `stage_model.sh` stages a model in RAM. |
| `docs/` | `cluster.md`: how to run every shell script, with reasons and caveats. `glossary.md`: project words. |
| `configs/cluster/` | Profiles: `metax_c550.env` (training), `alibaba_zw810e.env` (judges), `local_3090.env` (development) |
| `tests/` | Unit tests. `fakes.py` is an in-memory OpenAI-compatible server, so sampling, KL, best-of-n, evaluation, and judging run without a GPU. `test_verl_contract.py` runs only where verl is installed. |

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

1. In Git Bash on the PC, run `PORT=<ssh-port> scripts/cluster/up.sh`. It copies this repository to the instance, seeds the tenant drive the first time, and runs `scripts/cluster/provision.sh` there. That script installs into the image without replacing its torch, vLLM, or verl. It links models on the tenant drive (`MODEL_STORE`) into `/root/models/` and the Hugging Face cache. It then stages the policies in RAM. Every step is safe to run again. The first run needs the large files git does not track (the datasets, the cmudict archive, and the spaCy wheel) in `.scratch/`. It also needs the SSH key loaded in Git's ssh-agent and the SSH gateway as `CLUSTER_SSH_HOST` in `.env` (see `.env.example`). `docs/cluster.md` explains those files and every script's options. To update only the code later, rerun `up.sh`. Or run `PORT=<ssh-port> TOOLKIT=<toolkit folder> scripts/cluster/push.sh`, then run `cd /root/readability && tar -xzf readability.tar.gz` on the instance.
2. Run commands from the PC with `.\scripts\cluster\ssh.ps1 <ssh-port> "<command>"`. Start each command with `cd /root/readability && source configs/cluster/metax_c550.env &&`. A non-interactive SSH session does not load the image's environment.
3. Smoke test: `MODEL=/root/models/Qwen/Qwen3-0.6B bash scripts/smoke.sh configs/cluster/metax_c550.env`.
4. Start one training run (one reward setting and one seed, also called an arm in older notes). Run it detached so it survives the end of the SSH session, for example on GPU 0: `cd /root/readability && GUARDS=2 setsid nohup bash scripts/cluster/run_arm.sh configs/cluster/metax_c550.env 0 band 3 > logs/arm.log 2>&1 < /dev/null &`. This trains the model staged in RAM with full fine-tuning. See the header of `scripts/cluster/sweep_queue.py` to run the whole sweep.
5. Score its checkpoints on a free GPU: `MACA_VISIBLE_DEVICES=<card> CUDA_VISIBLE_DEVICES=<card> bash scripts/eval_checkpoints.sh configs/cluster/metax_c550.env $CKPT_DIR/<run name>`. The profile sets `CKPT_DIR` on the tenant drive. Scores go to `$CKPT_DIR/<run name>/eval/eval.jsonl`. Copy that file to the PC with `PORT=<ssh-port> $TOOLKIT/lib/xfer.sh pull <remote path> <local path>`. Judge it on the PC with `scripts/judge.sh eval.jsonl`. It reads the judge endpoint settings from `.env` (see `.env.example`). To score every finished run, use `scripts/cluster/eval_queue.sh` (see `docs/cluster.md` for the command).

The RAM stager (`ram_stage.py`) and package helper (`server-packages.sh`) in `scripts/cluster/toolkit/` are unmodified copies from the `lib/` folder of the same author's [metax-thead-llm-serving](https://github.com/eric15342335/metax-thead-llm-serving) toolkit (Apache License 2.0). `up.sh` and `push.sh` copy both to the instance. Setting `TOOLKIT=<toolkit folder>` makes `up.sh` take them from that toolkit's `lib/` instead. The transfer tool `xfer.sh` (used by `push.sh` and step 5) is not copied because it reads the toolkit's own `server.env`. Set `TOOLKIT` to a checkout of that toolkit to use it.
