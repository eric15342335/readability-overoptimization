# When Does Optimizing a Readability Formula Stop Helping Readers?

Individual project, CS40008.01 NLP and LLMs, Fall 2026.

Current plan and status: [task_plan.md](.planning/2026-11-22-fkgl-overoptimization/task_plan.md). Evidence and decisions: [findings.md](.planning/2026-11-22-fkgl-overoptimization/findings.md). Session log: [progress.md](.planning/2026-11-22-fkgl-overoptimization/progress.md).

## Layout

| Path | Contents |
| --- | --- |
| `proposal/` | Proposal (`proposal.tex`), Week 12 update (`progress-update.tex`), `references.bib`, built PDFs, ACL style files |
| `proposal/papers/` | Full text of every reference, indexed in its `README.md`; restore with `scripts/fetch_papers.py` |
| `src/readability_overoptimization/` | `metrics.py` FKGL terms, fragments, copying; `rewards.py` reward types and verl hooks; `data.py` Wikipedia splits; `llm.py` sampling and judging; `nli.py` omission checks; `cli.py` |
| `scripts/train_grpo.sh` | One verl 0.9 GRPO run; the training run is chosen by environment variables |
| `scripts/smoke.sh` | End-to-end Linux GPU smoke test: data, 3 GRPO steps, best-of-n, judging, LoRA checkpoint evaluation; `SKIP_GRPO=1` skips training (WSL2) |
| `scripts/eval_checkpoints.sh` | KL to the starting model (pi_0) and judge-ready rewrites for every saved checkpoint of one GRPO run |
| `scripts/lib.sh` | Shared shell helpers (wait for a vLLM server) |
| `scripts/make_random_lora.py` | Untrained random LoRA adapter, used by the smoke test |
| `scripts/setup_cuda_host.sh` | verl and vLLM environment for a CUDA host (3090 box or WSL2) |
| `scripts/cluster/` | `up.sh` brings an instance up from the PC (it runs `provision.sh` there); `ssh.ps1` runs a command on it; `push.sh` copies the code; `run_arm.sh` starts one training run; `sweep_queue.py` and `eval_queue.sh` run the training sweep and the checkpoint scoring; `stage_model.sh` stages a model in RAM |
| `docs/` | `cluster.md`: how to run every shell script, with the reasons and caveats; `glossary.md`: project words |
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

1. On the PC, in Git Bash: `PORT=<ssh-port> scripts/cluster/up.sh`. It copies this repository to the instance, seeds the tenant drive the first time, and runs `scripts/cluster/provision.sh` there. That script installs into the image without replacing its torch, vLLM or verl, links the models on the tenant drive (`MODEL_STORE`) into `/root/models/` and the Hugging Face cache, and stages the policies in RAM. Every step is safe to run again. The first run needs the large files that git does not track (the datasets, the cmudict archive and the spaCy wheel) in `.scratch/`, and the SSH key loaded in Git's ssh-agent. `docs/cluster.md` explains the large files and every script's options. To update only the code later, run `up.sh` again, or run `PORT=<ssh-port> TOOLKIT=<toolkit folder> scripts/cluster/push.sh` and then `cd /root/readability && tar -xzf readability.tar.gz` on the instance.
2. Run commands from the PC with `.\scripts\cluster\ssh.ps1 <ssh-port> "<command>"`. Start each command with `cd /root/readability && source configs/cluster/metax_c550.env &&`, because a non-interactive SSH session does not load the image's environment.
3. Smoke test: `MODEL=/root/models/Qwen/Qwen3-0.6B bash scripts/smoke.sh configs/cluster/metax_c550.env`.
4. Train one training run (one reward setting and one seed, also called an arm in older notes) on GPU 0, for example, detached so that it survives the end of the SSH session: `cd /root/readability && GUARDS=2 setsid nohup bash scripts/cluster/run_arm.sh configs/cluster/metax_c550.env 0 band 3 > logs/arm.log 2>&1 < /dev/null &`. It trains the model staged in RAM with full fine-tuning; the header of `scripts/cluster/sweep_queue.py` shows how to run the whole sweep.
5. Score its checkpoints on a free GPU: `MACA_VISIBLE_DEVICES=<card> CUDA_VISIBLE_DEVICES=<card> bash scripts/eval_checkpoints.sh configs/cluster/metax_c550.env $CKPT_DIR/<run name>`, where the profile sets `CKPT_DIR` on the tenant drive. The scores go to `$CKPT_DIR/<run name>/eval/eval.jsonl`. Copy that file to the PC with `PORT=<ssh-port> $TOOLKIT/lib/xfer.sh pull <remote path> <local path>` and judge it there with `scripts/judge.sh eval.jsonl`, which reads the judge endpoint settings from `.env` (see `.env.example`). To score every finished run, use `scripts/cluster/eval_queue.sh` (`docs/cluster.md` shows the command).

The RAM stager (`ram_stage.py`) and the package helper (`server-packages.sh`) in `scripts/cluster/toolkit/` are unmodified copies from the `lib/` folder of the same author's [metax-thead-llm-serving](https://github.com/eric15342335/metax-thead-llm-serving) toolkit (Apache License 2.0); `up.sh` and `push.sh` copy them to the instance, and `TOOLKIT=<toolkit folder>` makes `up.sh` take them from that toolkit's `lib/` instead. The transfer tool `xfer.sh` that `push.sh` and step 5 use is not copied, because it reads the toolkit's own `server.env`; set `TOOLKIT` to a checkout of that toolkit to use it.
