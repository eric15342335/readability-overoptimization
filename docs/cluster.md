# Running the shell scripts: workstation, cluster node and judging

This guide explains how to use the shell scripts in `scripts/` and `scripts/cluster/`, organised by task. Script headers only state what each script does and how to call it. The reasons, launch commands and caveats are here.

- Rules that must not be broken live in `AGENTS.md` (no `uv sync` on a node, the vLLM rollout hang, one weight-sync socket per GPU, and relaunching a finished run does nothing). This file links to them instead of repeating them.
- Project terms (training run, starting model, RAM holder process, card, tenant drive, profile) are defined in `docs/glossary.md`.
- The full box-by-box command record of the study is in `report/sections/a-record.tex`.

## Scripts at a glance

| Script | Runs on | Task | Section |
| --- | --- | --- | --- |
| `scripts/setup_cuda_host.sh` | CUDA workstation or WSL2 | create a verl + vLLM venv | [Set up a CUDA workstation](#set-up-a-cuda-workstation) |
| `scripts/smoke.sh` | any Linux GPU host | end-to-end smoke test | [Smoke test](#smoke-test) |
| `scripts/cluster/up.sh` | PC (Git Bash) | bring up a node | [Bring up a node](#bring-up-a-node) |
| `scripts/cluster/provision.sh` | node (called by `up.sh`) | install, link models, stage, test | [What provision.sh does](#what-provisionsh-does) |
| `scripts/cluster/bootstrap.sh` | node (called by `provision.sh`) | install this package without touching vendor builds | [bootstrap.sh](#bootstrapsh) |
| `scripts/cluster/stage_model.sh` | node (called by `provision.sh`) | copy a model into RAM | [Stage a model in RAM](#stage-a-model-in-ram) |
| `scripts/cluster/push.sh` | PC (Git Bash) | copy only the code | [Update the code on a node](#update-the-code-on-a-node) |
| `scripts/train_grpo.sh` | node or workstation | one GRPO training run | [Train](#train) |
| `scripts/cluster/run_arm.sh` | node | one training run on one GPU | [One training run per GPU](#one-training-run-per-gpu-run_armsh) |
| `scripts/cluster/backup_logs.sh` | node | copy logs to the tenant drive | [Keep the logs](#keep-the-logs) |
| `scripts/eval_checkpoints.sh` | node | score one run's checkpoints | [Evaluate checkpoints](#evaluate-checkpoints) |
| `scripts/cluster/eval_queue.sh` | node | score every finished run, one GPU per lane | [Evaluation lanes](#evaluation-lanes-eval_queuesh) |
| `scripts/cluster/sample_pi0.sh` | node | sample the starting model (baselines, best-of-n) | [Sample the starting model](#sample-the-starting-model) |
| `scripts/cluster/serve_gemma_judge.sh` | node | serve the Gemma judge for the LLM-judge reward runs | [Serve the Gemma judge](#serve-the-gemma-judge) |
| `scripts/judge.sh` | PC | judge a rewrites file against the judge endpoint | [Judge rewrites on the PC](#judge-rewrites-on-the-pc) |
| `scripts/lib.sh` | sourced by others | vLLM readiness and port helpers | [Conventions](#conventions) |

Python helpers also belong to this workflow or are called by these scripts. `scripts/cluster/sweep_queue.py` runs the training sweep (its docstring has launch and check-run commands). `scripts/cluster/ssh.ps1` runs a command on a node from the PC. `scripts/cluster/toolkit/` holds vendored `ram_stage.py` and `server-packages.sh` (see the README).

## Conventions

- Profile:
  - Most scripts take a profile path as the first argument and `source` it. `configs/cluster/metax_c550.env` is for the MetaX C550 training node, and `configs/cluster/local_3090.env` is for the CUDA workstation. `configs/cluster/alibaba_zw810e.env` is for the judge node. It sets no `ROLLOUT` or `GPU_MEM_UTIL`, so training and evaluation scripts do not run with it.
  - Values already set in the environment win over the profile, so you can override any profile value on the command line.
- Working directory:
  - Cluster scripts change into the repository root themselves (`cd "$(dirname "$0")/../.."`).
  - `smoke.sh`, `train_grpo.sh`, `eval_checkpoints.sh` and `setup_cuda_host.sh` use relative paths (`tests`, `scripts/...`, `data`, `.[models]`). Run them from the repository root (`/root/readability` on a node).
  - On a node, the repository root is `$WORK` (`/root/readability`). `/root` dies with the instance. Put anything that must survive on the tenant drive (`$PROJECT_STORE`).
- Choosing a GPU:
  - Scripts that use one GPU set both `MACA_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`, because the MetaX runtime reads its own variable first.
  - `eval_checkpoints.sh` refuses to start without both variables. The 8-card node trained on cards 0 to 5, so the caller must name the evaluation card. Without those variables, vLLM would start on card 0 beside a training run.
- Detaching long jobs:
  - Start long jobs detached, or they die with the SSH session. `<COMMAND>` is the job and `<LOG>` its log file:

    ```bash
    setsid nohup <COMMAND> > <LOG> 2>&1 < /dev/null &
    ```

  - Without `setsid`, the job stays in the launching SSH session's process group and gets killed when that session closes.
  - If the SSH command still does not return, end it on the PC. The detached job keeps running.
- Stopping jobs that start vLLM servers (`eval_checkpoints.sh`, `eval_queue.sh`, `sample_pi0.sh`, `serve_gemma_judge.sh`):
  - Kill the whole process group. `<PGID>` is the process group id; for a job started with `setsid`, it is the script's PID. The minus sign before it sends the signal to the group:

    ```bash
    kill -- -<PGID>
    ```

  - INT and TERM make the script exit. Its exit trap stops the vLLM servers it started and waits for them, freeing the card and ports before returning.
  - A plain `kill PID` on the script waits for the running Python call (`evaluate`, `bon`) to finish before the trap runs.
  - Do not use an unanchored `pkill -f` on the node. See `AGENTS.md`.
- vLLM readiness (`scripts/lib.sh`):
  - `wait_until_ready PORT PID LOG` polls `/health` every 5 s. It fails if the server exits early or is not ready after 20 minutes. An engine takes about 40 s on one card, and longer when several start at once.
  - The health check uses Python instead of curl. The MetaX verl image ships no curl. Its `http_proxy` also catches 127.0.0.1, so plain curl never reached the server. The Python check installs an empty proxy handler.
  - `port_is_free PORT` fails if anything is bound to the port or answers `/health` there.
- Ports: each job that serves a model gets its own port so several can share a node. The ports used so far are 8011 (smoke test), 8012 to 8016 (evaluation), 8100 to 8103 (`sample_pi0.sh`) and 8000 (Gemma judge, vLLM's default).

## Set up a CUDA workstation

Run this from the repository root. `<VENV_DIR>` is optional:

```bash
bash scripts/setup_cuda_host.sh <VENV_DIR>
```

- Creates a Python 3.12 venv in `<VENV_DIR>` (default `$HOME/.venvs/readability`) with verl 0.9.0, vLLM and this package (`models` extra). Use it for development and smoke tests on the RTX 3090 workstation or WSL2.
- Installs `uv` from astral.sh first if it is missing.
- Installs `TransferQueue==0.1.8` because verl 0.9.0 imports `transfer_queue` in its trainer without declaring it.
- Vendor clusters keep their own images and use `scripts/cluster/bootstrap.sh` instead.
- Activate the venv before running `scripts/smoke.sh` in the same shell:

  ```bash
  source <VENV_DIR>/bin/activate
  ```

## Smoke test

Run this from the repository root. `<PROFILE>` is the profile name, such as `local_3090`:

```bash
bash scripts/smoke.sh configs/cluster/<PROFILE>.env
```

On a node:

```bash
MODEL=/root/models/Qwen/Qwen3-0.6B bash scripts/smoke.sh configs/cluster/metax_c550.env
```

- Runs on one Linux GPU host: WSL2, the 3090 workstation or a cluster node.
- Steps:
  1. Builds a small dataset (`data --limit 0.01`) in `$WORK/data/smoke` if missing, then runs the unit tests.
  2. Runs 3 GRPO steps on `MODEL` (default Qwen3-0.6B) and checks that the log includes `actor/kl_loss`, `critic/score/mean`, `d_syntactic` and `d_lexical`. `SKIP_GRPO=1` skips this step on hosts verl does not support (WSL2 lacks the CUDA IPC that verl uses to pass weights).
  3. Creates an untrained random rank-8 LoRA adapter and serves the model with it on port 8011 in eager mode. Eager mode skips the nvcc kernel compile because the smoke test checks correctness instead of speed. The random adapter tests LoRA serving and the KL estimate without training.
  4. Runs best-of-n, `describe --nli`, pairwise judging and `evaluate` against that server. The policy judges itself only to test the endpoint path. Real judges come from other model families.
  5. Checks the KL. The base model against itself must stay near 0 (below 0.05), because the same prefill rescores both sides and leaves only kernel noise. The random adapter must raise KL above 0.5 (a random rank-8 adapter measured 5.8 to 10.6 nats).
- Logs go to `$WORK/logs/smoke-STAMP/`. Prints `SMOKE OK: <log dir>` at the end.

## Bring up a node

Run this from Git Bash on the PC. `<PORT>` is the instance's SSH port:

```bash
PORT=<PORT> scripts/cluster/up.sh
```

- Copies this repository to `$WORK` on the instance and places the toolkit's `server-packages.sh` and `ram_stage.py` in `$WORK/toolkit`. It seeds the tenant drive the first time, then runs `scripts/cluster/provision.sh` there.
- Safe to run again because both halves skip completed work. Run it again after restarting an instance. See "Bring up an instance" in `AGENTS.md` for why `stage_model.sh` must not be called alone first.
- Variables:
  - `PORT` (required): the instance's SSH port.
  - `HOST`: default `root@$CLUSTER_SSH_HOST`. `up.sh` and `ssh.ps1` read the gateway `CLUSTER_SSH_HOST` from the git-ignored `.env` (see `.env.example`) and stop if it is not set.
  - `PROFILE`: default `configs/cluster/metax_c550.env`. `WORK` is read from this profile so it is defined in one place.
  - `PAYLOAD_SRC`: local folder with the large files, default `.scratch`.
  - `TOOLKIT` (optional): a toolkit checkout whose `lib/` replaces the copy in `scripts/cluster/toolkit`.
  - `RESEED=1`: seed the tenant drive again.
  - `FORCE=step1,step2` or `FORCE=all`: passed to `provision.sh` to redo those steps.
  - `SSH`: the ssh program, default `ssh`. Use Git's ssh instead of Windows' ssh so it can reach the ssh-agent socket that holds the key.
- The file list uses `git ls-files -z` and `tar --null` because git otherwise quotes non-ASCII names. On the PC, the repository sits under a non-ASCII path.
- Before seeding, `up.sh` checks that `MODEL_STORE` from the profile is a folder on the instance. If it is not, set it in the profile.

### Large files on the tenant drive

- Git does not track the datasets (`data/`, `data-smoke/`), the cmudict archive (`nltk_data.tar.gz`) or the spaCy wheel (`en_core_web_sm-*.whl`). They are copied once from `PAYLOAD_SRC` (`.scratch` on the PC) to `$PAYLOAD` (`$PROJECT_STORE/payload`) on the tenant drive.
- Because they remain there, a replacement instance needs none of them from the PC.
- `.seeded` is written last so an interrupted transfer does not look complete. Set `RESEED=1` to copy them again.
- The models are placed on the tenant drive separately under `$MODEL_STORE/<org>/<name>` (box 3 of `report/sections/a-record.tex`).

### What provision.sh does

Run this on the instance, with `<PROFILE>` the profile name. `up.sh` normally pushes the files first and calls it.

```bash
bash scripts/cluster/provision.sh configs/cluster/<PROFILE>.env
```

It takes a bare GPU instance to "tests pass, models staged".

- Every step is idempotent and writes a marker under `$WORK/.provision`, so rerunning after a failure redoes only what is left. `FORCE=step1,step2` redoes named steps, and `FORCE=all` redoes all.
- Only PyPI and github.com are reached on the public internet. The node cannot resolve huggingface.co, so models, datasets and wheels come from `PAYLOAD` on the tenant drive, which outlives the node. The profile sets `HF_HUB_OFFLINE=1` (see `AGENTS.md`).
- The log goes to `$WORK/logs/provision-STAMP.txt` and is copied to `$PROJECT_STORE/provision-logs/`, even when a step fails.
- Steps, in order:
  1. `preflight` (not marked): checks that the tenant drive is mounted, `PAYLOAD` exists, Python is 3.12, and torch, verl and vLLM import. It also checks that the container can open at least `N_GPUS` cards. `mx-smi -L` lists every host card. Cards held by another tenant read "Not Available(MetaX Sysfs File Unaccessible)", so only available cards count.
  2. `packages`: runs the toolkit's `server-packages.sh` with `ALLOW_DEPENDENCY_UPGRADES=1`. On this image, the dependency upgrades are systemd and libx11 patch releases. The script still refuses any MACA, MetaX, mx or KMD change.
  3. `nltk`: unpacks the cmudict archive into `$NLTK_DATA`, owned by root and not group- or world-writable (NLTK refuses data a second account could rewrite). textstat counts syllables with cmudict. It runs before `python_packages`, whose install check scores a paragraph.
  4. `python_packages`: runs `bootstrap.sh` with the spaCy wheel from `PAYLOAD`. It checks that NLTK finds `corpora/cmudict`, since textstat otherwise silently falls back to its own syllable counter. It upgrades torchao to 0.18 if older than 0.16 (the image pairs peft 0.21 with torchao 0.9, which peft refuses for LoRA). It then checks that peft, torch, verl, vLLM and the reward import.
  5. `verl_metax`: installs MetaX's `verl-metax` plugin with `--no-deps` so pip does not replace the image's torch and vLLM. It provides MetaX's verl 0.9 fixes and the `verl-metax-ppo` entry point. It is pinned to commit `b39f7ce49014b605369344287896849a8457a76f` (used by the first working GRPO run) because the default branch moves.
  6. `zmq_tag`: patches verl's weight-sync socket name (see the next section).
  7. `flashinfer_name`: sglang looks for the distribution `flashinfer_python`, while the image installs that wheel as `flashinfer`. This step writes metadata under the expected name instead of installing a second copy.
  8. `models`: links each model repo on the tenant drive into `/root/models/<org>/<name>` and the Hugging Face hub cache so Hugging Face loads them offline. `refs/main` holds a fixed hash, and `snapshots/<hash>` links to the files. The repos are Qwen3-0.6B, Qwen3-1.7B, the embedder `Alibaba-NLP/gte-modernbert-base` and the two DeBERTa-v3 NLI models.
  9. `datasets`: copies the parquet files from `PAYLOAD` to `$WORK/data` and checks that each file reads and is not empty. Plain `cp` replaces any copy cut short by a dropped connection.
  10. `stage` (not marked, runs every time): stages Qwen3-0.6B and Qwen3-1.7B in RAM. RAM holder processes die with the node, so every provision run stages again. Any staged copy whose RAM holder is gone is deleted and staged again.
  11. `tests`: runs the unit tests.
- Prints `PROVISION OK: ...` at the end.

### Weight-sync socket patch

The rule is in `AGENTS.md` ("Training runs on one node must not share a weight-sync socket"). Here are the details:

- verl names the ZeroMQ socket that sends new weights from the trainer to vLLM after the Ray job id.
- Each training run starts its own Ray cluster, and the first job of a fresh cluster always gets id `01000000`. As a result, runs side by side on one node shared one socket path.
- On 2026-12-05, one training run crashed with `'str' object is not callable` in `rebuild_ipc`. Worse, a run can load another run's weights with no error at all.
- Fix: `run_arm.sh` sets `VERL_ZMQ_TAG=-card<device>`. The `zmq_tag` step of `provision.sh` appends `os.environ.get("VERL_ZMQ_TAG", "")` to the job id on both the sending side (`vllm_rollout.py`) and the receiving side (`vllm_async_server.py`) in verl's `workers/rollout/vllm_rollout/`.
- Check on a running node: during a weight sync, this shows one path per GPU.

  ```bash
  ls /tmp/rl-colocate-zmq-*
  ```

### bootstrap.sh

Normally `provision.sh` runs it. To run it by hand, with `<PROFILE>` the profile name:

```bash
bash scripts/cluster/bootstrap.sh configs/cluster/<PROFILE>.env
```

- Installs this package into the image's Python and fails if any vendor package changed.
- Saves the image's own package list once in `$WORK/.provision/vendor-before.txt` and keeps it. Freezing again on a later run would take the baseline from an environment the script may already have changed, so a replaced vendor build would look clean.
- `vendor-constraints.txt` pins every version already in the image, leaving out direct-URL and editable lines. `AGENTS.md` says to use it for any extra package on a node.
- The before/after check (`vendor-after.txt`) catches what constraints miss: direct-URL and editable vendor installs, and same-version rebuilds.
- pip cannot read the uv-only URL source for the spaCy model, so the wheel is installed by URL first. Nodes that cannot reach GitHub release downloads install it from `SPACY_WHEEL` (`provision.sh` sets this to the wheel in `PAYLOAD`).
- The extras cannot be resolved as a whole on the MetaX verl 0.9.0 image because its `datasets` conflicts with its `fsspec`. Package datasets 5.0.1 wants fsspec <= 2026.6.0, while the image has 2026.9.0. Instead, the script installs the missing third-party packages, leaves the image's `datasets` alone, and installs this package with `--no-deps` as an editable install (`-e .`).
- `pip check` conflicts are printed without failing the script. Compare them with the image before acting.

### Stage a model in RAM

Normally `provision.sh`'s `stage` step runs it. By hand, `<SOURCE_DIR>` is the model folder and `<NAME>` the name of its RAM copy:

```bash
bash scripts/cluster/stage_model.sh configs/cluster/<PROFILE>.env <SOURCE_DIR> <NAME>
```

- Starts the toolkit's `ram_stage.py` (detached with `setsid nohup`) to copy `<SOURCE_DIR>` into `$RAM_DIR/<NAME>` as memfd copies. It waits for `RAM_STAGE_READY.json` and prints the RAM path, so loading a policy never waits on the tenant drive.
- The RAM holder process must stay alive while the model is loaded or served. Never kill it while in use. See "Bring up an instance" in `AGENTS.md` for RAM holder and restart rules.
- If the ready marker exists, the script reuses the copy without checking the RAM holder. Check that the RAM holder is alive:

  ```bash
  pgrep -af ram_stage.py
  ```

- Log: `$WORK/logs/stage-<NAME>.log`.

## Update the code on a node

Either run `up.sh` again, or run `push.sh` from Git Bash on the PC. `<PORT>` is the instance's SSH port and `<TOOLKIT>` the toolkit folder:

```bash
PORT=<PORT> TOOLKIT=<TOOLKIT> scripts/cluster/push.sh
```

Then unpack on the instance:

```bash
cd /root/readability && tar -xzf readability.tar.gz
```

- `push.sh` copies the repository files (tracked and untracked, not ignored) as `/root/readability/readability.tar.gz`. It also copies the toolkit's `ram_stage.py` and `server-packages.sh` into `/root/readability/toolkit/`.
- `TOOLKIT` is required because transfers use the toolkit's `lib/xfer.sh`, which resumes, checks SHA-256 and never deletes. `xfer.sh` reads the toolkit's own `server.env`, so it is not copied into this repository.
- Because `bootstrap.sh` installs the package editable (`pip install -e .`), unpacking is enough for code changes. `bootstrap.sh` is only needed when the dependencies change, and `push.sh` says so in its last message.

## Train

### train_grpo.sh settings

Run this from the repository root for one GRPO run with verl 0.9. `<VERL_OVERRIDES>` is optional: extra verl overrides, separated by spaces.

```bash
bash scripts/train_grpo.sh configs/cluster/<PROFILE>.env <VERL_OVERRIDES>
```

On a node, start training runs through `run_arm.sh` or `sweep_queue.py` instead of calling this script directly.

- Training settings come from environment variables (defaults in brackets):
  - `MODEL` [`Qwen/Qwen3-1.7B`], `DATA` [`data`], `KIND` [`unbounded`; or `band`], `GUARDS` [`0`; 0 to 4], `KL_COEF` [`0`], `SEED` [`1`], `STEPS` [`300`], `SAVE_FREQ` [`10`].
  - `LORA_RANK` [`16`; 0 means full fine-tuning]. `run_arm.sh` sets 0.
  - `LR` [`1e-5` with LoRA, `1e-6` for full fine-tuning].
  - `REWARD_FN` [`compute_score`]. For the LLM-judge reward, set `REWARD_FN=compute_judge_score`, `JUDGE_URL` (ending in `/v1`) and `JUDGE_MODEL` (the served name). `JUDGE_URL` and `JUDGE_MODEL` are printed by `scripts/cluster/serve_gemma_judge.sh`. The judge model's basename is added to the run name.
  - From the profile: `ROLLOUT`, `GPU_MEM_UTIL`, `N_GPUS`, `CKPT_DIR`, `VERL_EXTRA` (profile-specific verl overrides, split on spaces) and `VERL_LAUNCHER`. MetaX ships its verl fixes as a plugin with its own entry point, `verl-metax-ppo`, which registers the platform before verl imports.
- Checkpoint directory: `${CKPT_DIR:-$WORK/checkpoints}/<name>`. The name is `KIND-gGUARDS-klKL_COEF-sSEED-<model basename>-rLORA_RANK-lrLR-<data basename>-REWARD_FN`, plus `-<judge model basename>` for the LLM-judge reward. `STEPS` is not part of it. See `docs/glossary.md` for which of these terms are baked into file names.
  - verl resumes from this directory. See "Relaunching a run does nothing" in `AGENTS.md`.
  - `PRINT_CKPT_DIR=1` prints the directory and exits. `sweep_queue.py` uses it to get a job's run name without duplicating the formula.
- KL loss: `use_kl_loss=true` stays on even at `KL_COEF=0` (where it has no effect) so `actor/kl_loss` logs a token-mean k2 trend check. The KL plotted in the report comes from `evaluate`, in nats per sequence. The loss type is k2 instead of `low_var_kl`, because k3's gradient is that of the reversed KL and the MetaX image's verl has no `low_var_kl+` variant.
- Saving: quality and KL are measured only on saved checkpoints. Saves keep the model and `extra` state while dropping the Adam state (`save_contents=[model,extra]`). That reduces each save to about 6.8 GB (about 14 s at the drive's 500 MB/s), or about 204 GB per 300-step run when saving every 10 steps. `load_contents` defaults to `save_contents`, so a resumed run continues with a fresh Adam optimizer.

### One training run per GPU (run_arm.sh)

`<device>` is the card index, `<kind>` is `unbounded` or `band`, and `<seed>` the seed:

```bash
bash scripts/cluster/run_arm.sh configs/cluster/<PROFILE>.env <device> <kind> <seed>
```

Detached from `/root/readability`, for card 0, kind `unbounded`, seed 1:

```bash
cd /root/readability && setsid nohup bash scripts/cluster/run_arm.sh configs/cluster/metax_c550.env 0 unbounded 1 > logs/arm.log 2>&1 < /dev/null &
```

- Sets the GPU (`MACA_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`), `VERL_ZMQ_TAG=-card<device>` ([Weight-sync socket patch](#weight-sync-socket-patch)), `MODEL` [`$RAM_DIR/Qwen3-1.7B`], `N_GPUS=1` and `LORA_RANK` [`0`]. It passes `GUARDS`, `KL_COEF`, `STEPS`, `SAVE_FREQ` and `DATA` through, then runs `train_grpo.sh`.
- Why one run per card: each training run trains on its own card as an independent single-GPU job. That beats one data-parallel job across all cards because the runs differ only in reward and seed, so nothing needs to be synchronised.
- How many at once:
  - Three at a time was the limit while the profile offloaded parameters and optimizer state to host RAM. Host RAM was the limit, not GPU memory. Each run held about 150 GB, and Ray kills workers at 95% of the container's 699 GB. Four runs crossed that limit about 18 minutes in, once Adam's moment buffers and every reward worker had materialised.
  - Four runs did not run at all. None of the four logged a single completed step in those 18 minutes (every progress bar read `?it/s`), and Ray then killed three of them.
  - The offload flags are now gone (see the comments in `configs/cluster/metax_c550.env`). Four at once then worked: the 10-step check run ran 4 at once at about 14 s per step, and the main sweep used `SLOTS=4`. `sweep_queue.py` still defaults to `SLOTS=3` and the profile still calls three the verified number. Both predate that run. Raise the number past four only with `/sys/fs/cgroup/memory.current` in view, and read a run that logs no step as this same failure, not as a slow start.

### The sweep (sweep_queue.py)

- `scripts/cluster/sweep_queue.py` runs the sweep jobs unattended through `run_arm.sh`, at most `SLOTS` at a time. Its docstring has the launch command, the stall rules and the 10-step check run.
- The job list is `configs/cluster/sweep.txt`.
- The queue keeps `backup_logs.sh` running.

## Keep the logs

`sweep_queue.py` starts it itself. To start it by hand, with `<PROFILE>` the profile name:

```bash
setsid nohup bash scripts/cluster/backup_logs.sh configs/cluster/<PROFILE>.env > /dev/null 2>&1 &
```

- Every five minutes, it copies `$WORK/logs/*.log` and `$WORK/sweep-status.txt` to `$PROJECT_STORE/logs/<hostname>/` using `cp -pu`. Growing logs are copied again, while finished logs are skipped. This includes the evaluation logs `$WORK/logs/eval-<run name>.log`.
- `$WORK` dies with the instance, and a run's step-by-step reward and validation metrics exist nowhere else. Checkpoints store weights, not the training curve. An earlier pilot was lost this way.
- Putting the hostname in the destination keeps a replacement instance from overwriting old logs.
- `setsid` is required. Without it, the loop belongs to the launching SSH session's process group and gets killed when that session closes, having copied nothing.
- Check whether it is alive by the age of `.last-sync` in the destination, rather than by whether files exist.

## Evaluate checkpoints

### eval_checkpoints.sh

This example uses card 6. `<RUN_DIR>` and the optional `<STEP>` numbers are explained below the command.

```bash
MACA_VISIBLE_DEVICES=6 CUDA_VISIBLE_DEVICES=6 \
    bash scripts/eval_checkpoints.sh configs/cluster/<PROFILE>.env <RUN_DIR> <STEP>
```

Run from the repository root. This script evaluates one GRPO run's saved checkpoints on development paragraphs. It computes KL to the starting model (pi_0) and generates rewrites for `describe` and `judge`.

- `<RUN_DIR>` (`RUN_DIR` below) is the run's `trainer.default_local_dir` (`${CKPT_DIR:-$WORK/checkpoints}/NAME`), which holds `global_step_N/`. Omit `<STEP>` to evaluate every saved step.
- Both device variables are required ([Conventions](#conventions)).
- Environment variables (defaults in brackets):
  - `MODEL` [`$RAM_DIR/Qwen3-1.7B`; must match the run].
  - `LORA_RANK` [from the run name, else 16]. The run name records the rank as `-rN-` (`train_grpo.sh`), where `-r0-` is a full fine-tune. An explicit `LORA_RANK` that disagrees with the name stops the script.
  - `DATA` [`data`], `DATA_FILE` [`$DATA/dev.parquet`], `LIMIT` [200], `KL_SAMPLES` [4], `PORT` [8012], `OUT_DIR` [`RUN_DIR/eval`].
  - `REFERENCES` [none]: a JSONL file with one fixed pi_0 rewrite per source (`evaluate --references`), so every checkpoint is compared against the same pi_0 rewrite. Without it, `evaluate` samples one.
  - `EVAL_BASE` [0]: setting 1 also evaluates pi_0 itself as a policy, whose KL should be near 0. This is needed once overall instead of once per run. With `EVAL_BASE=1`, `RUN_DIR` may contain no checkpoints at all.
- pi_0 is served from `MODEL` under the fixed name `pi0`, so its rows keep the same `kind` regardless of the `MODEL` path.
- Only finished saves are evaluated. verl updates `latest_checkpointed_iteration.txt` only after a save completes, so any `global_step_N` above that number is still being written.
- Resuming: a step is done when `eval.jsonl` has exactly one row of its kind for every source selected by `DATA_FILE` and `LIMIT`. Done steps are skipped before any merge or server starts. When none are left, the script exits at once with status 0. A partially scored step is run again, and `evaluate` scores only missing paragraphs (it appends to `eval.jsonl` and skips finished pairs). More than one row of a kind for a source stops the script. Repair the file or use a new `OUT_DIR`.
- LoRA runs: each step's adapter is extracted with `verl.model_merger` and served as a LoRA module beside pi_0 on `PORT`. The merged full model is deleted so full 1.7B copies do not fill the disk. The adapter's rank and `lora_alpha` are checked against `LORA_RANK` and `2 * LORA_RANK`. When a checkpoint lacks LoRA metadata, `model_merger` falls back to `lora_alpha` 0, which would serve the base model under the step's name.
- Full fine-tunes (`LORA_RANK=0`): there is no adapter. Each step is merged and served one at a time on `PORT + 1` so merged copies never pile up. Both servers share one card. Each engine reserves `GPU_MEM_UTIL` of the card, so two fit while `2 x GPU_MEM_UTIL` is at most about 0.9 (the profiles use 0.3 and 0.4).
- Merged copies go to node-local scratch in `$WORK/merge-$PORT`, one folder per `PORT` so two lanes never share one. They are kept out of the checkpoint tree on the tenant drive, where nothing should be deleted.
- Outputs under `OUT_DIR`:
  - `stepN/lora_adapter/`: LoRA adapter per step.
  - `eval.jsonl`: one row per policy and paragraph (`kind` is `stepN`, and `pi0` when `EVAL_BASE=1`).
  - `kl.jsonl`: mean KL, row count and standard error of the mean per kind. It is rebuilt from `eval.jsonl` after every `evaluate` call so resuming never leaves stale or duplicate lines. A torn last line from a killed `evaluate` call is skipped here and repaired by `evaluate` on its next run.
  - `vllm.txt`, `vllm-stepN.txt`: server logs.
- Stopping: see [Conventions](#conventions).
- To score the test split once, as in the report, see box 8 of `report/sections/a-record.tex` (`DATA_FILE=data/test.parquet LIMIT=300`, a fixed list of checkpoints).

### Evaluation lanes (eval_queue.sh)

A lane runs on one card and repeatedly evaluates checkpoints from finished training runs until no work is left. Start it on the instance from `/root/readability` after sourcing the profile:

```bash
CKPT_DIR=$PROJECT_STORE/checkpoints/sweep-v1 setsid nohup bash scripts/cluster/eval_queue.sh \
    configs/cluster/metax_c550.env 6 8012 plan >> logs/eval-queue-6.log 2>&1 < /dev/null &
```

- Arguments: profile, card, port, steps.
  - Steps `plan` uses the planned schedule. It evaluates every 30 steps for every run, and every 10 steps for the two runs starting with `unbounded-g0-kl0-s1-` and `band-g0-kl0-s1-`. A number N means every N steps for every run, up to `STEPS`.
  - Each lane uses its port and the next port (for full fine-tunes). The second lane uses card 7 and port 8014.
- `CKPT_DIR` must be set by the caller to an absolute path. The script reads it before sourcing the profile on purpose, because the profile's default (`$PROJECT_STORE/checkpoints`) holds old pilot checkpoints.
- Purpose: the sweep trains unattended for days, and every run must be evaluated when it finishes.
- On each pass, the lane:
  - checks every run directory under `CKPT_DIR` and takes runs whose tracker file has reached `STEPS` (default 300). Runs still training are skipped so they are not evaluated with unsaved steps.
  - calls `scripts/eval_checkpoints.sh` on each run with this lane's card and ports. Because that script skips done steps and exits immediately when none remain, calling it again is cheap.
  - unsets `OUT_DIR` and forces `EVAL_BASE=0`, because each run writes into its own `RUN_DIR/eval` and pi_0 is evaluated once by hand instead of once per run. `REFERENCES`, `LIMIT` and `DATA_FILE` pass through.
- Two lanes run at once, one per card. A per-run lock file in `$WORK/eval-locks/` (`flock -n`) stops two lanes from evaluating the same run together. A lane that finds a run locked moves on, and that run does not keep the lane alive.
- After 3 failures, a run is given up on and listed in the status file. The lane has no `set -e`, so one failed run does not stop it.
- When a full pass finds no work left and no training queue (`sweep_queue.py`) is running, the lane exits. Otherwise it sleeps 5 minutes and starts the next pass. The `pgrep` pattern is anchored to the Python interpreter so it does not match an SSH shell whose command line merely mentions the file.
- Check on the lane on card 6 with the two commands below. The status file shows the lane's PID (also its process group), its settings, current work and one line per run.

  ```bash
  cat $WORK/eval-status-6.txt
  ```

  ```bash
  tail logs/eval-queue-6.log
  ```

- Each run's evaluation output appends to `$WORK/logs/eval-<run name>.log`, which `backup_logs.sh` copies to the tenant drive with the training logs.
- Stop the lane, its evaluation and the vLLM servers it started, with `<PID>` from the status file:

  ```bash
  kill -- -<PID>
  ```

- The report's lanes (box 7 of `a-record.tex`) used port `8000 + 2 * card` and every 10 steps.

## Sample the starting model

The arguments are explained below the command.

```bash
bash scripts/cluster/sample_pi0.sh <PROFILE> <device> <port> <data.parquet> <n> <limit|-> <out.jsonl>
```

Samples from the untrained policy (pi_0) on one card for a baseline or a best-of-n curve.

- Serves the staged weights (`MODEL`, default `$RAM_DIR/Qwen3-1.7B`) directly with vLLM rather than verl, since pi_0 needs no trainer. The served name is `pi0`. It then runs `bon`.
- `<limit>` sets a paragraph limit, or `-` for all paragraphs.
- `<out.jsonl>` must be an absolute path, for example under `$RESULTS_DIR` on the tenant drive. The script changes into the repository root first, so a relative path would land under `/root` and die with the instance. `bon` appends to it and skips finished sources.
- Use a separate port per device so several jobs can share a node.
- `GPU_MEM_UTIL` comes from the environment, or else from the profile (0.3, its share on a shared card). Pass `GPU_MEM_UTIL=0.8` when this job has the card to itself.
- The server log is `$WORK/logs/server-<port>.log`.
- The script runs with `set -euo pipefail`. The exit trap ends with `|| true`, so stopping the server does not replace the script's own exit status.
- Stopping: see [Conventions](#conventions). The exit trap stops the server when the script ends, fails, receives Ctrl-C, or has its process group killed.
- The three baselines recorded in this script's header, with `$R` as `$RESULTS_DIR`:

  | device | port | data | n | limit | out | use |
  | --- | --- | --- | --- | --- | --- | --- |
  | `<dev>` | 8100 | `data/dev.parquet` | 1 | `-` | `$R/pi0-dev-n1.jsonl` | then `describe --nli`, for the table |
  | `<dev>` | 8103 | `data/test.parquet` | 1 | `-` | `$R/pi0-test-n1.jsonl` | |
  | `<dev>` | 8102 | `data/dev.parquet` | 1024 | 50 | `$R/bon-dev-n1024.jsonl` | reward against KL, 50 paragraphs |

  The best-of-n call above is the one recorded in commit 0bced60. The curve in the report comes from the later rerun with the current selection code: the same call with output `$R/bon-dev-n1024-v2.jsonl` (1,100 rows, 50 paragraphs). `docs/glossary.md` names that file.

## Serve the Gemma judge

This example serves on cards 5 and 6:

```bash
setsid nohup bash scripts/cluster/serve_gemma_judge.sh configs/cluster/metax_c550.env 5,6 \
    > logs/serve-gemma.log 2>&1 < /dev/null &
```

Serves the Gemma judge behind an OpenAI-compatible endpoint on spare cards of the training node for the LLM-judge reward runs (`REWARD_FN=compute_judge_score` in `src/readability_overoptimization/rewards.py`). It prints `JUDGE_URL` and `JUDGE_MODEL` for `run_arm.sh` and `train_grpo.sh` (read them from the log).

- Arguments: profile, `GPU_IDS`, `[PORT]`.
  - `GPU_IDS` is a comma-separated list of card indices, such as `5,6`. The tensor-parallel size is the number of ids.
  - `PORT` defaults to `$PORT`, else 8000.
- Other variables: `MODEL` [`$MODEL_STORE/google/gemma-4-26B-A4B-it`], `SERVED_NAME` [`gemma-4-26B-A4B-it`], `MAX_MODEL_LEN` [unset: vLLM's default from the model config], `GPU_MEM_UTIL_JUDGE` [0.9, vLLM's default].
- Stop the whole process group so the vLLM server stops too, with `<PID>` the script's PID:

  ```bash
  kill -- -<PID>
  ```

- What was recorded and what was not:
  - The two LLM-judge training runs (`REWARD_FN=compute_judge_score`, kind `unbounded`, `GUARDS=0`, seeds 1 and 2, 300 steps; `report/sections/a-record.tex`) served Gemma on spare cards of the same MetaX C550 node that trained them.
  - The serve command was not recorded, and that node no longer exists. Box 6 of `a-record.tex` leaves `GEMMA_URL` and `GEMMA_MODEL` as placeholders ("our serve command was not recorded").
  - Confirmed from the report and `train_grpo.sh`, and used by the script:
    - Model `google/gemma-4-26B-A4B-it` (from ModelScope), via the `\gemmajudge` macro in `report/macros.tex`.
    - The served name's basename must end in `gemma-4-26B-A4B-it`, so `train_grpo.sh`'s run-name suffix (`$(basename "$JUDGE_MODEL")`) matches the recorded run names.
    - `JUDGE_URL` must end in `/v1`, and `JUDGE_MODEL` is the served name.
  - Not recorded: `GPU_IDS`, `PORT`, `MAX_MODEL_LEN`, `GPU_MEM_UTIL_JUDGE`, and the model path. The default path follows the `$MODEL_STORE/<repo>` convention that `provision.sh` uses for other models. Where the script uses vLLM's own defaults, they are not the historical settings.

## Judge rewrites on the PC

`<REWRITES>` is the rewrites file. Any further options go to `readability-overoptimization judge`, such as `--limit-per-group 100`.

```bash
scripts/judge.sh <REWRITES>.jsonl
```

- The judges run on a separate self-hosted machine, not on the training node. This script judges a rewrites file from the PC against the endpoint configured in `.env`. `.env.example` lists the variables: `JUDGE_API_KEY`, `JUDGE_BASE_URL` (ending in `/v1`), `JUDGE_MODELS` (space-separated) and `JUDGE_MAX_CONCURRENCY`.
- For the endpoint operator's concurrency limits and running one `judge.sh` at a time, see "Judging on the PC" in `AGENTS.md`.
- Verdicts go to `<REWRITES>.verdicts.jsonl` beside the input, where `analyze` and `fit` look for them. Judging resumes from that file.
- Every judge uses the endpoint's highest effort (`"reasoning_effort": "max"` in the request body). Reasoning comes back separately from the answer, so the letter parser sees only the answer. The token cap (`--max-tokens 16384`) covers both. Because these two settings shape the verdicts, they live in the script instead of `.env`.
- Copy rewrites to the PC with the command below, or use the tar pipe in box 9 of `a-record.tex`. `<PORT>` is the instance's SSH port, `<REMOTE_PATH>` the file on the instance and `<LOCAL_PATH>` where it goes on the PC.

  ```bash
  PORT=<PORT> $TOOLKIT/lib/xfer.sh pull <REMOTE_PATH> <LOCAL_PATH>
  ```

## Check the shell scripts

Run these from the repository root on the PC (shellcheck and shfmt are dev dependencies). First a syntax check:

```bash
for f in scripts/*.sh scripts/cluster/*.sh; do bash -n "$f"; done
```

Then shellcheck:

```bash
uv run shellcheck -x scripts/*.sh scripts/cluster/*.sh
```

Then the formatting check:

```bash
uv run shfmt -d -i 4 -ci -sr scripts/*.sh scripts/cluster/*.sh
```

- `-i 4 -ci -sr` matches the script style: 4-space indent, indented `case` branches and a space after redirections. `shfmt -w` with the same flags applies formatting.
- `scripts/cluster/toolkit/` is vendored and left out.
- Shell scripts and profiles must keep LF line endings. `.gitattributes` keeps them LF in the repository and checkouts. On the PC, Python `write_text` writes CRLF, so edit them with a tool that keeps LF.
