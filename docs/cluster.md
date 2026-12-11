# Running the shell scripts: workstation, cluster node and judging

Notes on how to use the shell scripts in `scripts/` and `scripts/cluster/`, organised by task.
The script headers only say what each script does and how to call it; the reasons, launch recipes
and caveats are here.

- Rules that must not be broken (no `uv sync` on a node, the vLLM rollout hang, one weight-sync
  socket per GPU, relaunching a finished run does nothing) are in `AGENTS.md`. This file links to
  them instead of repeating them.
- Project words (training run, starting model, RAM holder process, card, tenant drive, profile)
  are explained in `docs/glossary.md`.
- The full command record of the study, box by box, is in `report/sections/a-record.tex`.

## Scripts at a glance

| Script | Runs on | Task | Section |
| --- | --- | --- | --- |
| `scripts/setup_cuda_host.sh` | CUDA workstation or WSL2 | create a verl + vLLM venv | [Set up a CUDA workstation](#set-up-a-cuda-workstation) |
| `scripts/smoke.sh` | any Linux GPU host | end-to-end smoke test | [Smoke test](#smoke-test) |
| `scripts/cluster/up.sh` | PC (Git Bash) | bring a node up | [Bring up a node](#bring-up-a-node) |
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

Python helpers that the shell scripts call or that belong to the same workflow:
`scripts/cluster/sweep_queue.py` (the training sweep; its docstring has the launch and check-run
commands), `scripts/cluster/ssh.ps1` (run a command on a node from the PC), and
`scripts/cluster/toolkit/` (vendored `ram_stage.py` and `server-packages.sh`, see the README).

## Conventions

- Profile:
  - Most scripts take the profile as the first argument and `source` it: `configs/cluster/metax_c550.env`
    (MetaX C550 training node), `configs/cluster/local_3090.env` (CUDA workstation),
    `configs/cluster/alibaba_zw810e.env` (judge node; it sets no `ROLLOUT` or `GPU_MEM_UTIL`, so the
    training and evaluation scripts do not run with it).
  - Values already in the environment win over the profile, so any profile value can be overridden
    on the command line.
- Working directory:
  - The cluster scripts change into the repository root themselves (`cd "$(dirname "$0")/../.."`).
  - `smoke.sh`, `train_grpo.sh`, `eval_checkpoints.sh` and `setup_cuda_host.sh` use relative paths
    (`tests`, `scripts/...`, `data`, `.[models]`), so run them from the repository root
    (`/root/readability` on a node).
  - On a node the repository root is `$WORK` (`/root/readability`). `/root` dies with the
    instance; anything that must survive goes to the tenant drive (`$PROJECT_STORE`).
- Choosing a GPU:
  - Scripts that use one GPU set both `MACA_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`: the MetaX
    runtime reads its own name first.
  - `eval_checkpoints.sh` refuses to start without both. The 8-card node trained on cards 0 to 5, so
    the caller must name the evaluation card; without the variables vLLM would start on card 0,
    beside a training run.
- Detaching long jobs:
  - Start long jobs with `setsid nohup ... < /dev/null &`, or they die with the SSH session.
  - `setsid` matters: without it the job belongs to the process group of the SSH session that
    launched it and is killed when that session closes.
  - If the SSH call still does not return, end it on the PC; the detached job keeps running.
- Stopping jobs that start vLLM servers (`eval_checkpoints.sh`, `eval_queue.sh`, `sample_pi0.sh`,
  `serve_gemma_judge.sh`):
  - Kill the whole process group: `kill -- -PGID` (the minus sign sends the signal to the group). For
    a job started with `setsid`, the PGID is the PID of the script.
  - INT and TERM make the script exit, and its exit trap stops the vLLM servers it started and waits
    for them, so the card and the ports are free again when it returns.
  - A plain `kill PID` of the script waits for the running Python call (`evaluate`, `bon`) to end
    before the trap runs.
  - Do not use an unanchored `pkill -f` on the node; see `AGENTS.md`.
- vLLM readiness (`scripts/lib.sh`):
  - `wait_until_ready PORT PID LOG` polls `/health` every 5 s and fails if the server exits first or
    is not ready after 20 minutes. An engine takes about 40 s on one card, longer when several start
    at once.
  - The health check uses Python, not curl: the MetaX verl image ships no curl, and its `http_proxy`
    also catches 127.0.0.1, so plain curl never reached the server. The Python check installs an
    empty proxy handler.
  - `port_is_free PORT` fails if anything is bound to the port or answers `/health` there.
- Ports: each job that serves a model gets its own port, so several can share a node. The ports
  used so far are 8011 (smoke test), 8012 to 8016 (evaluation), 8100 to 8103 (`sample_pi0.sh`) and
  8000 (Gemma judge, vLLM's default).

## Set up a CUDA workstation

`bash scripts/setup_cuda_host.sh [VENV_DIR]`, from the repository root.

- Creates a Python 3.12 venv (default `$HOME/.venvs/readability`) with verl 0.9.0, vLLM and this
  package with the `models` extra, for development and smoke tests on the RTX 3090 workstation or
  WSL2.
- Installs `uv` first if it is missing (from astral.sh).
- Also installs `TransferQueue==0.1.8`: verl 0.9.0 imports `transfer_queue` in its trainer but does
  not declare it.
- Vendor clusters keep their own images and use `scripts/cluster/bootstrap.sh` instead.
- Before running `scripts/smoke.sh` in the same shell: `source VENV_DIR/bin/activate`.

## Smoke test

`bash scripts/smoke.sh configs/cluster/PROFILE.env`, from the repository root. On a node:
`MODEL=/root/models/Qwen/Qwen3-0.6B bash scripts/smoke.sh configs/cluster/metax_c550.env`.

- Runs on one Linux GPU host: WSL2, the 3090 workstation or a cluster node.
- Steps:
  1. Builds a small data set (`data --limit 0.01`) in `$WORK/data/smoke` if it is missing, and runs
     the unit tests.
  2. Runs 3 GRPO steps on `MODEL` (default Qwen3-0.6B) and checks that the log has
     `actor/kl_loss`, `critic/score/mean`, `d_syntactic` and `d_lexical`.
     `SKIP_GRPO=1` skips this step on hosts verl does not support (WSL2 lacks the CUDA IPC that verl
     uses to pass weights).
  3. Makes an untrained random rank-8 LoRA adapter and serves the model with it on port 8011, in
     eager mode (eager skips the nvcc kernel compile; the smoke test checks correctness, not
     speed). The random adapter tests LoRA serving and the KL estimate without any training.
  4. Runs best-of-n, `describe --nli`, pairwise judging and `evaluate` against that server. The
     policy judges itself only to exercise the endpoint path; the real judges come from other
     model families.
  5. Checks the KL: the base model against itself must be near 0 (below 0.05; the same prefill
     rescores both sides, so only kernel noise is left), and the random adapter must move it (above
     0.5; a random rank-8 adapter measured 5.8 to 10.6 nats).
- Logs go to `$WORK/logs/smoke-STAMP/`. It prints `SMOKE OK: <log dir>` at the end.

## Bring up a node

From Git Bash on the PC: `PORT=<ssh-port> scripts/cluster/up.sh`.

- It copies this repository to `$WORK` on the instance, copies the toolkit's `server-packages.sh`
  and `ram_stage.py` to `$WORK/toolkit`, seeds the tenant drive the first time, and then runs
  `scripts/cluster/provision.sh` there.
- Safe to run again: both halves skip work already done. After a restart of the instance, run it
  again (see "Bring up an instance" in `AGENTS.md` for why `stage_model.sh` must not be called
  alone first).
- Variables:
  - `PORT` (required): the instance's SSH port.
  - `HOST`: default `root@ssh-gateway.invalid`.
  - `PROFILE`: default `configs/cluster/metax_c550.env`. `WORK` is read from this profile, so there
    is one definition of it.
  - `PAYLOAD_SRC`: local folder with the large files, default `.scratch`.
  - `TOOLKIT` (optional): a checkout of the toolkit whose `lib/` replaces the copy in
    `scripts/cluster/toolkit`.
  - `RESEED=1`: seed the tenant drive again.
  - `FORCE=step1,step2` or `FORCE=all`: passed on to `provision.sh` to redo named steps.
  - `SSH`: the ssh program, default `ssh`. Use Git's ssh, not Windows', so it can reach the
    ssh-agent socket that holds the key.
- The file list uses `git ls-files -z` and `tar --null`, because git quotes non-ASCII names
  otherwise (the repository sits under a non-ASCII path on the PC).
- Before seeding, `up.sh` checks that `MODEL_STORE` from the profile is a folder on the instance.
  If it is not, set it in the profile.

### Large files on the tenant drive

- The datasets (`data/`, `data-smoke/`), the cmudict archive (`nltk_data.tar.gz`) and the spaCy
  wheel (`en_core_web_sm-*.whl`) are not tracked by git. They come from `PAYLOAD_SRC` (`.scratch` on
  the PC) and go to `$PAYLOAD` (`$PROJECT_STORE/payload`) on the tenant drive once.
- They stay there, so a replacement instance needs none of them from the PC.
- `.seeded` is written last, so a transfer cut short does not look complete. `RESEED=1` redoes it.
- The models themselves are put on the tenant drive under `$MODEL_STORE/<org>/<name>` separately
  (box 3 of `report/sections/a-record.tex`).

### What provision.sh does

`bash scripts/cluster/provision.sh configs/cluster/PROFILE.env` on the instance; normally called by
`up.sh`, which pushes the files first. It takes a bare GPU instance to "tests pass, models staged".

- Every step is idempotent and writes a marker under `$WORK/.provision`, so a run after a failure
  redoes only what is left. `FORCE=step1,step2` redoes the named steps, `FORCE=all` redoes all.
- Nothing reaches the public internet except PyPI and github.com. The node cannot resolve
  huggingface.co, so models, datasets and wheels come from `PAYLOAD` on the tenant drive, which
  outlives the node. The profile sets `HF_HUB_OFFLINE=1` (see `AGENTS.md`).
- The log goes to `$WORK/logs/provision-STAMP.txt` and is copied to
  `$PROJECT_STORE/provision-logs/` even when a step fails.
- Steps, in order:
  1. `preflight` (not marked): the tenant drive is mounted, `PAYLOAD` exists, Python is 3.12, torch,
     verl and vLLM import, and the container can open at least `N_GPUS` cards. `mx-smi -L` lists
     every card in the host; cards held by another tenant read "Not Available(MetaX Sysfs File
     Unaccessible)", so only cards marked available are counted.
  2. `packages`: runs the toolkit's `server-packages.sh` with `ALLOW_DEPENDENCY_UPGRADES=1`. On this
     image the dependency upgrades are systemd and libx11 patch releases; the script still refuses
     any MACA, MetaX, mx or KMD change.
  3. `nltk`: unpacks the cmudict archive into `$NLTK_DATA`, owned by root and not group- or
     world-writable (NLTK refuses data that a second account could rewrite). textstat counts
     syllables with cmudict. It runs before `python_packages`, whose install check scores a
     paragraph.
  4. `python_packages`: runs `bootstrap.sh` with the spaCy wheel from `PAYLOAD`, checks that NLTK
     finds `corpora/cmudict` (textstat would silently fall back to its own syllable counter),
     raises torchao to 0.18 if it is older than 0.16 (the image pairs peft 0.21 with torchao 0.9,
     which peft refuses for LoRA), and checks that peft, torch, verl, vLLM and the reward import.
  5. `verl_metax`: installs MetaX's `verl-metax` plugin, which carries its verl 0.9 fixes and the
     `verl-metax-ppo` entry point, with `--no-deps` so pip does not replace the image's torch and
     vLLM. It is pinned to commit `b39f7ce49014b605369344287896849a8457a76f`, the one the first
     working GRPO run used, because the plugin's default branch moves.
  6. `zmq_tag`: patches verl's weight-sync socket name; see the next section.
  7. `flashinfer_name`: sglang looks for the distribution `flashinfer_python`, but the image
     installs the same wheel as `flashinfer`. The step writes metadata under the name sglang looks
     up instead of installing a second copy.
  8. `models`: links each model repo on the tenant drive into `/root/models/<org>/<name>` and into
     the Hugging Face hub cache (`refs/main` holds a fixed hash, `snapshots/<hash>` links to the
     files), so Hugging Face loads them offline. The repos are Qwen3-0.6B, Qwen3-1.7B, the embedder
     `Alibaba-NLP/gte-modernbert-base` and the two DeBERTa-v3 NLI models.
  9. `datasets`: copies the parquet files from `PAYLOAD` to `$WORK/data` and checks that each one
     reads and is not empty. Plain `cp`, so a copy cut short by a dropped connection is replaced.
  10. `stage` (not marked, runs every time): stages Qwen3-0.6B and Qwen3-1.7B in RAM. The RAM holder
      processes die with the node, so every provision run stages again; a staged copy whose RAM
      holder is gone is deleted and staged again.
  11. `tests`: runs the unit tests.
- It prints `PROVISION OK: ...` at the end.

### Weight-sync socket patch

The rule is in `AGENTS.md` ("Training runs on one node must not share a weight-sync socket"). The
detail:

- verl names the ZeroMQ socket that carries new weights from the trainer to vLLM after the Ray job
  id.
- Each training run starts its own Ray cluster, and the first job of a fresh cluster always gets id
  `01000000`, so training runs side by side on one node shared one socket path.
- On 2026-12-05 one training run crashed with `'str' object is not callable` in `rebuild_ipc`. Worse,
  a training run can load another run's weights and raise no error at all.
- Fix: `run_arm.sh` sets `VERL_ZMQ_TAG=-card<device>`, and the `zmq_tag` step of `provision.sh`
  appends `os.environ.get("VERL_ZMQ_TAG", "")` to the job id on both the sending side
  (`vllm_rollout.py`) and the receiving side (`vllm_async_server.py`) in verl's
  `workers/rollout/vllm_rollout/`.
- Check on a running node: `ls /tmp/rl-colocate-zmq-*` during a weight sync shows one path per GPU.

### bootstrap.sh

`bash scripts/cluster/bootstrap.sh configs/cluster/PROFILE.env`; normally run by `provision.sh`.

- Installs this package into the image's Python and fails if any vendor package changed.
- Records the image's own package list once, in `$WORK/.provision/vendor-before.txt`, and keeps it.
  Freezing again on a later run would take the baseline from an environment the script may already
  have changed, and the comparison would then call a replaced vendor build clean.
- `vendor-constraints.txt` pins every version already in the image (direct-URL and editable lines
  left out). `AGENTS.md` says to use it for any extra package on a node.
- The before/after comparison (`vendor-after.txt`) catches what constraints cannot: direct-URL and
  editable vendor installs, and same-version rebuilds.
- pip cannot read the uv-only URL source for the spaCy model, so the wheel is installed by URL
  first. Nodes that cannot reach GitHub release downloads take it from `SPACY_WHEEL`
  (`provision.sh` sets it to the wheel in `PAYLOAD`).
- The extras cannot be resolved as a whole on the MetaX verl 0.9.0 image, whose own `datasets`
  conflicts with its `fsspec` (datasets 5.0.1 wants fsspec <= 2026.6.0, the image has 2026.9.0). So
  it installs the third-party packages the image lacks, leaving its `datasets` alone, and then this
  package with `--no-deps` as an editable install (`-e .`).
- `pip check` conflicts are printed but do not fail the script; compare them with the image before
  acting.

### Stage a model in RAM

`bash scripts/cluster/stage_model.sh configs/cluster/PROFILE.env SOURCE_DIR NAME`; normally run by
the `stage` step of `provision.sh`.

- Starts the toolkit's `ram_stage.py` (detached with `setsid nohup`) to copy `SOURCE_DIR` into
  `$RAM_DIR/NAME` as memfd copies, waits for `RAM_STAGE_READY.json`, and prints the RAM path.
  Loading a policy then never waits on the tenant drive.
- The RAM holder process must stay alive while the model is loaded or served. See "Bring up an
  instance" in `AGENTS.md` for the rules about RAM holders and restarts.
- If the ready marker already exists the script reuses the copy without checking the RAM holder;
  check it with `pgrep -af ram_stage.py`.
- Its log is `$WORK/logs/stage-NAME.log`.

## Update the code on a node

Either run `up.sh` again, or from Git Bash on the PC:
`PORT=<ssh-port> TOOLKIT=<toolkit folder> scripts/cluster/push.sh`, then on the instance
`cd /root/readability && tar -xzf readability.tar.gz`.

- `push.sh` copies the repository's files (tracked and untracked, not ignored) as
  `/root/readability/readability.tar.gz`, plus the toolkit's `ram_stage.py` and `server-packages.sh`
  into `/root/readability/toolkit/`.
- `TOOLKIT` is required: the transfers use the toolkit's `lib/xfer.sh`, which resumes, checks
  SHA-256 and never deletes. `xfer.sh` reads the toolkit's own `server.env`, which is why it is not
  copied into this repository.
- The package is installed editable (`pip install -e .` in `bootstrap.sh`), so unpacking is enough
  for code changes. `bootstrap.sh` is only needed when the dependencies change, and `push.sh` says so
  in its last message.

## Train

### train_grpo.sh settings

`bash scripts/train_grpo.sh configs/cluster/PROFILE.env [extra verl overrides...]`, from the
repository root. One GRPO run with verl 0.9. On the node, start training runs through `run_arm.sh`
or `sweep_queue.py`, not directly.

- The training run's settings come from the environment (defaults in brackets):
  - `MODEL` [`Qwen/Qwen3-1.7B`], `DATA` [`data`], `KIND` [`unbounded`; or `band`], `GUARDS` [`0`;
    0 to 4], `KL_COEF` [`0`], `SEED` [`1`], `STEPS` [`300`], `SAVE_FREQ` [`10`].
  - `LORA_RANK` [`16`; 0 means full fine-tuning]. `run_arm.sh` sets 0.
  - `LR` [`1e-5` with LoRA, `1e-6` for full fine-tuning].
  - `REWARD_FN` [`compute_score`]. For the LLM-judge reward: `REWARD_FN=compute_judge_score` with
    `JUDGE_URL` (ending in `/v1`) and `JUDGE_MODEL` (the served name), both printed by
    `scripts/cluster/serve_gemma_judge.sh`. The judge model's basename is added to the run name.
  - From the profile: `ROLLOUT`, `GPU_MEM_UTIL`, `N_GPUS`, `CKPT_DIR`, `VERL_EXTRA` (profile-specific
    verl overrides, split on spaces) and `VERL_LAUNCHER` (MetaX ships its verl fixes as a plugin
    with its own entry point, `verl-metax-ppo`, which registers the platform before verl imports).
- Checkpoint directory: `${CKPT_DIR:-$WORK/checkpoints}/<name>`, where the name is
  `KIND-gGUARDS-klKL_COEF-sSEED-<model basename>-rLORA_RANK-lrLR-<data basename>-REWARD_FN`
  (plus `-<judge model basename>` for the LLM-judge reward). `STEPS` is not part of it. See
  `docs/glossary.md` for which of these words are baked into file names.
  - verl resumes from this directory; see "Relaunching a run does nothing" in `AGENTS.md`.
  - `PRINT_CKPT_DIR=1` prints the directory and exits. `sweep_queue.py` uses it to learn a job's run
    name without a second copy of the formula.
- KL loss: `use_kl_loss=true` stays on even at `KL_COEF=0`, where it has no effect, so that
  `actor/kl_loss` logs a token-mean k2 trend check. The KL plotted in the report comes from
  `evaluate`, in nats per sequence. The loss type is k2, not `low_var_kl`: k3's gradient is that of
  the reversed KL, and the MetaX image's verl has no `low_var_kl+` variant.
- Saving: quality and KL are measured only on saved checkpoints. Saves keep the model and the
  `extra` state but drop the Adam state (`save_contents=[model,extra]`). That trims each save to
  about 6.8 GB (about 14 s at the drive's 500 MB/s), so saving every 10 steps is about 204 GB per
  300-step training run. `load_contents` defaults to `save_contents`, so a resumed run continues
  with a fresh Adam optimizer.

### One training run per GPU (run_arm.sh)

`bash scripts/cluster/run_arm.sh configs/cluster/PROFILE.env <device> <kind> <seed>`. Detached, from
`/root/readability`:

```
cd /root/readability && setsid nohup bash scripts/cluster/run_arm.sh configs/cluster/metax_c550.env 0 unbounded 1 > logs/arm.log 2>&1 < /dev/null &
```

- Sets the GPU (`MACA_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`), `VERL_ZMQ_TAG=-card<device>`
  ([Weight-sync socket patch](#weight-sync-socket-patch)), `MODEL` [`$RAM_DIR/Qwen3-1.7B`], `N_GPUS=1`,
  `LORA_RANK` [`0`], and passes `GUARDS`, `KL_COEF`, `STEPS`, `SAVE_FREQ`, `DATA` through, then runs
  `train_grpo.sh`.
- Why one run per card: each training run trains on its own card as an independent single-GPU job.
  That beats one data-parallel job across all cards, because the runs differ only in reward and
  seed, and nothing has to be synchronised.
- How many at once:
  - Three at a time was the limit while the profile offloaded parameters and optimizer state to
    host RAM. The limit is host RAM, not GPU memory: a run held about 150 GB, Ray kills workers at
    95% of the container's 699 GB, and four runs crossed that about 18 minutes in, once Adam's
    moment buffers and every reward worker had materialised.
  - Four did not run slowly, it did not run: no run of the four logged a single completed step in
    those 18 minutes (the progress bars all read `?it/s`), and Ray then killed three of them.
  - The offload flags are now gone (see the comments in `configs/cluster/metax_c550.env`). Four at
    once then worked: the 10-step check run (`progress.md`) ran 4 at once at about 14 s per step, and
    the main sweep used `SLOTS=4`. `sweep_queue.py` still defaults to `SLOTS=3` and the profile
    still calls three the verified number; both predate that run. Raise the number past four only
    with `/sys/fs/cgroup/memory.current` in view, and read a run that logs no step as this same
    failure, not as a slow start.

### The sweep (sweep_queue.py)

- `scripts/cluster/sweep_queue.py` runs the sweep's jobs, each through `run_arm.sh`, at most
  `SLOTS` at a time, with nobody watching. Its docstring has the launch command, the stall rules
  and the 10-step check run.
- The job list is `configs/cluster/sweep.txt`.
- The queue keeps `backup_logs.sh` running.

## Keep the logs

`setsid nohup bash scripts/cluster/backup_logs.sh configs/cluster/PROFILE.env > /dev/null 2>&1 &`
(`sweep_queue.py` starts it itself).

- Every five minutes it copies `$WORK/logs/*.log` and `$WORK/sweep-status.txt` to
  `$PROJECT_STORE/logs/<hostname>/` with `cp -pu` (a growing log is copied again, a finished one is
  not). This includes the evaluation logs `$WORK/logs/eval-<run name>.log`.
- Why: `$WORK` dies with the instance, and a run's step-by-step reward and validation metrics exist
  nowhere else; checkpoints hold weights, not the curve. An earlier pilot was lost exactly this way.
- The hostname in the destination keeps a replacement instance from overwriting this one's logs.
- `setsid` is required: started without it, the loop belongs to the process group of the SSH
  session that launched it and is killed when that session closes, having copied nothing.
- Check that it is alive by the age of `.last-sync` in the destination, not by whether the files
  exist.

## Evaluate checkpoints

### eval_checkpoints.sh

```
MACA_VISIBLE_DEVICES=6 CUDA_VISIBLE_DEVICES=6 \
    bash scripts/eval_checkpoints.sh configs/cluster/PROFILE.env RUN_DIR [STEP ...]
```

From the repository root. Evaluates one GRPO run's saved checkpoints on development paragraphs: KL
to the starting model (pi_0) and rewrites ready for `describe` and `judge`.

- `RUN_DIR` is the run's `trainer.default_local_dir` (`${CKPT_DIR:-$WORK/checkpoints}/NAME`), which
  holds `global_step_N/`. Omit `STEP` to evaluate every saved step.
- Both device variables are required ([Conventions](#conventions)).
- Environment variables (defaults in brackets):
  - `MODEL` [`$RAM_DIR/Qwen3-1.7B`; must match the run].
  - `LORA_RANK` [from the run name, else 16]. The run name records the rank as `-rN-`
    (`train_grpo.sh`), and `-r0-` is a full fine-tune. An explicit `LORA_RANK` that disagrees with
    the name stops the script.
  - `DATA` [`data`], `DATA_FILE` [`$DATA/dev.parquet`], `LIMIT` [200], `KL_SAMPLES` [4],
    `PORT` [8012], `OUT_DIR` [`RUN_DIR/eval`].
  - `REFERENCES` [none]: a JSONL file with one fixed pi_0 rewrite per source
    (`evaluate --references`), so every checkpoint is compared against the same pi_0 rewrite.
    Without it, `evaluate` samples one.
  - `EVAL_BASE` [0]: 1 also evaluates pi_0 itself as a policy, whose KL should be near 0. This is
    needed once, not once per run. With `EVAL_BASE=1`, `RUN_DIR` may hold no checkpoints at all.
- pi_0 is served from `MODEL` under the fixed name `pi0`, so its rows keep the same `kind` whatever
  path `MODEL` has.
- Only finished saves are evaluated: verl rewrites `latest_checkpointed_iteration.txt` only after a
  save is complete, so a `global_step_N` above that number is a save still being written.
- Resuming: a step is done when `eval.jsonl` has exactly one row of its kind for every source that
  `DATA_FILE` and `LIMIT` select. Done steps are skipped before any merge or server starts, and when
  none is left the script exits at once with status 0. A step with only some of its rows is run
  again, and `evaluate` scores only the missing paragraphs (it appends to `eval.jsonl` and skips
  finished pairs). More than one row of a kind for a source stops the script; repair the file or use
  a new `OUT_DIR`.
- LoRA runs: each step's adapter is extracted with `verl.model_merger` (the merged full model is
  deleted, so full 1.7B copies do not fill the disk) and served as a LoRA module beside pi_0 on
  `PORT`. The adapter's rank and `lora_alpha` are checked against `LORA_RANK` and `2 * LORA_RANK`,
  because `model_merger` falls back to `lora_alpha` 0 when the checkpoint lacks LoRA metadata, which
  would serve the base model under the step's name.
- Full fine-tunes (`LORA_RANK=0`): there is no adapter. Each step is merged and served on `PORT + 1`
  in turn, one at a time, so merged copies never pile up. Both servers share the one card. Each
  engine reserves `GPU_MEM_UTIL` of the card, so two fit while `2 x GPU_MEM_UTIL` is at most about
  0.9, as at the profiles' 0.3 and 0.4.
- Merged copies go to node-local scratch, `$WORK/merge-$PORT`, one folder per `PORT` so two lanes
  never share one. They do not go under the checkpoint tree on the tenant drive, where nothing should
  be deleted.
- Outputs under `OUT_DIR`:
  - `stepN/lora_adapter/`: LoRA adapter per step.
  - `eval.jsonl`: one row per policy and paragraph (`kind` is `stepN`, and `pi0` when
    `EVAL_BASE=1`).
  - `kl.jsonl`: per kind, the mean KL, the number of rows and the standard error of the mean. It is
    rebuilt from `eval.jsonl` after every `evaluate` call, so a resumed run never leaves stale or
    duplicate lines. A torn last line, left by a killed `evaluate` call, is skipped; `evaluate`
    repairs it on its next run.
  - `vllm.txt`, `vllm-stepN.txt`: server logs.
- Stopping: see [Conventions](#conventions).
- To score the test split once, as in the report, see box 8 of `report/sections/a-record.tex`
  (`DATA_FILE=data/test.parquet LIMIT=300`, a fixed list of checkpoints).

### Evaluation lanes (eval_queue.sh)

One lane evaluates the checkpoints of finished training runs on one card, again and again, until no
work is left. Start it on the instance from `/root/readability` after sourcing the profile:

```
CKPT_DIR=$PROJECT_STORE/checkpoints/sweep-v1 setsid nohup bash scripts/cluster/eval_queue.sh \
    configs/cluster/metax_c550.env 6 8012 plan >> logs/eval-queue-6.log 2>&1 < /dev/null &
```

- Arguments: profile, card, port, steps.
  - Steps `plan` is the run plan's choice (`task_plan.md` step 3.7): every 30 steps for every run,
    and every 10 steps for the two runs whose names start with `unbounded-g0-kl0-s1-` and
    `band-g0-kl0-s1-`. A number N means every N steps for every run, up to `STEPS`.
  - Each lane uses its port and the port after it (for full fine-tunes). The second lane uses card
    7 and port 8014.
- `CKPT_DIR` must be set by the caller and must be an absolute path. It is read before the profile on
  purpose: the profile's default (`$PROJECT_STORE/checkpoints`) holds old pilot checkpoints.
- Why it exists: the sweep trains for days with nobody watching, and every run must be evaluated
  when it finishes.
- Each pass:
  - looks at every run directory under `CKPT_DIR` and takes the runs whose tracker file has reached
    `STEPS` (default 300). A run still training is skipped; it would be evaluated with steps it has
    not saved.
  - calls `scripts/eval_checkpoints.sh` on each with this lane's card and ports. That script skips
    done steps and exits at once when none is left, so calling it again is cheap.
  - `OUT_DIR` is unset and `EVAL_BASE=0` is forced, because each run writes into its own
    `RUN_DIR/eval` and pi_0 is evaluated once by hand, not once per run. `REFERENCES`, `LIMIT` and
    `DATA_FILE` pass through.
- Two lanes run at once, one per card (run plan, Rule 9). A lock file per run in
  `$WORK/eval-locks/` (`flock -n`) keeps two lanes from evaluating the same run at the same time: a
  lane that finds a run locked moves on, and that run does not keep the lane alive.
- A run that fails 3 times is given up and named in the status file. The lane has no `set -e`, so
  one failed run does not stop it.
- When a full pass finds no work left and no training queue (`sweep_queue.py`) is running, the lane
  exits. Otherwise it sleeps 5 minutes and starts the next pass. The `pgrep` pattern is anchored to
  the Python interpreter, so it does not match an SSH shell whose command line merely mentions the
  file.
- Check on it: `cat $WORK/eval-status-6.txt; tail logs/eval-queue-6.log`. The status file shows
  the lane's PID (also its process group), its settings, what it is doing, and one line per run.
- Each run's evaluation output is appended to `$WORK/logs/eval-<run name>.log`, which
  `backup_logs.sh` copies to the tenant drive with the training logs.
- Stop it, with the evaluation and the vLLM servers it started: `kill -- -PID` with the PID from the
  status file.
- The report's lanes (box 7 of `a-record.tex`) used port `8000 + 2 * card` and every 10 steps.

## Sample the starting model

```
bash scripts/cluster/sample_pi0.sh PROFILE <device> <port> <data.parquet> <n> <limit|-> <out.jsonl>
```

Samples from the untrained policy (pi_0) on one card, for a baseline or a best-of-n curve.

- It serves the staged weights (`MODEL`, default `$RAM_DIR/Qwen3-1.7B`) with vLLM directly, not
  through verl: pi_0 needs no trainer. The served name is `pi0`. Then it runs `bon`.
- `<limit>` is a paragraph limit, or `-` for all paragraphs.
- `<out.jsonl>` must be an absolute path, for example under `$RESULTS_DIR` on the tenant drive. The
  script changes into the repository first, so a relative path would land under `/root`, which dies
  with the instance. `bon` appends to it and skips finished sources.
- Use a separate port per device, so several of these can share a node.
- `GPU_MEM_UTIL` comes from the caller's environment, else from the profile (0.3, its share when the
  card is shared). Pass `GPU_MEM_UTIL=0.8` when this job has the card to itself.
- The server log is `$WORK/logs/server-<port>.log`.
- The script runs with `set -euo pipefail`. The exit trap ends with `|| true`, so stopping the
  server does not replace the script's own exit status.
- Stopping: see [Conventions](#conventions). The exit trap stops the server when the script ends,
  fails, gets Ctrl-C, or its process group is killed.
- The three baselines, as recorded in this script's header, with `$R` as `$RESULTS_DIR`:

  | device | port | data | n | limit | out | use |
  | --- | --- | --- | --- | --- | --- | --- |
  | `<dev>` | 8100 | `data/dev.parquet` | 1 | `-` | `$R/pi0-dev-n1.jsonl` | then `describe --nli`, for the table |
  | `<dev>` | 8103 | `data/test.parquet` | 1 | `-` | `$R/pi0-test-n1.jsonl` | |
  | `<dev>` | 8102 | `data/dev.parquet` | 1024 | 50 | `$R/bon-dev-n1024.jsonl` | reward against KL, 50 paragraphs |

  The best-of-n call above is the one recorded in commit 0bced60. The curve in the report comes from
  the later rerun with the current selection code (`.planning/.../run_plan.md` step 5.4,
  `progress.md`): the same call with output `$R/bon-dev-n1024-v2.jsonl` (1,100 rows, 50
  paragraphs). `docs/glossary.md` names that file.

## Serve the Gemma judge

```
setsid nohup bash scripts/cluster/serve_gemma_judge.sh configs/cluster/metax_c550.env 5,6 \
    > logs/serve-gemma.log 2>&1 < /dev/null &
```

Serves the Gemma judge for the LLM-judge reward runs (`REWARD_FN=compute_judge_score` in
`src/readability_overoptimization/rewards.py`) behind an OpenAI-compatible endpoint, on spare cards
of the training node, and prints the `JUDGE_URL` and `JUDGE_MODEL` that `run_arm.sh` and
`train_grpo.sh` expect (read them from the log).

- Arguments: profile, `GPU_IDS`, `[PORT]`.
  - `GPU_IDS` is a comma-separated list of card indices, for example `5,6`; the tensor-parallel size
    is the number of ids.
  - `PORT` defaults to `$PORT`, else 8000.
- Other variables: `MODEL` [`$MODEL_STORE/google/gemma-4-26B-A4B-it`], `SERVED_NAME`
  [`gemma-4-26B-A4B-it`], `MAX_MODEL_LEN` [unset: vLLM's default from the model config],
  `GPU_MEM_UTIL_JUDGE` [0.9, vLLM's default].
- Stop it with the whole process group, so the vLLM server stops too: `kill -- -PID`.
- What was recorded and what was not:
  - The two LLM-judge training runs (`REWARD_FN=compute_judge_score`, kind `unbounded`, `GUARDS=0`,
    seeds 1 and 2, 300 steps; `report/sections/a-record.tex`) served Gemma on spare cards of the same
    MetaX C550 node that trained them.
  - The exact serve command was never written down, and the node was deleted days later. Box 6 of
    `a-record.tex` leaves `GEMMA_URL` and `GEMMA_MODEL` as placeholders ("our serve command was not
    recorded").
  - Confirmed, from the report and `train_grpo.sh`, and used by the script:
    - model `google/gemma-4-26B-A4B-it` (from ModelScope); the `\gemmajudge` macro in
      `report/macros.tex`.
    - the served name's basename must end in `gemma-4-26B-A4B-it`, so `train_grpo.sh`'s run-name
      suffix (`$(basename "$JUDGE_MODEL")`) matches the recorded run names.
    - `JUDGE_URL` must end in `/v1`, and `JUDGE_MODEL` is the served name.
  - Not recorded: `GPU_IDS`, `PORT`, `MAX_MODEL_LEN`, `GPU_MEM_UTIL_JUDGE`, and the model path
    (the default follows the `$MODEL_STORE/<repo>` convention that `provision.sh` uses for other
    models). Where the script uses vLLM's own defaults, they are not the historical settings.

## Judge rewrites on the PC

`scripts/judge.sh REWRITES.jsonl [more readability-overoptimization judge options, such as --limit-per-group 100]`

- The judges run on a separate self-hosted machine, not on the training node. The script judges a rewrites file from the PC against
  the judge endpoint that `.env` describes. `.env.example` lists the variables: `JUDGE_API_KEY`,
  `JUDGE_BASE_URL` (ending in `/v1`), `JUDGE_MODELS` (space-separated) and `JUDGE_MAX_CONCURRENCY`.
- Concurrency limits of the endpoint's operator, and running one `judge.sh` at a time: see "Judging on the
  PC" in `AGENTS.md`.
- The verdicts go to `REWRITES.verdicts.jsonl` beside the input, where `analyze` and `fit` look for
  them. The judging resumes from that file.
- Every judge thinks at the endpoint's highest effort (`"reasoning_effort": "max"` in the request
  body). The reasoning comes back apart from the answer, so the letter parser sees only the answer;
  the token cap (`--max-tokens 16384`) covers both. These two settings shape the verdicts, so they
  live in the script and not in `.env`.
- Getting the rewrites to the PC: `PORT=<ssh-port> $TOOLKIT/lib/xfer.sh pull <remote path> <local path>`,
  or the tar pipe in box 9 of `a-record.tex`.

## Check the shell scripts

On the PC, from the repository root (shellcheck and shfmt are dev dependencies):

```
for f in scripts/*.sh scripts/cluster/*.sh; do bash -n "$f"; done
uv run shellcheck -x scripts/*.sh scripts/cluster/*.sh
uv run shfmt -d -i 4 -ci -sr scripts/*.sh scripts/cluster/*.sh
```

- `-i 4 -ci -sr`: 4-space indent, indented `case` branches, a space after redirections, as the
  scripts were written. `shfmt -w` with the same flags applies the formatting.
- `scripts/cluster/toolkit/` is vendored and left out.
- Shell scripts and profiles must keep LF line endings; `.gitattributes` keeps them LF in the
  repository and in checkouts. Python `write_text` on the PC writes CRLF, so edit them with a tool
  that keeps LF.
