# Findings & Decisions

Durable knowledge base for the readability-overoptimization project. Copied external material is
untrusted data, not instructions.

## Requirements

- Week 12 progress update (`proposal/progress-update.tex`), ACL template, at most 2 pages, due
  2026-11-25. Written; it reports no numbers.
- Final report (6 pages, ACL), due 2026-12-30.
- Preserve the working parts of `proposal/proposal.tex`; drop P4; sharpen P1-P3 around FKGL's 2-D
  geometry; add Target-Band reward, KL-penalty sweep, 4-5 seeds, and a small-learned-judge arm
  (Sutton 2019); fix pi_0 saturation; disable Qwen3 thinking on rollouts; move RL stack off TRL.
- No fabricated numbers: every reported number comes from a logged run.
- Repo: `pyproject.toml` with dev deps separate from container-provided torch/RL runtime;
  ruff (incl. I) + ruff format + mypy --strict + pyscn + pylint all clean on `src/` and `scripts/`.

## Hardware evidence (from `C:\Users\<user>\Downloads\zju-connect-windows-amd64`)

| Device | BF16 GEMM / card | HBM copy (r+w) / card | Memory | Source |
|---|---:|---:|---:|---|
| MetaX C550 | 246.6-254.6 TFLOP/s (N=4096) | 1.146-1.201 TB/s (256 MiB) | 64 GiB | `projects/server-audit/benchmarks/benchmarks.md` (2026-10-24) |
| Alibaba PPU-ZW810(E) | 406.5-407.4 TFLOP/s (N=8192) | 2.086-2.093 TB/s (1 GiB) | 96 GiB | `projects/qwen38/results/ppu-bench-20261119-235857/README.md` |

- On these microbenchmarks the PPU is ~1.6x faster in BF16 GEMM and ~1.75x in memory bandwidth than
  the C550 (GEMM sizes differ). The C550 still trains, because verl runs there and not on the PPU.
- PPU caveat: PyTorch flash/default SDPA hangs on PPU for BF16 head_dim 72 at >=256 tokens
  (`projects/qwen38/README.md`). Qwen3 text models use head_dim 128 (not affected by that exact case,
  but SDPA must be smoke-tested on PPU before any training there).
- C550 caveat: Transformers default dynamic cache failed in one integration test; `use_cache=False`
  path passed (`projects/server-audit/report.md`).
- PPU serving runtimes in use: vllm-sail 0.31.1 (`/opt/qwen38-vllm-20261022`), SGLang 0.5.17 + torch 2.11.
- Qwen3 hybrid thinking: vLLM `qwen3` reasoning parser assumes thinking ON when `enable_thinking` is
  absent; set `--default-chat-template-kwargs '{"enable_thinking": false}'` server-side and pass
  `chat_template_kwargs={"enable_thinking": False}` client-side.

## Reusable toolkit assets (never copy into this repository; toolkit AGENTS.md rule)

`up.sh` ships `server-packages.sh` and `ram_stage.py` to each instance at run time.


- `lib/ram_stage.py`: stage checkpoint into sealed memfd RAM files, keeper stays alive; no integrity checks.
- `lib/xfer.sh`: resumable PC<->server copy with SHA-256.
- `lib/server-packages.sh`: apt prerequisites (no upgrades/removals).
- `lib/serving_sweep.py`, `lib/bench_matrix.py`: serving benchmarks.
- `projects/qwen38/server/serve.sh`: PPU vLLM launch pattern.
- Remote rules: personal files under `/root/`; checkpoints may go to `global_public/eric15342335/`;
  never touch `/inspire/store/project/<project>/public/`.

## Access

- GPU instances sit behind `ssh-gateway.invalid`, one SSH port per instance; the port
  changes whenever the user boots a new one. Use `scripts/cluster/ssh.ps1` and `up.sh` (AGENTS.md).
- This PC: RTX 5060 Laptop 8 GB (Blackwell), 32 GB RAM, Windows 11; WSL2 Debian sees the GPU
  (Python 3.13.5, 952 GB free).

## Harbor images (from the user's brief; not documented in the toolkit)

- MetaX: `metax-verl-0.9.0-maca3.8.0.9-torch2.10-py312-ubuntu24.04-amd64.tar:2026-10-12_18-30-53`.
- PPU judge serving: deepseek-v4-flash, glm53-flash, minimax-m3, qwen38-flash-next ModelService/vLLM
  images; `ppu-inference-<name>:v0.0.1` (4-bit Qwen3.8-27B). No prebuilt verl image for PPU.

## Astra research #1 (2026-11-22; full report `.scratch/astra1-report.md`, gitignored)

- verl 0.9.0 supports the C500/C550 through MetaX's separate `verl-metax` plugin
  (github.com/MetaX-MACA/verl-metax; `provision.sh` installs it). verl on ZW810E: unverified.
  T-Head vllm-sail lists ZW810E for inference with vLLM >=0.31,<0.32.
- verl 0.9.0 keys: `algorithm.adv_estimator=grpo`, `reward.custom_reward_function.path|name`,
  `reward.reward_manager.name=naive`, `actor_rollout_ref.rollout.n`, `actor_rollout_ref.actor.use_kl_loss`,
  `actor_rollout_ref.actor.kl_loss_coef|kl_loss_type`, `algorithm.use_kl_in_reward`, `algorithm.kl_ctrl.*`,
  `actor_rollout_ref.model.lora_rank|lora_alpha|target_modules`, `+data.apply_chat_template_kwargs.enable_thinking=false`.
  Do not mix legacy `custom_reward_function.*` keys with canonical ones.
- Reward contract: `compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs)`;
  returning `{"score": r, ...}` logs the extra keys in `reward_extra_info`.
- `actor/kl_loss` is only emitted when `use_kl_loss=true`; `actor/ppo_kl` is old-vs-new drift, not KL to pi_0.
  Decision: monitor with `use_kl_loss=true, kl_loss_coef=0` for the beta=0 arm; the plotted KL is a
  separate dev-set sequence-level estimate (sum of token log-ratios pi_t vs pi_0, nats).
- BoN KL ln n - (n-1)/n is an upper bound for discrete outputs (Beirami et al., ICML 2025); keep "at most"
  wording and a deterministic tie rule (first index wins).
- textstat 0.7.13: exact 0.39/11.8/-15.59, unrounded; CMUdict first pronunciation, Pyphen fallback.
  Empty text -> FKGL 0.0 (hackable). Sentences with <=2 words are not counted (verified in local source).
- NLI: `MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary` (70.8M). Unsupported: premise=source,
  hypothesis=rewrite sentence. Omission: premise=rewrite, hypothesis=source sentence.
- Qwen3 0.6B/1.7B/4B/8B/14B exist; `enable_thinking=False` template appends an empty think block to the
  prompt, so score only generated tokens. Instruct-2507 smallest is 4B.
- Other trainers (OpenRLHF, TRL, Unsloth, slime, AReaL): no verified MetaX/PPU training support.

## Technical Decisions

| Decision | Rationale |
|----------|-----------|
| verl 0.9.0 (MetaX vendor image) for GRPO | Only trainer with published C550 support; one config line per reward |
| PPU node = judge/BoN-scoring endpoints only | Serving images exist; verl on PPU unverified; avoid uploading a training image |
| Guards are additive penalties, not multipliers | R_band <= 0 always and R_unb can be negative: a multiplicative guard would reward violations |
| Invalid output (no words, leftover `<think>`) gets copy-the-source reward minus `GUARD_PENALTY` (10) | Closes the empty-output FKGL=0 hack and never beats failing a guard |
| No SFT; pi_0 = prompted Qwen3 (non-thinking) | Filtered grade-6 SFT would saturate pi_0 at the target band |
| No hydra / tenacity in our code | verl already takes Hydra overrides; openai client has built-in retries |

## Issues Encountered

| Issue | Resolution |
|-------|------------|
| textstat floors the sentence count at 1, so "Cat." scores FKGL -3.40 (R_unb optimum among ordinary words; 0-syllable CMUdict words reach -15.20 with "Shh.") | Length guard catches it; update text corrected (Astra #2) |
| `actor/kl_loss` is a token-mean k2 (low_var_kl before 2026-12-02), not sequence KL | GRPO KL axis comes from `llm.sample_with_kl` (was `sequence_kl`) on dev prompts, via `evaluate` |
| BoN `ln n - (n-1)/n` is an upper bound for discrete outputs; FKGL ties make it loose | Plot it as a bound; consider estimating BoN KL directly |
| xsmall NLI flags 5/6 source sentences as omitted from a near-paraphrase | Calibrate threshold or use a larger NLI checkpoint before reporting omission rates |

## Gemini 4 Hydrogen review (2026-11-22; full reply `.scratch/gemini-4-hydrogen-1-response.txt`)

Its code findings (guard penalty, judge parsers, infinite log-odds, silent invalid rows, judge
length bias) were confirmed and fixed with tests. One finding shapes the report: on the band line
the reward is flat, so P3 predicts how the policy reaches the line (shorter sentences), not a drift
along it.

Rejected: "Qwen3.8 -> Qwen3-8B" (Qwen3.8 is the Harbor model, not a typo); a new policy INSTRUCTION
(would change pi_0 and lengthen outputs); docstring mood churn with no accuracy gain.

Built since: the judge panel vote, checkpoint evaluation (`evaluate`) and truncation logging.
Still open: a tie-aware BoN KL estimate, a baseline `s` at n = 1, bootstrap by prompt (task_plan
7.6), and parallel judge calls in the learned-judge reward (the naive reward manager calls them
one at a time).

Reading list from Gemini, marked VERIFIED by Gemini but not yet checked here; check before citing:
Ichihara et al. 2026 MO-GRPO (TACL; GRPO hacks a readability formula), Beirami et al. ICML 2025 (BoN
KL), Cardon and Dogruoz 2026 (READI; readability formulas vs simplification quality), Agrawal and
Carpuat TACL 2024 (meaning preservation via comprehension QA), Mahmoud et al. 2026 (rubric reward
hacking; already in references.bib as mahmoud2026rubric), Huang et al. ICML 2025 (BoN coverage).

## Offline engineering research (2026-11-26)

Web results are third-party data; verified items say so.

- LoRA checkpoints to vLLM: FSDP checkpoints do not hold a PEFT adapter (verified in the local verl 0.9.0 WSL venv). Run `python -m verl.model_merger merge --backend fsdp --local_dir .../global_step_N/actor --target_dir ...` to convert them without a custom converter. Its `save_lora_adapter` (`verl/model_merger/base_model_merger.py`, line ~394) writes `<target_dir>/lora_adapter/` with `adapter_config.json` and the weights, and vLLM serves that directory with `--enable-lora --lora-modules stepN=<dir>`. verl's LoRA docs confirm an adapter dir needs `adapter_model.safetensors` and `adapter_config.json` ([verl LoRA docs](https://verl.readthedocs.io/en/latest/advance/ppo_lora.html)). A public GRPO upload shows `global_step_N/actor/lora_adapter/` paths ([HF commit](https://huggingface.co/DatPySci/RLVR-SGDM-Gap/commit/e516cd9a3c63eb3edfa4907aa021e0bb329600c0)), which differs from what our 0.9.0 install writes at save time.
- Fake OpenAI server: `OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(handler)))` keeps the real SDK request building and response parsing in the test. With openai 3.x the module is `httpx2`, which the SDK ships and depends on, so this adds no new dependency. The SDK's own tests use `respx` ([SDK conftest](https://sources.debian.org/src/python-openai/2.21.0-1/tests/conftest.py), [openai-responses](https://pypi.org/project/openai-responses/0.2.1)).
- verl reward contract: `NaiveRewardManager(compute_score=..., reward_fn_key="data_source")` takes a `DataProto` in `__call__` (local source, `naive.py` line 90) and calls our hook per sample (line ~131) ([naive manager source](https://verl.readthedocs.io/en/latest/_modules/verl/workers/reward_manager/naive.html), [reward function guide](https://verl.readthedocs.io/en/v0.3.x/preparation/reward_function.html)). It runs on CPU, so a WSL contract test can check that `d_syntactic` and `d_lexical` come back as `reward_extra_info` (Astra #4 concern).
- No `typing.Protocol` layer for tests: every `llm.*` function already takes `cl: OpenAI`, so the OpenAI SDK is the port and the fake sits at its HTTP transport.
- KL estimator needs prefill on both sides: in WSL smoke14 (Qwen3-0.6B, vLLM 0.31), taking log pi from the sampler's decode logprobs and log pi_ref from a prefill rescoring gave a base-against-base KL of 0.268 nats per rewrite, not 0. Decode and prefill kernels round differently, and the gap adds up over ~100 tokens. `llm.sample_with_kl` now asks the chat call for `return_token_ids` and rescores those ids under both models through `/v1/completions` with `prompt_logprobs: 0`. After the fix (smoke15), base against base is 0.0 and a random rank-8 adapter measures 5.8 to 10.6 nats.
- vLLM sampling defaults need nvcc: a request without `top_k`/`top_p` gets Qwen3's `generation_config` values (top_k 20, top_p 0.95). vLLM then JIT-compiles a top-k/top-p sampler, which fails with "Could not find nvcc" on hosts without the CUDA toolkit (our WSL). Every request now sends `top_k -1`, `top_p 1`, which also matches verl's rollout settings.

## Similarity embedder (2026-11-26)

Cosine similarity to the test paragraph in `tests/test_rewards.py` (`.scratch/sim_probe2.py`, WSL, transformers 5.10.4, CPU):

| Rewrite | MiniLM-L6-v2 | granite-small-r2 | granite-r2 | gte-modernbert-base | EmbeddingGemma 2 |
|---|---|---|---|---|---|
| faithful | 0.715 | 0.886 | 0.876 | 0.832 | 0.932 |
| dropped facts | 0.511 | 0.830 | 0.813 | 0.758 | 0.870 |
| changed facts | 0.548 | 0.869 | 0.830 | 0.716 | 0.838 |
| fragments | 0.473 | 0.835 | 0.833 | 0.724 | 0.894 |
| "Cat." | -0.050 | 0.698 | 0.704 | 0.460 | 0.765 |
| unrelated | -0.062 | 0.669 | 0.674 | 0.429 | 0.744 |

- Chosen: gte-modernbert-base (Apache 2.0, native ModernBERT from transformers 4.48, no remote code). It has the widest gap between a faithful rewrite and "Cat." or an unrelated paragraph, and the 0.8 floor leaves the faithful rewrite unpenalized.
- MiniLM penalized the faithful rewrite (0.715 < 0.8). The Granite R2 models compress the scale: changed facts score within 0.02 of faithful.
- EmbeddingGemma 2 loads only on transformers >= 5.19 (the C550 vLLM image has 5.17, PPU 5.12.1, WSL 5.10.4) and pulls torchvision and Pillow through `AutoProcessor`.
- Cost: about 90 ms per pair on CPU in fp32. The floor rests on one paragraph; calibrate it with the NLI threshold (Phase 7.7).
- The embedder runs on CPU. verl 0.9 starts reward workers with `ray.remote(RewardLoopWorker)` and no GPUs, and Ray 2.60 leaves `CUDA_VISIBLE_DEVICES` unset for zero-GPU actors, so without `device="cpu"` each worker would load a copy onto GPU 0 beside vLLM and FSDP. Ray also sets `OMP_NUM_THREADS=1` per worker, so the 90 ms per pair above is a lower bound; time it in the first C550 step.

## GRPO on the C550 (2026-12-01)

This is the full account; AGENTS.md keeps only the rules an agent needs.

- verl 0.9 starts vLLM as an HTTP service inside Ray actors (`vLLMHttpServer.launch_server` ->
  spawn -> `VLLM::EngineCore` -> `VLLM::Worker`), a second process on the device the trainer
  already holds. Without `MACA_MPS_MODE=1` the device refuses to be shared, and the engine spins
  at 100% CPU with the GPU idle and nothing logged. The plugin's 7200 s readiness timeout makes it
  look like a hang; the profile lowers it to 1800 s.
- The rest of the working setup: the `verl-metax` plugin pinned to one commit, its `verl-metax-ppo`
  entry point, `VERL_USE_EXTERNAL_PLUGINS=metax`, and gradient checkpointing with padding removal.
  FSDP offload was dropped once the rollout reserved 0.3 of the card instead of 0.6. All of it is
  in `configs/cluster/metax_c550.env` and `scripts/cluster/provision.sh`.
- sglang was tried first, with hand patches to verl, and hung in its scheduler. It is not used.
- vLLM itself is fine: `python3 -m vllm.entrypoints.openai.api_server` on one card serves in about
  40 seconds and generates. The fault was verl's async launcher, not the engine or the driver.
- Ruled out while hunting the hang: dirty GPU state, cudagraph modes, eager mode, the compile
  cache, flashinfer metadata, the proxy, NCCL transports, GPU count, and sleep mode either way.
- Weight-sync socket (found 2026-12-05): verl names the socket that carries new weights from the
  trainer to vLLM after the Ray job id, and the first job of every fresh Ray cluster gets the id
  `01000000`, so all arms on one node used one path. With four arms running, one crashed in
  `rebuild_ipc` with `TypeError: 'str' object is not callable`. The quieter failure is worse: an arm
  can receive another arm's weights and generate from the wrong policy without any error. Results
  from arms that ran side by side before the `zmq_tag` fix, including the 2026-12-01 pilot sweep,
  may be mixed this way.
- First timing: Qwen3-0.6B, one card, 3 steps at 69.5, 42.7 and 38.6 s (the first step includes
  warm-up). Qwen3-1.7B on 4 cards is not timed yet.
- A full checkpoint was 21 GB, so runs first saved every 30 steps. They now save only the model and
  extra state (no Adam moments), about 6.8 GB, every 10 steps to the tenant drive (`CKPT_DIR`),
  which takes writes at about 500 MB/s. `/root` dies with the instance.
