#!/usr/bin/env bash
# Evaluate one GRPO run's saved checkpoints on development paragraphs: KL to pi_0 and rewrites
# ready for `describe` and `judge`.
#   bash scripts/eval_checkpoints.sh configs/cluster/PROFILE.env RUN_DIR [STEP ...]
# RUN_DIR is trainer.default_local_dir (${CKPT_DIR:-$WORK/checkpoints}/NAME), with global_step_N/.
# Omit STEP to evaluate every saved step. Environment variables (defaults in brackets):
#   MODEL [Qwen/Qwen3-1.7B, must match the run]  LORA_RANK [16]  DATA [data]  LIMIT [200]
#   KL_SAMPLES [4]  PORT [8012]
# A full fine-tune (LORA_RANK=0) has no adapter: each step is merged and served on PORT + 1 in turn.
# Writes under RUN_DIR/eval/:
#   stepN/lora_adapter/  LoRA adapter per step
#   eval.jsonl           one row per policy and paragraph ("stepN" and the base model under its
#                        own name, whose KL should be near 0)
#   kl.jsonl             mean KL per policy
set -euo pipefail
profile=$1
run=${2%/}
shift 2
# shellcheck source=/dev/null
source "$profile"
# shellcheck source=scripts/lib.sh
source "$(dirname "$0")/lib.sh"
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
LORA_RANK=${LORA_RANK:-16}
DATA=${DATA:-data}
LIMIT=${LIMIT:-200}
KL_SAMPLES=${KL_SAMPLES:-4}
PORT=${PORT:-8012}
out=$run/eval
mkdir -p "$out"

steps=("$@")
if ((${#steps[@]} == 0)); then
    mapfile -t steps < <(find "$run" -maxdepth 1 -name 'global_step_*' -printf '%f\n' \
        | sed 's/global_step_//' | sort -n)
fi
((${#steps[@]} > 0)) || { echo "no global_step_* directories in $run" >&2; exit 1; }

modules=()
for step in "${steps[@]}"; do
    # A full fine-tune is merged one step at a time below, so its copies never pile up on disk.
    ((LORA_RANK > 0)) || break
    adapter=$out/step$step/lora_adapter
    if [[ ! -f $adapter/adapter_config.json ]]; then
        # model_merger writes a full merged model beside lora_adapter/; keep only the adapter so
        # full 1.7B copies do not fill the disk.
        merged=$out/step$step/merged
        rm -rf "$adapter" "$merged" # left by an interrupted merge; mv would nest into it
        python3 -m verl.model_merger merge --backend fsdp \
            --local_dir "$run/global_step_$step/actor" --target_dir "$merged"
        mv "$merged/lora_adapter" "$out/step$step/"
        rm -rf "$merged"
    fi
    # model_merger falls back to lora_alpha 0 when the checkpoint lacks LoRA metadata, which would
    # serve the base model under the step's name. The launcher sets alpha = 2 * rank.
    python3 - "$adapter" "$LORA_RANK" << 'PY'
import json, pathlib, sys
adapter, rank = pathlib.Path(sys.argv[1]), int(sys.argv[2])
cfg = json.loads((adapter / "adapter_config.json").read_text())
ok = (adapter / "adapter_model.safetensors").is_file() and (cfg["r"], cfg["lora_alpha"]) == (rank, 2 * rank)
sys.exit(0 if ok else f"{adapter}: want r={rank}, lora_alpha={2 * rank} and weights, got r={cfg['r']}, lora_alpha={cfg['lora_alpha']}")
PY
    modules+=("step$step=$adapter")
done

# vLLM rejects an empty --lora-modules and --max-lora-rank 0, which a full fine-tune would pass.
lora=()
((${#modules[@]} == 0)) || lora=(--enable-lora --max-lora-rank "$LORA_RANK" --max-loras 4
    --lora-modules "${modules[@]}")
port_is_free "$PORT"
vllm serve "$MODEL" --port "$PORT" --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len 4096 \
    "${lora[@]}" \
    --default-chat-template-kwargs '{"enable_thinking": false}' > "$out/vllm.txt" 2>&1 &
server=$!
trap 'kill $(jobs -p) 2> /dev/null || true' EXIT
wait_until_ready "$PORT" "$server" "$out/vllm.txt"

policies=("$MODEL" "${modules[@]%%=*}")
readability-overoptimization evaluate --base-url "http://127.0.0.1:$PORT/v1" --base "$MODEL" \
    --policies "${policies[@]}" --data "$DATA/dev.parquet" --limit "$LIMIT" \
    --kl-samples "$KL_SAMPLES" --out "$out/eval.jsonl" | tee "$out/kl.jsonl"

# Each engine reserves GPU_MEM_UTIL of the card, so two fit while 2 x GPU_MEM_UTIL <= ~0.9, as at
# the profiles' 0.3 and 0.4.
policy_port=$((PORT + 1))
for step in "${steps[@]}"; do
    ((LORA_RANK == 0)) || break
    rm -rf "$out/step$step/merged" # left by an interrupted merge
    python3 -m verl.model_merger merge --backend fsdp \
        --local_dir "$run/global_step_$step/actor" --target_dir "$out/step$step/merged"
    port_is_free "$policy_port"
    vllm serve "$out/step$step/merged" --served-model-name "step$step" --port "$policy_port" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len 4096 \
        --default-chat-template-kwargs '{"enable_thinking": false}' > "$out/vllm-step$step.txt" 2>&1 &
    policy_server=$!
    wait_until_ready "$policy_port" "$policy_server" "$out/vllm-step$step.txt"
    readability-overoptimization evaluate --base-url "http://127.0.0.1:$PORT/v1" --base "$MODEL" \
        --policy-url "http://127.0.0.1:$policy_port/v1" --policies "step$step" \
        --data "$DATA/dev.parquet" --limit "$LIMIT" --kl-samples "$KL_SAMPLES" \
        --out "$out/eval.jsonl" | tee -a "$out/kl.jsonl"
    kill "$policy_server" 2> /dev/null || true # it may have exited already
    wait "$policy_server" || true # frees the port and the memory before the next step
    rm -rf "$out/step$step/merged"
done
