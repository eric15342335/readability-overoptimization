#!/usr/bin/env bash
# Evaluate the saved checkpoints of one GRPO run on development paragraphs: KL to pi_0 and rewrites
# ready for `describe` and `judge`.
#   bash scripts/eval_checkpoints.sh configs/cluster/PROFILE.env RUN_DIR [STEP ...]
# RUN_DIR is the run's trainer.default_local_dir ($WORK/checkpoints/NAME), holding global_step_N/.
# Without STEP arguments every saved step is evaluated. Environment, defaults in brackets:
#   MODEL [Qwen/Qwen3-1.7B, must match the run]  LORA_RANK [16]  DATA [data]  LIMIT [200]
#   KL_SAMPLES [4]  PORT [8012]
# Writes RUN_DIR/eval/stepN/lora_adapter/ per step, RUN_DIR/eval/eval.jsonl (one row per policy and
# paragraph; policies are "stepN" and the base model under its own name, whose KL should be near 0)
# and RUN_DIR/eval/kl.jsonl (mean KL per policy).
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
    adapter=$out/step$step/lora_adapter
    if [[ ! -f $adapter/adapter_config.json ]]; then
        # model_merger writes the full merged model next to lora_adapter/; only the adapter is
        # kept, since a full 1.7B copy per checkpoint would fill the disk.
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

port_is_free "$PORT"
vllm serve "$MODEL" --port "$PORT" --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len 4096 \
    --enable-lora --max-lora-rank "$LORA_RANK" --max-loras 4 --lora-modules "${modules[@]}" \
    --default-chat-template-kwargs '{"enable_thinking": false}' > "$out/vllm.txt" 2>&1 &
server=$!
trap 'kill "$server" 2> /dev/null || true' EXIT
wait_until_ready "$PORT" "$server" "$out/vllm.txt"

policies=("$MODEL")
for step in "${steps[@]}"; do policies+=("step$step"); done
readability-overoptimization evaluate --base-url "http://127.0.0.1:$PORT/v1" --base "$MODEL" \
    --policies "${policies[@]}" --data "$DATA/dev.parquet" --limit "$LIMIT" \
    --kl-samples "$KL_SAMPLES" --out "$out/eval.jsonl" | tee "$out/kl.jsonl"
