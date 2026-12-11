#!/usr/bin/env bash
# One training run on one GPU, so a multi-GPU node runs several at once. Detach it:
#   setsid nohup bash scripts/cluster/run_arm.sh PROFILE <device> <kind> <seed> \
#       > logs/arm.log 2>&1 < /dev/null &
# See docs/cluster.md#one-training-run-per-gpu-run_armsh.
set -euo pipefail
profile=${1:?pass a profile, for example configs/cluster/metax_c550.env}
device=${2:?pass a device index, for example 0}
kind=${3:?pass a reward arm: unbounded or band}
seed=${4:?pass a seed, for example 1}
cd "$(dirname "$0")/../.."
# shellcheck source=/dev/null
source "$profile"
# MACA_VISIBLE_DEVICES as well as CUDA_VISIBLE_DEVICES: the MetaX runtime reads its own name first.
export MACA_VISIBLE_DEVICES=$device CUDA_VISIBLE_DEVICES=$device
# Gives this training run its own weight-sync socket: docs/cluster.md#weight-sync-socket-patch.
export VERL_ZMQ_TAG=-card$device
export MODEL=${MODEL:-$RAM_DIR/Qwen3-1.7B} DATA=${DATA:-data}
export KIND=$kind SEED=$seed
export STEPS=${STEPS:-300} SAVE_FREQ=${SAVE_FREQ:-10}
export GUARDS=${GUARDS:-0} KL_COEF=${KL_COEF:-0}
export N_GPUS=1 LORA_RANK=${LORA_RANK:-0}
exec bash scripts/train_grpo.sh "$profile"
