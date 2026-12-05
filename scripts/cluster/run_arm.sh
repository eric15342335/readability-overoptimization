#!/usr/bin/env bash
# One sweep arm on one device, so a multi-GPU node runs several arms at once:
#   bash scripts/cluster/run_arm.sh configs/cluster/PROFILE.env <device> <kind> <seed>
# Each arm trains on its own card as an independent single-GPU job, which beats one data-parallel
# job across all cards: the arms differ only in reward and seed, and nothing has to be synchronised.
#
# Three at a time was the limit while the profile offloaded parameters and optimizer state to host
# RAM. The limit is host RAM, not GPU memory: a run held about 150 GB, Ray kills workers at 95% of
# the container's 699 GB, and four runs crossed that about 18 minutes in, once Adam's moment buffers
# and every reward worker had materialised. Four did not run slowly, it did not run: no run of the
# four logged a single completed step in those 18 minutes, the progress bars all reading ?it/s, and
# Ray then killed three of them. Whether four fits now that the offload flags are gone has not been
# tested; raise it only with /sys/fs/cgroup/memory.current in view, and read a run that logs no step
# as this same failure rather than as a slow start.
#
# Detach it, or the run dies with the ssh session that started it:
#   setsid nohup bash scripts/cluster/run_arm.sh PROFILE 0 unbounded 1 > logs/arm.log 2>&1 &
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
# Gives this arm its own weight-sync socket; provision.sh's zmq_tag step explains why.
export VERL_ZMQ_TAG=-card$device
export MODEL=${MODEL:-$RAM_DIR/Qwen3-1.7B} DATA=${DATA:-data}
export KIND=$kind SEED=$seed
export STEPS=${STEPS:-300} SAVE_FREQ=${SAVE_FREQ:-10}
export GUARDS=${GUARDS:-0} KL_COEF=${KL_COEF:-0}
export N_GPUS=1 LORA_RANK=${LORA_RANK:-0}
exec bash scripts/train_grpo.sh "$profile"
