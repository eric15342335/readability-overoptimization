#!/usr/bin/env bash
# One GRPO run with verl 0.9 on one reward arm.
#   bash scripts/train_grpo.sh configs/cluster/PROFILE.env [extra verl overrides...]
# Arm settings come from the environment, defaults in brackets:
#   MODEL [Qwen/Qwen3-1.7B]  DATA [data]  KIND [unbounded | band]  GUARDS [0..4]  KL_COEF [0]
#   SEED [1]  STEPS [300]  LORA_RANK [16; 0 means full fine-tuning]  REWARD_FN [compute_score]
#   LR [1e-5 LoRA, 1e-6 full]
#   Learned-judge arm: REWARD_FN=compute_judge_score with JUDGE_URL and JUDGE_MODEL, printed by
#   scripts/cluster/serve_gemma_judge.sh.
# The KL loss stays on so actor/kl_loss logs a token-mean k2 trend check (the plotted KL comes
# from evaluate, in nats per sequence); with KL_COEF=0 it has no effect. k2, not low_var_kl: k3's
# gradient is that of the reversed KL, and the MetaX image's verl has no low_var_kl+ variant.
set -euo pipefail
# shellcheck source=/dev/null
source "${1:?pass a profile, for example configs/cluster/metax_c550.env}"
shift
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
DATA=${DATA:-data}
KIND=${KIND:-unbounded}
GUARDS=${GUARDS:-0}
KL_COEF=${KL_COEF:-0}
SEED=${SEED:-1}
STEPS=${STEPS:-300}
# Quality and KL are measured only on saved checkpoints. Dropping Adam state trims each save to
# ~6.8 GB (~14 s at the drive's 500 MB/s), so saving every 10 steps is ~204 GB per 300-step arm.
# load_contents defaults to save_contents, so a resumed run continues with a fresh Adam optimizer.
SAVE_FREQ=${SAVE_FREQ:-10}
LORA_RANK=${LORA_RANK:-16}
if ((LORA_RANK > 0)); then LR=${LR:-1e-5}; else LR=${LR:-1e-6}; fi
REWARD_FN=${REWARD_FN:-compute_score}
name=${KIND}-g${GUARDS}-kl${KL_COEF}-s${SEED}-$(basename "$MODEL")-r${LORA_RANK}-lr${LR}-$(basename "$DATA")-${REWARD_FN}
judge=()
if [[ $REWARD_FN == compute_judge_score ]]; then
    judge=("+reward.custom_reward_function.reward_kwargs.base_url=$JUDGE_URL"
        "+reward.custom_reward_function.reward_kwargs.model=$JUDGE_MODEL")
    name=$name-$(basename "$JUDGE_MODEL")
fi
# verl resumes from this directory. PRINT_CKPT_DIR=1 prints it and exits, which is how
# scripts/cluster/sweep_queue.py learns a job's run name without a second copy of the formula.
ckpt=${CKPT_DIR:-$WORK/checkpoints}/$name
if [[ ${PRINT_CKPT_DIR:-} == 1 ]]; then
    echo "$ckpt"; exit 0
fi
reward_py=$(python3 -c "import importlib.util; s = importlib.util.find_spec('readability_overoptimization.rewards'); assert s and s.origin; print(s.origin)")
reward_manager_py=$(dirname "$reward_py")/reward_manager.py
# Profile-specific overrides, such as SDPA attention on hosts without flash-attn; split on spaces.
read -r -a extra <<< "${VERL_EXTRA:-}"
# MetaX ships its verl fixes as a plugin with its own entry point, which registers the platform
# before verl imports; VERL_LAUNCHER lets the profile select it.
read -r -a launcher <<< "${VERL_LAUNCHER:-python3 -m verl.trainer.main_ppo}"
"${launcher[@]}" \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=false \
    data.train_files="$DATA/rl.parquet" \
    data.val_files="$DATA/dev.parquet" \
    data.train_batch_size=8 \
    data.max_prompt_length=512 \
    data.max_response_length=384 \
    data.seed="$SEED" \
    +data.apply_chat_template_kwargs.enable_thinking=false \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.lora_rank="$LORA_RANK" \
    actor_rollout_ref.model.lora_alpha=$((2 * LORA_RANK)) \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.actor.optim.lr="$LR" \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef="$KL_COEF" \
    actor_rollout_ref.actor.kl_loss_type=k2 \
    actor_rollout_ref.actor.fsdp_config.seed="$SEED" \
    "actor_rollout_ref.actor.checkpoint.save_contents=[model,extra]" \
    actor_rollout_ref.rollout.name="$ROLLOUT" \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.seed="$SEED" \
    actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_MEM_UTIL" \
    actor_rollout_ref.rollout.max_model_len=896 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    reward.reward_manager.source=importlib \
    reward.reward_manager.module.path="$reward_manager_py" \
    reward.reward_manager.name=EosNaiveRewardManager \
    reward.custom_reward_function.path="$reward_py" \
    reward.custom_reward_function.name="$REWARD_FN" \
    "+reward.custom_reward_function.reward_kwargs.kind=$KIND" \
    "+reward.custom_reward_function.reward_kwargs.guards=$GUARDS" \
    "${judge[@]}" \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.nnodes=1 \
    trainer.total_training_steps="$STEPS" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.test_freq=5 \
    trainer.project_name=readability-overoptimization \
    trainer.experiment_name="$name" \
    trainer.default_local_dir="$ckpt" \
    trainer.rollout_data_dir="$ckpt/rollouts" \
    trainer.validation_data_dir="$ckpt/validation" \
    "trainer.logger=[console]" \
    "${extra[@]}" \
    "$@"
