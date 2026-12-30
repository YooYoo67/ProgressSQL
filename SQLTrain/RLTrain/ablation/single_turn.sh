#!/usr/bin/env bash
set -eo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export SQLDATA_ROOT="${SQLDATA_ROOT:-${PROJECT_ROOT}/data/sqldata}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Coder-7B-Instruct}"
CKPT_ROOT="${CKPT_ROOT:-${PROJECT_ROOT}/checkpoints}"

# Table 3, "Single-turn RL": one SQL per rollout; format + execution + accuracy reward.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export VLLM_CUSTOM_ALL_REDUCE=0
export MASTER_PORT=31944
export VLLM_ATTENTION_BACKEND=XFORMERS
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export PYTHONPATH="${PROJECT_ROOT}/verl:${PROJECT_ROOT}/SQLTrain:${PROJECT_ROOT}/SQLTrain/RLTrain${PYTHONPATH:+:$PYTHONPATH}"

WORKING_DIR="${PROJECT_ROOT}/verl"
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}


project_name='SQL'
exp_name="${EXP_NAME:-single_turn}"
output_dir="${CKPT_ROOT}/$project_name/$exp_name"

# Paper settings (Table 4). ALGO=gspo gives the GSPO run of Table 14.
ALGO="${ALGO:-grpo}"
ROLLOUT_N="${ROLLOUT_N:-8}"
case "$ALGO" in
  grpo) ALGO_ARGS=(actor_rollout_ref.actor.policy_loss.loss_mode=vanilla
                   actor_rollout_ref.actor.clip_ratio=0.2) ;;
  gspo) ALGO_ARGS=(actor_rollout_ref.actor.policy_loss.loss_mode=gspo
                   actor_rollout_ref.actor.clip_ratio_low=0.0003
                   actor_rollout_ref.actor.clip_ratio_high=0.0004) ;;
  *) echo "ALGO must be grpo or gspo" >&2; exit 1 ;;
esac

python3 -m verl.trainer.main_ppo \
 algorithm.adv_estimator=grpo \
 actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
 data.train_files="${PROJECT_ROOT}/data/progresssql_rl_train.parquet" \
 data.val_files="${PROJECT_ROOT}/data/progresssql_rl_train.parquet"  \
 data.train_batch_size=64 \
 data.max_prompt_length=6000 \
 data.max_response_length=8192 \
 data.filter_overlong_prompts=True \
 data.prompt_key=prompt \
 data.truncation=left \
 custom_reward_function.name=compute_score \
 custom_reward_function.path="${PROJECT_ROOT}/SQLTrain/RLTrain/sql_rl_reward.py" \
 actor_rollout_ref.model.path="${MODEL_PATH}" \
 actor_rollout_ref.model.use_remove_padding=True \
 actor_rollout_ref.model.enable_gradient_checkpointing=True \
 actor_rollout_ref.actor.optim.lr=1e-6 \
 actor_rollout_ref.actor.ppo_mini_batch_size=16 \
 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
 actor_rollout_ref.actor.fsdp_config.param_offload=True \
 actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
 actor_rollout_ref.rollout.name=vllm \
 actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=3072 \
 actor_rollout_ref.rollout.max_num_batched_tokens=15000 \
 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
 actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
 actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
 actor_rollout_ref.rollout.val_kwargs.temperature=1.4 \
 actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
 +actor_rollout_ref.ref.model.path="${MODEL_PATH}" \
 actor_rollout_ref.ref.fsdp_config.param_offload=True \
 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
 critic.optim.lr=1e-5 \
 critic.ppo_micro_batch_size_per_gpu=4 \
 trainer.logger=['console','wandb'] \
 trainer.critic_warmup=0 \
 trainer.val_before_train=False \
 trainer.default_hdfs_dir=null \
 trainer.n_gpus_per_node=4 \
 trainer.nnodes=1 \
 trainer.max_actor_ckpt_to_keep=4 \
 trainer.save_freq=20 \
 trainer.test_freq=500 \
 trainer.project_name=$project_name \
 trainer.experiment_name=$exp_name \
 trainer.default_local_dir=$output_dir \
 trainer.total_epochs=1 \
 "${ALGO_ARGS[@]}" "$@" 2>&1 | tee "${exp_name}_$(date +%Y%m%d).log"
