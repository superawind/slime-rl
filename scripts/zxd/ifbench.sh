# for rerun the task
pkill -9 sglang
sleep 3
ray stop --force
pkill -9 ray
pkill -9 python
sleep 3
pkill -9 ray
pkill -9 python
source "${REPO_ROOT}/scripts/models/qwen3-4B.sh"
CKPT_ARGS=(
  --hf-checkpoint "${MODEL_DIR}"
  --ref-load "${REF_DIR}"
  --save "${SAVE_DIR}"
  --save-interval 20
)
ROLLOUT_ARGS=(
  --prompt-data "/mnt/code/zhaoxudong03/RL/verl/datas/ifbench/IF_multi_constraints_upto5_filter_slime.jsonl"
  --input-key input
  --metadata-key metadata
  --apply-chat-template
  --rollout-shuffle
  --rm-type ifbench
  --num-epoch 3
  --rollout-batch-size 16
  --n-samples-per-prompt 4
  --rollout-max-response-len 512
  --rollout-temperature 0.8
  --global-batch-size 64
  --balance-data
)
GRPO_ARGS=(
  --advantage-estimator grpo
  --use-kl-loss
  --kl-loss-coef 0.00
  --kl-loss-type low_var_kl
  --entropy-coef 0.00
  --eps-clip 0.2
  --eps-clip-high 0.28
)
PERF_ARGS=(
  --tensor-model-parallel-size 2
   --sequence-parallel

  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 8
  --expert-tensor-parallel-size 1

  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu 8192
)
OPTIMIZER_ARGS=(
  --optimizer adam
  --lr 1e-6
  --lr-decay-style constant
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98
)

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine 1
  --sglang-mem-fraction-static 0.7
)
MISC_ARGS=(
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
)
ray stop --force || true
pkill -f sglang || true
ray start \
  --head \
  --node-ip-address "${MASTER_ADDR}" \
  --num-gpus "${NUM_GPUS}" \
  --disable-usage-stats \
  --dashboard-host=0.0.0.0 \
  --dashboard-port=8265
RUNTIME_ENV_JSON="$(cat <<EOF
{
  "env_vars": {
    "PYTHONPATH": "${REPO_ROOT}",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1"
  }
}
EOF
)"
ray job submit --address="http://${MASTER_ADDR}:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 "${REPO_ROOT}/train.py" \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node "${NUM_GPUS}" \
  --colocate \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${GRPO_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${PERF_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${MISC_ARGS[@]}"