#!/bin/bash

# for rerun the task
pkill -9 sglang
sleep 3
ray stop --force
pkill -9 ray
pkill -9 python
sleep 3
pkill -9 ray
pkill -9 python

set -ex

# will prevent ray from buffering stdout/stderr
export PYTHONBUFFERED=16

# export TAU_USER_MODEL=/opt/models/Qwen3.5-122B-A10B
# export TAU_USER_MODEL_PROVIDER=openai
# export TAU_USER_API_HOST=10.159.0.45
# export TAU_USER_API_PORT=6027
# export TAU_USER_API_KEY=EMPTY

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

if command -v nvidia-smi >/dev/null 2>&1; then
    DETECTED_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
else
    DETECTED_GPUS=0
fi
NUM_GPUS=${NUM_GPUS:-${DETECTED_GPUS}}
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -le 0 ]; then
    NUM_GPUS=8
fi
echo "NUM_GPUS: $NUM_GPUS"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "/datas/zxd/slime/scripts/models/qwen3-4B-Instruct-2507.sh"

# CKPT_ARGS=(
#    --hf-checkpoint /root/Qwen3-4B
#    #--hf-checkpoint /root/Qwen3-4B-FP8
#    --ref-load /root/Qwen3-4B_torch_dist
#    --load /root/Qwen3-4B_slime/
#    --save /root/Qwen3-4B_slime/
#    --save-interval 20
# )

# ROLLOUT_ARGS=(
#    --prompt-data /root/dapo-math-17k/dapo-math-17k.jsonl
#    --input-key prompt
#    --label-key label
#    --apply-chat-template
#    --rollout-shuffle
#    --rm-type deepscaler
#    --num-rollout 3000
#    --rollout-batch-size 32
#    --n-samples-per-prompt 8
#    --rollout-max-response-len 8192
#    --rollout-temperature 1

#    --global-batch-size 256
#    --balance-data
# )

CKPT_ARGS=(
   --hf-checkpoint "/dev/shm/models/Qwen3-4B-Instruct-2507"
   --ref-load "/dev/shm/models/Qwen3-4B-Instruct-2507_torch_dist"
   --load "/dev/shm/Qwen3-4B_slime2"
   --save "/dev/shm/Qwen3-4B_slime2"
   --save-interval 200
)

# ROLLOUT_ARGS=(
#    --prompt-data /datas/zxd/IF_multi_constraints_upto5_filter_slime.jsonl
#    --input-key prompt
#    --metadata-key metadata
#    --apply-chat-template
#    --rollout-shuffle

#    # DAPO-style reward
#    --rm-type ifbench

#    --num-rollout 100
#    --rollout-batch-size 16
#    --n-samples-per-prompt 8
#    --rollout-max-response-len 2048
#    --rollout-temperature 1

#    # --apply-chat-template-kwargs '{"enable_thinking":false}'


#    # DAPO-style dynamic sampling
#    # --over-sampling-batch-size 64
#    # --dynamic-sampling-filter-path slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std

#    --num-steps-per-rollout 1 # 非1 时存在问题，sglang 停止不动
#    --global-batch-size 128
#    --balance-data
# )

# EVAL_ARGS=(
#    --eval-interval 20
#    --eval-prompt-data /root/aime-2024/aime-2024.jsonl
#    --n-samples-per-eval-prompt 16
#    --eval-max-response-len 16384
#    --eval-top-p 1
# )

# EVAL_ARGS=(
#    --eval-interval 20
#    --eval-prompt-data /datas/zxd/IFBench_eval_for_slime.jsonl
#    --n-samples-per-eval-prompt 8
#    # --n-samples-per-eval-prompt 16
#    --eval-max-response-len 4096
#    --eval-top-p 1
# )

# PERF_ARGS=(
#    --tensor-model-parallel-size 2
#    --sequence-parallel
#    --pipeline-model-parallel-size 2
#    --context-parallel-size 1
#    --expert-model-parallel-size 1
#    --expert-tensor-parallel-size 1

#    --recompute-granularity full
#    --recompute-method uniform
#    --recompute-num-layers 1

#    # --micro-batch-size 1
#    --use-dynamic-batch-size
#    --max-tokens-per-gpu 9216
# )


ROLLOUT_ARGS=(
   --prompt-data /datas/zxd/IF_multi_constraints_upto5_filter_slime.jsonl
   --input-key prompt
   --label-key label
   --metadata-key metadata
   --apply-chat-template
   --rollout-shuffle

   --num-rollout 3000
   --rollout-batch-size 32
   --n-samples-per-prompt 8
   --rollout-max-response-len 4096
   --rollout-temperature 1
   --rollout-top-p 0.95
   

   --global-batch-size 256
   --balance-data
)

EVAL_ARGS=(
   --eval-interval 10
   --eval-prompt-data ifbench /datas/zxd/IFBench_eval_for_slime.jsonl
   --n-samples-per-eval-prompt 4
   --eval-max-response-len 16384 # 增大，16384, 设置 kl_loss_coef 为 0.001 观察效果
   --eval-top-p 0.95
   # --eval-temperature 0.6

   # --skip-eval-before-train
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   # --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 24000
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

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

WANDB_ARGS=(
   # --use-wandb
   # --wandb-project slime-dev
   # --wandb-group qwen3-4B-test
   # --wandb-key 192ef1e2e848883d6854625135a576cf0a454b3a
   # --wandb-host "https://api.bandw.top"
)

# 如果如果你发现 reward 还能涨但 KL 漂得快，降 LR 往往很有效。 设置use-kl-loss，但是 kl_loss_coef 为0，没起到 loss = loss + args.kl_loss_coef * kl_loss 作用

# PROJECT_NAME='Qwen3-4B-RL'
# EXPERIMENT_NAME='Qwen3-4B-RL-IF'
# SWANLAB_KEY='QV0Q6qG6dhGHkUNGkXauo'

# SWANLAB_ARGS=(
#    --use-swanlab
#    --swanlab-project ${PROJECT_NAME}
#    --swanlab-name ${EXPERIMENT_NAME}
# )



SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 2
   --sglang-mem-fraction-static 0.7

   --sglang-max-running-requests 50
)

MISC_ARGS=(
   # default dropout in megatron is 0.1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # need to comment this when using model with MLA
   --attention-backend flash
)

# launch the master node of ray in container
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus ${NUM_GPUS} --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

# Build the runtime environment JSON with proper variable substitution
RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node ${NUM_GPUS} \
   --colocate \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]}
