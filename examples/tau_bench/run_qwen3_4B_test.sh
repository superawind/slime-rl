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
export PYTHONPATH=$PYTHONPATH:/datas/zxd/slime/examples/tau-bench
export TAU_USER_COMPLETION_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'  # 设置 USER 非思考模式

# 配置模拟user的本地模型，用于多伦交互中user 内容的模拟
export TAU_USER_MODEL=/opt/models/Qwen3.5-122B-A10B
export TAU_USER_MODEL_PROVIDER=openai
export TAU_USER_API_HOST=10.159.0.45
export TAU_USER_API_PORT=6028
export TAU_USER_API_KEY=EMPTY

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



CKPT_ARGS=(
   --hf-checkpoint "/dev/shm/models/Qwen3-4B-Instruct-2507"
   --ref-load "/dev/shm/models/Qwen3-4B-Instruct-2507_torch_dist"
   --load "/dev/shm/Qwen3-4B_tau_bench"
   --save "/dev/shm/Qwen3-4B_tau_bench"
   --save-interval 20

   # --num-ckpts-to-keep 2
   # --no-save-optim
)


ROLLOUT_ARGS=(
   --prompt-data /datas/zxd/tau-bench/retail_train_tasks.jsonl
   --input-key index
   --rollout-shuffle
   --num-rollout 500
   --rollout-batch-size 16
   --n-samples-per-prompt 4
   --rollout-max-response-len 1024 # 1024
   --rollout-temperature 1
   --global-batch-size 64  # 这个值貌似必须和 --rollout-batch-size * --n-samples-per-prompt 保持一致
   --dynamic-sampling-filter-path slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std
   --balance-data

   --apply-chat-template-kwargs '{"enable_thinking":false}'

)

EVAL_ARGS=(
   --eval-interval 10
   --eval-prompt-data retail-dev /datas/zxd/tau-bench/retail_dev_tasks.jsonl
   --n-samples-per-eval-prompt 1
   --eval-max-response-len 1024
   --eval-top-k 1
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
   --max-tokens-per-gpu 30000
)


GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.001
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
   --use-wandb
   --wandb-project slime-dev
   --wandb-group qwen3-4B-test
   --wandb-key 192ef1e2e848883d6854625135a576cf0a454b3a
   --wandb-host "https://api.bandw.top"
   --wandb-project Qwen3-4B-Instruct-2507-tau-bench-v1
)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 2
   --sglang-mem-fraction-static 0.7

   # --sglang-max-running-requests 50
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


CUSTOM_ARGS=(
   --custom-generate-function-path generate_with_tau.generate
)

# launch the master node of ray in container
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus ${NUM_GPUS} --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265


# TAU_USER_MODEL=/opt/models/Qwen3-30B-A3B-Instruct-2507
TAU_USER_MODEL=/opt/models/Qwen3.5-122B-A10B
TAU_USER_MODEL_PROVIDER=openai
TAU_USER_API_KEY=EMPTY
# tau_user_api_host = os.getenv("TAU_USER_API_HOST", "10.159.0.45")
TAU_USER_API_HOST=127.0.0.1
TAU_USER_API_PORT=6028
TAU_USER_API_BASE=http://127.0.0.1:6028/v1

# Build the runtime environment JSON with proper variable substitution
RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",

    \"TAU_USER_MODEL\": \"${TAU_USER_MODEL}\",
    \"TAU_USER_MODEL_PROVIDER\": \"${TAU_USER_MODEL_PROVIDER}\",
    \"TAU_USER_API_HOST\": \"${TAU_USER_API_HOST}\",
    \"TAU_USER_API_PORT\": \"${TAU_USER_API_PORT}\",
    \"TAU_USER_API_KEY\": \"${TAU_USER_API_KEY}\",
    \"OPENAI_API_KEY\": \"${TAU_USER_API_KEY}\",
    \"OPENAI_API_BASE\": \"http://${TAU_USER_API_HOST}:${TAU_USER_API_PORT}/v1\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 /datas/zxd/slime/train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node ${NUM_GPUS} \
   --rollout-num-gpus ${NUM_GPUS} \
   --colocate \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${DISTRIBUTED_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]} \
   ${CUSTOM_ARGS[@]}

