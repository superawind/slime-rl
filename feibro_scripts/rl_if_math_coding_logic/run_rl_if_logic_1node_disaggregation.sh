#!/bin/bash

# Single-node train/rollout disaggregation:
#   - Train actor uses GPUs 0,1,2,3
#   - SGLang rollout uses GPUs 4,5,6,7

# for rerun the task
pkill -9 sglang
sleep 5
ray stop --force
pkill -9 ray
pkill -9 python
sleep 5
pkill -9 ray
pkill -9 python
sleep 5

set -ex

# will prevent ray from buffering stdout/stderr
export PYTHONBUFFERED=16

# Make the intended physical GPU order explicit for Ray placement.
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

# ============================================================
# Configuration - Modify these paths for your environment
# ============================================================
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"

# Model config - choose model size (modify for your model)
# For Qwen3-4B:
source "${PROJECT_DIR}/scripts/models/qwen3.5-4B.sh"


MODEL_NAME="Qwen3.5-4B"
DATA_DIR="/mnt/code/wangfei61/dataset/post_training_data/rl_data"
HF_CHECKPOINT="/opt/users/models/${MODEL_NAME}"                     # HuggingFace model for SGLang rollout
REF_CHECKPOINT="/opt/users/models/${MODEL_NAME}_torch_dist"          # Reference model (Megatron format)
TRAIN_CHECKPOINT="/mnt/code/wangfei61/models/${MODEL_NAME}-RL-IF-LOGIC"        # Training checkpoint save/load path
TRAIN_DATA="${DATA_DIR}/rl_if_logic_slmfmt_40k.jsonl"               # Training data
# EVAL_DATA="/datas/data/zebralogicbench_eval_200.jsonl"                 # Eval data (optional)
WANDB_KEY=e03b39deecdd780633be1083a4b387b8bdf17fe9
PROJECT_NAME="Slime-RL-IF-LOGIC"
EXPERIMENT_NAME="${PROJECT_NAME}-${MODEL_NAME}-disagrt-1node"

CKPT_ARGS=(
   --hf-checkpoint ${HF_CHECKPOINT}
   --ref-load ${REF_CHECKPOINT}
   --load ${TRAIN_CHECKPOINT}
   --save ${TRAIN_CHECKPOINT}
   --save-interval 50
   --no-save-optim
)

ROLLOUT_ARGS=(
   --prompt-data ${TRAIN_DATA}
   --input-key prompt
   --label-key label
   --metadata-key metadata
   --apply-chat-template
   --apply-chat-template-kwargs '{"enable_thinking":false}'
   --rollout-shuffle
   --custom-rm-path examples.rl_if_math_coding_logic.joint_reward.joint_reward
   --num-rollout 3000
   --rollout-batch-size 48
   --n-samples-per-prompt 16
   --rollout-max-prompt-len 4096
   --rollout-max-response-len 16384
   --rollout-temperature 1.0
   
   --num-steps-per-rollout 1
   # --global-batch-size 256
   --balance-data
)

EVAL_ARGS=(
   --eval-interval 50
   --eval-prompt-data ifbench ${DATA_DIR}/ifbench_test.jsonl zebralogicbench ${DATA_DIR}/zebralogicbench_eval_200.jsonl
   --n-samples-per-eval-prompt 1
   --eval-max-response-len 16384
   --eval-top-p 0.95
   --eval-temperature 0.6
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
   --max-tokens-per-gpu 9216

   # --log-probs-chunk-size 1024
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.01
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

   # --optimizer-cpu-offload
   # --overlap-cpu-optimizer-d2h-h2d
   # --use-precision-aware-optimizer
)

WANDB_ARGS=(
   # --use-wandb
   # --wandb-project slime-dev
   # --wandb-group qwen3-4B-test
   # --wandb-key ${WANDB_KEY}
)

SWANLAB_ARGS=(
   --use-swanlab
   --swanlab-project ${PROJECT_NAME}
   --swanlab-name ${EXPERIMENT_NAME}
)

SGLANG_ARGS=(
   --rollout-num-gpus 4
   --rollout-num-gpus-per-engine 2
   --sglang-mem-fraction-static 0.6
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
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

# Build the runtime environment JSON with proper variable substitution
RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/\",
    \"CUDA_VISIBLE_DEVICES\": \"${CUDA_VISIBLE_DEVICES}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 4 \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${SWANLAB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]}
