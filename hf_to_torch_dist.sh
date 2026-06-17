cd /datas/zxd/slime
source scripts/models/qwen3-4B-Instruct-2507.sh

PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint /dev/shm/models/Qwen3-4B-Instruct-2507 \
    --save /dev/shm/models/Qwen3-4B-Instruct-2507_torch_dist