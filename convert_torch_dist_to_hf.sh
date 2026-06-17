
cd /datas/zxd/slime
source scripts/models/qwen3-4B-Instruct-2507.sh


PYTHONPATH=/root/Megatron-LM python tools/convert_torch_dist_to_hf.py \
  --input-dir /dev/shm/Qwen3-4B_slime2/iter_0001199 \
  --output-dir /dev/shm/Qwen3-4B-Iter-1200steps \
  --origin-hf-dir /dev/shm/models/Qwen3-4B-Instruct-2507