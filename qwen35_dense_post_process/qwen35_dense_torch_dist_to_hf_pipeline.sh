#!/bin/bash
set -ex

ORIGIN_HF_DIR=/opt/users/models/Qwen3.5-4B
TORCH_DIST_DIR=/opt/users/models/Qwen3.5-4B-RL-IF-LOGIC/iter_0000399
HF_DIR=/opt/users/models/Qwen3.5-4B-RL-IF-LOGIC-ckpt400-hf

SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
SLIME_DIR=$(dirname "$SCRIPT_DIR")

# Intermediate directories (auto-cleaned at the end)
HF_DIR_CONVERTED=${HF_DIR}_tmp_converted
HF_DIR_MERGED=${HF_DIR}_tmp_merged

# Step 1: torch_dist -> HF (language weights only, no visual/mtp)
python ${SLIME_DIR}/tools/convert_torch_dist_to_hf_parallel.py \
    --input-dir ${TORCH_DIST_DIR} \
    --output-dir ${HF_DIR_CONVERTED} \
    --origin-hf-dir ${ORIGIN_HF_DIR} \
    --load-max-workers 4 \
    --save-max-workers 16

# Step 2: Merge missing weights (visual + mtp) from original model
python ${SCRIPT_DIR}/merge_original_visual_to_hf_new.py \
    --original-hf-dir ${ORIGIN_HF_DIR} \
    --converted-hf-dir ${HF_DIR_CONVERTED} \
    --output-dir ${HF_DIR_MERGED}

# Step 3: Re-pack into clean shards (remove redundant data from hard-linked shard files)
python ${SCRIPT_DIR}/convert_unfused_to_fused_dense.py \
    --input-dir ${HF_DIR_MERGED} \
    --output-dir ${HF_DIR} \
    --original-model-dir ${ORIGIN_HF_DIR}

# Cleanup intermediate directories
rm -rf ${HF_DIR_CONVERTED} ${HF_DIR_MERGED}

echo "Done! Final output: ${HF_DIR}"