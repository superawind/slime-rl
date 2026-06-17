"""
Re-pack dense model checkpoint after merge_original_visual_into_hf.

merge_original_visual_into_hf hard-links entire shard files from the original
model. Those shards may contain both visual AND language weights, but the
merged weight_map only references the visual subset from them. This causes the
output directory to be much larger than the actual tensor data (e.g. 12 GB
instead of 8.8 GB).

This script reads only the tensors referenced in weight_map, re-saves them
into clean safetensors shards, and copies config/tokenizer files — producing
an output whose size matches the actual tensor data.

For MoE models, use convert_unfused_to_fused.py instead.

Usage:
    python tools/convert_unfused_to_fused_dense.py \\
        --input-dir  /path/to/merged-hf-checkpoint \\
        --output-dir /path/to/final-output \\
        --original-model-dir /path/to/original-hf-model   # optional
"""

import argparse
import json
import os
import re
import shutil
import sys

from safetensors.torch import load_file, save_file


CONFIG_FILES = [
    "config.json",
    "configuration.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
]

EXPERT_PATTERN = re.compile(
    r"^model\.language_model\.layers\.\d+\.mlp\.experts\.\d+\."
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Re-pack dense model checkpoint: read only weight_map tensors, re-save into clean shards."
    )
    parser.add_argument("--input-dir", type=str, required=True,
                        help="Path to merged HF checkpoint directory")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Path to output directory")
    parser.add_argument("--original-model-dir", type=str, default=None,
                        help="Path to original HF model directory, used to recover missing weights (e.g. MTP) and config files")
    parser.add_argument("--max-shard-size-gb", type=float, default=5.0,
                        help="Max shard size in GB (default: 5)")
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir
    original_model_dir = args.original_model_dir
    max_shard_size = int(args.max_shard_size_gb * 1024 * 1024 * 1024)

    index_path = os.path.join(input_dir, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        print(f"ERROR: {index_path} not found", file=sys.stderr)
        sys.exit(1)

    with open(index_path) as f:
        index_data = json.load(f)
    weight_map = index_data["weight_map"]

    # Guard: refuse to process MoE checkpoints
    for weight_name in weight_map:
        if EXPERT_PATTERN.match(weight_name):
            print(
                "ERROR: per-expert weights detected — this is a MoE checkpoint.\n"
                "       Use convert_unfused_to_fused.py instead.",
                file=sys.stderr,
            )
            sys.exit(1)

    print(f"Dense model detected. {len(weight_map)} weights in weight_map.")

    # If original model dir is provided, detect missing weights and recover them
    missing_weights = {}
    if original_model_dir:
        orig_index_path = os.path.join(original_model_dir, "model.safetensors.index.json")
        if os.path.isfile(orig_index_path):
            with open(orig_index_path) as f:
                orig_index = json.load(f)
            orig_weight_map = orig_index.get("weight_map", {})
            orig_keys = set(orig_weight_map.keys())
            merged_keys = set(weight_map.keys())
            missing_keys = orig_keys - merged_keys

            if missing_keys:
                print(f"\nFound {len(missing_keys)} weights in original model but missing from merged checkpoint:")
                for k in sorted(missing_keys):
                    print(f"  {k}")

                # Load missing weights from original model
                missing_shard_files = sorted(set(orig_weight_map[k] for k in missing_keys))
                print(f"\nLoading {len(missing_shard_files)} shard files from original model to recover missing weights...")
                for shard_file in missing_shard_files:
                    shard_path = os.path.join(original_model_dir, shard_file)
                    print(f"  Loading {shard_file}...")
                    orig_shard = load_file(shard_path)
                    for k in missing_keys:
                        if orig_weight_map[k] == shard_file and k in orig_shard:
                            missing_weights[k] = orig_shard[k]
                    del orig_shard

                print(f"Recovered {len(missing_weights)} missing weights from original model.")
            else:
                print("No missing weights detected compared to original model.")

    # Collect which shard files to load
    shard_files = sorted(set(weight_map.values()))
    print(f"Loading {len(shard_files)} shard files...")

    shard_data = {}
    for shard_file in shard_files:
        shard_path = os.path.join(input_dir, shard_file)
        print(f"  Loading {shard_file}...")
        shard_data[shard_file] = load_file(shard_path)

    # Read only the tensors referenced in weight_map
    all_weights = {}
    for wname, shard_file in weight_map.items():
        all_weights[wname] = shard_data[shard_file][wname]

    # Free shard_data
    del shard_data

    # Add recovered missing weights
    all_weights.update(missing_weights)
    del missing_weights

    print(f"Total {len(all_weights)} tensors to save.")

    # Save into clean shards
    os.makedirs(output_dir, exist_ok=True)

    shards = []
    current_shard = {}
    current_size = 0

    for wname in sorted(all_weights.keys()):
        tensor = all_weights[wname]
        tensor_size = tensor.numel() * tensor.element_size()

        if current_size + tensor_size > max_shard_size and current_shard:
            shards.append(current_shard)
            current_shard = {}
            current_size = 0

        current_shard[wname] = tensor
        current_size += tensor_size

    if current_shard:
        shards.append(current_shard)

    new_weight_map = {}
    total_size = 0

    for i, shard in enumerate(shards):
        if len(shards) == 1:
            shard_name = "model.safetensors"
        else:
            shard_name = f"model-{i+1:05d}-of-{len(shards):05d}.safetensors"

        shard_path = os.path.join(output_dir, shard_name)
        print(f"Saving {shard_name} ({len(shard)} tensors)...")
        save_file(shard, shard_path)

        for wname, tensor in shard.items():
            new_weight_map[wname] = shard_name
            total_size += tensor.numel() * tensor.element_size()

    # Save new index
    new_index = {
        "metadata": {"total_size": total_size},
        "weight_map": new_weight_map,
    }
    with open(os.path.join(output_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(new_index, f, indent=2)

    print(f"\nSaved {len(shards)} shards, {len(new_weight_map)} weights, "
          f"{total_size / 1024**3:.2f} GB total tensor data.")

    # Copy config files
    for fname in CONFIG_FILES:
        dst = os.path.join(output_dir, fname)
        src = os.path.join(input_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"Copied {fname} (from input)")
        elif original_model_dir:
            src_orig = os.path.join(original_model_dir, fname)
            if os.path.exists(src_orig):
                shutil.copy2(src_orig, dst)
                print(f"Copied {fname} (from original model)")

    print(f"\nDone! Output saved to {output_dir}")


if __name__ == "__main__":
    main()
