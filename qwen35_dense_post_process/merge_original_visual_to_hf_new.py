import argparse
import json
import os
import shutil
from pathlib import Path


INDEX_FILENAME = "model.safetensors.index.json"


def _load_index(model_dir: str) -> dict:
    index_path = Path(model_dir) / INDEX_FILENAME
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing index file: {index_path}")
    with open(index_path) as f:
        return json.load(f)


def _ensure_empty_output_dir(output_dir: Path, force: bool) -> None:
    if output_dir.exists():
        if not force:
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)


def _copy_regular_assets(src_dir: Path, dst_dir: Path) -> None:
    for entry in src_dir.iterdir():
        if entry.name == INDEX_FILENAME or entry.name.endswith(".safetensors"):
            continue
        dst = dst_dir / entry.name
        if entry.is_dir():
            shutil.copytree(entry, dst, dirs_exist_ok=True)
        elif entry.is_file():
            shutil.copy2(entry, dst)


def _link_or_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _reserve_output_filename(filename: str, used_names: set[str]) -> str:
    if filename not in used_names:
        used_names.add(filename)
        return filename

    stem, suffix = os.path.splitext(filename)
    candidate = f"{stem}.orig_visual{suffix}"
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate

    idx = 1
    while True:
        candidate = f"{stem}.orig_visual_{idx:03d}{suffix}"
        if candidate not in used_names:
            used_names.add(candidate)
            return candidate
        idx += 1


def _copy_referenced_shards(
    src_dir: Path,
    dst_dir: Path,
    filenames: set[str],
    used_names: set[str],
    allow_missing_shards: bool,
) -> dict[str, str]:
    rename_map = {}
    for filename in sorted(filenames):
        src = src_dir / filename
        dst_name = _reserve_output_filename(filename, used_names)
        rename_map[filename] = dst_name
        if src.is_file():
            _link_or_copy_file(src, dst_dir / dst_name)
        elif not allow_missing_shards:
            raise FileNotFoundError(f"Missing shard file referenced by index: {src}")
        else:
            print(f"[warn] Missing shard file, keep index reference only: {src}")
    return rename_map


def _estimate_merged_total_size(
    original_index: dict,
    converted_index: dict,
) -> int | None:
    original_total = original_index.get("metadata", {}).get("total_size")
    converted_total = converted_index.get("metadata", {}).get("total_size")
    if original_total is None and converted_total is None:
        return None
    if original_total is None:
        return converted_total
    if converted_total is None:
        return original_total
    # The original model already contains the visual tower, while the converted
    # model is the non-visual round-trip result. In practice the merged model's
    # byte size should be close to the larger of the two.
    return max(int(original_total), int(converted_total))


def merge_original_visual_into_hf(
    original_hf_dir: str,
    converted_hf_dir: str,
    output_dir: str,
    *,
    force: bool = False,
    allow_missing_shards: bool = False,
) -> Path:
    original_hf_dir = str(Path(original_hf_dir).resolve())
    converted_hf_dir = str(Path(converted_hf_dir).resolve())
    output_dir_path = Path(output_dir).resolve()

    original_index = _load_index(original_hf_dir)
    converted_index = _load_index(converted_hf_dir)

    original_weight_map = dict(original_index.get("weight_map", {}))
    converted_weight_map = dict(converted_index.get("weight_map", {}))

    # Collect weights from original model that are missing in the converted checkpoint.
    # This includes model.visual.* (dropped during HF→torch_dist) and mtp.* (not
    # saved during training), among any other keys the round-trip may have lost.
    converted_keys = set(converted_weight_map.keys())
    missing_weight_map = {k: v for k, v in original_weight_map.items() if k not in converted_keys}
    if not missing_weight_map:
        raise ValueError(f"No missing weights to merge from {original_hf_dir}")

    output_dir_path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_empty_output_dir(output_dir_path, force=force)

    original_dir = Path(original_hf_dir)
    converted_dir = Path(converted_hf_dir)

    _copy_regular_assets(converted_dir, output_dir_path)
    _copy_regular_assets(original_dir, output_dir_path)

    used_output_filenames: set[str] = set()

    converted_rename_map = _copy_referenced_shards(
        converted_dir,
        output_dir_path,
        set(converted_weight_map.values()),
        used_output_filenames,
        allow_missing_shards,
    )
    original_visual_rename_map = _copy_referenced_shards(
        original_dir,
        output_dir_path,
        set(missing_weight_map.values()),
        used_output_filenames,
        allow_missing_shards,
    )

    merged_weight_map = {}
    for key, filename in converted_weight_map.items():
        merged_weight_map[key] = converted_rename_map[filename]
    for key, filename in missing_weight_map.items():
        merged_weight_map[key] = original_visual_rename_map[filename]

    merged_index = {
        "metadata": {
            "total_size": _estimate_merged_total_size(original_index, converted_index),
        },
        "weight_map": merged_weight_map,
    }

    with open(output_dir_path / INDEX_FILENAME, "w") as f:
        json.dump(merged_index, f, indent=2)

    print(
        f"Merged {len(missing_weight_map)} missing weights (visual, mtp, etc.) into "
        f"{len(converted_weight_map)} converted weights. "
        f"Output saved to {output_dir_path}"
    )
    return output_dir_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge model.visual.* weights from an original HF model back into a torch_dist-converted HF model."
    )
    parser.add_argument("--original-hf-dir", required=True, help="Original HF model directory containing model.visual.*")
    parser.add_argument(
        "--converted-hf-dir",
        required=True,
        help="HF model directory produced from torch_dist, which is missing model.visual.*",
    )
    parser.add_argument("--output-dir", required=True, help="Output directory for the merged HF model")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite output directory if it exists")
    parser.add_argument(
        "--allow-missing-shards",
        action="store_true",
        help="Allow shard files referenced by index.json to be missing. Useful when validating with config-only model dirs.",
    )
    args = parser.parse_args()

    merge_original_visual_into_hf(
        args.original_hf_dir,
        args.converted_hf_dir,
        args.output_dir,
        force=args.force,
        allow_missing_shards=args.allow_missing_shards,
    )


if __name__ == "__main__":
    main()
