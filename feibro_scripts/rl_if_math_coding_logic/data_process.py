#!/usr/bin/env python3
"""Find bad rows in mixed IF / math / coding / logic RL training data.

Validates against the assumptions used by
    --custom-rm-path examples.rl_if_math_coding_logic.joint_reward.joint_reward

which dispatches to:
    if   -> examples.if_bench.if_bench_reward.if_bench_reward
    math -> examples.math_rl.math_reward.math_reward
    code -> examples.coding_rl.coding_reward.coding_reward
    guru_rl -> examples.guru_rl.guru_rl_reward.guru_rl_reward
    nemotron_rl_reasoning_gym -> examples.nemotron_rl_reasoning_gym.reasoning_gym_reward.reasoning_gym_reward
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


SUPPORTED_DATA_TYPES = {
    "if",
    "math",
    "code",
    "guru_rl",
    "nemotron_rl_reasoning_gym",
}


@dataclass
class BadSample:
    line_number: int
    zero_based_index: int
    reasons: list[str]
    data_type: str | None
    sample_id: Any
    label_preview: str
    ground_truth_preview: str
    record: dict[str, Any] | None


def read_jsonl(file_path: str) -> list[dict[str, Any]]:
    data_list: list[dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data_list.append(json.loads(line))
    return data_list


def write_jsonl(data: list[dict[str, Any]], jsonl_path: str) -> None:
    path = Path(jsonl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _preview(value: Any, limit: int = 160) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except TypeError:
            text = repr(value)
    text = text.replace("\n", "\\n")
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _is_non_empty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return value != ""


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _sample_id(record: dict[str, Any], metadata: Any) -> Any:
    if isinstance(metadata, dict):
        for key in ("uuid", "source_index", "index", "id"):
            if key in metadata:
                return metadata[key]
        extra_info = metadata.get("extra_info")
        if isinstance(extra_info, dict):
            for key in ("index", "id"):
                if key in extra_info:
                    return extra_info[key]
    for key in ("uuid", "id", "index"):
        if key in record:
            return record[key]
    return None


# ---------------------------------------------------------------------------
# Prompt validation (shared by all data types)
# ---------------------------------------------------------------------------

def _validate_prompt(prompt: Any) -> Iterable[str]:
    if isinstance(prompt, str):
        if not prompt.strip():
            yield "prompt is an empty string"
        return

    if not isinstance(prompt, list):
        yield f"prompt must be a string or a list of messages, got {type(prompt).__name__}"
        return

    if not prompt:
        yield "prompt message list is empty"
        return

    for i, message in enumerate(prompt):
        if not isinstance(message, dict):
            yield f"prompt[{i}] must be a dict, got {type(message).__name__}"
            continue

        role = message.get("role")
        if not isinstance(role, str) or not role.strip():
            yield f"prompt[{i}].role must be a non-empty string"

        if "content" not in message:
            yield f"prompt[{i}] is missing content"
            continue

        content = message["content"]
        if isinstance(content, str):
            if not content.strip():
                yield f"prompt[{i}].content is an empty string"
        elif isinstance(content, list):
            for j, segment in enumerate(content):
                if not isinstance(segment, dict):
                    yield f"prompt[{i}].content[{j}] must be a dict, got {type(segment).__name__}"
        else:
            yield (
                f"prompt[{i}].content has unsupported type {type(content).__name__}; "
                "expected str or list of dicts"
            )


# ---------------------------------------------------------------------------
# Per-data-type validation
# ---------------------------------------------------------------------------

def _validate_if(metadata: dict[str, Any]) -> Iterable[str]:
    instruction_id_list = metadata.get("instruction_id_list")
    if instruction_id_list is None:
        yield "if_bench_reward will raise KeyError: metadata['instruction_id_list'] is missing"
        return
    if not isinstance(instruction_id_list, list):
        yield f"metadata['instruction_id_list'] must be a list, got {type(instruction_id_list).__name__}"
        return
    if not instruction_id_list:
        yield "metadata['instruction_id_list'] is an empty list"

    instruction_kwargs = metadata.get("instruction_kwargs")
    if instruction_kwargs is None:
        yield "if_bench_reward will raise KeyError: metadata['instruction_kwargs'] is missing"
        return
    if not isinstance(instruction_kwargs, list):
        yield f"metadata['instruction_kwargs'] must be a list, got {type(instruction_kwargs).__name__}"
        return

    if isinstance(instruction_id_list, list) and isinstance(instruction_kwargs, list):
        if len(instruction_id_list) != len(instruction_kwargs):
            yield (
                f"len(instruction_id_list)={len(instruction_id_list)} != "
                f"len(instruction_kwargs)={len(instruction_kwargs)}; "
                "if_bench_reward will raise AssertionError"
            )


def _validate_math(record: dict[str, Any], metadata: dict[str, Any]) -> Iterable[str]:
    label = record.get("label")
    metadata_label = metadata.get("label")

    has_valid = False
    for val in (label, metadata_label):
        if isinstance(val, (str, int, float)) and str(val).strip():
            has_valid = True
            break

    if not has_valid:
        yield (
            "math_reward will raise ValueError: sample.label and metadata['label'] "
            "are both missing, non-string, or empty"
        )


def _validate_code(metadata: dict[str, Any]) -> Iterable[str]:
    test_cases = metadata.get("test_cases")
    if test_cases is None:
        yield "metadata['test_cases'] is missing; coding_reward returns 0.0"
        return
    if not isinstance(test_cases, list):
        yield f"metadata['test_cases'] must be a list, got {type(test_cases).__name__}"
        return
    if not test_cases:
        yield "metadata['test_cases'] is an empty list; coding_reward returns 0.0"

    language = metadata.get("language", "python")
    if isinstance(language, str) and language.lower() != "python":
        yield f"metadata['language']={language!r}; coding_reward only supports python, returns 0.0"

    test_type = metadata.get("test_type", "function_call")
    if isinstance(test_type, str) and test_type not in ("function_call", "stdin_stdout"):
        yield f"metadata['test_type']={test_type!r}; expected 'function_call' or 'stdin_stdout'"


def _validate_guru_rl(record: dict[str, Any], metadata: dict[str, Any]) -> Iterable[str]:
    label = record.get("label")
    ground_truth = metadata.get("ground_truth")

    if not _is_non_empty(label) and not _is_non_empty(ground_truth):
        yield (
            "guru_rl_reward will raise ValueError: sample.label and metadata['ground_truth'] "
            "are both missing or empty"
        )

    data_source = metadata.get("data_source")
    if not isinstance(data_source, str) or not data_source.strip():
        yield "metadata['data_source'] is missing or empty; reward falls back to string match"

    if isinstance(data_source, str) and data_source == "stem_web":
        extra_info = metadata.get("extra_info")
        if not isinstance(extra_info, dict) or not extra_info.get("question"):
            yield "stem_web sample is missing metadata.extra_info.question; reward returns 0.0"


def _validate_nemotron_rl_reasoning_gym(
    record: dict[str, Any], metadata: dict[str, Any]
) -> Iterable[str]:
    label = record.get("label")
    ground_truth = metadata.get("ground_truth")

    if not _is_non_empty_string(label) and not _is_non_empty_string(ground_truth):
        yield (
            "reasoning_gym_reward will raise ValueError: sample.label and metadata['ground_truth'] "
            "are both missing, non-string, or empty"
        )

    source_dataset = metadata.get("source_dataset")
    if not isinstance(source_dataset, str) or not source_dataset.strip():
        yield "metadata['source_dataset'] is missing or empty; reward uses generic cascade"

    # Task-specific required keys (direct [] access in reward, will KeyError if missing)
    _TASK_REQUIRED_KEYS: dict[str, list[str]] = {
        "cryptarithm": ["words_letters", "result_letters"],
        "simple_integration": ["variable", "integrand"],
        "tower_of_hanoi": ["num_disks", "num_pegs", "start_peg", "target_peg"],
        "palindrome_generation": ["letters"],
    }

    if isinstance(source_dataset, str) and source_dataset in _TASK_REQUIRED_KEYS:
        for key in _TASK_REQUIRED_KEYS[source_dataset]:
            if key not in metadata:
                yield (
                    f"reasoning_gym_reward will KeyError for source_dataset={source_dataset!r}: "
                    f"metadata[{key!r}] is missing"
                )


# ---------------------------------------------------------------------------
# Top-level record validation
# ---------------------------------------------------------------------------

def validate_record(record: Any, line_number: int) -> BadSample | None:
    reasons: list[str] = []

    if not isinstance(record, dict):
        return BadSample(
            line_number=line_number,
            zero_based_index=line_number - 1,
            reasons=[f"top-level JSON value must be an object, got {type(record).__name__}"],
            data_type=None,
            sample_id=None,
            label_preview="",
            ground_truth_preview="",
            record=None,
        )

    if "prompt" not in record:
        reasons.append("missing key 'prompt'")
    else:
        reasons.extend(_validate_prompt(record["prompt"]))

    metadata_raw = record.get("metadata")
    if metadata_raw is None:
        metadata: dict[str, Any] = {}
        reasons.append("key 'metadata' is missing or null")
    elif not isinstance(metadata_raw, dict):
        metadata = {}
        reasons.append(f"metadata must be a dict, got {type(metadata_raw).__name__}")
    else:
        metadata = metadata_raw

    data_type_raw = metadata.get("data_type")
    if isinstance(data_type_raw, str):
        data_type = data_type_raw.strip().lower()
    else:
        data_type = None

    if not data_type:
        reasons.append("metadata['data_type'] must be a non-empty string")
    elif data_type not in SUPPORTED_DATA_TYPES:
        reasons.append(
            f"unsupported data_type {data_type!r}; "
            f"expected one of {sorted(SUPPORTED_DATA_TYPES)}"
        )

    # Dispatch per-type checks
    if data_type == "if":
        reasons.extend(_validate_if(metadata))
    elif data_type == "math":
        reasons.extend(_validate_math(record, metadata))
    elif data_type == "code":
        reasons.extend(_validate_code(metadata))
    elif data_type == "guru_rl":
        reasons.extend(_validate_guru_rl(record, metadata))
    elif data_type == "nemotron_rl_reasoning_gym":
        reasons.extend(_validate_nemotron_rl_reasoning_gym(record, metadata))

    if not reasons:
        return None

    return BadSample(
        line_number=line_number,
        zero_based_index=line_number - 1,
        reasons=reasons,
        data_type=data_type,
        sample_id=_sample_id(record, metadata_raw),
        label_preview=_preview(record.get("label")),
        ground_truth_preview=_preview(metadata.get("ground_truth")),
        record=record,
    )


def judge_valid_record(item: Any) -> tuple[bool, str | None]:
    """Judge whether one JSONL record is safe for mixed RL training.

    Returns:
        (True, None): valid sample
        (False, reason): invalid sample and the reason
    """
    bad = validate_record(item, line_number=-100)
    if bad is None:
        return True, None
    return False, "；".join(bad.reasons)


def split_valid_invalid(
    data: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split data into valid and invalid lists.

    Returns:
        (valid_data, invalid_data) where invalid_data items have
        {"index": int, "reason": str, "data": dict} structure.
    """
    valid_data: list[dict[str, Any]] = []
    invalid_data: list[dict[str, Any]] = []
    for i, item in enumerate(data):
        flag, reason = judge_valid_record(item)
        if flag:
            valid_data.append(item)
        else:
            invalid_data.append({"index": i, "reason": reason, "data": item})
    return valid_data, invalid_data


# ---------------------------------------------------------------------------
# CLI entry points
# ---------------------------------------------------------------------------

def split_valid_invalid_main() -> None:
    data = read_jsonl(
        "/mnt/code/wangfei61/dataset/post_training_data/rl_data/"
        "rl_if_coding_math_logic_slmfmt_71k.jsonl"
    )
    valid_data, invalid_data = split_valid_invalid(data)
    print(f"valid: {len(valid_data)}, invalid: {len(invalid_data)}")

    jsonl_path = (
        "/mnt/code/wangfei61/dataset/post_training_data/rl_data/"
        "rl_if_coding_math_logic_slmfmt_71k_valid.jsonl"
    )
    # write_jsonl(valid_data, jsonl_path)


def iter_bad_samples(path: Path) -> Iterable[BadSample]:
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                yield BadSample(
                    line_number=line_number,
                    zero_based_index=line_number - 1,
                    reasons=["blank line"],
                    data_type=None,
                    sample_id=None,
                    label_preview="",
                    ground_truth_preview="",
                    record=None,
                )
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                yield BadSample(
                    line_number=line_number,
                    zero_based_index=line_number - 1,
                    reasons=[f"invalid JSON: {exc}"],
                    data_type=None,
                    sample_id=None,
                    label_preview="",
                    ground_truth_preview="",
                    record=None,
                )
                continue

            bad = validate_record(record, line_number)
            if bad is not None:
                yield bad


def write_report(
    path: Path, bad_samples: list[BadSample], *, include_record: bool
) -> None:
    with path.open("w", encoding="utf-8") as f:
        for bad in bad_samples:
            row: dict[str, Any] = {
                "line_number": bad.line_number,
                "zero_based_index": bad.zero_based_index,
                "sample_id": bad.sample_id,
                "data_type": bad.data_type,
                "reasons": bad.reasons,
                "label_preview": bad.label_preview,
                "ground_truth_preview": bad.ground_truth_preview,
            }
            if include_record:
                row["record"] = bad.record
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Find bad samples in mixed IF/math/coding/logic RL training data."
    )
    parser.add_argument("data_path", type=Path, help="Training JSONL file to validate.")
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Optional JSONL report path. Defaults to printing a summary only.",
    )
    parser.add_argument(
        "--include-record", action="store_true",
        help="Include the full original JSON object in the JSONL report.",
    )
    parser.add_argument(
        "--show-limit", type=int, default=20,
        help="Number of bad rows to print to stdout.",
    )
    parser.add_argument(
        "--fail-on-bad", action="store_true",
        help="Exit with status 1 when any bad sample is found.",
    )
    args = parser.parse_args()

    bad_samples = list(iter_bad_samples(args.data_path))

    by_reason: Counter[str] = Counter()
    by_data_type: Counter[str] = Counter()
    lines_by_reason: dict[str, list[int]] = defaultdict(list)
    for bad in bad_samples:
        by_data_type[bad.data_type or "<missing>"] += 1
        for reason in bad.reasons:
            by_reason[reason] += 1
            if len(lines_by_reason[reason]) < 20:
                lines_by_reason[reason].append(bad.line_number)

    print(f"Checked: {args.data_path}")
    print(f"Bad samples: {len(bad_samples)}")

    if by_data_type:
        print("\nBy data_type:")
        for data_type, count in by_data_type.most_common():
            print(f"  {data_type}: {count}")

    if by_reason:
        print("\nBy reason:")
        for reason, count in by_reason.most_common():
            examples = ", ".join(str(x) for x in lines_by_reason[reason])
            suffix = f" (example lines: {examples})" if examples else ""
            print(f"  {count}x {reason}{suffix}")

    if bad_samples and args.show_limit > 0:
        print(f"\nFirst {min(args.show_limit, len(bad_samples))} bad rows:")
        for bad in bad_samples[: args.show_limit]:
            print(
                f"  line={bad.line_number} index={bad.zero_based_index} "
                f"id={bad.sample_id!r} data_type={bad.data_type!r} "
                f"label={bad.label_preview!r} ground_truth={bad.ground_truth_preview!r}"
            )
            for reason in bad.reasons:
                print(f"    - {reason}")

    if args.output is not None:
        write_report(args.output, bad_samples, include_record=args.include_record)
        print(f"\nWrote JSONL report: {args.output}")

    if bad_samples and args.fail_on_bad:
        return 1
    return 0


if __name__ == "__main__":
    # raise SystemExit(main())
    split_valid_invalid_main()
