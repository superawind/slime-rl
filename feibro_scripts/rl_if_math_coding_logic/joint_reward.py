"""Joint reward function for mixed IF / math / coding / logic RL training.

Dispatches reward computation according to ``sample.metadata["data_type"]``:

- ``if``: delegates to ``examples.if_bench.if_bench_reward.if_bench_reward``
- ``math``: delegates to ``examples.math_rl.math_reward.math_reward``
- ``code``: delegates to ``examples.coding_rl.coding_reward.coding_reward``
- ``guru_rl``: delegates to ``examples.guru_rl.guru_rl_reward.guru_rl_reward``
- ``nemotron_rl_reasoning_gym``: delegates to ``examples.nemotron_rl_reasoning_gym.reasoning_gym_reward.reasoning_gym_reward``
- ``zebralogicbench``: delegates to ``examples.zebralogicbench.zebralogicbench_reward.zebralogicbench_reward``

Recommended custom RM path:
    --custom-rm-path examples.rl_if_math_coding_logic.joint_reward.joint_reward
"""

from __future__ import annotations

import asyncio
from typing import Any


def _get_metadata(sample: Any) -> dict[str, Any]:
    metadata = getattr(sample, "metadata", None)
    if not isinstance(metadata, dict):
        raise ValueError("sample.metadata must be a dict")
    return metadata


def _get_data_type(sample: Any) -> str:
    metadata = _get_metadata(sample)
    data_type = metadata.get("data_type")
    if not isinstance(data_type, str) or not data_type.strip():
        raise ValueError("sample.metadata['data_type'] must be a non-empty string")
    return data_type.strip().lower()


async def _score_if(args: Any, sample: Any, **kwargs) -> float:
    from examples.if_bench.if_bench_reward import if_bench_reward

    return float(await if_bench_reward(args, sample, **kwargs))


async def _score_math(args: Any, sample: Any, **kwargs) -> float:
    from examples.math_rl.math_reward import math_reward

    return float(await math_reward(args, sample, **kwargs))


async def _score_code(args: Any, sample: Any, **kwargs) -> float:
    from examples.coding_rl.coding_reward import coding_reward

    return float(await coding_reward(args, sample, **kwargs))


async def _score_guru_rl(args: Any, sample: Any, **kwargs) -> float:
    from examples.guru_rl.guru_rl_reward import guru_rl_reward

    return float(await guru_rl_reward(args, sample, **kwargs))


async def _score_nemotron_rl_reasoning_gym(args: Any, sample: Any, **kwargs) -> float:
    from examples.nemotron_rl_reasoning_gym.reasoning_gym_reward import reasoning_gym_reward

    return float(await reasoning_gym_reward(args, sample, **kwargs))


async def _score_zebralogicbench(args: Any, sample: Any, **kwargs) -> float:
    from examples.zebralogicbench.zebralogicbench_reward import zebralogicbench_reward

    return float(await zebralogicbench_reward(args, sample, **kwargs))


async def _score_klear_math(args: Any, sample: Any, **kwargs) -> float:
    from examples.klear_math.klear_math_reward import klear_math_reward

    return float(await klear_math_reward(args, sample, **kwargs))


async def _score_klear_code(args: Any, sample: Any, **kwargs) -> float:
    from examples.klear_code.klear_code_reward import klear_code_reward

    return float(await klear_code_reward(args, sample, **kwargs))

async def _score_if_bench_rule_content(args: Any, sample: Any, **kwargs) -> float:
    from examples.if_bench_rule_content.if_bench_rule_content_reward import if_bench_rule_content_reward

    return float(await if_bench_rule_content_reward(args, sample, **kwargs))



async def _score_single_sample(args: Any, sample: Any, **kwargs) -> float:
    data_type = _get_data_type(sample)

    if data_type == "if":
        return await _score_if(args, sample, **kwargs)
    if data_type == "math":
        return await _score_math(args, sample, **kwargs)
    if data_type == "code":
        return await _score_code(args, sample, **kwargs)
    if data_type == "guru_rl":
        return await _score_guru_rl(args, sample, **kwargs)
    if data_type == "nemotron_rl_reasoning_gym":
        return await _score_nemotron_rl_reasoning_gym(args, sample, **kwargs)
    if data_type == "zebralogicbench":
        return await _score_zebralogicbench(args, sample, **kwargs)
    if data_type == "klear_math":
        return await _score_klear_math(args, sample, **kwargs)
    if data_type == "klear_code":
        return await _score_klear_code(args, sample, **kwargs)
    if data_type == "if_bench_rule_content":
        return await _score_if_bench_rule_content(args, sample, **kwargs)


    raise ValueError(
        f"unsupported data_type: {data_type!r}; "
        "expected one of 'if', 'math', 'code', "
        "'guru_rl', 'nemotron_rl_reasoning_gym', 'zebralogicbench'"
    )


async def joint_reward(args: Any, sample_or_samples: Any, **kwargs) -> float | list[float]:
    """Reward entrypoint for mixed IF / math / coding / logic datasets.

    Supports both single-sample mode and batch/group mode.
    """
    if isinstance(sample_or_samples, list):
        return await asyncio.gather(
            *(_score_single_sample(args, sample, **kwargs) for sample in sample_or_samples)
        )
    return await _score_single_sample(args, sample_or_samples, **kwargs)


custom_rm = joint_reward

