"""Tests for examples/rl_if_math_coding_logic/joint_reward.py."""

import asyncio
import json
import os
import sys
import types
import unittest
from typing import Any

# Ensure project root is on sys.path so both `examples.*` and `slime.*` resolve.
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# Stub out ray so importing slime.rollout.rm_hub.* works in test envs without Ray.
if "ray" not in sys.modules:
    sys.modules["ray"] = types.ModuleType("ray")

# Stub out torch so that `slime.utils.types` can be imported without PyTorch.
if "torch" not in sys.modules:
    _torch_stub = types.ModuleType("torch")
    _torch_stub.dtype = type("dtype", (), {})
    _torch_stub.Size = type("Size", (tuple,), {})
    _torch_stub.Tensor = type("Tensor", (), {})
    sys.modules["torch"] = _torch_stub

from examples.rl_if_math_coding_logic.joint_reward import joint_reward
from slime.utils.types import Sample


def _run(coro):
    return asyncio.run(coro)


def _make_sample(response: str, metadata: dict[str, Any], label: Any = None) -> Sample:
    return Sample(response=response, metadata=metadata, label=label)


class TestJointReward(unittest.TestCase):
    def test_if_sample_uses_ifbench_reward(self):
        sample = _make_sample(
            response="<think>reasoning</think>this answer ends with valuable",
            metadata={
                "data_type": "if",
                "instruction_id_list": ["last_word:last_word_answer"],
                "instruction_kwargs": [{"last_word": "valuable"}],
            },
        )

        reward = _run(joint_reward(None, sample))
        self.assertEqual(reward, 1.0)

    def test_math_sample_uses_metadata_label(self):
        sample = _make_sample(
            response="###Response\nAnswer: \\boxed{34}",
            metadata={"data_type": "math", "label": "34"},
            label=None,
        )

        reward = _run(joint_reward(None, sample))
        self.assertEqual(reward, 1.0)

    def test_code_sample_uses_coding_reward(self):
        sample = _make_sample(
            response=(
                "```python\n"
                "n = int(input())\n"
                "print(n * 2)\n"
                "```"
            ),
            metadata={
                "data_type": "code",
                "language": "python",
                "test_type": "stdin_stdout",
                "timeout": 5,
                "test_cases": [
                    {"input": "2\n", "expected_output": "4"},
                    {"input": "7\n", "expected_output": "14"},
                ],
            },
        )

        reward = _run(joint_reward(None, sample))
        self.assertEqual(reward, 1.0)

    def test_guru_rl_graph_logical_exact_match(self):
        sample = _make_sample(
            response="<answer>True</answer>",
            metadata={"data_type": "guru_rl", "data_source": "logic__graph_logical_dataset"},
            label="True",
        )
        reward = _run(joint_reward(None, sample))
        self.assertEqual(reward, 1.0)

    def test_nemotron_cascade_string_match(self):
        sample = _make_sample(
            response="<answer>hello</answer>",
            metadata={
                "data_type": "nemotron_rl_reasoning_gym",
                "source_dataset": "unknown_dataset",
                "ground_truth": "hello",
            },
            label=None,
        )
        reward = _run(joint_reward(None, sample))
        self.assertEqual(reward, 1.0)

    def test_zebralogicbench_grid_partial(self):
        grid_truth = json.dumps({
            "header": ["House", "Name", "Drink"],
            "rows": [
                ["House 1", "Alice", "Tea"],
                ["House 2", "Bob", "Coffee"],
            ],
        })
        sample = _make_sample(
            response='{"solution": {"House 1": {"Name": "Alice", "Drink": "Tea"}, "House 2": {"Name": "Bob", "Drink": "Water"}}}',
            metadata={
                "data_type": "zebralogicbench",
                "mode": "grid",
            },
            label=grid_truth,
        )
        reward = _run(joint_reward(None, sample))
        self.assertEqual(reward, 0.75)  # 3/4 cells correct

    def test_batch_mode_mixed_data_types(self):
        samples = [
            _make_sample(
                response="this answer ends with valuable",
                metadata={
                    "data_type": "if",
                    "instruction_id_list": ["last_word:last_word_answer"],
                    "instruction_kwargs": [{"last_word": "valuable"}],
                },
            ),
            _make_sample(
                response="###Response\nAnswer: \\boxed{5}",
                metadata={"data_type": "math", "label": "5"},
            ),
            _make_sample(
                response="```python\nprint(input())\n```",
                metadata={
                    "data_type": "code",
                    "language": "python",
                    "test_type": "stdin_stdout",
                    "timeout": 5,
                    "test_cases": [{"input": "ok\n", "expected_output": "ok"}],
                },
            ),
            _make_sample(
                response="<answer>True</answer>",
                metadata={"data_type": "guru_rl", "data_source": "logic__graph_logical_dataset"},
                label="True",
            ),
            _make_sample(
                response="<answer>hello</answer>",
                metadata={
                    "data_type": "nemotron_rl_reasoning_gym",
                    "source_dataset": "unknown_dataset",
                    "ground_truth": "hello",
                },
                label=None,
            ),
            _make_sample(
                response='{"answer": "Paris"}',
                metadata={
                    "data_type": "zebralogicbench",
                    "mode": "mc",
                    "ground_truth": "Paris",
                },
                label="Paris",
            ),
        ]

        rewards = _run(joint_reward(None, samples))
        self.assertEqual(rewards, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    def test_unknown_data_type_raises(self):
        sample = _make_sample(response="irrelevant", metadata={"data_type": "other"})

        with self.assertRaisesRegex(ValueError, "unsupported data_type"):
            _run(joint_reward(None, sample))

    def test_missing_data_type_raises(self):
        sample = _make_sample(response="irrelevant", metadata={})

        with self.assertRaisesRegex(ValueError, "data_type.*must be a non-empty string"):
            _run(joint_reward(None, sample))

    def test_missing_math_label_raises(self):
        sample = _make_sample(
            response="###Response\nAnswer: \\boxed{34}",
            metadata={"data_type": "math"},
            label=None,
        )

        with self.assertRaisesRegex(ValueError, "math sample must provide"):
            _run(joint_reward(None, sample))


if __name__ == "__main__":
    unittest.main()

