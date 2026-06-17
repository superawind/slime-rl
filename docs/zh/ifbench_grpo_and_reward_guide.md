# slime 中 IFBench / Math 数据与 Reward 接入说明

本文整理以下问题与结论：

- 如果要对 `IFBench/data/IFBench_test.jsonl` 进行 GRPO 训练，完整流程是什么
- IFBench 数据需要处理成什么格式，才能被 `slime` 正确读取和打分
- `slime` 是根据哪个字段选择不同 reward 的
- 对普通 `math` 数据，`slime` 可接受的数据格式是什么
- 如何为 `slime` 添加新的 reward 计算方式

## 1. slime 训练主链路概览

`slime` 的训练入口是 `train.py`，主流程可以概括为：

1. 初始化 Ray、rollout manager、actor/critic。
2. 从数据集里取 prompt。
3. rollout 生成 response。
4. 根据 reward 逻辑给每个样本打分。
5. 用 GRPO/PPO 等算法把 rollout 数据转换成训练 batch。
6. 训练 actor，按配置保存和评估。

对本文关心的问题来说，核心是下面三块：

- 数据读取：`slime/utils/data.py`
- reward 分发：`slime/rollout/rm_hub/__init__.py`
- IFBench 评分：`slime/rollout/rm_hub/ifbench.py`

## 2. slime 读数据时真正关心什么

`slime` 读取 `jsonl/parquet` 数据时，会把每条样本映射成一个 `Sample`，主要读取这几个字段：

- `input-key` 指定的字段 -> `Sample.prompt`
- `label-key` 指定的字段 -> `Sample.label`
- `metadata-key` 指定的字段 -> `Sample.metadata`

也就是说，训练样本最核心的信息只有三类：

- prompt
- label
- metadata

最常见的训练参数类似：

```bash
--prompt-data train.jsonl
--input-key prompt
--label-key label
--metadata-key metadata
```

如果使用 instruct/chat 模型，通常还会加：

```bash
--apply-chat-template
```

这样 `slime` 会把字符串 prompt 自动包装成对话模板，或者直接处理 `messages` 格式的数据。

## 3. slime 根据哪个字段选择 reward

reward 类型的优先级是：

1. `sample.metadata["rm_type"]`
2. 如果没有，再使用全局参数 `--rm-type`

也就是说：

- 你可以通过命令行统一指定整个数据集的 reward 类型
- 也可以在每条样本的 `metadata` 里单独指定 `rm_type`

伪代码逻辑如下：

```python
metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
rm_type = (metadata.get("rm_type") or args.rm_type or "").strip()
```

因此，`metadata.rm_type` 是单样本级别的 reward 路由字段。

## 4. 普通 math 数据，slime 能接受什么格式

### 4.1 最常见格式：字符串 prompt + 标准答案

对于普通数学数据，最常见的 `jsonl` 训练格式是：

```json
{"prompt": "If x+1=3, what is x?", "label": "2"}
{"prompt": "Solve 1/2 + 1/3", "label": "\\frac{5}{6}"}
```

训练时对应参数：

```bash
--prompt-data your_math.jsonl
--input-key prompt
--label-key label
--apply-chat-template
--rm-type math
```

这里：

- `prompt` 是模型看到的问题
- `label` 是标准答案
- `math` reward 会拿模型生成的 `response` 和 `label` 做匹配/判分

### 4.2 另一种格式：OpenAI messages

如果你希望直接控制 system/user 多轮模板，也可以写成：

```json
{
  "messages": [
    {"role": "system", "content": "You are a careful math solver."},
    {"role": "user", "content": "Solve x^2-1=0"}
  ],
  "label": "x=1 or x=-1"
}
```

训练参数改成：

```bash
--input-key messages
--label-key label
--apply-chat-template
--rm-type math
```

### 4.3 可选 metadata

如果希望将来支持多任务混训、按样本切换 reward，推荐直接带上 `metadata`：

```json
{
  "prompt": "Solve x^2-1=0",
  "label": "x=1 or x=-1",
  "metadata": {
    "rm_type": "math",
    "source": "custom_math"
  }
}
```

这样即使命令行不写 `--rm-type math`，单样本也能自己声明 reward 类型。

## 5. math reward 实际依赖哪些字段

对普通 `math` 数据，`slime` 的内置 `math` reward 主要依赖：

- `sample.response`
- `sample.label`

也就是模型生成答案与标准答案做比较。

从使用角度可以理解为：

- `prompt` 决定模型输入
- `label` 决定监督判分标准
- `rm_type` 决定用哪一种 reward 函数

## 6. IFBench 数据能不能直接拿来训练

结论：原始 `IFBench_test.jsonl` 不能直接原样喂给 `slime` 的 `ifbench` reward。

原因不是数据内容不对，而是字段位置不对。

原始 IFBench 数据长这样：

```json
{
  "key": "0",
  "prompt": "What is the female equivalent to chivalry?...",
  "instruction_id_list": ["count:keywords_multiple"],
  "kwargs": [
    {
      "keyword1": "meridian",
      "keyword2": "gossamer"
    }
  ]
}
```

但 `slime` 在默认读取时，只会自动把：

- `input-key` 指向的字段放进 `Sample.prompt`
- `label-key` 指向的字段放进 `Sample.label`
- `metadata-key` 指向的字段放进 `Sample.metadata`

而 `ifbench` 的评分逻辑要求关键信息必须在 `metadata` 中：

- `record_id`
- `prompt_text`
- `instruction_id_list`
- `kwargs`

所以必须先做一层预处理。

## 7. IFBench 数据应该处理成什么格式

推荐把原始 IFBench 数据转成如下格式：

```json
{
  "input": "What is the female equivalent to chivalry?...",
  "metadata": {
    "rm_type": "ifbench",
    "record_id": 0,
    "prompt_text": "What is the female equivalent to chivalry?...",
    "instruction_id_list": ["count:keywords_multiple"],
    "kwargs": [
      {
        "keyword1": "meridian",
        "keyword2": "gossamer"
      }
    ]
  }
}
```

字段含义：

- `input`: 给模型生成时使用的 prompt
- `metadata.rm_type`: 告诉 `slime` 这条样本用 `ifbench` reward
- `metadata.record_id`: IFBench 样本 id
- `metadata.prompt_text`: 原始 prompt 文本，供 IFBench evaluator 使用
- `metadata.instruction_id_list`: 该样本包含的指令约束
- `metadata.kwargs`: 每条约束的参数

这里通常不需要 `label`，因为 IFBench 的判分不是比对标准答案，而是检查 response 是否满足 prompt 中的 instruction-following 约束。

## 8. IFBench reward 在 slime 中是怎么工作的

`slime` 已经内置了 `ifbench` reward，因此这部分通常不需要你再重新实现。

它的逻辑是：

1. 从 `metadata` 中取出 `instruction_id_list`、`kwargs`、`prompt_text`、`record_id`
2. 组装成 IFBench 官方 evaluator 需要的 `InputExample`
3. 调用官方的 strict evaluator
4. 如果满足全部约束，reward 返回 `1.0`
5. 否则返回 `0.0`

因此，对 IFBench 来说，最关键的不是自己手写 reward，而是把数据预处理正确。

## 9. IFBench 的完整训练流程

如果要在 `slime` 中对 IFBench 数据做 GRPO 训练，建议流程如下：

1. 准备基础模型和参考模型。
2. 读取原始 IFBench 数据。
3. 预处理成 `slime` 可用格式，把 IFBench 评分需要的字段塞到 `metadata`。
4. 使用 `--rm-type ifbench` 或每条样本 `metadata.rm_type=ifbench`。
5. 启动 `train.py`，使用 `--advantage-estimator grpo` 训练。
6. 训练过程中由 rollout 生成 response，随后调用 IFBench reward 打分。

额外建议：

- `IFBench_test.jsonl` 从实验规范上更适合评测，不建议直接拿 test split 做正式训练
- 更合理的是 train/dev 训练，test 只做最终评估

## 10. IFBench 训练数据预处理脚本示例

下面给出一个简单的预处理示例，将原始 IFBench `jsonl` 转成 `slime` 可读格式：

```python
import json
from pathlib import Path

src = Path("IFBench/data/IFBench_test.jsonl")
dst = Path("data/ifbench_train.slime.jsonl")
dst.parent.mkdir(parents=True, exist_ok=True)

with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
    for idx, line in enumerate(fin):
        line = line.strip()
        if not line:
            continue

        ex = json.loads(line)
        key = ex.get("key", idx)
        try:
            record_id = int(key)
        except Exception:
            record_id = idx

        sample = {
            "input": ex["prompt"],
            "metadata": {
                "rm_type": "ifbench",
                "record_id": record_id,
                "prompt_text": ex["prompt"],
                "instruction_id_list": ex["instruction_id_list"],
                "kwargs": ex.get("kwargs", []),
            },
        }
        fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
```

训练时对应：

```bash
--prompt-data data/ifbench_train.slime.jsonl
--input-key input
--metadata-key metadata
--apply-chat-template
--rm-type ifbench
```

## 11. IFBench 的完整 GRPO 训练脚本示例

下面给出一个完整示例。这里假设你已经准备好：

- 基础模型目录 `MODEL_DIR`
- 参考模型目录 `REF_DIR`
- `slime` 仓库路径 `REPO_ROOT`

```bash
#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/Users/a58/Desktop/code/slime"
IFBENCH_ROOT="/Users/a58/Desktop/code/IFBench"

RAW_TRAIN_DATA="${IFBENCH_ROOT}/data/IFBench_test.jsonl"
WORK_DIR="${REPO_ROOT}/tmp/ifbench_grpo"
PROCESSED_TRAIN="${WORK_DIR}/ifbench_train.slime.jsonl"

MODEL_DIR="/path/to/Qwen3-4B"
REF_DIR="/path/to/Qwen3-4B_torch_dist"
SAVE_DIR="/path/to/outputs/qwen3_4b_ifbench_grpo"

NUM_GPUS="${NUM_GPUS:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

mkdir -p "${WORK_DIR}" "${SAVE_DIR}"
export RAW_TRAIN_DATA PROCESSED_TRAIN

python3 - <<'PY'
import json
import os
from pathlib import Path

src = Path(os.environ["RAW_TRAIN_DATA"])
dst = Path(os.environ["PROCESSED_TRAIN"])
dst.parent.mkdir(parents=True, exist_ok=True)

with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
    for idx, line in enumerate(fin):
        line = line.strip()
        if not line:
            continue
        ex = json.loads(line)

        key = ex.get("key", idx)
        try:
            record_id = int(key)
        except Exception:
            record_id = idx

        out = {
            "input": ex["prompt"],
            "metadata": {
                "rm_type": "ifbench",
                "record_id": record_id,
                "prompt_text": ex["prompt"],
                "instruction_id_list": ex["instruction_id_list"],
                "kwargs": ex.get("kwargs", []),
            },
        }
        fout.write(json.dumps(out, ensure_ascii=False) + "\n")
PY

source "${REPO_ROOT}/scripts/models/qwen3-4B.sh"

CKPT_ARGS=(
  --hf-checkpoint "${MODEL_DIR}"
  --ref-load "${REF_DIR}"
  --save "${SAVE_DIR}"
  --save-interval 20
)

ROLLOUT_ARGS=(
  --prompt-data "${PROCESSED_TRAIN}"
  --input-key input
  --metadata-key metadata
  --apply-chat-template
  --rollout-shuffle
  --rm-type ifbench

  --num-epoch 3
  --rollout-batch-size 16
  --n-samples-per-prompt 4
  --rollout-max-response-len 512
  --rollout-temperature 0.8

  --global-batch-size 64
  --balance-data
)

GRPO_ARGS=(
  --advantage-estimator grpo
  --use-kl-loss
  --kl-loss-coef 0.00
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

PERF_ARGS=(
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1

  --use-dynamic-batch-size
  --max-tokens-per-gpu 4096

  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
)

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine 1
  --sglang-mem-fraction-static 0.7
)

MISC_ARGS=(
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
)

ray stop --force || true
pkill -f sglang || true

ray start \
  --head \
  --node-ip-address "${MASTER_ADDR}" \
  --num-gpus "${NUM_GPUS}" \
  --disable-usage-stats \
  --dashboard-host=0.0.0.0 \
  --dashboard-port=8265

RUNTIME_ENV_JSON="$(cat <<EOF
{
  "env_vars": {
    "PYTHONPATH": "${REPO_ROOT}",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1"
  }
}
EOF
)"

ray job submit --address="http://${MASTER_ADDR}:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 "${REPO_ROOT}/train.py" \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node "${NUM_GPUS}" \
  --colocate \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${GRPO_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${PERF_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${MISC_ARGS[@]}"
```

## 12. 如何添加新的 reward 计算方式

有两种方式。

### 12.1 推荐方式：使用 `--custom-rm-path`

这是最推荐的方法，因为不需要改 `slime` 核心代码。

例如新建 `my_project/my_reward.py`：

```python
async def custom_rm(args, sample, **kwargs):
    response = sample.response
    label = sample.label
    metadata = sample.metadata or {}

    if response.strip() == str(label).strip():
        return 1.0
    return 0.0
```

训练时：

```bash
--custom-rm-path my_project.my_reward.custom_rm
```

如果开启了 `--group-rm`，那么函数签名要改成接收 `list[Sample]` 并返回同长度 reward 列表：

```python
async def custom_rm(args, samples, **kwargs):
    rewards = []
    for sample in samples:
        rewards.append(1.0 if sample.response.strip() == str(sample.label).strip() else 0.0)
    return rewards
```

### 12.2 修改内置 reward hub

如果你希望像 `--rm-type math` 一样，通过一个新名字直接调用新的 reward，可以：

1. 新建 `slime/rollout/rm_hub/your_rm.py`
2. 在里面实现 reward 函数
3. 在 `slime/rollout/rm_hub/__init__.py` 里加入 `elif rm_type == "your_rm": ...`

示例：

```python
# slime/rollout/rm_hub/your_rm.py
def compute_your_reward(response, label, metadata=None):
    return 1.0 if response.strip() == str(label).strip() else 0.0
```

然后在 reward 分发中接入。

这种方式适合你想把新 reward 做成仓库内置功能的情况。

## 13. 对 IFBench 是否需要新增 reward 的结论

结论：一般不需要。

因为 `slime` 已经内置了 `ifbench` reward，通常只要：

1. 预处理 IFBench 数据
2. 确保 IFBench 评分依赖的字段进入 `metadata`
3. 设置 `--rm-type ifbench`

就可以直接训练。

所以 IFBench 的关键工作不是“新增 reward 代码”，而是“把数据喂成 reward 需要的格式”。

## 14. 总结

### 对普通 math 数据

- 最小格式通常是 `{"prompt": "...", "label": "..."}`。
- `--input-key` 指定题目字段，`--label-key` 指定标准答案字段。
- `math` reward 主要基于 `response` 与 `label` 比较。

### 对 reward 路由

- 优先使用 `metadata.rm_type`
- 如果没有，则退回命令行的 `--rm-type`

### 对 IFBench

- 原始 IFBench 数据不能直接原样喂给 `slime`
- 需要先预处理，把 `instruction_id_list`、`kwargs`、`prompt_text` 等字段放到 `metadata`
- `slime` 已内置 `ifbench` reward，通常不需要再自行实现

### 对新增 reward

- 推荐用 `--custom-rm-path`
- 如果要变成内置功能，再修改 `slime/rollout/rm_hub/__init__.py`
