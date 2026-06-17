# 将ifbench的data处理成slime的data格式
import json
import os
import random
import re

if __name__ == "__main__":
    # ifbench 开源的原始数据中，过滤掉了超长 prompt 的数据，太长会导致 oom
    ifbench_data_path = "/mnt/code/zhaoxudong03/RL/verl/datas/ifbench/IF_multi_constraints_upto5_filter.jsonl"
    save_to_slime = '/mnt/code/zhaoxudong03/RL/verl/datas/ifbench/IF_multi_constraints_upto5_filter_slime.jsonl'
    # slime_data_path = "/root/ifbench/IFBench_eval.jsonl"
    
    with open(ifbench_data_path, "r", encoding="utf-8") as f,  open(save_to_slime, 'w', encoding='utf8') as f2:
        for line in f:
            data = json.loads(line)
            prompt = data["prompt"]
            metadata = data["metadata"]
            instruction_id_list = metadata["instruction_id_list"]
            kwargs = metadata["instruction_kwargs"]
            
            sample = {
                "prompt": prompt,
                "label": '', 
                "metadata": {
                    "source": "ifbench",
                    "rm_type": "ifbench",
                    "record_id": 0,
                    "prompt_text": prompt[0]["content"],
                    "instruction_id_list": instruction_id_list,
                    "kwargs": kwargs
                }
            }
            f2.write(json.dumps(sample, ensure_ascii=False) + "\n")