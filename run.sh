# nohup bash scripts/test.sh > a1.log 2>&1 &

# SWANLAB_API_KEY=QV0Q6qG6dhGHkUNGkXauo
# swanlab login --api-key $SWANLAB_API_KEY

nohup bash scripts/run-qwen3-4B.sh > a1.log 2>&1 &
# nohup bash examples/tau-bench/run_qwen3_4B_test.sh > a2.log 2>&1 &
