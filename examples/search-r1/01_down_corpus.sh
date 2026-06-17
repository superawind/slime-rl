# 设置保存路径
save_path=/opt/users/zxd/retriver

# export HF_ENDPOINT="https://hf-mirror.com"
# # 下载索引和语料库文件
# python /mnt/code/zhaoxudong03/RL/slime/examples/search-r1/local_dense_retriever/download.py --save_path $save_path

# # 合并分割的索引文件
# cat $save_path/part_* > $save_path/e5_Flat.index

# 解压语料库
gzip -d $save_path/wiki-18.jsonl.gz