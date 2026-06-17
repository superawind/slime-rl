# 设置工作目录
WORK_DIR=/datas/zxd/Search-R1
LOCAL_DIR=$WORK_DIR//data/nq_search

# 处理多个数据集的搜索格式训练文件
# DATA=nq,hotpotqa
# python $WORK_DIR/scripts/data_process/qa_search_train_merge.py \
#     --local_dir $LOCAL_DIR \
#     --data_sources $DATA

# （可选）处理多个数据集的搜索格式测试文件
# # 注意：最终文件未经过打乱
DATA=nq,triviaqa,popqa,hotpotqa,2wikimultihopqa,musique,bamboogle
python $WORK_DIR/scripts/data_process/qa_search_test_merge.py \
    --local_dir $LOCAL_DIR \
    --data_sources $DATA