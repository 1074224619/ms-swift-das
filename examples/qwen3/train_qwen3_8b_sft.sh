#!/bin/bash
# Qwen3-8B 全参数 SFT
#
# 用法：
#   bash train_qwen3_8b_sft.sh <模型路径> <数据集路径> <RCCLENV 路径>
# 例：
#   bash train_qwen3_8b_sft.sh \
#       Qwen/Qwen3-8B /cfs/ms-swift/data/sft.jsonl /cfs/megatron-code/ms-swift/env.sh
#
# 多机由 run_train.sh 调起，NNODES / MASTER_ADDR / NODE_RANK 从环境变量读取，
# MASTER_PORT 固定为 23456（所有 rank 必须一致，见下方说明）；单机调试：
#   NNODES=1 MASTER_ADDR=127.0.0.1 bash train_qwen3_8b_sft.sh ...
#
# 预调参数（单机 8 卡）：TP=2 CP=1 PP=1 EP=1，DP=4，MBS=4，GBS=32
set -e

MODEL=${1:-Qwen/Qwen3-8B}
DATASET=${2:-train.jsonl}
RCCLENV=${3:-env.sh}

NNODES=${NNODES:-1}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
NODE_RANK=${NODE_RANK:-${OMPI_COMM_WORLD_RANK:-0}}
# 不能从环境继承: master pod 默认带 MASTER_PORT=23456, 但远端节点经 ssh 启动时
# 没有这个变量, 会回落到脚本默认值, 导致 rank0/rank1 端口不一致、初始化永久卡住。
# OpenMPI 不导出 OMPI_COMM_MASTER_PORT, 这里直接固定端口, 保证各 rank 一致。
MASTER_PORT=23456
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
OUTPUT_DIR=${OUTPUT_DIR:-megatron_output/qwen3-8b-sft}

# 数据集缓存路径，避免多机重复处理
export MODELSCOPE_CACHE=${DATASET}/cache

source /opt/dtk/env.sh
source "${RCCLENV}"

export GPU_MAX_HW_QUEUES=4
export NVTE_USE_HIPBLASLT_GROUPEDGEMM=1
export HSA_NO_SCRATCH_RECLAIM=1

echo "[qwen3-8b-sft] model=${MODEL} nodes=${NNODES} TP=2 CP=1 PP=1 EP=1 DP=4 MBS=1 GBS=32"

NNODES=${NNODES} \
NODE_RANK=${NODE_RANK} \
MASTER_ADDR=${MASTER_ADDR} \
MASTER_PORT=${MASTER_PORT} \
NPROC_PER_NODE=${NPROC_PER_NODE} \
HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES} \
megatron sft \
    --model ${MODEL} \
    --dataset ${DATASET} \
    --load_from_cache_file true \
    --split_dataset_ratio 0.01 \
    --packing true \
    --max_length 32768 \
    --system 'You are a helpful assistant.' \
    --dataloader_num_workers 8 \
    --dataset_num_proc 8 \
    --tuner_type full \
    --finetune true \
    --tensor_model_parallel_size 2 \
    --sequence_parallel true \
    --context_parallel_size 4 \
    --sequence_packing_scheduler dp_balanced \
    --pipeline_model_parallel_size 1 \
    --micro_batch_size 1 \
    --global_batch_size 32 \
    --train_iters 20 \
    --cross_entropy_loss_fusion true \
    --lr 1e-5 \
    --lr_warmup_fraction 0.05 \
    --min_lr 1e-6 \
    --attention_backend flash \
    --use_distributed_optimizer true \
    --optimizer_cpu_offload true \
    --optimizer_offload_fraction 1 \
    --use_precision_aware_optimizer true \
    --main_grads_dtype bf16 \
    --main_params_dtype fp32 \
    --exp_avg_dtype fp32 \
    --exp_avg_sq_dtype fp32 \
    --overlap_grad_reduce true \
    --logging_steps 1 \
    --no_save_optim true \
    --no_save_rng true \
    --save_safetensors false \
    --output_dir ${OUTPUT_DIR}
