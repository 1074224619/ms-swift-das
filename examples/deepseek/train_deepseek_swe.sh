#!/bin/bash
set -e

NNODES=${1:-16}
MASTER_ADDR=${2:-127.0.0.1}
MODEL=${3:-/mnt/yusong/models/DeepSeek-V4.1-Flash-1017-bf16}
DATASET=${4:-}
RCCLENV=${5:-examples/tools/rcclenv.sh}

# 集群环境(DTK / RCCL),每个节点各自 source
source /opt/dtk/env.sh
source ${RCCLENV}

# 数据集缓存路径
export MODELSCOPE_CACHE=${DATASET}/cache

export GPU_MAX_HW_QUEUES=10
export NVTE_USE_HIPBLASLT_GROUPEDGEMM=1
export HSA_NO_SCRATCH_RECLAIM=1

NNODES=${NNODES} \
NODE_RANK=${OMPI_COMM_WORLD_RANK:-0} \
MASTER_ADDR=${MASTER_ADDR} \
MASTER_PORT=23456 \
NPROC_PER_NODE=8 \
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
megatron sft \
    --model ${MODEL} \
    --dataset ${DATASET} \
    --load_from_cache_file true \
    --split_dataset_ratio 0.01 \
    --tuner_type full \
    --finetune true \
    --save_safetensors true \
    --max_length 131072 \
    --packing true \
    --dataset_shuffle true \
    --train_dataloader_shuffle true \
    --streaming false \
    --packing_strategy binpack \
    --packing_num_proc 1 \
    --truncation_strategy delete \
    --bf16 true \
    --dataloader_num_workers 8 \
    --dataset_num_proc 64 \
    --tensor_model_parallel_size 1 \
    --context_parallel_size 32 \
    --cp_partition_mode contiguous \
    --sequence_packing_scheduler dp_balanced \
    --pipeline_model_parallel_size 4 \
    --expert_model_parallel_size 32 \
    --expert_tensor_parallel_size 1 \
    --optimizer_cpu_offload true \
    --optimizer_offload_fraction 1 \
    --use_precision_aware_optimizer true \
    --use_distributed_optimizer true \
    --main_grads_dtype fp32 \
    --main_params_dtype fp32 \
    --exp_avg_dtype fp32 \
    --exp_avg_sq_dtype fp32 \
    --moe_permute_fusion true \
    --moe_grouped_gemm true \
    --moe_shared_expert_overlap true \
    --moe_aux_loss_coeff 1e-6 \
    --megatron_extra_kwargs '{"moe_router_fusion": true}' \
    --engram_tokenizer_map engram_tokenizer_map.json \
    --micro_batch_size 1 \
    --global_batch_size 32 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --num_train_epochs 1 \
    --cross_entropy_loss_fusion true \
    --masked_softmax_fusion false \
    --lr 1e-5 \
    --lr_warmup_fraction 0.05 \
    --min_lr 1e-6 \
    --attention_backend flash \
    --apply_dsa_kernel_fusion true \
    --use_fused_mhc true \
    --cross_entropy_fusion_impl te \
    --logging_steps 1 \
    --eval_iters 0 \
    --save_steps 500 \
    --no_save_optim true \
    --no_save_rng true \
    --report_to tensorboard \
    --output_dir /mnt/wangxiangjie/ms-swift-das/megatron_output/DeepSeek-V4.1-Flash-swe-sft
