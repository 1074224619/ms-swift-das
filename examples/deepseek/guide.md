# ms-swift-das deepseek v4 guide

## 创建容器
```bash

docker run -it \
    --shm-size=64G \
    --device=/dev/kfd \
    --device=/dev/mkfd \
    --device=/dev/dri \
    --cap-add=SYS_PTRACE \
    --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 \
    --ipc=host \
    --network=host \
    --group-add video \
    --privileged \
    --name name \
    -v /opt/hyhal:/opt/hyhal:ro \
    -v /root/.ssh:/root/.ssh:ro \
    -v /workspace:/workspace \
    10.16.1.152:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-20261119-0654 \
    /bin/bash
```
## 下载模型

|模型|下载路径|
|--|--|
|DeepSeek-V4.1-Flash-1017| `modelscope download --model deepseek-ai/DeepSeek-V4.1-Flash-1017`|

## 下载数据集并处理
--dataset 支持本地 jsonl / json / csv / txt / parquet 文件, 训练时在线 tokenize + packing. 

- 预训练:
    
    只要是类似`{"text": "一段预训练文本"}`格式的就行, 以`oscar-en-10k`为例:
    1. 下载数据集: `modelscope download --dataset kanliu/oscar-en-10k-megatron --local_dir ./oscar-en-10k`
    2. 直接将jsonl文本传给dataset即可 `--dataset oscar-en-10k/oscar-en-10k.jsonl`

    使用pt训练时会`use_chat_template=false`

- sft/lora:
    
    普通的sft格式即可, 以`Chinese-DeepSeek-R1-Distill-data-110k-SFT`为例: 
    1. 下载数据集: `modelscope download --dataset liucong/Chinese-DeepSeek-R1-Distill-data-110k-SFT --local_dir ./Chinese-DeepSeek-R1-Distill-data-110k-SFT`
    2. 直接将jsonl文本传给dataset即可 `--dataset Chinese-DeepSeek-R1-Distill-data-110k-SFT/distill_r1_110k_sft.jsonl`

    长seq数据集(>128k)为例:
    1. 下载数据集: `modelscope download --dataset nebius/SWE-rebench-openhands-trajectories trajectories.parquet --local_dir ./SWE-rebench-openhands-trajectories`
    2. 处理数据集: `python examples/deepseek/prepare_swe_sft.py --input SWE-rebench-openhands-trajectories/trajectories.parquet --output SWE-rebench-openhands-trajectories/resolved.jsonl`
    3. 直接将jsonl文本传给dataset即可 `--dataset SWE-rebench-openhands-trajectories/resolved.jsonl`

- grpo/RL(暂无):

    以`DAPO-Math-17k`为例:
    1. 下载数据集: `modelscope download --dataset AI-ModelScope/DAPO-Math-17k  --local_dir ./DAPO-Math-17k`
    2. 转成支持的格式

## 配置节点环境

### 填写hostfile下的可用节点列表: 

编辑当前的hostfile文件, `vi hostfile`, 示例:
```
192.168.0.1
192.168.0.2
...
```

### 配置rcclenv.sh并测试rccltest是否正常 

编辑rcclenv.sh文件, `vi examples/tools/rcclenv.sh`

执行单机和多机rccltest
- 单机
    ```
    cd examples/tools
    bash test_rccl.sh single
    ```
- 多机

    需要先确保多机环境配好免密, 并开启免密端口 `/usr/sbin/sshd -p 25950`
    ```
    cd examples/tools
    SSH_PORT=25950 bash test_rccl.sh multi path/to/hostfile
    ```

## 配置dsv4特定版本meatron-lm
dsv4需要特定版本的megatron-lm

1. 获取代码 `git clone --branch dsv41-pr7224-engram-local https://github.com/tastelikefeet/Megatron-LM.git`
2. 在megatron-lm和mcore-bridge上打patch, 加入hcu特有的融合算子, 见下方「HCU 融合算子 patch」
3. 配置python路径: 在rcclenv.sh中可以将新的megatron-lm路径加进去: `export PYTHONPATH=path/to/Megatron-LM:$PYTHONPATH`

### HCU 融合算子 patch

`examples/deepseek` 下有针对 dsv41 分支的 HCU patch：

| patch | 作用 | 文件数|
|---|---|---|
| `megatron_local_changes.patch` | 把 DSA 稀疏注意力的融合 kernel 后端从 cudnn-frontend 换成 HCU 的 `hip_dsa`, 把 DSv4.1 的 mHC 融合算子接入 HCU 的 `fused_mhc`, optim和rope用到的一些shape修复| 11 |
| `mcore_bridge_dsv41_flash.patch` | 把 dsv4 和 dsv4.1 对 dynamic_context_parallel的限制, 并且暴露非均匀切分的pp接口 | 2 |

```bash
cd path/to/Megatron-LM      # dsv41-pr7224-engram-local
git apply --check path/to/ms-swift-das/examples/deepseek/megatron_local_changes.patch
git apply         path/to/ms-swift-das/examples/deepseek/megatron_local_changes.patch
cd 3rdparty/mcore-bridge
git apply --check path/to/ms-swift-das/examples/deepseek/mcore_bridge_dsv41_flash.patch
git apply         path/to/ms-swift-das/examples/deepseek/mcore_bridge_dsv41_flash.patch
```

**训练时需打开对应开关**（ms-swift 默认关闭，不打开的话 patch 不生效）：

```bash
--apply_dsa_kernel_fusion true   # 映射为 dsa_kernel_backend=cudnn，打过 dsa patch 后实际调 hip_dsa，仅 dsv4_hybrid 有效
--use_fused_mhc true             # mHC 走 fused_mhc 融合算子，打过 mhc patch 后为 HIP 实现
```

## 启动训练

通过run_train.sh启动训练, 参数设置通常为:
`SSH_PORT=开放的端口 MODEL=模型路径 DATASET=数据集路径 RCCLENV=rcclenv.sh路径 bash run_train.sh hosfile路径 节点数 训练方案`

- sft:

    以SWE数据集为例: `MODEL=path/to/DeepSeek-V4.1-Flash-1017 DATASET=path/to/SWE-rebench-openhands-trajectories/resolved.jsonl RCCLENV=/path/to/rcclenv.sh bash run_train.sh hostfile 16 swe`


## 简单调参
ms-swift自有参数和megatron-lm参数相互搭配组合, 
- ms-swift在swift/megatron/arguments/megatron_args.py中定义参数
- 对于没有定义的, 可以通过--megatron_extra_kwargs直接映射到transformerconfig

常见的参数设置方法如下所示:

- 切分配置相关参数
    ```python
    --tensor_model_parallel_size 1
    --sequence_parallel true
    --context_parallel_size 1
    --pipeline_model_parallel_size 1
    --expert_model_parallel_size 1
    --expert_tensor_parallel_size 1
    ```
- 显存优化相关参数
    ```python
    # offload
    # 用于sft/pretrain
    --optimizer_cpu_offload true 
    --optimizer_offload_fraction 1.0 
    --use_precision_aware_optimizer true
    # 用于grpo/gkd等 rollout 场景
    --offload_optimizer true
    --offload_mode true
    --offload_bridge true # 仅 GRPO/GKD：导出的 HF 权重放 CPU 主存
    --offload_teacher_model true # 仅 GKD：teacher 放 CPU

    # recompute
    --recompute_granularity full # selective 配合--recompute_modules, 默认 core_attn；另有 moe_act layernorm mla_up_proj mlp moe
    --recompute_method uniform # uniform / block 
    --recompute_num_layers 1 #需要被整除
    --mhc_recompute_layer_num 1 # 仅dsv4的mhc

    # 分布式ddp优化器
    --use_distributed_optimizer true

    ```
- 性能优化相关参数
    ```python
    --overlap_grad_reduce true 
    --attention_backend flash
    --moe_permute_fusion true 
    --moe_grouped_gemm true 
    --moe_shared_expert_overlap true 
    --moe_aux_loss_coeff 1e-6 
    --megatron_extra_kwargs '{"moe_router_fusion": true,}' # 无语义校验，绕过检查, 字段名必须在 mcore 里存在, 给 swift 没暴露的 mcore 字段开口子
    ```
- 数据集配置相关参数
    ```python
    --finetune #断点续训
    --max_length 8192 #最大的seq, 超出会截断
    --packing true
    --truncation_strategy #对于超长数据处理: delete(默认, 跳过数据), left留末尾丢开头, right留开头丢末尾, split(切成多个batch, 只能pretrain用)
    --streaming true # 流式, 配合train_iter使用
    --split_dataset_ratio 0.01 #未设置--val_dataset时从训练集中抽部分做eval
    --system # 给样本加上system prompt, 在样本没有system字段时补上.
    --add_non_thinking_prefix true #对于没有think数据集, 自动补上一个空的think的标识
    --loss_scale ignore_empty_think  #将空think块的loss权重设置为0. 可选参数:
        # - default: SFT, 只对 assistant 回复算 loss（含历史轮，权重 1）；system/user/多模态 token 不算	
        # - last_round: RLHF（DPO/GRPO 等）, 只对最后一轮 assistant 回复算 loss（最后一个 user 之后的内容）
        # - all: swift pt, 所有 token 都算 loss，包括 system/user
    ```
- 训练方案相关参数
    ```python
    --tuner_type full #可选 full(全参训练) / lora(冻结基座) / lora_llm(只对llm)
        # - lora时: --target_modules [all-linear]在指定层使用低秩矩阵, --lora_rank/--lora_alpha 输出adapter, --merge_lora 控制导出时是否合并
        # - lora_llm时: merge_lora=true

    --num_train_epochs # 训练集过几遍, 会覆盖train_iters
    --language_model_only true # 多模态模型只跑文本模型
    # 加载vit但是只训练纯文本: --language_model_only false, --freeze_vit true, --freeze_llm false, freeze_aligner true
    ```