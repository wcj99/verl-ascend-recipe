# Qwen4 MoE 在 Ascend 上的 GRPO 训练

从仓库根目录运行以下命令。训练环境需已加载 CANN，并安装支持 Qwen4 MoE 的 FSDPTurbo、vLLM 和 vLLM Ascend。
本次基于 [VeOmni PR #2](https://github.com/JeffDamon/VeOmni/pull/2) 中的 veRL 补丁和检查脚本适配，
兼容 FSDPTurbo `qwen4-sft-baseline` 的 `Qwen4MoeLMHead`。

## 快速启动

[`run.sh`](../../run.sh) 选择单机 16 卡的 R3 配置，再调用 [`run_qwen4.sh`](../../run_qwen4.sh) 组装训练参数。
直接运行后者会使用另一组默认值，需要单独开启 R3、FP32 LM Head 和 PLE 分片加载。

| 配置项 | `bash run.sh` 的默认值 |
| --- | --- |
| Actor | FSDP、EP、VP 均为 16，CP 和 SP 均为 1 |
| Rollout | TP 8、DP 1、EP 1、PP 1，每个 prompt 采样 5 条 |
| 长度 | 输入 1024、回答 2048、模型上下文 3072 tokens |
| 训练 | GRPO，批大小和 PPO mini-batch 均为 16，关闭 KL loss，500 步 |
| 验证与保存 | 启动前验证关闭，`trainer.test_freq=-1`、`trainer.save_freq=-1` |

默认模型在 `/mnt/share/weight/Qwen4-35B-A3B`，训练集在 `/mnt/share/weight/datasets/dapo-math-17k/dapo-math-17k.parquet`，
验证集在仓库父目录的 `datasets/aime2025/test.parquet`。可用 `MODEL_PATH`、`TRAIN_FILE`、`TEST_FILE` 分别覆盖。
配置检查也会校验这些文件是否存在。脚本启用了 `trust_remote_code`，请使用可信的模型目录。

```bash
# 只查看配置，不启动训练
bash run.sh --cfg job

# 训练 1000 步，在第 5 步采集 Rollout
PROFILE_STEP=5 TOTAL_TRAINING_STEPS=1000 bash run.sh
```

不指定 `PROFILE_STEP` 和其他采集参数时默认关闭 Profiling。开启后只选 Rollout 的 rank 0，
vLLM 跳过前 128 次迭代，最多采集 10 次。日志和采集目录共用实验名与时间戳，
默认写入 `logs/<实验名>-<时间戳>.log` 和 `profiles/<实验名>-<时间戳>/`。
可用 `PROFILE_DIR` 指定目录。显式传入 `global_profiler.save_path` 时该值优先。
如果自行传入完整的 vLLM `profiler_config`，请一并设置其中的 `torch_profiler_dir`。

## 适配范围

- **R3 路由回放**由两端配合完成。Rollout 用已有的 `enable_rollout_routing_replay` 返回各层专家编号。
  Actor 在前向和反向重计算中复用编号，用本地 logits 重新计算可求导的路由权重。
  重复编号的行（如未采集的末 token 或补齐行）使用本地路由。整批缺失路由、形状不匹配或层数不符会报错。
  此实现要求 `qwen4_moe`、`use_remove_padding=True`、CP 和 SP 均为 1、每个 token 至少选择两个专家。
- 训练和推理通过 **FP32 输出层** 对齐 logits 精度，两端均指定 `head_dtype=float32`。Actor 复用原权重对象，用 FP32 计算 logits，
  保留 FSDPTurbo 的分块损失接口。该路径要求无偏置输出层并关闭 `model.use_fused_kernels`。
- **vLLM 版本检查**保留正式版 0.22.0 的版本下限。对版本号较低的开发构建，额外检查
  `enable_return_routed_experts` 和 `aux_output_config`。正常结束且生成了 token 的请求若缺少专家编号，会立即报错。
- 启动脚本复用已有的 [PLE 分片初始化](../../docs/ascend_tutorial/zh/model_support/qwen4_ple_loading.md)。
  Qwen4 MoE 的 VP 与 FSDP 排除规则都指向 `ngram_embedding`。启动进程和 Ray 工作进程共用项目内的
  `TORCH_EXTENSIONS_DIR`，避免复用其他环境编译的扩展。

## 验证

```bash
PYTHONPATH="$PWD:$PYTHONPATH" python3 experiments/qwen4_rl/verify_alignment.py -v
# 替换为本次训练的日志文件名
python3 experiments/qwen4_rl/check_log.py logs/qwen4-r3-YYYYMMDD_HHMMSS.log --min-steps 5
```

第一条命令用 CPU 验证路由回放、梯度、FP32 投影和分块损失接口。第二条命令读取从第 1 步开始的连续训练日志，
要求每步有有效回答 token，且所有已完成步骤的 `training/rollout_logprobs_diff_mean` 均小于 0.01。
此阈值用于检查训练与推理的 log probability 一致性。模型效果需另看奖励和验证集得分。
