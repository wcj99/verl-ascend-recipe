# Qwen4 PLE 分片初始化

Last updated: 12/07/2026.

FSDP Turbo 默认仍使用原有的完整 state dict 广播路径。对于已经按 VP 行切分的 Qwen4 MoE PLE 表，可以显式启用：

```bash
TOTAL_TRAINING_STEPS=100 bash ./run_qwen4.sh \
  actor_rollout_ref.actor.fsdp_config.qwen4_ple_sharded_load=True
```

该参数可追加到现有启动命令，不需要修改 vLLM 或 vLLM Ascend。

启用后，checkpoint → Actor 初始化时，PLE 不再在每张卡上申请完整表进行广播。rank 0 从 CPU 源权重逐块拷贝并广播，每块最多 64 MiB，每个 rank 仅写入自己的 VP 行区间。FP32/BF16 精度沿用目标参数配置；普通权重、buffer 和 offload 处理沿用原有加载流程。Actor → vLLM 权重同步流程不受影响。

适用条件：非 LoRA 的 `qwen4_moe` 模型、`fsdp_turbo` 引擎，以及一个 `Shard(0)` mesh 轴，可同时存在 Replicate 轴。不支持的布局会显式报错。此开关不会自动设置 VP 大小。

rank 0 仍保留完整的 CPU checkpoint 源权重，且每张卡仍需容纳本地模型分片；64 MiB 仅是 PLE 临时传输块上限，不是总显存上限。此功能不处理 rollout KV cache、激活、优化器或其他大张量导致的 OOM。

验证覆盖：4 进程 CPU/Gloo、FP32/BF16、非均匀与空分片、复制 mesh 轴、缺失权重校验及广播块大小限制。完整 Ascend 训练需单独验证。
