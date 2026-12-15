# Qwen4 35B A3B 的 Ascend A3 单机 R3 训练

本目录记录 2026-12-15 的 Qwen4 MoE GRPO 训练环境。目标机器为 Linux ARM64、16 张 Ascend 910_9382，原驱动为 25.5.1。原镜像为 `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3-openeuler`。[container.sh](container.sh) 按 digest 拉取，包含 openEuler 24.03 LTS-SP4、Python 3.12.13、CANN 9.3.0.P253、Torch 2.10.0+cpu 及 torch-npu 2.10.0.post7。保留镜像自带的 Python 和 CANN。

## 1. 在宿主机准备代码和输入

使用此 PR 的 head 或合并后的仓库，在仓库根目录执行。若已检出代码，跳过前两行。需要 GitHub、GitCode、Quay、Python 包源及编译依赖下载权限。源码目录必须尚不存在，下载中断时请使用新的目标目录。

```bash
git clone --single-branch --branch repro/rl-environment-20261215 https://github.com/wcj99/verl-ascend-recipe.git
cd verl-ascend-recipe
bash Qwen4-RL/restore.sh ./src
bash Qwen4-RL/restore.sh --verify ./src
```

[versions.lock](versions.lock) 固定四个完整提交。远端标签前缀为 `qwen4-rl-20261215/`。[REQUIRED_VERL.txt](REQUIRED_VERL.txt) 供仓库通用工具识别单个 verl 版本。完整安装请使用下方的专用脚本。

| 分支 | 源码目录 | 提交 |
| --- | --- | --- |
| verl | verl-qwen4-rl | d5e1f1c8 |
| vllm | vllm-qwen4exp_moe | 65ada0c4 |
| vllm-ascend | vllm-ascend-qwen4exp_moe | b5810e4d |
| FSDPTurbo | FSDPTurbo | 0e680f4b |

校验应输出六条 OK，包括 vLLM Ascend 的 catlass 及其 googletest。原训练目录中的 verl/recipe 未初始化，脚本保持这一状态。校验覆盖 HEAD 和受跟踪文件。临时文件、旧启动脚本、分析产物、未提交的 PLE 文档修改和二进制缓存不参与训练还原。

请自行准备有权使用的 Qwen4-35B-A3B 模型目录（含 33 个权重分片、配置、Python 实现和 tokenizer）、DAPO Math 17k 训练集及 AIME 2025 验证集。按实际情况替换以下绝对路径。模型实现会由训练程序加载，使用前请确认来源可信。

```bash
export MODEL_PATH=/path/to/Qwen4-35B-A3B
export TRAIN_FILE=/path/to/dapo-math-17k.parquet
export TEST_FILE=/path/to/aime2025/test.parquet
bash Qwen4-RL/container.sh
```

脚本使用独占的 16 卡机器、宿主网络和 IPC，将源码挂载到 /workspace，并只读挂载输入。使用新的容器名 qwen4-r3-repro，退出后可用 `docker start -ai qwen4-r3-repro` 返回。按集群策略配置驱动、设备和共享内存。原机采用 host IPC，开启了 privileged。这里仅映射必要的设备与驱动，未在新主机实测此启动方式。

## 2. 在新容器中安装和检查

在 /workspace 内执行。安装会更改当前 Python 环境，请只用于新容器。输入检查会顺序读取约 106 GiB。出现不匹配时先核实输入。模型权重、数据、镜像、驱动和第三方 wheel 均未随 PR 分发。

```bash
set -e
python3 Qwen4-RL/check.py inputs
bash Qwen4-RL/install.sh ./src
python3 Qwen4-RL/check.py inventory
python3 Qwen4-RL/check.py runtime ./src
```

[requirements-image.txt](requirements-image.txt) 是基于运行容器相对镜像的变更和已安装元数据提取的 49 个版本，包括 mathruler、NumPy 2.5.5 和 Transformers 5.26.0。安装使用 --no-deps 保留镜像内其他包，再按源码重新编译和可编辑安装四个项目。若包源缺少特定构建，需要提供对应 wheel 或设置 PIP_FIND_LINKS。原生扩展需要 A3 编译环境和足够的 CPU 内存。

[packages.snapshot](packages.snapshot) 是 299 条包名与版本记录。MindStudio 有同名多版本，清单只用于核对。vLLM Ascend 的安装元数据保留了较早的提交标识，实际代码固定在 b5810e4d。inventory 检查完整版本集合，runtime 另检查四个导入目录、原生扩展和可见设备数。检查版本无法证明二进制逐字节相同。

## 3. 核对配置，启动训练

```bash
bash Qwen4-RL/run-r3.sh ./src config > r3-config.log
python3 Qwen4-RL/verify_config.py ./src r3-config.log
# 确认配置通过、16 张卡均空闲后执行
bash Qwen4-RL/run-r3.sh ./src train
```

实际运行使用 FSDP、EP、VP 各 16，Rollout TP 2、DP 2、EP 4、PP 1。批大小 16，每个提示采样 5 次，输入和输出上限分别为 1024 和 2048，目标 1000 步，第 5 步采集 Rollout rank 0。为匹配原配置，入口在 run.sh 的 TP 8 默认值上追加 Hydra 覆盖项。最终值以配置输出为准。默认关闭定期保存和验证。

[r3-overrides.txt](r3-overrides.txt) 列出 128 项去重后的有效覆盖参数，路径用占位符表示。verify_config.py 比较原始 Hydra job 的完整配置摘要，忽略映射顺序及四处路径前缀的变化。建议使用无空格、无 Hydra 特殊字符的绝对路径。

在 src/verl-qwen4-rl 下检查本次生成的日志，将文件名替换为实际名称。

```bash
cd src/verl-qwen4-rl
python3 experiments/qwen4_rl/check_log.py logs/qwen4-r3-YYYYMMDD_HHMMSS.log --min-steps 5
```

检查器要求从第一步开始连续记录，每步有效且 training/rollout_logprobs_diff_mean 小于 0.01。它评估训练与推理的一致性，不能据此判断收敛或保证数值完全相同。

## 验证范围

已校验 56 个输入文件的 SHA-256，用独立源码检出核对四个提交及两个子模块，在原容器检查依赖与导入，并运行配置模式与原 Hydra 配置比对。尚未在全新容器执行完整编译或重新训练 1000 步。还原依赖上游继续提供固定镜像、源码、构建依赖和 Python 包。
