# 在昇腾上对比 KDA 的 KCP 和 Ulysses

主要看 [TorchTurbo 端到端训练基准](../scripts/benchmarks/benchmark_kda_e2e_npu.py) 的稳态 step 时间和全局 tokens/s。先在同一后端比较 Ulysses 和 [KCP](https://github.com/fla-org/flash-linear-attention/blob/620fe8dd98353f6ff7aeac7e271b4a3642ea7522/fla/ops/cp/README.md)，再比较两个后端。下表是两个基准共用的 KDA 核心路径。

实际运行的结果和失败记录见 [运行记录](kda_kcp_npu_results.md)。

| 后端 | Ulysses 基线 | KCP 实验路径 |
| --- | --- | --- |
| `fla` | TorchTurbo 的 `ops.kda(impl="fla_kda")` | FLA 原生 `chunk_kda(..., cp_context=cp)`，使用 Triton-Ascend |
| `ascendc` | TorchTurbo 的 `ops.kda(impl="ascendc_kda")` | 脚本用 fla-npu 独立算子、HCCL 和自定义 autograd 组合的原型 |

两个后端复用 FLA 的 `build_cp_context` 生成连续分片元数据。FLA 两条路径使用默认反向重算，AscendC 两条路径保存中间量。跨后端比较包含这种差异和算子拆分的影响。不能将全部差值归因于通信。

## 准备主仓 A3 镜像

以 [TorchTurbo 主仓 9e7a12c 的 NPU Dockerfile](https://github.com/inclusionAI/TorchTurbo/blob/9e7a12c36eae39c8d79d92f8bd70730743722b13/docker/npu/Dockerfile_aarch64) 为准。四组实验使用同一个 A3 镜像，保留镜像内的算子包和补丁。不要在容器内再安装其他版本的 FLA、fla-npu 或 Triton。

| 组件 | 镜像版本及来源 |
| --- | --- |
| 基础镜像 | `quay.io/ascend/cann:9.2.1-a3-openeuler24.03-py3.11` |
| 框架 | `torch==2.10.0+cpu.nomimalloc`、`torch_npu==2.10.0.post7`、`transformers==5.23.0` |
| Triton | 依次安装 `triton==3.5.0` 和 `triton-ascend==3.2.2.post2` |
| FLA | [620fe8dd](https://github.com/fla-org/flash-linear-attention/tree/620fe8dd98353f6ff7aeac7e271b4a3642ea7522) 加 [HCCL 和 KDA 反向修复](../docker/npu/patches/flash-linear-attention/0001-hccl_fix_uboverflow.patch)，版本为 `0.6.0+fix0001` |
| fla-npu | [ec7585b3](https://github.com/flashserve/flash-linear-attention-npu/tree/ec7585b32cfd63cbf1734a11ba51a99cb94b7361) 加 [KDA 前向舍入修复](../docker/npu/patches/flash-linear-attention-npu/0001-kda_fix_forward_rounding.patch)，使用 `FLA_NPU_SOC=ascend910_93` 和 `FLA_NPU_LOCAL_VERSION=post1.fix0001` 构建 `flash-linear-attention-npu-a3==26.10.0+post1.fix0001` |

已有该镜像可以直接使用。需要重建时，在 AArch64 构建机上从 TorchTurbo 根目录运行。构建上下文选 `docker/npu`，以便 Dockerfile 复制两个补丁目录。

```bash
docker build -f docker/npu/Dockerfile_aarch64 -t torchturbo-kcp:a3 docker/npu
```

在已挂载昇腾设备和 TorchTurbo 源码的容器内执行以下检查。若仅有基础训练镜像，先补齐 [TorchTurbo 运行依赖](../pyproject.toml) 中缺少的包。确认 `fla` 和 `fla_npu` 从镜像加载，避免本地源码遮蔽已安装的包。

```bash
npu-smi info
python - <<'PY'
from importlib.metadata import version
import torch_npu
import fla
import fla_npu
from fla.modules.convolution import causal_conv1d
from fla.ops.cp import build_cp_context
from fla.ops.kda import chunk_kda
from fla_npu.ops.ascendc import (
    npu_chunk_fwd_h, npu_chunk_gated_delta_rule_bwd_dhu,
    npu_chunk_kda_fwd_prepare, npu_chunk_kda_fwd_finalize,
    npu_chunk_kda_bwd_prepare, npu_chunk_kda_bwd_finalize,
    npu_pre_process_fwd_kernel_merged, npu_pre_process_bwd_kernel_merged,
    npu_merge_fwd_bwd_kernel,
)
print(fla.__version__, fla.__file__)
print(version("flash-linear-attention-npu-a3"), fla_npu.__file__)
PY
```

两个基准启动时由 rank 0 打印 `versions` 和 `fla_path`。先核对版本再比较性能，`null` 表示未找到对应发行包的元数据。镜像内的 [build_cp_context](https://github.com/fla-org/flash-linear-attention/blob/620fe8dd98353f6ff7aeac7e271b4a3642ea7522/fla/ops/cp/context.py#L163-L180) 默认连续切分，不接受 `layout` 参数。导入检查只验证 Python 入口，仍需用下面的两卡实验验证设备内核、跨卡通信和数值。

## 主测试 · TorchTurbo 端到端训练

从 TorchTurbo 根目录运行。两卡用例中每卡 2048 个 token，文档边界在 1536，第二篇跨卡。每次启动先在同一份初始权重上校验 Ulysses 和 KCP，再只训练并计时指定路径。每个组合启动独立进程，避免另一组的权重更新和 AdamW 状态影响对比。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
module=scripts.benchmarks.benchmark_kda_e2e_npu
for backend in fla ascendc; do
  for path in ulysses kcp; do
    torchrun --standalone --nproc-per-node=2 -m "$module" \
      --backend "$backend" --path "$path" --sp-size 2 --heads 8 --layers 2 \
      --lengths 1536 2560 --warmup 2 --windows 2 --steps 3 || exit 1
  done
done
```

### 测量范围

- 独立的 `TurboModel` 通过 `engine.build_model(load_weights=False)` 构建并初始化。每个 SP 组共享一行随机 token，DP 组使用不同种子。固定输入和文档边界，计时前构建 CP 元数据，不含数据加载、分词、编译预热或保存 checkpoint。
- TorchTurbo 在模型入口切分序列，每个 KDA 层由 FSDP2 分片。完整 step 包含清梯度、embedding、多层 KDA、LM head、`engine.compute_loss` 的 packed next-token 交叉熵、反向与梯度同步，以及 `engine.prepare_optimizer` 创建的 AdamW 更新。loss 按 TorchTurbo SFT 适配器的无 `num_items_in_batch` 路径乘回 SP 大小。
- 每层使用 RMSNorm、QKV/衰减/beta 投影、三路核宽 4 的因果卷积、KDA、逐头 RMSNorm、输出门控、输出投影和残差。四路均用 [FLA Triton 卷积](https://github.com/fla-org/flash-linear-attention/blob/620fe8dd98353f6ff7aeac7e271b4a3642ea7522/fla/modules/conv/cp/ops.py)，Ulysses 在聚合序列后卷积，KCP 通过 SP 组交换同文档历史及其梯度。`--backend` 只指定 KDA 后端。KCP 编排在基准内完成，不需要改训练 YAML 或注册业务模型。
- 默认 4 层、8 头、头维 128、隐藏维度 `heads * 128`、词表 1024、BF16 混合精度、AdamW 学习率 1e-4 和权重衰减 0.01。默认启用 TorchTurbo 层级激活重算，用 `--no-checkpoint` 关闭。模型不包含 FFN、MoE 或其他注意力层。改变头数也会改变投影计算量。
- `--sp-size` 默认等于总卡数，至少为 2，必须能整除总卡数、头数和全局序列长度。每卡至少 3 个 token。每篇长度为正，至少有一篇包含两个 token。每张卡只处理本 SP 组的一段，不能重复计算吞吐。

### 精度与计时

预检比较 loss、logits 和每个参数梯度的相对 L2 误差。先对 FSDP 各分片的平方和做全局归约，再开方求比值。默认 `--tolerance 0.05` 用于筛查，超限或出现非有限值即停止。预检会额外持有一份参考梯度和 logits，显存紧张时先减小层数或序列长度。通过预检只表示初始单步在设定误差范围内，不能证明长期收敛一致。

默认预热 5 次参数更新，随后测 5 个窗口，每个窗口连续 5 步。只在窗口边界同步设备，每个窗口取最慢 rank 的平均每步毫秒数，最后取中位数。rank 0 打印 JSON。

| 字段 | 含义 |
| --- | --- |
| `median_step_ms` | 主要指标。同一后端下用 Ulysses 时间除以 KCP 时间，大于 1 表示 KCP 更快 |
| `window_step_ms` | 各窗口耗时，用于检查抖动 |
| `global_tokens_per_step` | 每行 token 数乘 DP 大小，SP 组内每个 token 只统计一次 |
| `global_tokens_per_s` | 全局每步 token 数除以每步秒数 |
| `peak_allocated_mib` | 计时阶段各卡的最大 PyTorch 已分配显存，不含部分外部分配 |
| `first_loss`、`last_loss` | 计时阶段首尾 step 的平均 loss |

### 正式对比

先固定 8 卡、SP=8、4 层、16 头，按显存逐步增大全局长度。对比时保持后端、卡数、SP、文档边界、头数、层数、重算与步数一致。再分别切换重算、修改 packed 分布或用 `--sp-size 4` 观察 DP=2 的场景。改变 SP 也会改变每步全局 token 数，跨配置时同时看吞吐。

```bash
for backend in fla ascendc; do
  for tokens in 8192 32768 65536 131072; do
    for path in ulysses kcp; do
      torchrun --standalone --nproc-per-node=8 -m "$module" \
        --backend "$backend" --path "$path" --sp-size 8 --heads 16 --layers 4 \
        --lengths "$tokens" --checkpoint --warmup 5 --windows 5 --steps 5 || exit 1
    done
  done
done
```

## 辅助测试 · 算子与通信

用 [算子基准](../scripts/benchmarks/benchmark_kda_kcp_npu.py) 解释端到端结果。计时仅包含 KDA 核心、布局转换和并行通信，输入是合成 Q/K/V、gate、beta 和上游梯度，不含卷积、投影、FSDP2 或优化器。

先用两卡单文档检查跨卡状态，再用四卡覆盖中间 rank 上的文档切换、多 rank 合并和不跨卡的对照组。每个进程使用一张 NPU，整个 WORLD 作为单个 SP 组。每条命令自动运行同一后端的 Ulysses 和 KCP。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
bench=scripts/benchmarks/benchmark_kda_kcp_npu.py
for backend in fla ascendc; do
  torchrun --standalone --nproc-per-node=2 "$bench" --backend "$backend" --heads 8 --lengths 4096 --warmup 2 --iters 5
  torchrun --standalone --nproc-per-node=4 "$bench" --backend "$backend" --heads 8 --lengths 1536 2560
  torchrun --standalone --nproc-per-node=4 "$bench" --backend "$backend" --heads 8 --lengths 1024 1024 1024 1024
done
```

`--lengths` 是全局每篇文档的有效长度，禁止零长段。总长度必须能被卡数整除，单篇长度可以不整除。为同时运行 Ulysses，头数也须能被卡数整除。固定 B=1、Q/K/V 等头、D=128、chunk=64，BF16 Q/K/V 和 gate，FP32 beta logits 与 gate 参数，核内 L2 归一化、sigmoid 和 safe gate，lower_bound=-5。采用较弱的衰减，便于暴露漏传状态的问题。

两卡单文档只需合并一个相邻 rank 的摘要，通信仍用 AllGather。四卡单文档能覆盖多段矩阵合并。全局长度 4096 时，`1536 2560` 让 rank 1 接收前一篇文档的状态，并向 rank 2 发送后一篇文档的摘要。四篇各 1024 的输入没有跨卡依赖，当前实现仍执行集合通信，可测固定开销。

### 算子实验矩阵

建议一次只改变一个变量。下表给出起始测试点，可按实际卡数和显存调整。数值校验会同时持有两路结果。

| 研究问题 | 固定条件 | 扫描变量 |
| --- | --- | --- |
| KCP 从多长的序列开始获益 | 8 卡、32 头、单文档 | 全局长度 8K、32K、64K、128K |
| 增加卡数能否缩短同一任务的耗时 | 32 头、全局 32K、单文档 | 2、4、8 卡 |
| 每卡工作量固定时能否保持吞吐 | 32 头、每卡 4K、单文档 | 2、4、8 卡，全局长度为卡数乘 4K |
| 头数如何影响两种并行方式 | 8 卡、全局 32K、单文档 | 8、16、32、64 头 |
| 文档边界如何影响耗时 | 4 卡、8 头、全局 4096 | 单篇 4096、两篇 1536 和 2560、四篇各 1024 |

先运行第一组，找到耗时比接近 1 的区间，再在区间内加密长度取点。

```bash
for backend in fla ascendc; do
  for tokens in 8192 32768 65536 131072; do
    torchrun --standalone --nproc-per-node=8 "$bench" --backend "$backend" \
      --heads 32 --lengths "$tokens" --warmup 5 --iters 30
  done
done
```

### 算子结果

- `max_rank_relative_l2` 报告各 rank 中最大的相对 L2 误差。校验同一输入和上游梯度下的输出、七个输入梯度，另查开头 64 个 token 的输出与末尾 64 个 token 的 dV。A_log 和 dt_bias 梯度在比较前按组求和。默认 0.03 为筛查阈值，超限或非有限值会停止计时。基线是同后端 Ulysses，不能代替独立 FP32 参考。
- `fwd` 打开梯度记录，`fwd_bwd` 完成一次前反向。每轮同步设备计时，先取最慢 rank，再取各轮中位数。记录 `median_ms`、全组 `global_tokens_per_s` 和最坏 rank 的 `peak_allocated_mib`。显存为 PyTorch 分配器统计，可能不含 HCCL 或算子外部分配。
- `ulysses_ms_over_kcp_ms` 大于 1 表示 KCP 更快。优先看 `fwd_bwd`。按相同卡型、拓扑、全局长度、文档边界和头数配对。H 个头时，每个方向每 rank 的 FP32 摘要为 `H * 128 * 256 * 4` 字节。以 32 头、8 卡为例，每 rank 摘要为 4 MiB，AllGather 输出缓冲为 32 MiB。摘要大小与序列长度无关，生成摘要和合并仍有计算开销。

### 两条 KCP 路径的计时范围

FLA 直接调用 [chunk_kda](https://github.com/fla-org/flash-linear-attention/blob/620fe8dd98353f6ff7aeac7e271b4a3642ea7522/fla/ops/kda/chunk.py) 的 eager CP 路径。AscendC 原型在 Prepare 和扫描之间调用 [fla-npu 的 CP 算子](https://github.com/flashserve/flash-linear-attention-npu/tree/ec7585b32cfd63cbf1734a11ba51a99cb94b7361/fla/ops/ascendc/cp)，由脚本发起 HCCL AllGather。前向发送末篇摘要并把 h0 写入首篇，反向发送首篇摘要并把 dht 写入末篇。两条路径都在计时前构建分片元数据。脚本测量整条 KDA 路径，未单独计时摘要生成、通信或合并。
