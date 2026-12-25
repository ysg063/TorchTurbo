# KDA KCP 与 Ulysses 基准：A3 镜像运行记录

记录 [基准方法](kda_kcp_npu.md) 在 A3 镜像上的实际运行结果，按时间倒序排列。数值取自基准脚本在 rank 0 打印的 JSON 和各组合的 torchrun 日志，没有二次加工。文中的"比值"均指同一后端下 Ulysses 耗时除以 KCP 耗时，大于 1 表示 KCP 更快。

## 2026-12-25：首轮

### 结论

- **AscendC 后端两条路径都能跑通。** 8 卡端到端在 65536 和 131072 两档通过预检并完成计时，Ulysses 耗时是 KCP 的 1.11 倍和 1.02 倍。8192 和 32768 两档的预检相对误差略超 5% 的阈值，没有进入计时。算子基准四档全部通过，`fwd_bwd` 下 Ulysses 耗时是 KCP 的 1.59 到 1.87 倍。
- **FLA 后端 14 个组合全部中止，本轮没有计时数据。** 预检阶段执行 KCP 前向时，镜像内的 Triton-Ascend 编译 `pre_process_fwd_kernel_merged` 触发 `UNREACHABLE`，进程收到 SIGABRT。Ulysses 路径自己的前向和反向内核在同一镜像上都能编译并运行，但预检总会执行 KCP，所以 `--path ulysses` 的组合也一并中止。
- 中止是否由 Triton-Ascend 版本引起没有验证，见[未验证项](#未验证项)。

### 环境

| 项目 | 取值 |
| --- | --- |
| 运行时间 | 2026-12-25 15:22–15:45（北京时间），另有一次单独重跑，见[运行过程中的一处干扰](#运行过程中的一处干扰) |
| 任务 | iTASK 普通任务，单机 A3，8 卡，64 核，800 GiB 内存 |
| NPU | 8 张 `Ascend910_9382`，`torch.npu.device_count()` 为 8 |
| 镜像 | 按本仓库 `docker/npu/Dockerfile_aarch64` 构建的 2026-12-24 版本 |
| 代码 | 分支 `perf/kda-kcp-npu`，提交 `ceee34f8` |
| 容器内额外安装 | 仅 `omegaconf==2.4.0`。它是 TorchTurbo 的运行依赖，镜像里没有。FLA、fla-npu、Triton 均为镜像自带，未改动 |

基准在 rank 0 打印的版本：

| 包 | 版本 |
| --- | --- |
| flash-linear-attention | `0.6.0+fix0001`，上游 620fe8dd |
| flash-linear-attention-npu-a3 | `26.10.0+post1.fix0001`，上游 ec7585b3 |
| torch / torch_npu | `2.10.0+cpu.nomimalloc` / `2.10.0.post7` |
| triton / triton-ascend | `3.5.0` / `3.2.2.post2` |
| transformers | `5.23.0` |

运行时 `triton.__version__` 报告 `3.2.0`，FLA 导入时提示低于其推荐的 3.3.0。

28 个组合与[方法文档](kda_kcp_npu.md)的三组命令逐条一致，每个组合单独起一个 `torchrun --standalone`，按冒烟、正式矩阵、算子矩阵的顺序串行执行。运行前在单进程里核对了基准调用的全部 FLA 和 fla-npu 接口，并对两个后端各做了一步 512 token 的前向反向，均通过。

### 结果

#### 2 卡冒烟

`--sp-size 2 --heads 8 --layers 2 --lengths 1536 2560 --warmup 2 --windows 2 --steps 3`。每卡 2048 个 token，第二篇文档跨卡。

| 后端 | 路径 | 稳态 step | 全局 tokens/s | 峰值显存 | 预检最差相对误差 | 整个组合用时 |
| --- | --- | --- | --- | --- | --- | --- |
| AscendC | Ulysses | 36.7 ms | 111550 | 357 MiB | 1.72e-2（`layers.1.beta.weight`） | 29 s |
| AscendC | KCP | 39.9 ms | 102536 | 359 MiB | 同上 | 21 s |
| FLA | Ulysses | 中止 | | | | 71 s |
| FLA | KCP | 中止 | | | | 52 s |

两个窗口的 step 时间：Ulysses 为 36.8 和 36.6 ms，KCP 均为 39.9 ms。两个 AscendC 组合的 `loss_rel` 为 1.58e-5，`logits_rel_l2` 为 9.50e-3。这一档总共 4096 个 token，KCP 比 Ulysses 慢 9%。

#### 8 卡端到端（正式矩阵）

`--sp-size 8 --heads 16 --layers 4 --lengths <tokens> --checkpoint --warmup 5 --windows 5 --steps 5`，单篇文档。

| 后端 | tokens | Ulysses | KCP | 比值 | 全局 tokens/s（Ulysses / KCP） | 峰值显存（Ulysses / KCP） | 预检最差相对误差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AscendC | 8192 | 未计时 | 未计时 | | | | 超阈值 |
| AscendC | 32768 | 未计时 | 未计时 | | | | 超阈值 |
| AscendC | 65536 | 208.5 ms | 188.0 ms | 1.11 | 314319 / 348547 | 1705 / 1708 MiB | 4.40e-2（`layers.0.dt_bias`） |
| AscendC | 131072 | 416.3 ms | 406.2 ms | 1.02 | 314820 / 322677 | 2973 / 2976 MiB | 4.31e-2（`embed.weight`） |
| FLA | 8192 ~ 131072 | 中止 | 中止 | | | | |

通过的两档，五个窗口的 step 时间：

| tokens | 路径 | 五个窗口（ms） | `loss_rel` | `logits_rel_l2` | 首步 / 末步 loss |
| --- | --- | --- | --- | --- | --- |
| 65536 | Ulysses | 208.5、208.4、208.5、208.9、208.6 | 8.52e-6 | 2.32e-2 | 5.5899 / 0.1074 |
| 65536 | KCP | 188.4、188.5、188.0、187.3、187.6 | 8.52e-6 | 2.32e-2 | 5.5865 / 0.1083 |
| 131072 | Ulysses | 416.1、416.2、416.3、416.4、416.4 | 6.02e-6 | 2.31e-2 | 6.1378 / 0.6331 |
| 131072 | KCP | 397.4、406.5、407.3、406.2、403.1 | 6.02e-6 | 2.31e-2 | 6.1383 / 0.6332 |

每个组合的用时：AscendC 为 26 到 46 s，FLA 为 54 到 112 s。

#### 8 卡算子基准

`--heads 32 --lengths <tokens> --warmup 5 --iters 30`，单篇文档。每个组合同时测 Ulysses 和 KCP 的 `fwd` 与 `fwd_bwd`。时间取各轮中位数的最慢 rank。

| 后端 | tokens | `fwd` Ulysses | `fwd` KCP | 比值 | `fwd_bwd` Ulysses | `fwd_bwd` KCP | 比值 | `fwd_bwd` 全局 tokens/s（Ulysses / KCP） | 峰值显存（Ulysses / KCP） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AscendC | 8192 | 2.821 ms | 1.454 ms | 1.94 | 5.059 ms | 3.173 ms | 1.59 | 1.62e6 / 2.58e6 | 321 / 319 MiB |
| AscendC | 32768 | 8.165 ms | 3.536 ms | 2.31 | 15.555 ms | 8.820 ms | 1.76 | 2.11e6 / 3.72e6 | 1092 / 1066 MiB |
| AscendC | 65536 | 15.848 ms | 6.558 ms | 2.42 | 30.557 ms | 16.561 ms | 1.85 | 2.14e6 / 3.96e6 | 2119 / 2061 MiB |
| AscendC | 131072 | 31.207 ms | 12.499 ms | 2.50 | 60.132 ms | 32.167 ms | 1.87 | 2.18e6 / 4.07e6 | 4174 / 4052 MiB |
| FLA | 8192 ~ 131072 | 中止 | 中止 | | 中止 | 中止 | | | |

四档的预检最大相对误差均为 `last_dv`，取值在 4.08e-3 到 4.09e-3 之间。以 8192 为例，其余各项：`out` 2.66e-3、`dq` 2.69e-3、`dk` 2.99e-3、`dv` 3.05e-3、`dg` 3.13e-3、`dbeta` 2.73e-3、`dA_log` 1.82e-3、`ddt_bias` 1.93e-3、`first_out` 2.67e-3。

每个组合的用时：AscendC 为 26 到 31 s，FLA 为 58 到 68 s。

### 失败分析

#### FLA 后端：14 个组合全部在预检阶段中止

每个 FLA 组合都有一到多个 rank 收到 SIGABRT（torchrun 记录的退出码为 -6），日志里的报错是：

```text
%183 = "builtin.unrealized_conversion_cast"() : () -> tensor<64xi32>
encountered AddPtrOp produced by unsupported operation
UNREACHABLE executed at /home/triton_build_dir/triton-ascend/third_party/ascend/lib/TritonToLinalg/BlockPtrAnalysis.cpp:505!
```

这是 Triton-Ascend 编译器在 lowering 阶段遇到了不支持的写法。出错的是 FLA 的 `fla/ops/cp/chunk_delta_h.py` 中的 `pre_process_fwd_kernel_merged`，它由 `chunk_gated_delta_rule_fwd_h_pre_process` 在传入 `cp_context` 且本 rank 不是文档链末端时启动。

三条证据：

1. **内核启动顺序。** 在 2 卡冒烟的 `fla / ulysses` 组合上，给每个 Triton 内核启动前加上名字打印，崩溃前的顺序如下。前一段是 Ulysses 路径的前向和反向，全部执行完毕；后一段是预检中的 KCP 前向，走到 `pre_process_fwd_kernel_merged` 时进程中止。

   ```text
   # Ulysses 路径，每层每个 rank 一轮，正常结束
   causal_conv1d_fwd_coregrid_kernel, l2norm_fwd_kernel, fused_beta_sigmoid_fwd_kernel,
   kda_gate_chunk_cumsum_vector_kernel_npu,
   chunk_kda_fwd_kernel_intra_sub_chunk_npu, chunk_kda_fwd_kernel_diag_solve_npu,
   chunk_kda_fwd_kernel_inter_solve_fused_npu, recompute_w_u_fwd_kda_kernel_npu,
   chunk_gated_delta_rule_fwd_kernel_h_blockdim64_npu, chunk_gla_fwd_kernel_o_npu
   chunk_kda_bwd_kernel_dAv_npu, chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64_npu,
   chunk_kda_bwd_kernel_wy_{v_part,k_part,dw_part,dA_finalize}_npu,
   chunk_kda_bwd_kernel_intra_{dq_db,dkt_future,dk_dg}_npu,
   chunk_local_cumsum_vector_kernel_npu, kda_gate_bwd_kernel_npu,
   l2norm_bwd_kernel, fused_beta_sigmoid_bwd_kernel, causal_conv1d_bwd_coregrid_kernel

   # 预检里的 KCP 前向
   causal_conv1d_fwd_kernel, causal_conv1d_fwd_kernel_scalar, _silu_kernel, l2norm_fwd_kernel,
   fused_beta_sigmoid_fwd_kernel, kda_gate_chunk_cumsum_vector_kernel_npu,
   chunk_kda_fwd_kernel_intra_sub_chunk_npu, chunk_kda_fwd_kernel_diag_solve_npu,
   chunk_kda_fwd_kernel_inter_solve_fused_npu, recompute_w_u_fwd_kda_kernel_npu,
   pre_process_fwd_kernel_merged   <- rank 0 在此中止
   merge_fwd_bwd_kernel            <- rank 1 在 rank 0 退出前已启动
   ```

2. **编译缓存。** 整轮运行结束后，`~/.triton/cache` 里没有最终产物的内核目录只有 `pre_process_fwd_kernel_merged`，对应 2 卡和 8 卡的几种形状；其余内核都有 `.npubin`。

3. **Ulysses 路径本身可用。** 同一轮里 Ulysses 的前向和反向内核在同一编译器上全部编译成功。预检会先在同一份初始权重上跑 Ulysses 再跑 KCP，与 `--path` 的取值无关，所以 FLA 的 `--path ulysses` 组合同样中止。算子基准的预检也是两条路径都跑，4 个 FLA 组合的日志报错相同。

出错的内核属于 FLA 620fe8dd 中通用的 CP 代码。FLA 4568ede 另有一份为 Triton-Ascend 重写的实现 `fla/ops/cp/backends/triton_ascend/chunk_delta_h.py`（`pre_process_fwd_kernel_merged_npu` 等），其 NPU extra 声明的是 `triton-ascend==3.6.0`。现象与"旧内核需要更新的 Triton-Ascend，或新内核才能在 3.2.2 上编译"相符，但两个方向都没有实测。

#### AscendC 端到端：8192 和 32768 预检超出阈值

四个组合都在预检处抛出 `RuntimeError: End-to-end KCP check failed`，没有进入计时。rank 0 的报错：

```text
8192:  {'layers.2.a_log': 0.05212, 'layers.2.beta.weight': 0.05006, 'layers.3.beta.weight': 0.05222}
32768: {'layers.0.a_log': 0.05396}
```

默认阈值是 0.05。同一后端下 KCP 与 Ulysses 的梯度相对误差，超标的是 `a_log` 和 `beta.weight` 这两个参数的梯度。通过的 65536 和 131072 两档最差值是 4.40e-2 和 4.31e-2，也接近阈值；2 卡冒烟是 1.72e-2，算子基准是 4.1e-3。

方法文档对预检的说明是：通过只表示初始单步在设定误差范围内，不能证明长期收敛一致。

#### 运行过程中的一处干扰

矩阵运行期间，为了定位 FLA 的中止原因，在同一个容器里额外启动了一个 2 卡的诊断运行，与 `e2e__fla__kcp-65536__n8` 重叠。该组合随后在 HCCL 初始化时报错退出，退出码是 -15 和 -9，日志里没有上面的编译器报错：

```text
Communication_Error_Bind_IP_Port(EI0020): Failed to enable listening for the NPU network adapter socket.
Reason: The IP address ... and port 16666 ...
```

这是两个任务共用一台机器时后启动者撞上 HCCL 端口，和 FLA 内核无关。矩阵结束后按原命令把这个组合单独重跑了一次（15:50–15:51），结果与其余 FLA 组合相同：`BlockPtrAnalysis.cpp:505` 的 `UNREACHABLE`，退出码 -6。上文的"14 个组合"以重跑结果为准。诊断运行没有与任何 AscendC 计时组合重叠。

### 其它观察

- FLA 导入时打印 `Current Triton version 3.2.0 is below the recommended 3.3.0 version`。pip 里 `triton` 的发行版本是 3.5.0，但运行时 `triton.__version__` 是 3.2.0。
- fla-npu 的 AscendC 算子全部经 Stable-ABI 启动器绑定（`backend=stable`）。
- 同一机器上并行运行两个分布式任务时，后启动的任务需要设置不同的 HCCL 端口范围，否则在通信域初始化时报 `EI0020`。

### 未验证项

- FLA 内核中止与 Triton-Ascend 版本的因果关系。换一版 Triton-Ascend 能否编译 620fe8dd 的 `pre_process_fwd_kernel_merged`，以及 4568ede 的昇腾专用实现能否在 3.2.2.post2 上编译，都没有测。
- FLA 后端 Ulysses 路径的端到端和算子耗时。路径本身可用，但被预检中的 KCP 拖累，本轮没有数据。

### 局限

- 每个组合只跑了一次。计时是 5 个窗口（端到端）或 30 次（算子）的中位数，抖动见上面的窗口数据。
- AscendC 端到端的预检结果处在阈值边缘，通过和未通过的两档相差不到 0.01。
- 只测了 8 卡 SP=8 一种正式配置，没有测 16 卡或 `--sp-size 4`。
- 运行期间同账号另有一个 4 卡任务在集群内运行，是否与本任务同在一台物理机上没有核对。

### 原始数据

保存在运行任务的持久化目录下，没有提交到仓库：

- `progress.log`：每个组合一行结果和汇总表
- `probe.log`：运行前的接口和版本核对
- `results.jsonl`：每个组合一行，含基准脚本打印的全部 JSON
- `logs/<组合>.log`：每个组合完整的 torchrun 输出
