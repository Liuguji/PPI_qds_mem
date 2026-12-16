# 独立优化版 flow_imb_optimized

这是从当前已验证实现整理出的独立 Python 包。计算代码全部在本目录内，不依赖 `code/core` 或 `flow_imb_memory_study`。原有目录保持原状。

默认启用已实现的优化组合：**axis_tail_k 算子**（head t0/t3 `out=` 直写 + 尾部 t6/t7 Triton kernel + η 逐元融合，无 Triton 时自动回退到 axis_tail）、stage-major RK 工作区、低显存 dopri5、跳过未用插值、消峰一/二、H 轨迹预分配和及时释放旧正向状态。尚未实现的六列 k、flat 状态布局不在本版内；七列 RK 阶段导数及完整 RK 误差估计仍保留。

### 49 格点单卡和四卡基线（2026-12-15）

同一版求解代码在 A100-SXM4-40GB 上各跑一次到自然收敛，单卡 **3155.28 秒**，四卡 **818.74 秒**，端到端加速比 **3.854×**，并行效率 **96.35%**。相对[上一版](../docs/优化演进与实测结果.md)，四卡节省 166.31 秒，七项四卡输出逐位一致。

基准脚本在两组中均使用 `forward_executor="eta"`、`reverse_eta_broadcast=True`、`multigpu_trial_graph=False`，并设置 `QDS_N49_FUSED_HEAD=1`、`QDS_ETA_H_GRAPH=both` 和 `QDS_ETA_PACK_O=1`。单卡使用 `gpu_ids=[0], operator_counts=[49]`，四卡使用 `gpu_ids=[0,1,2,3], operator_counts=[10,13,13,13]`。该分片针对本机实测配置，未改动通用调度器或默认执行器。

[结果与精度校验](../docs/优化演进与实测结果.md) · [复现实验](examples/n49_a100_baseline.py)

### 工程验证记录（2026-11-11）

默认路径已包含 **RK阶段求和融合**、**仅读取dtype而不生成全状态abs**、**初始化f0直写flat输出**，以及此前验证的operator直写stage与正向/H段内端点导数缓存。

单卡A100、n=49/b=49、FP32、linear/H-only同配置完整流程：阶段求和版5494.263 s → dtype修复版5302.418 s → f0直写版 **5263.853 s**。f0单项减少38.566 s（0.727%）；相对11-07基线6527.935 s累计缩短19.364%。7个归档数组文件级一致，NFE/缓存命中和关键结果标量一致，allocated约31.911 GiB、reserved约35.086 GiB。

f0直写沿用`rhs_out`开关及适用条件；已有缓存时直接返回缓存，不重新计算。`stage_sum_fused=False`或`QDS_STAGE_SUM=0`可关闭阶段融合，`rhs_out=False`恢复初始化与阶段的普通包装路径。未启用无净收益的head双累加原型、CD32或输入flat复用候选。实现、边界和证据见[工程接入记录](docs/ENGINEERING_RELEASE_20261111.md)。以下旧日期的局部测量作为历史数据保留，后续完整对照见上方基线及优化纪要。

### t7 分块试验：已回撤（2026-11-15）

发现旧 t7 写法在 SM 12.0（RTX 5070 Ti，16 GB）+ Triton 3.4 下被 ptxas 溢出成 40 个寄存器、
**1394 个 spill**，n=49/b=49 从 A100 的 6.17 ms 退化到 145.37 ms。当天实现了一版分块 GEMM
（`32×128` 输出块、K 按 16 流式、`input_precision='ieee'`、掩码折在 epilogue），编译后 168 个
寄存器、0 spill、同一形状 **6.48 ms（22.4×）**；整条链路在 5070 Ti 上兑现为算子 4.00×、
完整 RHS 3.92×、n=36 的 9 点短流程 **17.59→4.91 s（3.585×）**，NFE、solve 次数、缓存命中与
峰值显存完全一致，`Hint`/`H0_diag`/`Imbalance` 等数组逐位相同。

**该实现已从生产代码移除**：真实生产在 A100，而改动只在 SM 12.0 生效，对 A100 收益为 0，
不值得为它维护两条路径。代码、测量与复现步骤见
[t7 分块试验记录](docs/KERNEL_T7_TILED_20261115.md)（实现在
`validation/t7_tiled_20261115/t7_tiled.patch`，需要时可打回）。

这次试验留下两条与后续相关的结论：

1. **旧写法在 Triton 3.4 下不挑架构。** 用 3.4 交叉编译到 sm_80/sm_90，ptxas 同样报
   7840/7924 字节 spill；A100 现在正常是因为它的环境是 Triton 3.1.0。**A100 升级 Triton
   到 ≥ 3.4 之前必须先重测 t7**，否则会静默退化。
2. **A100 上 t7 仍有空间。** 旧实现 6.17 ms 只用到约 35% 的 DRAM 带宽和 40% 的 FP32 峰值
   （含 PAD 浪费）；按带宽折算分块写法在 A100 上约 2.4–3.4 ms（1.8–2.6×），折合完整 n=49
   流程 6–8%（约 320–450 s）。这是屋顶线推算，尚未在 A100 实测（lab 当天不可达）。

## 使用方式

把整个 `flow_imb_optimized` 目录放在运行脚本旁边，安装 [requirements.txt](requirements.txt)。已验证环境是 PyTorch 2.5.1、torchdiffeq 0.2.5；完整流水线需要 CUDA。

```python
from flow_imb_optimized import flow_imb_memory_pipeline, OptimizationOptions

# 现有 n、hamiltonian、grid 和其他实验参数继续使用。
result = flow_imb_memory_pipeline(
    n, hamiltonian, dl_list=grid,
    gpu_ids='0',
    optimizations=True,             # 全部开启，默认值
    rtol=1e-6, atol=1e-6,
    ode_error_control='hamiltonian',
)
```

只需在原调用中把导入改成新包，并添加或修改 `optimizations` 参数。`hamiltonian` 的格式、网格、检查点、调度和返回物理量接口沿用当前实现。

```python
# 全关：reference RHS + 安装版标准 ODE + 普通轨迹存储。
result = flow_imb_memory_pipeline(n, hamiltonian, dl_list=grid,
                                optimizations=False, gpu_ids='0')

# 仅关闭消峰一，其余保持开启。
flags = OptimizationOptions(endpoint_output=False)

# 仅开启消峰一、二，其余全关。
flags = OptimizationOptions.disabled().with_overrides(
    endpoint_output=True, h_only_error=True)

result = flow_imb_memory_pipeline(n, hamiltonian, dl_list=grid,
                                optimizations=flags, gpu_ids='0')
```

也可传普通字典，例如 `optimizations={'endpoint_output': False}`；**字典中省略的项默认开启**。若希望从全关开始，请使用 `OptimizationOptions.disabled()`。关闭 `rhs_optimized` 时也需关闭 `axis_tail`，否则会直接报错。

## 多卡静态调度

在 Linux 多 GPU 上，可向 `flow_imb_memory_pipeline` 传 `forward_executor="process"`。采样卡在父进程计算，其他卡各用一个常驻进程，按原网格推进各自的固定算符分片。采样卡判断停止条件、保存检查点。正向结束后，子进程各自一次性交回末态，原有物理演化和反向流水线接续运行。默认执行方式为 `"thread"`。进程版正向采用逐内核提交，反向仍按原配置选择执行路径。

`forward_process_startup_s` 和 `forward_process_handoff_s` 分别记录启动及末态交接耗时，两项均计入正向与整程墙钟。`forward_process_workers` 提供各子进程的计数与显存分配峰值。使用进程版时，结果中的 `peak_allocated_bytes_scope` 标记了按卡合并各进程峰值所得的上界。

`forward_executor="eta"` 让采样卡推进正向 H 并决定 DOPRI5 的步长，各卡按同一套阶段 η 和积分权重推进本地算符。相邻区间最多有两个阶段包在途，算符端点逐一检查有限性，采样卡在发布检查点及完成正向前收齐结果。H 和每卡 O 都跨区间复用 FSAL 导数。物理演化开始前，各卡收到同一个最终 H。该执行器支持单卡和多卡，要求 H 控制误差、低存储 DOPRI5、`axis_tail_k` 和默认内核优化配置。可与反向 η 广播同时启用，`forward_eta_metrics` 记录正向 H 及逐卡 O 的实际求导次数和传输字节。[正向计时与数值验证](../docs/优化演进与实测结果.md)

实验选项 `reverse_eta_broadcast=True` 让第一张 GPU 在每个反向区间的 H 锚点上求一次 DOPRI5。本卡直接回放求导阶段的 η、积分权重和接受决定，有其他卡时才向它们发送。每张卡继续推进自己持有的算符，拒步按原控制器的决定重试。该选项支持固定 H 生产卡、`axis_tail_k`、低存储 DOPRI5 和默认优化开关，要求按 H 控制误差、关闭反向 H 核验。可同时指定 `multigpu_trial_graph=False`。默认的反向路径广播 H。结果中的 `reverse_eta_metrics` 分别给出 H 和每卡 O 的实际求导次数、拒步数、数据包数及 D2D 字节。[n=49 实验记录](../docs/优化演进与实测结果.md)

η 执行器还支持两个可独立启用的选项，默认关闭。

- `QDS_ETA_H_GRAPH=both` 在正反向分别捕获 H 的六级 DOPRI5 试步，可改为 `forward` 或 `reverse` 只启用一个方向。适用于 n ≥ 49 且满足快速控制器条件的 CUDA 路径。每个方向先预热，步长决定、拒步重试、检查点、η 分发和 H 重算仍走原路径。显存余量不足或捕获不受支持时退回逐核执行。该选项与 `multigpu_trial_graph` 分开控制。
- `QDS_ETA_PACK_O=1` 在反向每段开始时把实部与虚部合成同一个算符批，回放后通过视图恢复原顺序。仅启用已测的 n=49 CUDA FP32 分片宽度 10、11、12、13、14、49。两部分的求导次数与积分权重保持不变。批宽变化可能使密度或不平衡度出现 FP32 舍入差异。其他尺寸保留原路径。

2026-12-12 更新。默认优化下，CUDA FP32 的 H 端点试算支持任意匹配的方阵 H₂ 和四阶 H₄，要求关闭 TF32 与 autocast。该试算适用于正反向共享 η 以及符合条件的段内 H 重算。建议步长未覆盖区间时直接进入原求解器，试算被拒时沿用缩短后的建议步长。求解器创建的标准掩码在同卡正反向间共享，请保持只读。启用 Triton 时，`build_eta_fused` 可按非零下标计算对角相互作用与 V₂ 的对易子。自定义掩码、常规原地修改后的掩码和不支持的精度会沿用稠密缩并。[跨规模实验与整程验证](../docs/优化演进与实测结果.md)

对 n=49 的 10 至 14、49 及这些宽度合批后的算符分片，`QDS_N49_FUSED_HEAD=1` 可合并前三个 `η₄ × O₂` 乘积，默认值为 `0`。要求连续 CUDA FP32 张量、关闭 TF32 且可用 Triton。开启时，Linux 下无梯度、无自动混合精度的匹配任务会尝试用 nvcc 编译 `write_head`，同一进程按 GPU 架构复用。编译器不可用或显式设置 `QDS_DISABLE_NATIVE_HEAD=1` 时使用原 Torch/Triton 版本。单卡可一次处理全部 49 个算符。

大规模 H 求导在 n≥49 时可直接沿张量各轴累加矩阵乘积，适用于连续 CUDA FP32、关闭梯度、自动混合精度及 TF32 的 `h_optimized_fused` 路径。T7 末项按算符分组复用掩码，覆盖 n=49 的 10 至 14、49 及这些宽度合批后的算符分片与 n=64 的 16 算符分片，需保持默认分块和线程束数。两项均独立于头部开关。四张 A100 上 n=49 整程从 1067.36 秒降至 **988.82 秒**，七项输出逐字节一致。n=64 的前 81 个区间往返从 49.90 秒降到 45.57 秒。[四卡实测、适用条件和复现步骤](../docs/优化演进与实测结果.md)

2026-12-12 四卡算符回放更新。n=49 的 [11, 12, 13, 13] 分片在 6352 个流区间后收敛，整程从 1160.01 秒降至 **1067.36 秒**，七项输出逐字节一致，四卡中最高的已分配显存从 6.31 GiB 变为 7.48 GiB。反向共享 η、段槽至少两个且首卡算符数低于最大分片时，首卡允许下一段 H 重算与当前段算符回放重叠。可在 `telemetry["overlap_h_recompute"]` 查看是否开启。单段槽可关闭这种重叠。n=64 的 fused4 路径对 t2 使用分块直接累加，四卡均分在前 81 个流区间上验证。[大规模四卡测试与数值核对](../docs/优化演进与实测结果.md)

2026-12-12 早一轮的跨规模优化在相同的四卡、分片和数值配置下，n=49 完整求解在 6352 个流区间后收敛，用时 **1160.01 s**。与[前一版](../docs/优化演进与实测结果.md)的 1211.87 s 相比缩短 **4.28%**，七项最终输出逐字节一致。该计时含正反向和结果汇总，预热除外。

2026-12-03 的四卡基线在 4 张 A100-SXM4-40GB（NV4）上运行，n=49 线性势的组合为 `operator_counts=[11,12,13,13]`、`ckpt_step=40`、`segment_slots=2`、`forward_executor="eta"`、`reverse_eta_broadcast=True`、`multigpu_trial_graph=False` 及 `QDS_N49_FUSED_HEAD=1`。完整求解在第 6352 个区间收敛，单卡 5236.02 s，四卡 1416.61 s，整程加速 **3.696×**。本轮同源码的四卡多进程对照为 1437.12 s（3.643×），两种四卡配置的七项输出逐字节相同。[本轮参数、配对结果及复现命令](../docs/优化演进与实测结果.md) · [前一轮反向广播与融合内核实验](../docs/优化演进与实测结果.md)

多卡小分片可将 DOPRI5 每次试算的六个求导阶段录入同一张 CUDA Graph。各卡分别录制正向与反向图。步长、误差检验、拒步重试、终点导数复用和检查点传输沿用原求解器。该路径用于 H 控制误差、显式双点端点及默认的 `axis_tail_k`／低存储求解配置，有效流网格至少 65 个点，每个分片的 FP32 状态至多 8 MiB。已有并发求解时跳过新图录制。较大分片或图内存不足时使用逐内核提交。可传 `multigpu_trial_graph=False` 关闭该优化。结果中的 `joint_trial_graph_ranks` 和 `joint_trial_graph_setup_s` 分别给出实际录图的逻辑卡及各阶段准备时间。复现实验的独占计时包含录图。[多卡前后对照与原始记录](../diagnostics/taco_multigpu_optimization_20261203/)

### 双向 η 的自动分片

新入口 `plan_eta_schedule` 在正式积分前为每个活动 GPU 确定算符行数。与正式任务使用相同的 model 和 settings，后者需开启正反向 η，给出 `ckpt_step`，保持固定 H 生产策略。首次使用可运行短测，后续按 GPU 顺序、拓扑、数值设置、源码与预算核对缓存。已有 `operator_counts` 时直接沿用手动值。GPU 预算按字节传入，并事先扣除显存余量。默认按每卡 PyTorch 保留峰值筛选，包含缓存。也可显式选择工作集模式，限制活跃分配并复查驱动余量。活跃分配的峰值另见求解输出 `peak_allocated_bytes`。[64 格点显存复核](../docs/优化演进与实测结果.md)

```python
from flow_imb_optimized import plan_eta_schedule, flow_imb_memory_pipeline

plan = plan_eta_schedule(n, model, settings, gpu_memory_budget_bytes=budgets,
                         cache_path=f"plans/eta-{n}.json")
result = flow_imb_memory_pipeline(n, model, **dict(settings, operator_counts=plan.operator_counts))
```

多张同型号卡可设 `strategy="frontier", max_candidates=3, repeats=1`，直接用正式检查点间距比较均分和两组减轻首卡的布局。候选较多时可用 `strategy="race"` 先短测再复核。工作集模式 `memory_policy="working_set"` 对每卡活跃分配、额外保留量与分配重试分别筛选。每次都会记录 Graph 回退。已有 reserved 硬上限时沿用默认预算模式。[新分配器与四卡测量](../docs/优化演进与实测结果.md)

如有各卡不同批宽的耗时与峰值，可传入 `rank_costs` 进行双阶段整数优化。设置 `max_candidates=0` 时只做 CPU 计算，未提供耗时表则均分。单次作业需考虑标定开销。[完整示例与算法](../docs/多卡η静态分片规划器.md) · [真实 GPU 测试](../docs/优化演进与实测结果.md)

### 检查点间距与反向重算合段

`plan_eta_segments` 可在固定算符分片上比较不同的采样间隔 K、每段检查点区间数 B、在途槽位 S、H 重算路数 P。使用 `checkpoint_group_size=B` 解耦检查点间隔与调度段长度，`recompute_lanes=P` 限制并发。两者默认为 1。共享反向 η 路径允许每条 H 链复用自己的左锚点，O 仍按原网格逆序运行。测量时固定外部区间总数。

在多次重用同一配置的情况下，可先用 `calibrate_segment_model` 在 CPU 上预测，再将候选交给 `plan_eta_segments` 同步实测并检查输出。直接复用经验证的 `plan.pipeline_kwargs` 可免去下次标定。[公式、参数与调用示例](../docs/多卡η检查点分组规划.md) · [四卡实验记录](../docs/优化演进与实测结果.md)

### 手动分片和旧版静态入口

正式启动前确定检查点跨度、在途段槽、检查点预取距离、H 生产策略和算符分片。
正向和反向使用同一组格点归属；反向不迁移 O、不重分片、不动态调槽或预取距离。
默认均分，双段槽，第一张 GPU 固定生产 H。短测确定配置后，可以直接传入：

```python
result = flow_imb_memory_pipeline(
    49, hamiltonian, dl_list=grid, gpu_ids='0,1,2,3',
    operator_counts=(11, 13, 13, 12), ckpt_step=40,
    segment_slots=2, checkpoint_prefetch_slots=4, checkpoint_prefetch_ahead=1,
)
```

固定 H 生产卡且采用双段槽时，可从标定数据生成分片。给每张设备一张
`{本地 O 行数: 代表性反向段耗时（秒）}` 表，容量筛选通过的行数才进入表中。
H 的解码与重算时间应对应同样长度的分段。

```python
counts, predicted_reverse_period = plan_static_operator_counts(
    49, reverse_seconds_by_count, h_seconds=measured_h_seconds,
)
```

`plan_static_operator_counts` 可从 `flow_imb_optimized` 导入。它在所有行数之和
为 n 的分片里，最小化各卡的反向计算负载，其中生产卡加上 H 时间。返回值中的
周期是稳态计算负载下界，不含 D2D、主机提交、槽等待和启动/排空，适合比较分片，
不能直接当作整段墙钟。把返回的 `counts` 用作 `operator_counts`，并用匹配生产配置的
短窗口验证正反向总耗时和逐卡峰值。

可调用 `plan_ppt_checkpoint_schedule`，用已标定的单点存取和单步重算耗时按采样模型选 `ckpt_step`。
它在 CPU 与 GPU 可行区间内枚举整数步长。CPU 预算覆盖编码锚点及反向锁页预取，GPU 预算为扣除其他工作区和余量后留给反向缓冲的字节数。
每个外层区间对应一个重播区间时，可把返回的 `pipeline_kwargs` 传给 `flow_imb_memory_pipeline`。
预取提前量用准备加 H2D 的 P95 时延，减去当前槽已有的重叠时间，再除以估计段周期向上取整；最终还受槽位容量约束。
窗口包含当前待取点，求解器仍按段解码。即使只预取当前点，流水线也保留两个轮换槽，保护正在被 GPU 使用的载荷。
运行结果的 `telemetry['checkpoint_prefetch_peak_ready']` 记录排队等候使用的检查点峰值，其中可能有已提交 H2D、正在等待 CUDA 事件的点。

如需在已测的完整计划中自动选择，在同一硬件、网格窗口和算式上预热，再为每个候选收集重复耗时
和逐卡峰值 reserved。候选数据用 `schedule`、`seconds`、`gpu_peak_bytes`
三个键表示。用 `select_static_schedule(candidates, n=49, gpu_memory_budget_bytes=budgets)`
丢弃超过任一卡预算的候选，按墙钟中位数选型，再把返回的字典用 `**plan` 传给流水线。
设置 CPU 检查点预算时，每个候选还要提供 `checkpoint_cpu_bytes`。
短窗口的检查点数量少，若为长任务选型，应按正式任务预计检查点总数估算这一项。
预算应先扣除安全余量；若使用多个校准窗口，所有候选用相同窗口、相同权重比较。
建议用未参与选型的窗口检查墙钟、峰值显存和数值一致性后再投长任务。
结果的 `static_schedule` 记录生效参数；旧参数 `adaptive_scheduling` 不再启用动态策略。

## 全部开关

以下开关默认按照下表配置。

| 参数 | 控制内容 | 关闭后的路径 |
|---|---|---|
| `rhs_optimized` | 对角 eta 化简、owned 临时量原地 mask/符号处理 | reference RHS，需同时关闭 axis_tail |
| `axis_tail` | O4 后四项缩并直接累加到输出 | optimized RHS 的 einsum |
| `rk_gemv` | RK 阶段、误差与所需插值中点的矩阵向量加权 | 原乘法与求和 |
| `stage_major_k` | 七阶段缓冲区改为 `(7, state)`，加权使用连续矩阵乘 | 原 `(state, 7)` 行主序布局与 tall-skinny GEMV |
| `stage_sum_fused` | FP32/CUDA适用布局下融合阶段加权和与base加法 | stage-major的`matmul + add_`；CPU/不支持布局自动回退 |
| `independent_fsal` | 独立保存终点导数，使上一轮 k 可释放 | 终点导数保留为 k 的视图 |
| `six_column_k` | 实验候选：六列 k + 独立 f1 | 保持七列 k |
| `release_stage_rhs` | 阶段导数复制进 k 后及时释放局部 RHS 输出 | 保留局部引用至后续覆盖/函数返回 |
| `rhs_out` | tuple RHS 直接写入 stage-major 的 `k[i+1]`，绕过 `cat` 和 flat 输出拷贝 | 保留原 `cat`/flat copy |
| `operator_out` | `axis_tail_k`的O4直接写入指定RK输出分量 | 生成独立O4结果后复制 |
| `chunked_error` | 通用范数路径的误差分母分块 | 安装版完整误差缩放表达式 |
| `skip_unused_interpolation` | 两时刻且终点有 step_t 边界时跳过未用插值系数 | 构造普通插值多项式 |
| `endpoint_output` | 消峰一：不分配 `[2,N]` 输出区 | 正常分配两时刻输出区 |
| `endpoint_clone` | 默认 `False`：端点返回 flat 视图，避免 `_solve` 再克隆六个分量 | 设为 `True` 恢复独立分量副本 |
| `h_only_error` | 默认：只计算 H2/H4 误差向量；joint 模式保留完整误差 | 为完整状态构造并缩放误差 |
| `h_only_vector` | 默认 `True`：只计算 H2/H4 误差向量 | 保留完整 N 误差向量 |
| `endpoint_shortcut` | 默认 `True`：显式终点直接返回 y1 | 走通用插值返回 |
| `release_solver_y0` | 默认 `True`：首步后释放 solver 初始 flat 引用 | 保留初始引用 |
| `reuse_first_step` | 默认 `True`：把上一区间最后建议的 dt 作为下一区间 `first_step` | 每区间重新自动选初始步长 |
| `reuse_endpoint_derivative` | 连续正向/H段内复用已接受端点导数；H段边界清缓存，反向不复用 | 每次solve重新计算初始导数 |
| `preallocate_replay` | H 重放轨迹一次分配，逐点写入 | 列表保留各点后 stack |
| `release_forward_state` | 反向入口释放不再需要的旧正向状态和 RHS 引用 | 继续持有这些引用 |

`reuse_first_step=True` 的 A100 测试：n=49 连续 4 区间 3.585→3.198 s
（1.121×，nfe 32→29）；n=30 短流程 1.344→1.075 s，nfe 40/16/40→36/15/36；
最终物理量一致。该开关已包含在上述完整n=49验收配置中；这组局部测量仅说明历史单项收益。

开关范围是本次整理的计算与存储优化。`optimizations=False` **不会修改** `rtol/atol`、H-only/joint 数值模式、检查点压缩、检查点间隔、预取和调度；这些仍通过原参数设置。这里的“全关”是当前独立流水线的对照路径，不等于把整个项目恢复到某个历史提交。

若传入 `rhs_backend` 或 `ode_backend`，显式后端优先于相关开关。全关配置与显式优化后端冲突时直接报错，避免对照实验误开优化。

- 自动选择：全开时为 `axis_tail_k/lowmem`，全关时为 `reference/standard`。
- `solver='rk4'` 自动使用标准求解器，ODE 工作区优化不生效。
- `ode_backend='standard'` 时所有 ODE 优化不生效。
- `ode_error_control='joint'` 时 H-only 缩放特化不生效，保留完整状态误差控制。
- 非连续或空 O4 的 axis_tail 路径回退到 optimized。
- `rhs_backend='compiled'` 保留为实验选项，未默认开启，不承诺更快或更省显存。
`rhs_backend='axis_first'` 是前四项 baddbmm 的实验候选；A100 单算子约 1.024×，未设为默认。

RHS direct-out（`rhs_out=True`）在 tuple 输入、正时间、`stage_major_k=True` 且求解器走 lowmem 时启用：
RHS 仍返回六个分量结果，但包装层把各分量直接写入 `k[i+1]`，不再构造 flat `torch.cat`，
也不需要额外的 `k[i+1].copy_(f)`。减少的是包装层的一份 N 临时和一次 cat；RHS 内部张量仍按原算子路径计算。
反向时间和非 tuple 输入保留原路径。
2026-11-06 A100 单区间 A/B（n=49、b=49）：固定 first_step 为 2941.8→2845.8 ms（1.034×），自动 first_step 为 3072.2→2979.7 ms（1.031×）；六分量终点 SHA-256 一致，allocated/reserved 峰值不变。这轮单项 A/B 使用单区间口径。
2026-11-06 相对 stage-major/axis_tail 旧版本的累计优化（n=49、b=49 单区间）：
固定 first_step 2942.753→2766.272 ms（1.0638×），自动 first_step
3072.068→2896.176 ms（1.0607×）；两种场景 allocated 峰值均由 29.854 降到
27.748 GiB，nfe 保持 25/26，六分量终点 SHA-256 全部一致。
累计收益来自 `rhs_out`、完整 H-only 误差向量、endpoint 捷径、首步后释放
`solver.y0`；六列 k、axis_first 和 compile 未计入当前默认。

2026-11-06 追加 H-only 误差向量 A/B（n=49、b=49 单区间，其余默认）：
固定 first_step 2943.9→2769.0 ms（1.063×），allocated 峰值 32.003→27.748 GiB；
自动 first_step 3082.3→2899.5 ms（1.063×），allocated 峰值同为 32.003→27.748 GiB；
nfe 分别保持 25/26，六分量终点 SHA-256 全部一致。
六列 k 候选的 A100 单区间仅约 1.005×，allocated 峰值基本不变；`axis_first`
固定步长约 1.013×，自动步长出现明显回退，因此二者均保留为实验候选，不设为默认。
`endpoint_clone=False` 和首步后释放 `solver.y0` 已接入；完整端到端性能仍需扩大重复次数。


当前支持的 RHS 后端为 `reference`、`optimized`、`axis_tail`、`axis_first`、`axis_tail_eta`、`axis_tail_k`、`compiled`（**默认 `axis_tail_k`**）。`axis_tail_eta` 是首个手写 Triton kernel（η 逐元融合），见 [kernel 第一步报告](docs/KERNEL_ETA_20261106.md)，实测端到端仅约 1.002×。`axis_tail_k` 融合尾部 t6/t7 并把掩码折进 epilogue，见 [tail kernel 报告](docs/KERNEL_TAIL_20261106.md)，A100 n=49,b=49 实测六分量 RHS 82.65→73.09 ms（1.131×）且逐位相同。同日的 [head `out=` 改写](docs/KERNEL_HEAD_20261106.md) 已并入 `axis_tail`/`axis_tail_k`，合计 RHS **82.31→66.73 ms（1.234×）**。`axis_tail_k` 自 2026-11-06 起为默认；在无 CUDA/Triton、非连续输入或空批量时自动回退到与原 `axis_tail` 逐位相同的 BLAS 路径，回退实测无性能退化（76.29 vs 76.28 ms）。手写 Triton `fused` 后端已移除，旧参数会报错。`compiled` 仍由 PyTorch 编译器选择底层实现，可能自动生成 Triton 内核；它与已删除的手写融合内核是不同路径。后续方向见 [替代路径评估](docs/ALTERNATIVES.md)。

结构化 η 实验方案已于 2026-11-06 移除；实现、后端入口和专用测试脚本均已删除。CPU/GPU 测量仅保留为[历史实验记录](docs/STRUCTURED_ETA_GPU_20261106.md)，不代表当前包支持该后端。

结果中的 `optimization_config` 记录请求的开关，`optimization_effective` 记录结合后端和数值模式后生效的开关；同时保存实际 `rhs_backend/ode_backend`。后者描述配置选择，具体输入仍可能触发上述回退。

## 查看配置与验证

从包含本目录的父目录查看配置；以下命令只打印配置，不启动计算，也不初始化 CUDA：

```bash
python -m flow_imb_optimized
python -m flow_imb_optimized --optimizations off
python -m flow_imb_optimized --disable endpoint_output --disable h_only_error
python -m flow_imb_optimized --optimizations off --enable endpoint_output --enable h_only_error
```

CPU 验证入口只测试算子、单区间 ODE、开关和存储逻辑，不运行完整流水线：

```bash
python flow_imb_optimized/run_checks.py
```

独立的 n=4、b=2 单区间反向示例，默认显示帮助；显式 `--run` 才计算：

```bash
python flow_imb_optimized/examples/single_reverse.py
python flow_imb_optimized/examples/single_reverse.py --run
```

若直接在原仓库根目录执行 `import torch` 遇到 `No module named core`，原因是已有 `code/` 与 Python 标准库同名。上面的脚本入口已避开此冲突；把本包单独复制到服务器工作目录也可避开。无需修改原仓库。

## 数值与适用边界

低显存适配仅用于 `torch.no_grad()` 下的 dopri5，依赖 torchdiffeq 0.2.5 的内部接口。通过项目自有子类接入，不替换安装版函数或原 `dopri5` 注册项。

消峰二不改变既有 H-only 范数，也不删除 O 的积分。H-only 本身不保证 O 达到相同误差容差；若实验要求 O 同样参与误差控制，应明确设置 `ode_error_control='joint'`。算子变换与 GEMV 的浮点运算顺序可能与 reference 不同，因此“全开 vs 全关”按容差验证，不能笼统承诺逐位相同。

消峰一/二是在其余配置相同条件下对照验证的：n=49、b=49 单区间 GPU 实测峰值 36.257→29.854 GiB。2026-11-06 又在当前包上接入 stage-major `k` 并完成 A100 A/B：固定初始步长 6642.2→2933.7 ms（2.264×），自动初始步长 6771.8→3066.7 ms（2.208×），峰值仍为 29.8537 GiB。详见 [stage-major GPU 验证](docs/STAGE_MAJOR_K_GPU_20261106.md) 和 [验证记录与显存账本](docs/VALIDATION.md)。完整 n=49 正反向收敛流水线也已完成：总耗时由 **4.56 h 降至 2.58 h（1.768×）**，allocated/reserved 峰值不变，收敛步数和 NFE 一致，stage-major 已接受用于当前单卡 float32 生产路径。严格 `1e-6` 逐元素数组检查未全通过，但最大相对 L2 为 `2.9e-5`；详见[完整对比摘要](../docs/优化演进与实测结果.md)。`rhs_out` 的完整端到端流程仍未重跑。

前向快照会冻结全部优化开关并检查源码哈希。旧目录产生的快照因源码不同，不保证通过新包的 equivalent 校验；实验性跨版本读取仍需显式选择原有 `snapshot_mode='experiment'`，不能据此宣称数值等价。

## 文件导航

- [optimization.py](optimization.py)：统一开关与后端解析。
- [pipeline.py](pipeline.py)：完整流水线，主入口 `flow_imb_memory_pipeline`。
- [ode_lowmem.py](ode_lowmem.py)：RK 工作区与消峰一/二；`solve_interval` 可单独调用。
- [rhs_kernels.py](rhs_kernels.py)：reference、optimized、axis_tail 和实验后端。
- [examples/configurations.py](examples/configurations.py)：可直接复用的配置。
- [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)：整理前输入源码来源与哈希，保留已移除文件的历史来源；当前交付文件以 MANIFEST.sha256 为准。
- [MANIFEST.sha256](MANIFEST.sha256)：本次交付文件校验清单，生成后修改文件会改变校验值。
- [SOURCE_NOTICE.txt](SOURCE_NOTICE.txt)：原作者与许可声明。
