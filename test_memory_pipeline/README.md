# 联合流方程与 CPU 采样点实验

基于 2026-10-01 的 `feature/ckpt`（`c8366ac85`），单卡加 CPU 主存的优化范围以[《量子动力学模拟的执行与存储优化详解》第 3 至 5 节](/workspace/QDS_PPT/量子动力学模拟_执行与存储优化详解.md)为准。文档第 6 节引用的历史成绩只用于理解机制，11 月、12 月的工程版本均不作为移植目标。

实验范围（2026-09-29 确定）：后续实验以 **n≤49** 为范围，重点评估该范围内的
自适应算符分配、流水线效率和存储开销。n=64 的失败记录仅保留为当前配置的容量边界，
不再推进其扩容优化。这是实验范围约定，不在模拟函数中硬编码 n 的上限。

入口是 `code/core/diag_routines/spinless_fermion copy.py` 中独立的
`flow_imb_memory_pipeline(...)`。正式 `flow_imb` 未修改，也不会被这个函数调用。

## 单 GPU 与 CPU 主存

单卡、`solver='dopri5'` 且 `ode_error_control='hamiltonian'` 时，默认
`execution='auto'` 选择阶段回放。显式 `execution='replay'` 会检查这三项条件。
多卡、RK4 或联合误差控制默认走原有求解器。用 `execution='joint'` 可单独切换到
原联合求解器，误差仍由 `ode_error_control` 控制。联合积分沿用原先的列表收集与
`torch.stack` 拼段，默认使用扁平 COO，关闭按阶段筛选。回放采用预分配的段缓冲。
两条路径都可显式指定编码选项。复核 10 月 1 日的历史结果时，请使用该提交的独立源码。

10 月 1 日已有算符批量协同、同阶段共享生成元、按 H 范数判步、间隔采样和单点压缩。
这次的主要增量是将 H 的试步与 O 的更新分开，减少整批算符的临时存储与重复求导，
并改进检查点编码和反向补算的写入方式。

| 《详解》 | 在 10 月 1 日版上的处理 | 代码 |
|---|---|---|
| §3.1–3.3 批量推进 | 沿用按站点批处理。H 产生阶段生成元和步长权重，只有 H 形成误差向量。拒步重试保留起点，接受后整批 O 回放，阶段信息不写入 CPU 检查点 | [StageReplay](../code/core/flow_replay.py) |
| §3.4–3.5 单步显存 | O₄ 八项收缩直接累加到阶段行。H 用七行，O 用六行，终点形成后复用首行。大向量用 Triton 融合加权和起点相加，其他情况用矩阵乘法与原地加法 | [收缩与加权](../code/core/flow_contractions.py) |
| §3.6–3.7 跨步复用 | 正向和段内 H 补算复用已接受端点导数及建议步长。换段后重算起点导数。反向每个区间重取右端 H，只继承建议步长，跳过无后续用途的最终 O 求导 | [积分器](../code/core/flow_replay.py) |
| §3.8、§4.1–4.3、§5.2 演化与归档 | 沿用海森堡绘景实虚分量批处理、CDW 归约、间隔采样、有界异步转存和预取。补算直接写入预分配的轨迹段，避免列表与拼接结果并存 | [流水线](../code/core/diag_routines/spinless_fermion%20copy.py) |
| §4.4–4.5 单点编码 | 比较切片和扁平 COO 实际字节。根据阶段、上次成功秩和失败记录筛选 rSVD 候选，保留逐元素解码验收与稠密回退 | [检查点编码](../code/core/checkpoint_compression.py) |
| §5.1 采样间隔 | `plan_checkpoint_stride` 按归档预算、双段显存和理想准备时间选最小可行整数，返回可传给流水线的 `pipeline_kwargs`，无解时报错 | [离线估算](../code/core/memory_pipeline_scheduling.py) |

单卡的 H 补算与 O 反向推进共用计算流。两段缓冲允许预取，时间不等式只描述理想重叠。
估算时要从可用显存中另扣算符、积分器、编解码、端点和中转空间。参考配置固定间隔 40，
不会自动套用离线模型。两项中间轴收缩按算符逐个提交，仍需整程计时评估调度开销。

### 复现短测

在仓库根目录运行，使用带 CUDA 的 PyTorch、torchdiffeq 和可选的 Triton。
如编译器找不到 `cuda.h`，将 CUDA 头文件目录加入 `CPATH`。下例取原 10,000 点网格的
前三个点，包含零点，只演化两个区间。可用 `--qmax` 调整前缀长度。
同一配置加 `--qmax 10000` 可使用全部网格并按收敛条件提前结束。配置固定
`ckpt_step=40` 和两个段槽，开启预取和异步转存，关闭自适应选点、段槽调整和失败后联合重跑。

```bash
CPATH=/usr/local/cuda/include CUDA_VISIBLE_DEVICES=0 python test_memory_pipeline/scripts/benchmark.py \
  --config test_memory_pipeline/configs/single_gpu_n49_prefix.json \
  --output /tmp/qds_n49_prefix.json
python test_memory_pipeline/scripts/smoke_test.py --gpu-ids 0
python test_memory_pipeline/scripts/single_gpu_replay_test.py -v
```

查看 `execution` 和 `ode_error_control_retry` 确认实际路径。`stage_replay` 分正向、
补算、反向报告 H 与整批 O 求导次数、跨区间端点命中、步长继承及接受和拒绝次数。
反向 O 的一次计数包含实部和虚部。`checkpoint_formats` 与 `checkpoint_compression_records`
给出编码计数、逐点误差与跳过原因。旧字段 `nfe` 在回放路径按 H 求导次数计。

### 2026-12-25 按《详解》修正后的单卡核对

在 A100-SXM4-40GB 上使用 PyTorch 2.9.1、FP32。以下只核对路径和短程结果。

| 算例 | 核对结果 |
|---|---|
| n=4，7 个区间，t=0.3，自动压缩 | 从 Git 单独导出 `c8366ac85`，与工作区的 `execution='joint'` 比较。H、正反向算符、密度和不平衡度逐项相同，三阶段求导次数相同，检查点均占 3,376 字节。工作区回放与该提交的密度和不平衡度最大绝对差分别为 4.71×10⁻⁶、2.87×10⁻⁶ 以内 |
| n=4，同一网格，稠密检查点 | 回放与独立 SciPy FP64 解比较，H 及正反向算符最大绝对差在 1.72×10⁻⁷ 以内 |
| n=4，参考配置取 43 个点 | 42 个区间得到 3 个检查点，补算 40 个区间。正向、段内补算和反向的跨区间导数复用各为 41、38、0 次。实测间隔 40，两个段槽，预取和异步转存开启，两项自适应关闭 |
| n=36、49，参考配置各取 3 个点 | 各完成两个区间的正向、海森堡绘景演化和反向。两例均补算一个 H 区间，分别生成一个扁平 COO 和一个切片 COO，未触发联合重跑 |

### 2026-12-25 单卡验证（范围修正前）

以下数据来自先前的工作区快照。修正后的实现沿用 10 月 1 日的掩码分配和运行时段槽预算，
并去掉了自动编码时额外的百分比收益门槛。表中时间、峰值与压缩结果仅代表当时的代码。

在 A100-SXM4-40GB、PyTorch 2.9.1、torchdiffeq 0.2.2 上使用 FP32。
峰值为测量前重置统计后的 `torch.cuda.max_memory_allocated`，覆盖正向到反向的整个短窗。

| 算例 | 结果 | 适用范围 |
|---|---|---|
| n=4，7 个区间，t=0.3 | 对照 SciPy FP64，H 和正反向算符各分量最大绝对差 1.72×10⁻⁷ 以内 | 另测 t=0 往返、端点一致性、异常退出和重试 |
| n=25，3 个区间，t=10 | 独立导出的 `c8366ac` 峰值 1,670.69 MiB，当前回放 702.43 MiB，降低 57.96%。Density 和 Imbalance 最大绝对差分别为 6.74×10⁻⁶ 和 1.32×10⁻⁶ 以内 | 同一模型、两边均用稠密检查点，隔离执行和工作区改动。H₂ 最大绝对差 8.02×10⁻⁵ 以内 |
| n=49，2 个区间，t=10 | [短测配置](configs/single_gpu_n49_prefix.json) 峰值 19.40 GiB，补算 1 个 H 区间，1 个扁平 COO 和 1 个切片 COO 合计 421,792 字节 | 只验证新路径能跑通，未测旧版同规模峰值 |

n=25 对照沿用上述模型参数，将 n 改为 25，网格取 `[0, .002, .004, .006]`，
`ckpt_step=2`，开启 `check_backward_h`，其余数值容差相同。以上均未跑到完整收敛，
不能据此推断整程加速比或长期误差。

## 当前框架图与文档导航

![测试函数当前 CPU/GPU 框架](figures/memory_pipeline_framework.png)

另有精简标注、突出两层存储优化的 [中文版框架图](figures/memory_pipeline_framework_zh.png)，
可直接使用 [中文 PDF](figures/memory_pipeline_framework_zh.pdf) 或
[中文 SVG](figures/memory_pipeline_framework_zh.svg) 进行论文排版。

图中 S 为正向采样 GPU，R 为反向 H 重算 GPU，两者可能是同一张卡。H 与算符在 GPU
初始化；采样点集合保存在 CPU 普通内存，反向只补算未保存的 H。R 的解压、重算和
本卡算符反向在同一计算 stream 串行，由同一个 R 生产线程连续提交 H 与本卡 ODE；
传输独立，其他 GPU 可与下一段重算重叠。
图中块宽不表示测量时间。

| 文档/文件 | 内容 |
|---|---|
| [FRAMEWORK.md](FRAMEWORK.md) | 当前四阶段流程、CPU/GPU 数据归属、stream 依赖、边界复用、自适应范围 |
| [英文 SVG](figures/memory_pipeline_framework.svg) / [英文 PDF](figures/memory_pipeline_framework.pdf) | 可编辑矢量图 / 论文插图 |
| [中文 SVG](figures/memory_pipeline_framework_zh.svg) / [中文 PDF](figures/memory_pipeline_framework_zh.pdf) | 中文版矢量图；SVG 文字转轮廓、PDF 嵌入字体 |
| [三张设计细节图](DETAIL_FIGURES.md) | 两层存储、实虚部分离、反向调度与流水线；附图注及 PDF/SVG |
| [ANALYSIS.md](ANALYSIS.md) | 已验证结果和标注版本的历史分析 |
| [TODO.md](TODO.md) | 待讨论、实现及验证事项 |
| [ADAPTIVE_DESIGN.md](ADAPTIVE_DESIGN.md) | 当前调度规则及明确标注的待实现模型 |
| [正向后台回传性能对照](results/checkpoint_background_ab_20260929_full/analysis/REPORT.md) | 冻结代码 A/B/B/A 与新 n=49 长测，按案例完成自动更新；未完成时不提前宣称加速 |

本 README 保留参数与运行说明。完整流程以 FRAMEWORK 为入口，历史记录不作为当前设计。

## 动态 baseline

`flow_imb_baseline_dynamic(...)` 保留 branch 0 的全轨迹 CPU 存储和逐 site 串行处理。
先独立积分 Hamiltonian，保存每个输入网格端点的 H；随后逐个算符演化，每个正向区间
从保存的左端点 H 开始，联合积分 `(H2, H4, O2, O4)`，每次 RHS 从当前 H 计算 eta。
反向区间从保存的右端点 H 开始，联合积分 H 和算符实部、虚部，H 和算符导数同时取负。
每个区间结束后舍弃联合积分得到的 H，下一步重新从保存的轨迹锚定 H，算符状态连续传递。
默认 `dynamic` 模式不做轨迹插值；它会为每个算符、每个正反向区间重新积分局部 H。
`nfe['hamiltonian']` 包括建轨迹和联合积分中的 H 求导次数，诊断项
`hamiltonian_reintegrations_during_operator_flow` 记录算符阶段局部 H 重积分的区间数。
该 baseline 没有检查点压缩、预取、batch 或流水线。

baseline 在每个正反区间、测试函数在每个反向区间使用输入网格端点重新锚定 H；
测试函数正向则连续联合演化本卡 H+O。过宽的输入区间仍可能
放大反向 H 误差，应通过加密 `dl_list` 和完整算符往返检查验证精度。

短测试示例（从仓库根目录运行）：

```python
result = flow.flow_imb_baseline_dynamic(
    n=4, hamiltonian=ham, dl_list=grid, qmax=len(grid), cutoff=1e-6,
    device='cpu', t_val=0.0, diagnostics=True,
)
```

该函数仍按 branch 0 的 H2-only 条件停止，并返回 `H4_offdiag_max` 供诊断；因此
`converged=True` 表示 H2 达到 cutoff，不表示 H4 同时达到 cutoff。默认
`operator_h_mode='dynamic'`，也可以传入 `operator_h_mode='fixed'` 复现原 branch 0
区间内固定 H 的算符驱动。
如需在 GPU 上做短测试，可以显式传入 `device='cuda:0'`。
测试函数保留按 GPU 划分算符批次和多 GPU pipeline，新增 CPU 检查点的 COO/rSVD 压缩；没有磁盘 checkpoint。

## 流时间网格与充分性报告

`flow_imb_memory_pipeline` 可以省略 `dl_list` 和 `qmax`，此时自动生成
`[0] + logspace(log10(flow_lmin), log10(flow_lmax), flow_grid_size - 1)`。零点对应
输入的初始 Hamiltonian 和算符。默认参数是 `flow_lmin=1e-3`、`flow_lmax=1000`、
`flow_grid_size=10000`，其中 `flow_grid_size` 包含零点；调用者可以显式覆盖，`qmax`
仍可作为网格点数上限保留旧接口兼容。为避免无谓地执行完整上限，流在达到 `cutoff`
后立即停止。

返回值中新增：

- `h2_converged`、`h4_converged`、`flow_sufficient`：H2/H4 是否达到对应阈值；未传入
  `h4_cutoff` 时 `h4_converged=None`（只报告 H4 数值），只有传入阈值才参与停止条件。
- `H2_offdiag_max`、`H4_offdiag_max`：实际终点的最大非对角元。
- `flow_lmax_requested`、`flow_lmax_used`、`flow_lmax_reached`：请求上限、生成网格
  实际上限和本次实际终点。
- `flow_grid_size_requested`、`flow_grid_size_used`、`flow_grid_generated`：网格配置。
- `flow_termination_reason`：`h2_cutoff`、`h2_h4_cutoff` 或
  `flow_lmax_insufficient`/`flow_grid_exhausted`。

例如：

```python
result = flow.flow_imb_memory_pipeline(
    n=4, hamiltonian=ham, cutoff=1e-6,
    flow_lmax=2000, flow_grid_size=20000,  # 可选覆盖默认值
    h4_cutoff=1e-6, gpu_ids='0',
)
```

## 已实现的流程

1. 传入模型参数字典时，在第一张选定 GPU 上直接构造 H2/H4，再复制同一份 H 到其他
   GPU；每张 GPU 直接创建自己的算符行，不再单卡分配完整算符后分发。已有 Hamiltonian
   数组/张量入口继续保留原始数值；参数入口不在 CPU 构造 H4。初始 checkpoint 也经 D2H 保存。
2. 每个相邻 `dl_list` 区间更新 `(H2, H4, O2_batch, O4_batch)`。
   单卡回放按 H 已接受的阶段更新 O，联合求解器在每次 RHS 同时更新 H 和 O。
3. 每隔 `ckpt_step` 个输入网格区间保存 H，保留初始点和最终点。H2 保持稠密，H4 按
   检查点选择 dense/COO/rSVD；CPU 长期保存编码后的数据。默认使用有界 pinned CPU
   队列异步 D2H。默认在采样 GPU 的独立 stream 编码，CPU 负责队列及 staging；
   显式 `compression_device='cpu'` 才在 CPU worker 编码。`async_checkpoint_d2h=False`
   可退回同步 D2H 对照。
4. 各 GPU 并发执行本地全部算符的对角基物理时间演化：共享 H 相关系数，通过批量
   张量运算代替逐 site/逐元素循环，直接返回浮点 `(O2_real, O4_real, O2_imag, O4_imag)`。
   保留项目既有截断公式和二阶项 cos 约定；复用实部输入空间，不构造完整复数算符。
5. 重算 GPU 按逆序读取 CPU 采样点，只重建两个采样点之间未保存的 H；已保存端点
   直接复用，最终 H 使用采样 GPU 的现有值。算符使用每个小步的 **右端点** 初始化 H，
   按 `(-dH, -dO)` 反向积分，并可用段左采样点继续反向一步。解压、H 重算和本卡算符
   反向在同一计算 stream 逐段串行，H2D/D2D 独立。各卡消费按本地 FIFO/就绪事件
   推进，不逐段等待其他卡；允许显存预算内缓存多段轨迹。
6. 每个 GPU 计算自己算符的密度与局部不平衡度，按实际 site 编号加权，只将一个
   标量传给 H 重算 GPU 求和。正向采样 owner 直接将最终 H 返回 CPU；各 GPU 的局部
   密度和 site 编号也发给 H 重算 GPU，在其上拼成完整 `Density` 数组后一次性返回 CPU。
   `return_operators=True` 可额外返回正向和反向算符，默认关闭以避免大规模输出复制。

`gpu_ids` 可以指定任意数量的可用 GPU。正向阶段将算符 site batch 分到所有指定 GPU，
每张 GPU 复制 H 并动态联合演化；只有一个 sampling owner 负责 checkpoint 采样、压缩
和 D2H。算符数非均分时 owner 选数量最少的 GPU，均分时选物理编号最小的 GPU。反向阶段由
第一张 GPU 重算轨迹，并初始保留它在正向阶段负责的算符 batch；当一段 H 重算时间短于
其他 GPU 的算符反向时间时，该 GPU 会同时承担算符反向演化。每个完成段更新所有 GPU
的固定/增量成本和实际 RHS 次数，连续两段确认后按预测流水线周期调整算符数量：
任意 GPU 变慢时可以迁出，恢复后可以再次接收。预计收益覆盖迁移成本时才请求共同
segment 边界，排空此前已提交任务后调整；其他段各卡独立推进。随后每段
H 轨迹广播到当前 operator GPU，各 GPU 并行处理自己的反向算符 batch，整个反向过程中
不汇总完整算符。`gpu_ids='0'` 可在单卡运行。

`flow_imb_memory_pipeline` 默认使用 `ode_error_control='hamiltonian'`：
回放路径仅构造 H2/H4 的误差，联合求解器的自适应范数只读取 H2/H4。
即使锚点相同，不同的建议步长历史也可能让补算与原正向采用不同的内部小步。
`check_operator_finite=False` 默认关闭每次 ODE 结束的算符 NaN/Inf 扫描；反向阶段不再
重复执行同一项扫描。显式开启后，发现算符 NaN/Inf 可从头使用 `ode_error_control='joint'`
重跑；关闭检查时不会自动发现这种失败或触发该重试。传入 `retry_joint_on_failure=False` 可关闭自动重跑，
只报告错误。`ode_error_control='joint'` 保留原来的联合状态误差控制，适合恢复运行和精度
对照；它不保证与 H-only 模式有相同的 RHS 调用次数。

`device_h` 为反向 H 重算 GPU（输入列表第一张）；`forward_sampling_owner` 为正向采样
负责人，两者可能不同。已取消单独的输出 GPU 角色与 `output_gpu_id` 字段；正向采样
owner 保留最终 H 并直接返回 CPU，相互作用统计也在 owner 本地提取。所有反向演化结束后，
各 GPU 在本地计算 `I_g = (2/n) * sum((-1)**site * density_site)`，只将标量 `I_g`
传给 H 重算 GPU 求和得到最终 `Imbalance`。必须使用原始 site 编号而不是当地 batch 行号，
以支持反向阶段算符重新分配。不同归约顺序可能带来 float32 舍入量级差异。
完整算符不汇集到其他 GPU。只有显式 `return_operators=True` 才会把完整算符复制到
CPU 并按 site 排序；默认关闭。`Density` 在 H 重算 GPU 按 site 放置，CPU 直接接收完整数组。

单卡模式下采样、H 重算与局部不平衡度计算均在同一张卡，无需标量 D2D。反向的解压、
H 重算和算符演化使用同一计算 stream，预取传输使用独立 stream。当前实现不把反向联合积分
得到的 Hamiltonian 用作下一个小区间的输入，而是每个小区间都从重算轨迹的右端点重新锚定。
反向积分得到的 Hamiltonian 不进入后续小步；`check_backward_h=True` 时先用于端点
误差检查再释放，默认 `False` 时直接丢弃。重锚定限制 H 误差跨步传播，但不保证严格
时间对称，也不替代算符精度验证。

多个 GPU 的初始 H 相同，之后各自延续自己的 H，sampling owner 提供 CPU 采样点；
收敛指标在 owner 本地计算，不将 H 复制到额外的输出卡。每张 GPU 在一个网格区间内直接联合演化自己分到的全部 operator
site，不再使用固定的内部分块参数。各 GPU 的当前 operator 状态分别常驻所属 GPU，
正向结束后先在本卡进行物理时间演化，再进入各自的反向 batch。反向阶段可迁移部分
算符行并更新 site 映射；不平衡度只归约标量，Density 和显式返回的算符按 site 放置。

### 真正的 GPU 模型初始化

```python
result = flow.flow_imb_memory_pipeline(
    n=16,
    hamiltonian=dict(dim=2, dis_type='linear', d=1.0, J=1.0, delta=0.1),
    gpu_ids='0,1,2,3',
)
```

参数入口支持 linear、curved、random，保留原项目 1/2/3 维最近邻构造和相互作用系数。
随机模型只在一张 GPU 生成一次再复制，使用局部 CUDA RNG；同一 seed 不等于旧 NumPy
的随机样本。与已有 CPU 数据比较时继续传原始 Hamiltonian，或明确传相同 `onsite`。
`benchmark.py` 默认 `--initialization gpu-model`，`--compare-original` 自动保留数组入口。

### 多 GPU 传输

入口检测 CUDA peer access 以及 NVLink 拓扑，用 UUID 对齐 CUDA 与 nvidia-smi 编号。
结果记入 `gpu_topology`。跨卡仍使用 PyTorch/CUDA device copy，运行时使用可用 P2P/NVLink；
拓扑未知或不可 peer 时保留运行时降级，不调用不存在的 Python `enable_peer_access`。
H 重算 GPU 增加独立发送 stream，目标卡使用独立复制 stream 和就绪事件。
拓扑报告表示能力，实际链路流量由测试脚本的 NVLink 计数器另行验证。

## 反向精度：重锚定与积分器内部子步不同

缩小 RK4 内部子步不能消除反向 Hamiltonian 对数值误差的放大。早期实验中，
`n=16` 的 `I(0)` 接近 1，但算符张量误差超过 `1e9`，因此不能只检查 imbalance。

当前默认使用误差控制的 `dopri5`。正向、H 重算和反向全部沿用初始外层网格，
不自动添加端点。每个原网格区间分别调用一次算符 ODE；H-only ODE 只用于补齐没有
保存的 H，跳过通往下一个已保存采样点的最后一次重算。采样间隔只控制保存/重建的
段边界，不改变积分小步；反向每步仍重新设置 H。

例如网格 0…6、采样点 0/3/6：先从 H3 重算 H4/H5，接上已有 H6，用右锚点
H6/H5/H4/H3 完成算符 6→5→4→3→2；下一段只从 H0 重算 H1/H2，再完成 2→1→0。
没有重算 H3/H6，也没有把动态反向得到的 H2 用作下一步的 H。每个采样段省一次 H
ODE；采样每个网格点时，H-only 重算次数为零。默认不启用检查时，若初始 H0 只用于
比较而不用于补算，最后这个零工作段也会跳过。

- `reverse_max_step=None`：不细分，`reverse_grid_mode='input_grid'`，
  `replay_steps == steps_evolved` 表示每卡反向区间数；实际 H-only 调用数由
  `h_recompute_steps` 报告，节省数由 `h_recompute_steps_saved` 报告。
  初始化不再计算用于细分的 H2 谱宽。
- `check_backward_h=False` 默认跳过反向小步的 H 左端点比较，避免差分、归约和 GPU→CPU
  标量同步。开启后按 `atol + rtol * max(abs(H_left), abs(H_right))` 逐元素缩放，
  超过 100 或遇到非有限值会抛出异常。`diagnostics=True` 不会自动开启该检查。
  关闭时 `backward_h_check_passed`、`h_step_roundtrip_max_abs` 和
  `h_step_roundtrip_max_scaled` 均为 `None`，表示未测量，而非误差为零或检查通过。
  跨段那一步的左参考尚未重算时，开启的检查会延后到下一段就绪，仅保留该步的 H
  诊断结果。保存点边界与段内误差分别记为 `h_saved_boundary_max_abs` 和
  `h_replay_interior_max_abs`。不再重算采样端点，原 `recompute_endpoint_max_abs`
  返回 None，不能把直接复用的端点当作一次独立精度检查。
- 只有显式传入 `reverse_max_step` 才使用旧的重算/反向细分对照路径，结果标为
  `reverse_grid_mode='explicit_subdivision'`；正式默认不启用。外层区间一致并不保证
  自适应积分器内部的 RHS 时间点严格逆序，也不自动保证粗网格数值稳定。
- `solver='rk4', substeps=32` 可用于对照；固定 RK4 不使用 `rtol/atol` 控制局部截断误差，
  开启反向端点检查时，这两个参数仍用于该检查。
- `replay_max_points=1024` 限制每段重建轨迹的点数。超限会提示缩小 `ckpt_step` 或加密
  `dl_list`，不会静默分配无限增长的区间轨迹。

`converged` 按 H2 非对角元判断，H4 非对角元仅作为诊断输出。`qmax` 是输入网格点数上限，最多进行
`qmax-1` 个正向网格区间。未收敛的短测试会标记 `converged=False`；其物理时间结果
不能作为完整对角化模拟的精度证明。

## 检查点压缩与设备选择

`checkpoint_compression` 默认 `auto`，支持 `dense`、`coo`、`rsvd`、`auto`。
H2 始终使用稠密 float32，H4 在实际评估且通过误差验收的候选中取载荷最小者。
回放默认先比较 COO 与 dense，再以现有载荷限制 rSVD 秩。采用
`compression_phase_aware=True`，可根据稀疏度、近期失败及上次成功秩减少分解尝试。
设为 `False` 可关闭这项筛选，保留按字节下界排除无收益候选。
默认在采样 GPU 上创建一份不可变快照，由单一后台线程和独立压缩 stream 完成，
可与后续正向流重叠；不再强制两种编码互相竞争 GPU 资源。只有获选数据回传 CPU。
显式 coo/rsvd 也会回退，避免为了压缩而放宽误差或保存比原始张量更大的结果。

- `compression_coo_encoding='flat'` 保存展平索引和值，通常采用 int32 索引。
  回放默认 `'sliced'`，按前两轴分片并存 int32 指针，后两轴在 n≤16 时合占 1 字节，
  在 17≤n≤256 时合占 2 字节。超出范围或指针开销过高时仍用扁平索引。
  `compression_eps=1e-8` 控制筛选阈值；密度/交换项精确保留。eps=0 只删除精确零。
- rSVD 使用局部随机数生成器、随机投影、QR、幂迭代和小矩阵 SVD，是真正的随机化
  SVD。初探秩最多为 8，启用阶段筛选后可从前一次成功的秩开始，受
  `compression_max_rank=64` 和实际存储收益限制。`compression_oversample=8`、
  `compression_niter=1`、`compression_seed=42` 可调，不改变全局 Torch RNG。
  解码时精确恢复密度/交换项；输入满足费米子禁止指标零掩码时，解码也保持该零掩码。
- 每个候选实际解码，并要求逐元素满足
  `abs(H4 - decoded) <= compression_atol + compression_rtol * abs(H4)`，
  默认 `compression_atol=1e-8`、`compression_rtol=1e-6`。
  显式 coo/rsvd 时，`compression_min_savings=0.05` 要求整个记录至少节省 5%。
  自动比较时，按已验收候选的最小载荷限制可尝试的秩，rSVD 只需更小即可获选。
  大小相同时优先保留 dense。
  局部重建界限不是动力学误差保证，仍需完整算符往返与网格收敛验证。

`compression_device` 支持：

| 值 | 写入路径 |
|---|---|
| `cpu` | 稠密 H 回传 CPU，后台压缩 |
| `gpu` | 采样 GPU 后台压缩；auto 用存储下界排除无收益候选后选最小 |
| `recompute` | H 传到重算 GPU 压缩，编码数据回传 CPU |
| `auto`（默认） | auto 格式固定在采样 GPU 比较 COO/rSVD/dense；不再进行跨设备低秩校准 |

显式指定单一 rsvd 格式并保留 auto 设备时，仍保留旧的跨设备一次性校准以便对照。
默认候选比较的目标是存储字节，不保证总耗时最小；实际执行低秩重构验收仍会占用
临时显存。每个记录的 kind 标识用于反向选择解码器，candidates 记录两种方法是否
实际计算、是否通过验收、有效字节数、耗时和拒绝原因。未执行的 rSVD 记录明确的
`lower_bound_bytes` 和 `cannot_beat_current_size`，不伪造候选的实际大小。
初始检查点现在与其他检查点一样从 GPU 经 writer 编码/回传；D2H 统计包含初始点。

默认 auto 压缩 + auto/gpu 设备 + 异步 D2H 路径中，编码完成后由后台线程连续提交
独立 D2H stream，另一个完成线程等待事件、复制到普通 CPU 内存并释放缓冲。无需
下一次 `add()` 或 `finish()` 才推进已完成任务。正向主线程只申请快照槽、复制并入队。
`compression_queue_size=2` 分别限制快照/编码与 D2H/CPU 转存两级的任务数，包括正在
执行的任务；两级容量都仍为固定值，快照槽满时主线程仍等待，防止无界积压。
2026-09-29 已确定沿用默认值 2，允许启动时指定该参数，当前不做在线扩缩。
显式同步、其他压缩设备或单一 codec 模式保留旧对照路径。长期记录使用普通 pageable
CPU 内存，正常结束及异常退出都会等待在途 DMA 安全结束并回收工作线程和缓冲。

新增 `checkpoint_writer_metrics`：

- `policy`：默认后台路径为 `background_encode_d2h_pageable`；旧对照路径为
  `caller_driven_explicit_mode`，不将未测量的等待伪记为零。
- `foreground_slot_wait_s` / `foreground_slot_wait_count` / `foreground_slot_wait_max_s`：
  快照槽满时的前台等待总时间、次数和最长时间。
- `snapshot_slots_peak` / `transfer_slots_peak`：两级占用峰值，均包含正在执行的任务。
- `transfer_slot_wait_s`：编码线程等待传输槽的时间；`pageable_copy_s`：后台转存累计时间。
- `checkpoints`：逐点记录入队、编码排队/耗时、pinned 分配、D2H 事件时间和完成时间。

主机等待、后台工作和 GPU 传输可重叠，不直接相加当作正向开销。
验证脚本：`python test_memory_pipeline/scripts/checkpoint_background_test.py`；需先激活
`qds_venv_torch`。覆盖无后续调用的自动回传、两级回压、异常/取消清理及单/双/四卡对照。

当前只压缩长期检查点，活动 H、算符和重建段仍为稠密张量。压缩不会修改正在正向
积分的 H；H2-only 停止规则不变。采样和补算调度也沿用现有实现，这一改动没有实现
完整的采样密度/GPU 分工自适应系统。

## CPU → GPU 预取

压缩采样点缓冲与稠密重算段缓冲分别控制。`checkpoint_prefetch_slots=4` 是采样点槽
上限，最低允许 2，按需分配 pinned host / GPU payload，并受显存预算约束；最初提前取一个点。
设置 1 会报错，预算限制也不会悄悄降为 1；连两个最大编码载荷都容纳不了时明确报错。
独立 `memory-flow-prefetch` CPU 线程负责普通内存→pinned staging 及 H2D 提交，
不再在 H 重算线程中复制下一个采样点。第一点在启动重算前完成预热；稳态线程提前准备
后续点，重算通过事件依赖确保传输完成后再解压。解压、重算及 H GPU 本地算符
反向使用同一计算 stream；有 CPU 条件变量约束逐段顺序，避免多个提交线程把这些
计算交错排队。本卡算符全部提交后即可提交下一段重算；同一 stream 保证 GPU 上仍按
解压→H→O→下一段解压执行，提交线程不再等本卡 O 完成。其他卡可继续消费上一段。
每段完成后根据 CPU staging + H2D 实测耗时与 R 的完整“解压 + 重算 + 本地算符”区间比值，
估计后续提前量，带 25% 余量。这是启发式，尚未证明全局最优或完全掩盖传输。
复用 host 槽前等待 H2D，复用 GPU 槽前等待重算完成。`prefetch=False` 保留同步搬运。
每段报告 `checkpoint_ready_before_recompute` 和 `checkpoint_prefetch_host_wait_s`，
两者需一起看：H2D 在检查时已完成，不等于 CPU 没有先等待 staging。启动预热单独报告
`telemetry.checkpoint_prefetch_warmup_s`。缓冲不足或传输持续慢于消费时不能保证零等待。
稠密 segment 仍从两个 slot 启动、受各 GPU 显存约束；更多 CPU 内存不等于可以无限增加它们。

`checkpoint_gpu_bytes=0` 指长期检查点集合不驻留 GPU，临时压缩工作空间、编码缓冲、
解码后的 H 和重建段仍然占显存。保存点边界复用后不再为“重算端点比较”额外读取
段末检查点；最终 H 从采样 owner 到 H GPU 的复制单独计为 `transfers.final_anchor_d2d_bytes`。

## 运行时 telemetry 与自适应 slot

每张 GPU 有独立消费者线程与 FIFO。源端 D2D 发送流、目标端 D2D 接收流均与当地
计算流分离，算符计算仅等待自己所需轨迹的就绪事件。各 GPU 可处于不同反向段。
R 生产线程在同一计算 stream 上提交 H 和本卡 ODE，独立传输线程再按输入 GPU 顺序提交 D2D；发送流
通过 H-ready event 等待数据。R 不依赖 D2D 的提交或完成；远端卡复制一经提交就可
收到自己的任务，不等其他目标卡。没有新增目的 GPU 优先级策略。
R 不再启动独立的本卡算符提交线程；远端卡由独立完成观察线程等待 O 完成事件、统计计时并释放轨迹引用；算符提交线程不再逐段
执行 stream.synchronize()。这移除了关键路径上的主机完成等待，不代表 ODE 完全脱离 CPU。
共享段额度覆盖一段从开始生产到最后一个消费者完成的整个生命周期；快卡可提前释放
自己的段，慢卡可同时缓存若干段。额度耗尽会暂停生产，防止显存无限增长。

反向阶段默认从两个 segment slot 启动。`adaptive_scheduling=True` 时，在每个
`adaptive_window` 个 segment 完成后，比较 CUDA event 测得的 R 完整工作区间与其他卡
计算区间，同时查看其他卡缺数据/提交间隙、R 等额度时间及缓存占用：R 持续更慢时
不盲目增加槽；额度回压和消费者缺数据同时出现时才尝试加 1；长期闲置的容量可减 1，
自动收缩不低于 2。显式配置 1 仍支持；若有压力且预算允许，则恢复到 2。单卡不做
此项远端缓冲适配。这里的 CUDA 区间可能含主机提交间隙和暴露的 H2D 等待。
调整只在 segment 边界发生，并受 `max_segment_slots`、GPU 可用显存和
`adaptive_memory_fraction` 限制。可以通过 `segment_slots` 指定初始值，或设置
`adaptive_scheduling=False` 使用固定 slot 数。

返回结果中的 `telemetry` 包含：

- producer/consumer 的平均、p50、p95 和最大 segment 时间；
- `queue_full_puts`、`queue_empty_gets`、credit 等待和 slot event 等待；
- 初始/最终/最大 slot 数、每次调整的原因和测量值；
- 估计的单 slot 字节数和用于调度限制的显存预算。
- `peak_inflight_segments`、`peak_resident_segments_per_gpu`：在途段及每卡排队/活动段峰值；
- `rebalance_rendezvous`：仅为算符迁移请求的共同边界及完成时间；
- `stream_roles`：各卡计算、D2D 接收/发送 stream 标识。
- `segment_slot_policy_history`：每次窗口评估，包括保持槽数不变的原因；
- `r_dispatch_policy` / `completion_policy`：R 直接派发与独立完成观察策略。

`reverse_dispatch_policy='per_gpu_fifo_local_dependencies'`、
`per_segment_global_barrier=False` 标明普通段没有全卡屏障；不表示数据等待、额度
回压或迁移对齐被取消。控制消息队列容量为 0（无上限），实际 GPU 段仍由额度限制。
`consumer_queue_wait_s` 是主线程等待消息的时间，不能当作 GPU 空闲时间。

当前 D2D 保持 R 到各目标 GPU 的直连。链式 `R→GPU1→GPU2` 虽然可以用 relay stream
实现，但中继 GPU 仍要保留轨迹完成自己的 ODE，不能在转发后立即释放该段的全局
segment credit；否则慢卡会导致远端显存无界积压。多跳复制还增加延迟和带宽竞争，
因此当前不启用链式转发，也不将其画入框架图。后续只有在 profiler 证明 R 发送流是
瓶颈时，才考虑每卡独立额度和拓扑感知 relay。

`reverse_segment_records` 记录每卡主机提交开始/结束及完成观察时刻，并区分：

- `h_prepare_gpu_s`：R 从准备本段到 H 就绪的设备区间，含暴露的预取等待、解压和重算；
- `h_gpu_cycle_s`：上述起点至 R 本卡 O 完成的完整设备区间；
- `r_between_segments_gpu_s`：R 本卡上一段 O 完成至下一段解压开始的计算流设备间隙；可含额度或迁移对齐等待，不等于整张 GPU 无工作；
- `r_post_h_gpu_gap_s`：H 就绪到 R 本卡 O 计时起点的设备间隙；
- `consumer_gpu_between_segments_gpu_s` / `consumer_gpu_data_wait_s`：上段结束至下段进入等待点，以及该点之后等待轨迹的设备时间；
- `consumer_gpu_compute_s`：轨迹依赖之后的 ODE 计算区间，仍可包含内部主机提交间隙；
- `producer_credit_wait_s`：R 的主机提交线程等待段额度的时间，不等于 GPU 空闲。
- `producer_scheduling_wait_s`：R 主机线程等待算符迁移共同边界的时间。
- `checkpoint_exposed_wait_gpu_s`：R 准备开始至越过采样点 H2D 依赖的设备区间，含主机提交和事件开销，不是纯 DMA 时间。

较长案例与分窗分析见 [LONG_RUN_IDLE_ANALYSIS.md](LONG_RUN_IDLE_ANALYSIS.md)。
新分配策略的完整长测已完成，当前比较结果见
[ADAPTIVE_LONG_RUN_RESULTS.md](ADAPTIVE_LONG_RUN_RESULTS.md)：n=36 稳定分配后反向约 786.88 s，
n=25 约 728.24 s；分别较旧长测减少 22.36% 和增加 4.03%，不是已隔离环境因素的因果加速比。
2026-09-27 已确认四卡 n=25/36 两组长测完成，总时间分别 20.72/25.79 分钟，均达到
H2 阈值。传输和自适应段槽不是主要问题；n=36 暴露了单卡变慢、恢复后负载调整迟缓
及迁移边界等待。报告包含逐段曲线与后续优先级；尚无长程优化前后加速结论。
`scripts/reverse_long_run.py` 使用保存的 CPU 参数配置执行完整 GPU 流程，不跑 CPU baseline。
可选 `progress_callback` 在正向采样点和反向段完成时报告主机数据；长测脚本将记录
排队给独立写入线程，仿真线程不写文件、不为进度查询新增 CUDA 同步。

可用 `scripts/reverse_idle_probe.py` 在真实 GPU ODE 上测量这些间隙；脚本的
`--case-index` 和 `--grid-size` 控制多卡场景与段数。`results/reverse_idle_probe_*.json`
保存 n=16/25/36 的短流程观察。这些网格只到 `l=0.05`，H 未收敛，故结果只用于
调度诊断，不能作为完整模拟或论文加速比。短测中 3 个稠密段槽能减少 n=25 四卡的
设备间隙，但两次配对对照均未缩短反向总时间；n=36 四卡 2/3 槽的反向总时间也
几乎相同。H2D 预取在这些测试中均及时，D2D 等待和 R 的 H→O 交接较小。

兼容字段 `recompute_wall_s` 自本版起是 `h_prepare_gpu_s` 的别名，**不再是旧版主机墙钟**。
`recompute_submit_wall_s` 才是当前 H 准备/重算提交路径的墙钟区间。新旧同名指标不能
直接作性能对照；观察线程的完成时刻也不能当作设备完成时间戳。
不同卡与不同段可重叠，这些时间不能简单相加作为端到端耗时。

这些数据用于后续 checkpoint 间隔、D2H 队列和 GPU 分工的自适应控制。当前版本已经
实现稠密段 slot 自适应；反向算符分配每段更新所有卡的“固定 H/ODE + 算符增量”
成本，按实际 RHS 次数归一化，连续两段确认且预计收益超过排空/复制/重建成本后才迁移。
卡变慢时减载，恢复后可以重新接收；各卡之间均可迁移，不局限于 H GPU。
详见 [ADAPTIVE_ALLOCATION.md](ADAPTIVE_ALLOCATION.md)。实际 site 映射通过
`reverse_batch_site_ids` 返回。编码预取槽容量
在启动时确定，运行时调整的是提前量；D2H 队列容量仍由参数固定。

当未显式传入 `ckpt_step` 且 `adaptive_checkpoint=True` 时，函数会在正向流开始前根据
`replay_max_points`、`reverse_max_step` 和可用 CPU 内存估算选择安全间隔。该选择优先
满足重建轨迹上限；CPU 内存预算通过 `checkpoint_memory_budget_bytes` 指定，未指定时
使用可用内存的 `checkpoint_memory_fraction`。显式 `ckpt_step` 保持手动覆盖。返回的
`checkpoint_plan` 记录初始间隔、选中间隔、重建上限、内存预算和选择原因。当前一次调用
中反向阶段的实测传输/计算速度会记录在 `telemetry`，供后续分析或调用者调整间隔；
目前没有自动跨调用读取历史测量，也没有在线重选 checkpoint 位置。

## 环境和运行

使用已有环境 `qds_venv_torch`（PyTorch/CUDA、torchdiffeq、NumPy、SciPy、JAX）。
脚本把 JAX 初始化固定在 CPU。以下命令从仓库根目录运行：

```bash
conda activate qds_venv_torch
python test_memory_pipeline/scripts/smoke_test.py --gpu-ids 0,1 \
  --output test_memory_pipeline/results/coupled_smoke.json
python test_memory_pipeline/scripts/stability_test.py --gpu-ids 0,1
```

压缩回归检查（CPU 用例总会运行，真实 CUDA 用例在没有 CUDA 时跳过）：

```bash
python test_memory_pipeline/scripts/compression_test.py -v
```

检查格式选择、压缩比、逐元素误差、精确 H2、结构项、随机数状态、有界队列和线程异常。
CUDA 用例覆盖 CPU/GPU/重算 GPU/自动设备选择、异步传输以及压缩与稠密流水线对照。
原 smoke 与 n=16 stability 对照显式使用 dense；旧结果文件不代表压缩版的验证结果。

baseline 的小规模 CPU 回归检查：

```bash
python test_memory_pipeline/scripts/baseline_test.py -v
```

检查默认联合积分与独立 SciPy 双精度解的一致性（DOPRI5/RK4）、复数反向算符、
零时间完整算符往返、每步使用保存的 H 重新起步，以及 fixed 对照和 H2-only 停止规则。

smoke 测试检查独立双精度 SciPy 参考解、零时间算符往返、虚部、单卡/双卡、
batch、预取、不同采样间距，以及生产者和消费者异常后的线程回收。
stability 测试检查项目 `n=16` Hamiltonian 的完整算符往返、锚点加密、失稳拒绝，
并对一个真正收敛的非相互作用系统比较矩阵对角化的密度结果。

独立消费调度回归（当前脚本使用本机 4 张 GPU，n=4、6 个反向段）：

```bash
python test_memory_pipeline/scripts/async_reverse_test.py
```

覆盖单/双/四卡、乱序 GPU、压缩、1 段额度、无预取、慢卡不阻塞其他卡推进、实际
算符迁移和消费者异常清理；人为延迟用于验证调度，不作为加速比实验。

R 与 D2D/完成观察解耦的回归（3 张 GPU，4 个反向段）：

```bash
python test_memory_pipeline/scripts/event_dispatch_test.py
```

人为延迟 D2D 提交和完成观察，验证 R 仍能推进、D2D 固定顺序、完整算符/密度一致性
以及新增线程的异常清理。当前短测与前后耗时对照见 [ANALYSIS](ANALYSIS.md)。

```bash
python test_memory_pipeline/scripts/benchmark.py \
  --config test_memory_pipeline/configs/smoke.json --gpu-ids 0,1 \
  --output test_memory_pipeline/results/benchmark_smoke.json
python test_memory_pipeline/scripts/benchmark.py \
  --gpu-ids 0,1 --n 16 --qmax 8 --ckpt-step 3 --diagnostics \
  --output test_memory_pipeline/results/n16_checked.json
python test_memory_pipeline/scripts/analyze_results.py \
  test_memory_pipeline/results/n16_checked.json

# 反向阶段动态算符分配短测试（6 段，每段保留实际 H 重算）
python test_memory_pipeline/scripts/reverse_dynamic_benchmark.py \
  --n 16,25,36 --gpu-ids 0,1 --qmax 13 --ckpt-step 2 --adaptive-window 2 \
  --output test_memory_pipeline/results/reverse_dynamic_boundary_benchmark.json

# 比较 H-only 与联合状态误差控制
python test_memory_pipeline/scripts/ode_error_control_compare.py \
  --n 4 --gpu-ids 0,1 --qmax 5 --ckpt-step 1
```

`--checkpoint-compression dense` 关闭压缩；`--checkpoint-compression coo --compression-device gpu`
在 GPU 压缩，`--checkpoint-compression rsvd --compression-device cpu` 在 CPU 做低秩编码。
benchmark 同时支持上述 compression 参数的同名连字符选项。
`--check-backward-h` 显式开启反向小步 H 检查；默认关闭。
`--no-prefetch` 用于比较同步搬运。`--compare-original` 额外运行本仓库的 `flow_imb`。
其记录中的 `original_1111` 表示流水线、并行、压缩、检查点四个开关都设为 1，与 11 月 11 日无关。
使用上方短测配置对照原联合路径时，需同时指定
`--execution joint --compression-coo-encoding flat --no-compression-phase-aware`，覆盖配置中的回放和编码选项。
正式版本使用步内冻结 H/eta，新版使用联合动态积分，因此它们的差异不再只是采样点
存储位置，不能将时间差直接归因为内存优化。物理时间阶段沿用已有
`_time_evolve_n2_n4_torch` 的截断公式（包括二阶项的 cos 约定），本次未重新推导。
测试函数仅使用新的 `_time_evolve_memory_batch_real` 实现批量实数运算；正式函数和
baseline 使用的旧物理时间函数没有修改。

物理时间批量计算回归与局部计时（需先激活 `qds_venv_torch`）：

```bash
python test_memory_pipeline/scripts/physical_time_batch_test.py
```

覆盖多个 batch、零时间、正负时间、简并能级、输入空间复用和 H 不变性；与旧函数逐元素
比较。计时仅覆盖物理时间计算，不代表整个流方程模拟的加速比。

## 指标与结果

- `checkpoint_cpu_bytes` / `checkpoint_gpu_bytes`：实际采样点张量的字节数。
- `pinned_staging_bytes` / `gpu_staging_bytes`：反向编码预取槽的最大有效载荷字节总量。
- `checkpoint_pinned_staging_bytes`：正向异步 D2H 队列的最大 pinned 有效载荷字节数。
- `checkpoint_dense_bytes` / `checkpoint_compression_ratio`：稠密对照字节数与实际/稠密比值。
- `checkpoint_formats` / `checkpoint_compression_records`：格式数量及每点设备、秩、误差和回退原因。
- `compression_cpu_pending_peak_bytes`：待完成 CPU 编码任务的输入字节峰值，不含 SVD 工作空间。
- `compression_d2d_bytes`：将待压缩稠密 H 送往重算 GPU 的流量，与重建段分发分开。
- `compression_calibration`：旧单一 rsvd 模式的设备选择记录；默认 auto 比较路径为空。
- `compression_snapshot_gpu_peak_bytes`：有界 GPU 快照队列的有效载荷峰值，不含候选/分解临时空间。
- `timing.checkpoint_encode_s`：编码累计时间；可与正向流重叠，不应直接加到总时间。
- `segment_trajectory_max_bytes`：单段重建轨迹大小，不是程序显存峰值。
- benchmark 的 `peak_allocated_bytes`：逐 GPU 实测的 PyTorch 分配峰值。
- `timing`：联合正向、反向 pipeline、区间等待，以及 CUDA event 测得的重算/复制时间。
  并发阶段的时长不能直接相加；也不能用两阶段耗时之比推断实际重叠率。
- `transfers.imbalance_d2d_bytes`：最终局部不平衡度标量的卡间传输量，与轨迹 D2D 单独统计；
  float32 下每个非 H 重算 GPU 为 4 字节。局部密度及 site 编号的卡间复制不计入此标量统计。
- `reverse_timing_ratio`：H 重算段与算符反向段的平均时间比，用于判断 H GPU 是否有余量。
- `reverse_h_recompute_gpu_id`、`reverse_h_gpu_operator_count`、
  `reverse_h_gpu_handles_operators`：反向 H 重算 GPU 及其实际承担的算符数量。
- `reverse_h_recompute_short_first_segment`：首段中 H 重算是否明显短于其他 GPU 的算符演化。
- `reverse_h_recompute_short_latest`：最近一次再平衡判断中的 H 重算余量状态。
- `reverse_h_batch_migrated` / `reverse_operator_rebalance_history` / `reverse_batch_site_ids`：
  各次再分配决定、预测时间和算符到 GPU 的实际 site 映射。
- `reverse_initial_batch_ranges` / `reverse_batch_sizes`：反向初始连续分配范围和最终各 GPU
  的算符数量；发生迁移后以 `reverse_batch_site_ids` 作为实际映射。
- `reverse_segment_records`：每个反向 segment 的 H 重算时间、总 consumer 时间、各 GPU
  consumer 时间，以及调整前后的算符数量。
- `nfe` / `ode_solves` / `replay_steps`：求导次数、积分器调用次数和重锚定步数。
- `h_recompute_steps` / `h_recompute_steps_saved`：实际 H-only 调用数及复用保存端点省去的调用数。
- `reverse_compute_policy` / `checkpoint_boundary_policy`：单计算流及保存端点复用策略标识。
- `diagnostics=True`：`t_val=0` 时记录整个算符张量往返误差；不会自动开启逐步 H 检查。
  采样端点不再独立重算，`recompute_endpoint_max_abs=None`，并附未执行原因。
  开启 `check_backward_h` 后，`h_saved_boundary_max_abs` 与 `h_replay_interior_max_abs`
  分别报告保存点边界和段内 H 误差。

`results/exploratory_unvalidated/` 保存早期失稳或验证不完整的探索数据，不作为正确性
或性能结论。当前通过的检查见 `checkpoint_boundary_grid.json`、
`checkpoint_boundary_smoke.json`、`checkpoint_boundary_prefetch.json`、
`checkpoint_boundary_stability.json` 和分析文档。更早的结果保留各自的实现版本背景。
