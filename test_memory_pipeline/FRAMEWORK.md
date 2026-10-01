# 测试函数当前框架

更新时间：2026-09-29。本文描述当前 `flow_imb_memory_pipeline(...)` 的默认执行路径，
对应“采样边界复用、R 单计算流、事件依赖与独立 D2D 提交”的实现。
入口位于 [`spinless_fermion copy.py`](../code/core/diag_routines/spinless_fermion%20copy.py)。
参数、运行方式见 [README](README.md)，验证记录见 [ANALYSIS](ANALYSIS.md)，
待办事项见 [TODO](TODO.md)，调度模型见 [ADAPTIVE_DESIGN](ADAPTIVE_DESIGN.md)。

## 总体框架图

![测试函数的 CPU/GPU 总体框架](figures/memory_pipeline_framework.png)

**图 1：基于 CPU 采样点存储与多 GPU 联合流演化的模拟框架。** 上方为 CPU 调度与
存储，下方按初始化、正向流、物理时间演化和反向流分组展示 GPU 任务。H 与算符在
GPU 初始化、演化；CPU 普通内存长期保存编码采样点，pinned 缓冲承担有界 D2H/H2D
中转。反向复用已保存的 H，只重算缺失的网格点，并将短段轨迹分发给算符 GPU。
H 重算 GPU 上的解压、重算、本卡算符反向串行，其他 GPU 可与下一段重算形成流水线。
图中的块宽和箭头长度不代表测量时长；异步路径不表示保证完全重叠。

英文版可使用：

- [SVG 矢量图](figures/memory_pipeline_framework.svg)：文字可编辑，适合后续改图。
- [PDF 矢量图](figures/memory_pipeline_framework.pdf)：适合论文排版。
- [PNG 图片](figures/memory_pipeline_framework.png)：3600 × 2502，适合预览和插入文档。
- [图源](scripts/render_framework.py)：仅绘制文档，不启动模拟。

### 中文版

![测试函数的 CPU/GPU 总体框架（中文版）](figures/memory_pipeline_framework_zh.png)

中文版保留 CPU/GPU 资源布局与数据传输关系，精简实现细节，重点展示两层存储优化：
**① 轨迹采样存储**减少需要保存的 H 网格点数；**② 采样点压缩存储**进一步减少单个
采样点 H4 的存储量。第二层比较稠密、COO、rSVD 三种候选，选择最小有效表示并保存
格式标识；图中的并列候选不表示同时执行三种编码。反向的“② 采样点解压 → ① 短段
轨迹重算”采用相同编号与配色，表示两个层次的恢复顺序。两版对应同一实现。

- [中文 PDF 矢量图](figures/memory_pipeline_framework_zh.pdf)：嵌入字体，适合论文排版。
- [中文 SVG 矢量图](figures/memory_pipeline_framework_zh.svg)：文字已转为轮廓，跨设备显示不依赖字体；修改标注请使用图源。
- [中文 PNG 图片](figures/memory_pipeline_framework_zh.png)：3600 × 2502，适合预览和插入文档。

在仓库根目录、`qds_venv_torch` 环境下重建：

```bash
python test_memory_pipeline/scripts/render_framework.py                # 英文版
python test_memory_pipeline/scripts/render_framework.py --language zh  # 中文版
```

中文版使用随图源提供的 [中文字体子集](scripts/fonts/README.md)，无需联网下载或系统
安装字体。英文版文件名保持不变，中文版使用 `_zh` 后缀，互不覆盖。

### 三张设计细节图

2026-09-30 新增：[四个优化模块的框架图与流程图](MODULE_FIGURES.md)，每模块两张，
共八张，并提供统一图例和八页 PDF 合集。下列已有细节图继续保留。

详见 [DETAIL_FIGURES.md](DETAIL_FIGURES.md)，包含图注、时序解释和当前实现边界。

| 主题 | PNG 预览 | 论文矢量格式 |
|---|---|---|
| 两层压缩存储 | [图片](figures/memory_pipeline_storage_layers_zh.png) | [PDF](figures/memory_pipeline_storage_layers_zh.pdf) / [SVG](figures/memory_pipeline_storage_layers_zh.svg) |
| 物理时间演化与实虚部分离 | [图片](figures/memory_pipeline_physical_real_imag_zh.png) | [PDF](figures/memory_pipeline_physical_real_imag_zh.pdf) / [SVG](figures/memory_pipeline_physical_real_imag_zh.svg) |
| 反向调度与流水线：以 GPU R 为主线的执行泳道及条件性等待 | [图片](figures/memory_pipeline_reverse_schedule_zh.png) | [PDF](figures/memory_pipeline_reverse_schedule_zh.pdf) / [SVG](figures/memory_pipeline_reverse_schedule_zh.svg) |

## 角色与数据归属

设系统有 n 个 site 算符，调用者通过 `gpu_ids` 指定可用 GPU。实际正向工作卡数
为 `min(n, len(gpu_ids))`，多于 site 的卡会被校验，但不启动空正向 batch。

| 图中角色 | 选择方式 | 主要职责 |
|---|---|---|
| CPU host | 主线程、预取线程和有界后台任务 | 网格/调度、保存采样点、pinned staging、指标记录、接收结果 |
| Sampling GPU S | 正向算符数量最少者；并列选最小 GPU 编号 | 正向 H+O、唯一的采样/编码/D2H、保留并返回最终 H |
| H-recompute GPU R | 输入 `gpu_ids` 的第一张卡 | 初始化 H、反向解压/重算、本卡算符反向、汇总密度和不平衡度 |
| Other GPUs | 其余实际工作卡 | 正向本地 H+O、物理时间演化、反向本地 H+O、计算局部观测量 |

S 和 R 是两个任务角色，可能属于同一张 GPU；不是两张额外专用卡。图中的“其他 GPU”
代表一组设备，不限定总数为 4。单卡时这些角色合并，计算顺序不变，无卡间复制。

| 数据 | 长期/活动位置 | 临时位置 |
|---|---|---|
| 初始流时间网格与 site 映射 | CPU 网格；每卡维护自己的 site 编号 | ODE 调用在所属 GPU 创建局部时间张量 |
| 正向 H、算符及 ODE 工作空间 | 每张工作 GPU 的显存 | 采样时复制独立 H 快照 |
| 采样点集合 | CPU 普通内存；H2 稠密，H4 按点编码 | 有界 GPU 编码任务、pinned D2H/H2D 缓冲、GPU 编码槽 |
| 反向一段稠密 H | R 的显存及其他工作卡的段缓冲 | 由采样点恢复；用完释放，不保存全轨迹 |
| 反向算符实部/虚部 | 当前负责该 site 的 GPU | 再平衡时只迁移需要调整的算符行 |
| 最终 Density / Imbalance | R 计算后返回 CPU | 各卡先生成局部密度和标量贡献 |

`checkpoint_gpu_bytes=0` 仅表示采样点集合不长期驻留 GPU，不包括活动 H、编码
工作空间、传输槽、短段轨迹和 ODE 临时张量。

## 1. 初始化

CPU 校验输入、GPU 列表和参数，构造小型流时间网格；默认网格为
`[0] + logspace(log10(1e-3), log10(1000), 9999)`，总共 10000 点。
指定 `dl_list` 时使用该网格，`qmax` 可截断可用点数；运行中不会自动延长上限或加密网格。

模型参数字典入口在 R 上直接构造 H2/H4，再复制相同 H 到其他卡，各卡直接构造自己
负责的算符。算符数量尽量均分，没有额外固定 `batch_size`。原数组/张量入口保留，
用于与已有 CPU 实验使用完全相同的初始 Hamiltonian。

未指定 `ckpt_step` 时，初始采样间隔按网格规模、重算点数上限和 CPU 内存预算估计。
它目前是**启动时选择**，不会依据本次运行的耗时在线更改已确定的采样位置。

## 2. 正向流及采样点存储

每个相邻网格区间，各 GPU 联合积分自己的 `(H2, H4, O2_batch, O4_batch)`，每次
RHS 均由当前 H 构造生成元。CPU 等待这一网格区间的各卡结果后推进下一区间。
仅 S 判断停止条件并保存采样点：初始点、每隔 `ckpt_step` 个区间的点、实际最终点。
默认停止条件是 H2 最大非对角元不超过 cutoff；H4 只报告，除非显式设置 `h4_cutoff`。

采样 GPU 的三类 stream 各有职责：

| 路径 | 顺序与依赖 | 可以与什么重叠 |
|---|---|---|
| 正向计算 | H+O → 采样快照；随后继续下一区间 | 已产生快照的后台编码、已就绪载荷的 D2H |
| 编码 | 等快照事件 → COO/dense 比较 → 必要时 rSVD → 选最小有效载荷 | 后续正向流；不保证同卡计算无竞争 |
| D2H | 后台编码线程提交，等编码事件 → pinned CPU 缓冲 | 后续 GPU 计算，受依赖和队列容量限制 |

快照不会被后续正向流修改。编码由一个后台线程/独立 stream 完成，并非 COO 和 rSVD
同时开两条计算流。默认异步路径中，编码线程在传输槽可用时立即提交 D2H，不再等
下一次正向采样调用。另一个后台完成线程等待 D2H 事件，将 pinned 数据复制到普通
内存并释放传输槽。只有一个采样点且主线程没有后续调用时，这条链也会自行推进。
主线程只负责申请快照槽、复制快照并入队；快照槽满时仍有必要回压。

`compression_queue_size` 分别限制快照/编码阶段和 D2H/CPU 转存阶段，每一级都把
正在处理的任务计入容量，并不是两个阶段合计只能有这么多个采样点。容量仍固定，
尚未接入在线扩缩。默认 auto 压缩和 auto/gpu 设备选择使用此后台链；显式同步、
其他设备或单一编码模式保留原对照路径。`checkpoint_writer_metrics` 报告前台槽等待、
两级峰值占用、后台传输槽等待、CPU 转存时间及各点时间记录，均不应简单相加为总耗时。

auto 压缩只处理 H4：先获得 COO 有效大小，再用 rSVD 最低可能存储量排除必输候选；
若仍可能更小，则将 H4 看成 n²×n² 矩阵，做随机投影、QR、幂迭代和小矩阵 SVD。
候选重构误差合格后，按**当前实现产生的候选载荷**选最小，保留 kind/秩/误差/选择
信息。它不是对所有可能的秩、编码方案或端到端运行时间求全局最优。

正向结束时收尾所有编码/D2H 任务，再进入物理时间演化；不会让未完成的正向压缩任务
继续跨入反向阶段。

## 3. 物理时间演化

各卡直接使用本地最终 H 和本地全部算符，批量计算对角基下的物理时间演化。共享
H 相关系数，输出 `(O2_real, O4_real, O2_imag, O4_imag)` 四组 float32 张量，不生成
完整复数算符 batch。数学公式保留原项目的截断约定，包括二阶项的 cos 形式。

算符不先汇总到一张卡。进入反向时初始分布沿用正向分布，之后才按测量结果再平衡。
S 保留最终 H，R 首段需要它时直接复用；S≠R 时有一次必要的最终 H 卡间复制。

## 4. 反向预取、边界复用与流水线

### CPU 与传输流

独立 CPU 预取线程按反向消费顺序从普通内存取编码采样点，复制到 pinned 缓冲，再在
独立 H2D stream 提交复制。首点在反向启动前预热；后续点提前取，计算 stream 在
解压前等待对应就绪事件。编码格式可能不同，槽载荷按需分配。

`checkpoint_prefetch_slots` 默认上限 4，最低 2；显式 1 会报错。最低容量不等于
始终分配两份载荷；只有一个待取点时按需使用。该容量与稠密段的 `segment_slots`
独立。当前编码 GPU 槽要等对应段 H 重算完成后才能复用。

### H 重算 GPU 的计算顺序

R 上只有一条用于以下三项任务的计算 stream：

**采样点解压 → 正向补算缺失 H → 本地算符联合反向。**

CPU 条件变量只交接提交权：本卡 O 全部提交后即可排入下一段解压/重算，不等 GPU
完成。实际执行顺序由同一 stream 保证。H2D、D2D 使用独立复制 stream；H 提交后
记录 ready event，发送流在设备上等该事件，不再由生产线程 synchronize() 后提交。
同一段仍要 H 完整就绪才能实际发送，不表示将一段 H 拆开边重算边发。

每卡有独立 FIFO 消费队列和计算 stream；R 使用上述单计算 stream。R 生产线程提交
H 与本卡 O，再交给独立 D2D 线程按输入设备顺序发送；每个目标卡一经提交复制
便可收到任务。消费只等待本卡前一段算符完成和当前轨迹复制完成，
不等待其他卡完成相同段。R 完成本卡算符后可开始下一段重算及本卡反向，其他卡也
按各自进度推进。发送端和接收端均使用独立 D2D stream，通过事件衔接计算依赖。
完成观察线程单独等待每卡 O 完成事件并记录测量，不阻塞算符线程提交下一任务。
CPU 仍负责调用 ODE、提交 GPU 操作与管理缓冲，轨迹数据不会为调度而绕行 CPU。

当前 D2D 保持 R 到各目标卡的直连。链式 relay 虽然技术上可实现，但中继 GPU 仍需
保留轨迹完成本卡 ODE，不能在转发后立即释放全局 segment credit；多跳复制也不保证
比 NVLink 直连更快，因此当前不启用链式转发。

其他 GPU 可同时保存当前段和若干待用轨迹。默认从 2 个共享段槽启动，受
`max_segment_slots`（默认 8）和显存预算约束。每卡用完便释放该段引用；只有最后
一张卡用完，才归还该段的生产额度。因此常规执行没有逐段全卡屏障，但慢卡积压耗尽
额度时仍会限制继续生产，避免无限缓存。控制消息队列无容量上限，不代表 GPU 缓存无界。

算符重新分配需要相同的流时间边界：测量表明迁移可能有收益时，暂定 R 已开始的
最新段为对齐边界，不再生产更后的段。各卡完成至该边界后，迁移差额算符和 site
编号，再恢复独立推进。没有迁移请求的段不做该对齐。

### 采样点边界不重复重算

以初始网格 0…6，采样点 0/3/6 为例：

| 反向处理块 | 已有 H | 仅需重算 | 本块算符反向区间 |
|---|---|---|---|
| 后半段 | CPU 的 H3、GPU 的最终 H6 | H3→H4→H5 | 6→5、5→4、4→3、3→2 |
| 前半段 | CPU 的 H0 | H0→H1→H2 | 2→1、1→0 |

每个算符反向调用只需右端点 H；区间内 H 与算符动态演化。该调用返回的 H 不进入
下一调用；下一次重新取保存或重算的右端点。因此能用 H3 完成 3→2，而不必先得到 H2。
每段少重算一个已有 H，例中 H-only 调用从 6 次变成 4 次，算符反向仍为每卡 6 次。
每个网格点都采样时，H-only 重算为零；其余传输和算符动态 H+O 计算仍然存在。

默认关闭 H 端点检查。开启时，3→2 产生的 H2 仅为诊断暂存，等下一段重算 H2 后再
比较，然后释放；不传播到算符下一步。保存点边界误差与段内误差分别报告，不能将
“直接复用端点”写成独立重算误差为零。

### 结果返回

每张 GPU 从自己的反向算符计算局部密度和不平衡度贡献。R 收集小型密度数组及 site
编号组装 `Density`，对局部标量求和得到 `Imbalance`，再一次性返回 CPU。S 直接
返回最终 H。默认不跨卡汇总完整算符；只有 `return_operators=True` 才把完整算符
复制到 CPU 并按 site 排序。

## 当前自适应范围

| 项目 | 当前策略 | 尚未实现/不应推断 |
|---|---|---|
| GPU 数量与正向 batch | 按输入卡数和 n 均分；S 选最小负载 | 不自动寻找最优卡数；R 固定为输入第一卡 |
| 外层流网格 | 启动配置，H2/H4 条件决定提前停止 | 不在线加密、不自动延长 lmax；显式反向细分仅作对照 |
| 采样间隔 | 启动时按 replay/CPU 内存边界选择，可手动覆盖 | 不按在线带宽/耗时重选后续采样点 |
| 压缩格式 | 每个采样点重新比较合法候选大小 | 不按总执行时间选择 codec，不证明最小可能秩 |
| 预取槽/提前量 | 容量启动时受预算限制、至少 2；提前量按测量更新 | 容量本身不在线扩缩，也不保证零等待 |
| 稠密段槽 | 默认从 2 启动；按 R 完整周期、远端计算/缺数据、额度压力及占用调整 | R 持续更慢时加槽无益；受显存与上限限制，收益需多尺度验证 |
| 反向推进 | 每卡 FIFO 与本地事件依赖；可缓存多段轨迹 | 数据未就绪、显存回压、主机提交仍可能造成空闲 |
| 反向算符分配 | 每段测量全 GPU 固定/增量成本，连续两段确认、迁移收益验收后对齐边界 | 仿射模型和排空估计需实测校准，不保证零空闲 |

反向分配使用 `max(T_H + T_O,R, max(T_O,其他卡))` 估计瓶颈，H GPU 的两项计算时间
相加。预取提前量结合 staging/H2D 时间与 R 的工作周期；只在安全的段边界更改任务
分配，不修改正在执行的 ODE 或数值容差。
具体成本模型、速度恢复和收益判断见 [ADAPTIVE_ALLOCATION.md](ADAPTIVE_ALLOCATION.md)。

默认 ODE 误差范数只读取 H2/H4，算符仍在各内部阶段动态参与 RHS。原网格正反区间
对应，不等于内部自适应节点严格倒序。算符非有限值检查和逐步 H 端点检查默认关闭，
有限性检查开启时才可能触发非有限算符的 joint-norm 重跑。

## 对应验证与维护

- [事件派发依赖](results/event_dispatch_dependencies.json)：延迟 D2D 或完成观察不阻断 R；固定发送顺序及线程错误清理。
- [当前独立调度](results/event_dispatch_async.json)、[smoke](results/event_dispatch_smoke.json)、[预取](results/event_dispatch_prefetch.json)：单/双/四卡、迁移及数值对照。
- [n=16 前后短测](results/event_dispatch_comparison.json)：ABBA 顺序，每版本每拓扑两次；尚无稳定总体提速证据。
- [独立队列与迁移](results/async_reverse.json)：9 组短流程及消费者异常回收；人为拖慢一张卡时，其他卡可进入下一段，慢卡可缓存多段。
- [当前调度完整短流程](results/async_reverse_smoke.json)：10 个场景，包含独立 SciPy 参考和异常清理。
- [当前调度压缩与预取](results/async_reverse_prefetch.json)：单/双/四卡、n=16 及预取启动/稳态故障。
- [边界与 stream 顺序](results/checkpoint_boundary_grid.json)：7 组单/双/四 GPU 场景。
- [完整短流程](results/checkpoint_boundary_smoke.json)：10 个场景，包含独立 SciPy 参考和异常清理。
- [压缩与预取](results/checkpoint_boundary_prefetch.json)：2 槽、单卡、多卡及 n=16 对照。
- [稳定性](results/checkpoint_boundary_stability.json)：显式细分、粗网格拒绝和已收敛 n=2 对照。

这些结果验证短流程和数值一致性，不是所有参数下的精度保证或论文总体加速比。
本轮没有运行大规模 CPU baseline。后续改变数据归属、采样边界或 stream
顺序时，应同步更新本文、图源和 README；历史记录留在 ANALYSIS，不作为当前流程图。
