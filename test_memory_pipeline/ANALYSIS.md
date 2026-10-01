# 当前实现与验证结果

最新完整长测分析见 [ADAPTIVE_LONG_RUN_RESULTS.md](ADAPTIVE_LONG_RUN_RESULTS.md)：
新策略四卡 n=25/36 均完成，反向 728.24/786.88 s。n=36 分配稳定，n=25 未测得加速；
运行环境和旧版单卡异常尚未隔离，不将时间差直接归为算法收益。

当前四阶段流程和 CPU/GPU 框架图见 [FRAMEWORK.md](FRAMEWORK.md)。本文件保留历史
实验记录；当前调度以“各卡独立反向队列”一节为准，并沿用采样点边界复用及 H GPU
单计算流。早期数据的网格、
压缩策略和 stream 调度可能不同，不混作同一版本的性能结论。

正式 `flow_imb` 和其所有辅助函数保持不变。独立测试函数现在使用联合动态 ODE，
采样点保存在 CPU，反向阶段采用预取、区间重算、逐小步重锚定与多 GPU pipeline。
采样点支持矩阵压缩，默认在采样 GPU 编码后回传 CPU。物理时间公式保留既有约定，
实现已批量化；下文各节分别注明版本及验证条件。

2026-09-23 起，测试函数支持模型参数在 GPU 直接构造 H，再复制到其他 GPU，各卡直接
创建本地算符行。旧 NumPy/张量入口保留原始数值，以匹配已有 CPU 数据。流时间网格仍由 CPU 上的 NumPy 数组控制，ODE
求解器只接收每个区间的标量步长，因此不会额外在 GPU 保存完整时间网格。

正向检查点现在默认按记录选择 COO、随机化 SVD 或稠密存储，H2 保持稠密。
GPU 压缩传输编码数据，CPU 压缩传输稠密数据后交给有界后台 worker；反向传输编码
数据后在 GPU 解码。最新默认路径在采样 GPU 比较三种表示的有效载荷大小，使用存储
下界排除不可能更小的 rSVD 候选，其余候选实际编码并验收。默认采用单后台编码 stream；
旧的单一低秩模式仍保留一次设备校准供对照，不能作为整体加速结论。
参数、误差验收和统计口径见 README 的“检查点压缩与设备选择”。

当前压缩回归在 `qds_venv_torch` 和本机 A100 上通过 15 项测试，包括真实异步
D2H/H2D 与流水线对照，记录见 `results/checkpoint_boundary_compression.log`。

## 2026-09-27 完整流程长测结果

四卡 n=25/36 均正常完成，正向 542.04/532.56 s、反向 700.05/1013.46 s，
均达到 H2-only 阈值。采样点预取及时，n=36 段额度从 2 增至 4 后等待基本消失。
主要新发现是 n=36 的 GPU1 中途设备计算区间变长，以及恢复后 EMA/线性分配模型
仍长期只分给它 1 个算符；中间窗口该卡间隙占比达到 78.84%。
迁移共同边界等待明显，但包含等待慢卡完成必要计算，不能全部当作可删除的开销。
具体证据、计时口径和下一步建议见 [长测报告](LONG_RUN_IDLE_ANALYSIS.md)。
本次分析不修改模拟算法，不把单次运行或输出有限性当作性能/精度的完整证明。

## 2026-09-27 全 GPU 持续负载调整

后续按用户要求替换测试函数的单位算符 EMA 策略。现在每段按实际 RHS 数更新固定/增量
成本，连续两段确认后，结合有限预测范围内的净收益决定迁移；包括普通 GPU 之间减载
和恢复加载。模型、收益判断与限制见 [ADAPTIVE_ALLOCATION.md](ADAPTIVE_ALLOCATION.md)。
四卡 40 段延迟注入中 GPU1 的算符数实际完成 `2→0→2`，迁出/迁回都直接经过 GPU2/3。
完整算符数值对照、逐段 RHS 统计、site 守恒及现有流水线回归通过。
这属于功能验证，尚未据此声称长实验总时间改善。原 `flow_imb` 与 baseline 未修改。

## 2026-09-24 各卡独立反向队列（当前调度）

取消普通反向段中“收齐全部消费者结果，再启动下一段消费者”的屏障。每张 GPU
有一个持久消费者线程和 FIFO，当前算符及对应轨迹就绪即可推进。R 的解压、重算和
本卡算符仍在单计算 stream 串行；源端和目标端 D2D 都使用独立复制 stream。

可在非 R GPU 缓存多个轨迹段，默认从 2 个共享额度启动，最多受参数上限（默认 8）
及显存预算限制。最后一张卡用完一段才归还该段额度，因此慢卡长期落后仍会产生
有界回压。只有预测有收益的算符迁移才请求共同边界，排空已提交任务后调整算符行
和 site 映射，随后恢复独立推进。普通段收集测量不会等待快卡停下。

验证环境：`qds_venv_torch`、本机四张 A100。未运行大规模 CPU baseline。

- `scripts/async_reverse_test.py` 的 9 组流程及消费者异常清理通过。主要配置为 n=4、
  13 个网格点、l=0…0.024、ckpt_step=2、6 个反向段、物理时间 0.3。
  覆盖单/双/四卡、GPU 顺序与采样 owner 不同、压缩、1 段额度和无预取；与单卡的
  完整反向算符及密度在既定容差内一致，复制流与计算流标识不同。
- 独立性测试人为阻塞 GPU 2 的首段，直到 GPU 1 进入第二段。R 第二段在 0.19315 s
  开始，GPU 1 第二段在 0.19325 s 开始；GPU 2 首段至 0.44531 s 才结束。
  每卡排队/活动轨迹段峰值为 `[1, 2, 3]`。旧的逐段全卡屏障无法满足该触发顺序。
- 另一个测试在 R 上注入 CUDA 工作，实际触发两次算符迁移，分别在段 1 和段 4
  对齐；开启 H 端点诊断后仍通过数值对照，最终分配为 `[0, 4]`。
- 原 smoke 的 10 个场景通过，包含 RK4、无流动输入、异常传播与独立 float64 SciPy
  参考；最大参考绝对误差为 1.6608022e-5。
- 预取回归通过 n=5 四卡、n=4 双卡/单卡、n=16 四卡的短流程对照，及 n=16/25/36
  编码检查、预取线程启动和稳态故障清理；n=25/36 未在本轮做完整流模拟。

新记录包括各卡段开始/结束、段间主机间隙、CUDA 数据等待/计算区间、驻留段峰值和
迁移对齐。计算区间排除入口处的轨迹等待，但仍可能含 ODE 主机提交间隙。控制队列
等待不是 GPU 空闲；有重叠的计时不能直接相加。

数据：[独立推进](results/async_reverse.json)、[smoke](results/async_reverse_smoke.json)、
[预取](results/async_reverse_prefetch.json)。这些是短程正确性与调度证据；人为延迟
不用于计算性能收益，也不证明正式规模下所有 GPU 始终无空闲。

## 2026-09-25 R 派发与事件依赖更新

R 的 H 重算完成后不再由生产线程调用 `done.synchronize()`。生产线程先把 R 的本卡
算符任务放入 R 的 FIFO，再把同一段交给传输线程；传输线程在 `send_h` 上等待
`H-ready` CUDA event，然后按输入 GPU 顺序提交 D2D。这样“轨迹已生成”是 GPU 事件
依赖，不是 CPU 等待；D2D 提交或其他 GPU 的完成都不会阻塞 R 的本卡任务。R 的
解压、H 重算和本卡 H+O 仍在同一计算 stream，跨段由提交条件变量保证顺序。

每张卡的完成事件由独立观察线程等待，用于释放段引用、更新额度和记录 CUDA 区间；
它不再让算符提交线程逐段 `stream.synchronize()`。仍然保留三类必要同步：同一 R
stream 的提交顺序、D2D 源/目标 stream 的事件依赖、缓冲区/segment credit 复用前
的完成确认。算符迁移也仍在共同流时间边界同步，因为迁移会替换算符存储。删除这些
同步会产生未完成 DMA 覆盖、读写竞态或跨段 H/O 次序错误。

段槽控制改为使用 R 的完整 `h_gpu_cycle_s`（解压/重算到本卡 O 完成），并结合远端
计算、远端数据等待、R 的额度等待和驻留段峰值。R 持续更慢时增加 slot 不能改善
吞吐；额度压力与远端缺数据同时存在时才加槽，长期未用满时减槽，决策写入
`segment_slot_policy_history`。D2D 目标仍固定按 `reverse_devices` 顺序，没有加入
按“快要缺数据”排序。

事件派发回归 [event_dispatch_dependencies.json](results/event_dispatch_dependencies.json)
在三张 GPU 上人为延迟 D2D 提交及 R 完成观察，验证 R 仍可进入后续段、D2D 顺序为
`[1,2,1,2,…]`，并验证线程异常清理与数值结果一致。[event_dispatch_async.json]
覆盖单/双/四卡短流程；[event_dispatch_comparison.json] 使用 n=16、ABBA 顺序、
每个版本和拓扑两次运行。双卡反向流水线平均约慢 3.9%，四卡平均约快 1.8%；
样本很短且有 Python/ODE 提交开销，不能据此宣称总体加速。新版记录的
`r_post_h_gpu_gap_s` 平均约 0.41 ms（双卡）和 0.49 ms（四卡），旧版主机衔接指标
分别约 0.71 ms 和 1.33 ms，二者定义不同，只能作现象提示，不能直接作同口径差值。
需要长段、完整规模和 GPU profiler 才能区分提交空隙、ODE kernel 和 DMA 重叠。

## 2026-09-26 R 单线程提交与链式 D2D 评估

R 的本卡反向 ODE 已移入 `memory-flow-recompute`。该线程在 `stream_h` 上直接提交
本段 H 重算和本卡 ODE；R 不再启动 `memory-flow-operator-0`。远端 GPU 仍由独立
消费者线程提交，D2D 线程在 H-ready event 后工作。`event_dispatch_dependencies`、
`async_reverse` 的单/双/四卡短测和异常清理均通过，算符、Density 和固定 D2D 顺序
保持一致。

对 `R→GPU1→GPU2` 的链式转发分析表明，它不能实现“R 发给 GPU1 后立即释放整段
slot”：R 本卡 ODE 仍在读取同一段 H 轨迹，GPU1 也必须保留副本完成自己的 ODE。
若释放全局 segment credit，GPU1/GPU2 的待消费轨迹会失去有界约束；若保留 credit，
链式转发只改变路径，不解决 slot 回压。多跳复制还增加一次或多次 DMA 和中继带宽
竞争。因此当前不实现链式路径，保留直连 D2D；后续只有在 profiler 证明 R 发送流
成为瓶颈时，才考虑每卡独立额度和拓扑感知 relay。

用相同 n=16 配置对旧版函数和当前函数做 ABBA 短测（双卡、四卡各两次）后，当前
同线程提交版本的反向流水线均值分别为：双卡 `0.5391 s` 对 `0.6480 s`，四卡
`1.4296 s` 对 `1.7062 s`。这是短段结果，包含 Python/ODE 提交和线程调度开销；
旧版主机指标与当前 CUDA event 指标定义也不同，因此只能作为本次修改的初步结果，
不能替代正式规模 profiler 或论文加速比。

## 2026-09-23 多 GPU 初始化与传输更新

- 参数入口支持 linear/curved/random 以及显式 onsite。确定性构造在 1/2/3 维与原 CPU
  构造转 float32 后逐元素相同；CUDA random 可重复，但同 seed 不代表同 NumPy 样本。
- 四卡均分、双卡非均分和单卡各运行 6 个反向段，与原始数组输入、开启算符有限性检查、
  仅一个采样点预取槽的结果一致。默认路径没有执行算符张量的 NaN/Inf 扫描。
- 12 项压缩回归、四卡完整 smoke（含独立 SciPy 参考、异常清理）、GPU 参数 benchmark
  入口以及 n=16 稳定性回归通过；这些短测试不是大规模性能收益证明。
- 所有选定 GPU 两两 peer access 为真，物理拓扑 NV4。GPU 0→1 的 64 MiB 复制重复 32 次
  有效带宽约 91.50 GB/s；源卡 NVLink 4/5/6/7 的发送计数各增加 540672 KiB（含一次预热）。
  合计 2.0625 GiB，与 33 次 64 MiB 一致，证明此复制路径经过 NVLink。
- 新增源 GPU 独立发送 stream，保留目标复制 stream 和就绪事件。拓扑查询使用 UUID
  映射，避免 CUDA_VISIBLE_DEVICES 重排后误标。检测本身不等于链路流量测量。
- 本轮初版仍逐步检查反向 H，n=16 故意粗锚点触发异常。后续按用户决定改为
  `check_backward_h=False` 默认跳过、显式启用；开启的检查也不构成算符精度保证。
- checkpoint 预取缓冲默认容量上限 4，与 dense segment slots 分离；预取提前量根据
  staging/H2D 时间和 H GPU 的重算+本地算符工作周期估计，仍需长程测试验证收益。

数据：`results/gpu_runtime_update.json`、`results/gpu_runtime_smoke.json`、
`results/gpu_runtime_stability.json`、`results/gpu_initialization_benchmark_smoke.json`。

## 2026-09-23 物理时间批量计算与可选 H 检查

测试函数在各 GPU 上并发执行本地算符 batch 的物理时间演化，共享 H 相关系数，
直接生成浮点实部/虚部。实部复用输入空间，避免逐 site、逐元素 GPU 调用及完整复数
batch。保留旧截断公式，包括二阶项的 cos 约定；正式 `flow_imb`、动态 baseline 和
旧 `_time_evolve_n2_n4_torch` 的 AST 均与 HEAD 相同。

按用户决定，`check_backward_h=False` 默认跳过逐反向小步 H 端点差分、归约与标量同步；
显式开启时保留原缩放误差判据。两种模式每步都丢弃积分得到的 H，以重算轨迹右端点重新
初始化下一次积分。关闭时 H 检查结果和误差字段为 `None`，`diagnostics=True` 不自动开启。
slot/prefetch 策略本轮未改。

验证环境为 `qds_venv_torch`、本机 A100：

- 物理时间函数 24 组对照通过，覆盖 n=1/4/9、多个 batch、零/正/负时间及简并能级；
  与旧函数的最大绝对差异为 1.1921e-7，H 输入保持不变，输出全为 float32。
- 四卡 n=4、双卡 n=5、单卡 n=4 各运行 6 段；检查默认关闭且未测量字段为空，
  与显式开启检查的完整算符结果在既定容差内一致。
- 四卡 smoke 的 10 个场景通过，包含独立 SciPy 参考、非零物理时间、RK4、线程异常清理；
  对独立参考的最大绝对差异约 1.0472e-5。
- n=16 开启 H 检查的稳定性回归通过：完整算符往返误差约 5.1379e-5，故意使用过粗
  反向步长仍抛出失稳异常。它验证了开关保留的诊断功能，不保证关闭检查后的任意长程精度。

局部计时采用相同 GPU 输入、同步墙钟，克隆输入在计时外完成；旧路径按原 pipeline
逐 site 将复数结果写回实部/虚部，测量 3 次，新路径测量 5 次，表中为中位数：

| n | 本地算符数 | 原物理时间计算 | 批量计算 |
|---|---:|---:|---:|
| 4 | 4 | 31.83 ms | 0.483 ms |
| 9 | 3 | 307.74 ms | 0.487 ms |
| 16 | 4 | 2436.23 ms | 0.495 ms |

原路径包含大量 Python 标量索引和微小 GPU 操作，因此此阶段收益明显。计时仅覆盖物理
时间函数，不含整个模拟或多卡线程调度，不能将上述比值作为模拟总体加速比。n=16、
本地 4 个算符时，该函数额外峰值分配由 2,903,552 降至 1,580,032 字节。

数据：`results/physical_time_batch.json`、`results/physical_batch_runtime.json`、
`results/physical_batch_smoke.json`、`results/physical_batch_stability.json`。

## 2026-09-23 按已有 GPU 角色返回结果

取消测试函数的独立输出 GPU 和 `output_gpu_id`。最终 H 始终保留在正向采样 owner，
由其直接返回 CPU；相互作用统计也从 owner 本地 H 提取，不再复制最终 H 到另一张卡。
反向完成后，各 GPU 对其当前算符集合 S_g 计算
`I_g = (2/n) * sum_{i in S_g} (-1)^i <n_i(t)>`，仅发送标量给 H 重算 GPU，
最终 `I = sum_g I_g`。site 使用迁移后的显式映射，不用当地行号。原有 `Density`
返回值在这一版直接在 CPU 按 site 组装；随后按用户要求简化为下面的 GPU 汇总方式。
完整算符仍只在显式开启 `return_operators` 时回 CPU。

`qds_venv_torch` 下新回归覆盖：四卡 n=5、双卡 n=5、单卡 n=4，以及 n=2 时输入四张卡
但只启用两张的边界情形。输入 GPU 顺序为 3/1/0/2，验证采样 owner、H 重算 GPU 和
列表末卡可互不相同；记录最终 H 的 CPU 复制源全部为采样 owner，不平衡度 D2D 全部
为送往 H 重算 GPU 的零维标量。对应传输量为 12/4/0/4 字节。

额外用随机二阶/四阶算符、乱序 site 和空 batch 验证局部贡献求和，密度相对独立
NumPy 收缩最大误差约 3.43e-7；完整短流程的密度误差小于 3.14e-8。
四卡 smoke 的 10 个场景通过，包含独立 SciPy 参考、RK4、单卡及异常回收，最大参考
差异约 1.0472e-5。正式函数、baseline 和旧物理时间辅助函数的 AST 与 HEAD 一致。

数据：`results/distributed_output.json`、`results/distributed_output_smoke.json`；
脚本：`scripts/distributed_output_test.py`。这些测试用于验证分工和数值一致性，不作为
总体性能加速证据。

### Density 改由 H 重算 GPU 组装

各 GPU 将已计算的局部密度及 site 编号发到 H 重算 GPU，在其上用 `index_copy_`
按 site 放置到长度 n 的 `Density`，最后一次性复制到 CPU 返回。CPU 不再组装该数组。
不平衡度仍采用局部标量求和，最终 H 仍由正向采样 owner 返回。

`results/density_gpu_output.json` 记录单卡、双卡、四卡及 GPU 多于 site 四种短流程
全部通过，逐次确认完整密度数组仅从 H 重算 GPU 返回一次；密度与独立收缩的最大差异
小于 3.14e-8。复用现有 `scripts/distributed_output_test.py`，未增加新的配置项。

## 2026-09-23 同卡压缩候选比较与独立 CPU 预取（历史实现）

本节记录上一版双编码 stream 和自动反向细分的测试；当前实现以随后“原网格重算与
压缩候选裁剪”一节为准。独立 CPU 预取机制仍保留。

默认 `checkpoint_compression='auto', compression_device='auto'` 在正向采样 GPU
创建一份 H 快照，由两个后台线程向独立 stream 提交 COO/rSVD；两种方法只读同一快照。
按误差验收后的完整编码载荷字节数与 dense 比较，最小候选回传 CPU，平局优先 dense。
每个 checkpoint 保留 kind 解码标识，并记录 candidates 的字节数、误差与拒绝原因。
默认不再校准其他压缩设备；显式旧模式保留用于对照。并发候选与重构验收占临时显存，
不是零开销；两条 stream 可并发不等于所有 GPU kernel 都实际重叠。

独立 CPU 预取线程提前完成普通内存→pinned 的复制并提交 H2D，首点在 H 重算线程
启动前预热。重算使用事件依赖，缓冲只在旧段重算完成后复用。增加每段 host 等待和
H2D 已就绪状态；解压与 H 重算仍串在同一 stream，不新增解压流水线。

`qds_venv_torch` / A100 测试结果：

- 14 项 codec/队列/多卡压缩回归通过；覆盖两个候选都合格且 rSVD 小于 COO、快照
  与后续 H 修改隔离、两个独立 owner stream、异常后线程回收。仅获选载荷执行 D2H。
- 四组完整短流程均与 dense 参考在既定容差内一致：四卡 n=5、双卡 n=4（仅 1 槽）、
  单卡 n=4、四卡 n=16；每组 6 个反向段。默认 4 槽组的全部段在进入重算时 H2D 已完成，
  host 等待约 2–8 微秒。1 槽组虽最终读取时 H2D 已完成，仍有两段先等待 host staging
  约 0.49/0.77 毫秒。因此必须结合 host 等待判断，不能只看 ready 标志声称零等待。
- staging 在线程启动及后续环形复用时的异常均正确传出并清理线程。
- 四卡 smoke 共 10 个场景通过，独立 SciPy 参考最大绝对差异约 1.0472e-5。

初始 linear Hamiltonian 的单点写入计时（含快照、两种候选比较和回传，一次预热后
测量一次；不是实际演化后全轨迹的统计）：

| n | 单点写入耗时 | dense 字节 | COO 字节 | rSVD 字节 | 最终选择 |
|---|---:|---:|---:|---:|---|
| 16 | 9.01 ms | 263168 | 1408 | 19488 | COO |
| 25 | 7.11 ms | 1565000 | 3140 | 47532 | COO |
| 36 | 9.16 ms | 6723648 | 6144 | 98528 | COO |

n=36 单点测试额外显存峰值约 68.54 MiB，含分解与误差验收；候选快照字节指标不包含
这些临时空间。当前测试验证存储选择和数值流程，尚不能证明此默认策略让完整模拟更快。

本轮没有改变网格：正向外层仍使用输入网格，反向重算按 `reverse_max_step` 细分，
反向算符用同一 replay_times 倒序。二者对应的是重算与反向小步，不是原始正向 ODE
调用及其内部自适应节点的严格逐步逆序；是否统一正向细分网格仍待讨论。

数据：`results/checkpoint_prefetch_update.json`、`results/checkpoint_prefetch_smoke.json`、
`results/concurrent_compression_regression.log`。新增脚本为
`scripts/checkpoint_prefetch_update_test.py`。正式 flow_imb、baseline、旧物理演化辅助函数
的 AST 与 HEAD 相同。

## 2026-09-23 原网格重算与压缩候选裁剪（边界优化前）

原网格和压缩策略仍保留；本节重算到段末的做法已被下一节的保存点复用替代。

按用户决定，`reverse_max_step=None` 默认不细分，也不计算用于细分的 H2 谱宽。
正向、H-only 重算和 H+O 反向都使用初始网格的相邻区间。采样间隔只决定保存的 H
和重建段的边界，不改变积分区间。旧细分仅在显式传入 `reverse_max_step` 时启用。
结果新增 `reverse_grid_mode='input_grid'/'explicit_subdivision'`。

例如网格 l0…l6、采样点 l0/l3/l6：正向各 GPU 依次调用 6 次 H+O ODE。反向先取
H(l3)，按 3→4→5→6 调用 3 次 H-only ODE，在显存保存该段的 4 个 H；各卡随后按
6→5→4→3 调用 3 次 H+O 反向 ODE，再处理前一段。每次反向调用都取重算的右端点
H，结束后只保留算符，丢弃动态反向得到的 H。外层区间配对不等于积分器内部自适应
节点严格逆序，也不是粗网格的精度保证。

压缩 auto 先生成并验收 COO，与 dense 比较；设 d=n²，当前 rSVD 表示即使秩为 1
也至少占 `bytes(H2) + (4*d+1)*sizeof(H4元素)`，含精确保留的两组结构项。
若此下界不小于当前最小值，可严格排除 rSVD；否则实际生成低秩候选并验收，再按总
有效载荷字节数选最小。只传获选格式，记录 kind、候选字节数或排除下界及原因。
单后台线程/独立编码 stream 使用不可变 H 快照，可与后续正向流重叠；队列仍有界。

本轮未改反向 stream 或 slot 复用策略：解压和 H 重算在 `stream_h` 串行，本卡
算符反向使用其当前计算 stream，H2D/D2D 使用复制 stream。同段有数据依赖，潜在
计算重叠来自跨段；两条计算 stream 不隔离 SM，是否提高吞吐需另做对照。
一个 checkpoint 槽要等当前整段 H 重算完成才能复用；预取线程准备下一点期间，
H 重算 CPU 线程可能等待 ready 条目。该 host 等待不等于所有 GPU 空闲，H2D 事件
等待也是另一个独立指标。多槽允许提前准备后续采样点，但不保证任意负载下零等待。

验证环境：`qds_venv_torch` / A100。

- 15 项压缩回归通过，包括与三种候选全部计算的选择一致、存储下界命中时不调用
  rSVD、快照隔离、独立编码 stream 及异常回收。
- 单/双/四 GPU 的网格调用跟踪通过，覆盖自动/非均匀网格和 DOPRI5/RK4；默认
  `replay_steps == steps_evolved`，H 重算按段正序、反向按原区间倒序。
  三个短流程的完整算符往返最大误差为 7.16e-7。
- 10 个 smoke 场景通过，对独立 SciPy 参考的最大绝对误差为 8.50e-6。
- n=16/25/36 的初始 linear H 均选择 COO，载荷分别为 1408/3140/6144 字节，
  rSVD 下界分别为 5124/12504/25924 字节，因此无需实际分解。
- 四组 6 段短流程及预取异常清理通过；这验证功能与数值一致性，不证明总体性能收益。
- n=16 的故意粗原网格在显式开启 H 端点检查时仍会被拒绝；旧细分的稳定性对照
  改为显式传参。保留这项证据，后续再讨论网格精度，不据此恢复自动细分。

数据：`results/input_grid_replay.json`、`results/input_grid_smoke.json`、
`results/input_grid_stability.json`、`results/size_pruned_checkpoint_update.json`、
`results/size_pruned_compression.log`。新脚本：`scripts/input_grid_replay_test.py`。

## 2026-09-23 复用采样点边界与 H GPU 单计算流（沿用；消费调度已更新）

采样点已有 H，不再从前一个采样点重新积分到它。默认原网格 0…6、采样点 0/3/6
时，第一段只补算 H4/H5，接上已有最终 H6，用 H6/H5/H4/H3 完成算符 6→2；第二段
只补算 H1/H2，再完成 2→0。H-only ODE 从 6 次减为 4 次，算符反向仍为每卡 6 次。
一般情况下，每个采样段省一次 H-only 调用；`ckpt_step=1` 时 H-only 调用为零。
最终 H 来自采样 owner 的现有 GPU 状态，必要的一次 D2D 单独记为
`transfers.final_anchor_d2d_bytes`。默认关闭诊断时，不需要的初始零工作段也跳过。

H GPU 的解压、H 重算、本卡算符反向使用同一计算 stream，并由逐段 CPU 条件变量
明确排序，防止两个提交线程交错排入计算。下一段重算等待本卡算符结束，仍可与其他
GPU 上一段的算符演化重叠。H2D/D2D 的 stream 保持独立；算符迁移到 H GPU 后增加
跨 stream 就绪依赖。负载模型从 `max(H,O_H,O_other)` 改为 `max(H+O_H,O_other)`。
这避免了本卡 H/O 计算并发，未证明所有规模下总时间最优。

checkpoint 预取容量最低 2、默认上限 4，拒绝显式 1 槽；显存预算不会将其悄悄降成
单槽。开启预取且预算连两个最大编码载荷都容纳不了时明确报错。仍按需分配，因此
只有一个待取点时不强行分配第二份载荷。

端点检查仍默认关闭。显式开启时，在段左采样点继续反向一步产生的 H 仅临时用于
诊断，等下一段补出对应左参考后再检查；该 H 不参与后续积分。保存点处不再独立重算，
所以 `recompute_endpoint_max_abs` 返回 None，并分别记录保存点边界与段内误差。

`qds_venv_torch` / A100 验证：

- 7 个网格边界场景通过：单/双/四卡、非均匀/自动网格、RK4/DOPRI5、每步采样、
  单区间及末段不齐。跟踪实际 ODE 调用、共享 stream 及逐段提交顺序，确认每个反向
  区间恰好一次、保存的 H 不重算。短流程最大算符往返误差 7.16e-7。
- 10 个完整 smoke 场景通过，包含开启端点检查、关闭预取、空轨迹和线程异常回收；
  对独立 SciPy 参考的最大绝对误差 8.50e-6。
- 4 组 6 段压缩/稠密对照通过，含双卡两槽、单卡、四卡以及 n=16；预取异常清理通过。
- n=16 显式历史细分回归通过，段内 H 往返最大绝对误差 8.49e-5，保存点边界差异
  6.47e-4，最大缩放误差 59.11，仍低于未改变的 100 拒绝阈值。旧版单独测得的
  正向采样点与细分重算端点差异为 6.65e-4，说明这部分差异此前已存在，现在进入
  反向边界检查。测试保留段内原绝对界限和整体缩放界限，没有放宽运行时阈值。
- n=16 算符往返最大绝对误差 4.70e-5；与修改前同参数结果最大算符差异 2.88e-5。
  更细锚点、故意粗网格拒绝以及已收敛 n=2 对照通过。这些是短数值验证，不是完整
  对角化或总体性能加速证据。

数据：`results/checkpoint_boundary_grid.json`、`results/checkpoint_boundary_smoke.json`、
`results/checkpoint_boundary_prefetch.json`、`results/checkpoint_boundary_stability.json`、
`results/checkpoint_boundary_probe.json`。边界跟踪扩展 `scripts/input_grid_replay_test.py`；
`scripts/checkpoint_boundary_probe.py` 可通过 `--previous-source` 对照保留的旧代码。

## 数值验证（历史细分版本）

环境：`qds_venv_torch`，PyTorch 2.9.1、CUDA 12.9、torchdiffeq 0.2.2，GPU 0/1 为 A100 40GB。

| 验证 | 结果 |
|---|---|
| n=4，与独立 SciPy 双精度联合积分比较 H 和算符 | 最大绝对差异约 1.05e-5 |
| n=4，t=0 完整算符往返 | 最大绝对误差约 7.99e-6 |
| n=16，项目 linear Hamiltonian，t=0 完整算符往返 | 最大绝对误差 4.65e-5 |
| n=16，Hamiltonian 每个反向小步往返 | 最大绝对误差 8.11e-5；最大缩放误差约 6 |
| n=16，锚点间距减半 | 算符往返误差 5.67e-5；与默认结果在测试容差内一致 |
| n=16，故意使用过宽反向步长 | 正确抛出失稳异常并回收后台线程 |
| n=2，真正达到 cutoff 的非相互作用系统 | 密度相对矩阵对角化的最大绝对差异 6.42e-6 |
| 单卡/双卡、mini-batch、预取开关、采样间距、RK4 对照 | 通过 |
| 生产者/消费者异常、空轨迹、环境和 CUDA 设置保持 | 通过 |

n=16 使用 8 个输入网格点，l 从 0.001 到 0.15、ckpt_step=3、所有 16 个算符同一批，
rtol=atol=1e-6。它只验证短程联合流和往返，不是完整对角化实验。
n=2 测例在第 24 步达到 H2/H4 的非对角 cutoff=1e-5。

减半锚点间距没有使 float32 往返误差单调下降，额外积分步也会累积舍入误差。
因此当时的自动锚点策略只能尝试限制反向放大，仍需在正式长程实验中同时检查网格、
容差和精度的收敛性。该自动策略现在已取消，不能将历史结果当作原网格版本的验证。

## 反向失稳修复（历史细分版本）

早期仅增加 RK4 内部子步时，n=16 的 I(0) 约为 1.00006，但完整算符误差超过 1e9，
Hamiltonian 误差超过 1e11。该结果已归档到 `results/exploratory_unvalidated/`。

问题出在长区间内的反向 Hamiltonian 误差放大，换积分器并没有解决。
当时按 H2 的谱宽估计重锚定间距，启用 `check_backward_h=True` 时对每个细分小步检查
反向 H 终态与重算左端点的差异（该历史验证开启检查；现在默认关闭）；
当时间距约 0.000868，7 个输入区间变为 177 个重算/反向小步。
目前默认仍为带误差控制的 DOPRI5，但不自动细分；RK4 保留为可选对照。

## 存储与性能

n=16 短测试共 4 个 CPU 采样点，实际占用 1,052,672 字节；完整采样点的 GPU 占用为 0。
两个 pinned staging buffer 共 526,336 字节，两个 GPU staging buffer 同样大小。
GPU 仍保存当前算符、有限的重建轨迹和 ODE 中间变量，不能把 checkpoint_gpu_bytes=0
理解为程序不使用 GPU 存储。

有预热的两次试跑结果见 `results/n16_checked.json` 和 `results/n16_synchronous.json`。
预取版平均 7.333 s，同步复制版平均 7.325 s，当前规模未观察到总时间收益。
预取版算符 GPU 峰值约 216.97 MiB；其中相对调用前的增量约 208.85 MiB。
该规模的 H2D 数据不足 1 MiB，复制时间远小于联合积分与重算时间；两次重复不足以
证明预取带来稳定加速。本次目标是验证传输调度和数值流程，不能据此推断大系统收益。

在 n=16/25/36 的短基准中，反向阶段的主要瓶颈随规模快速转移到算符 GPU 的联合
H+O ODE。n=36 时典型 producer（checkpoint 取用、Hamiltonian 重算、D2D）约为
0.87 s/段，而 consumer（算符反向演化）约为 7.97 s/段；因此 pipeline 已经能够
隐藏大部分 producer 时间，继续加快 checkpoint 传输或增加重算 slot 对总时间帮助很小。
n=16 时两侧时间接近，双 GPU 的 stream、D2D 和启动开销甚至可能抵消重叠收益。后续
应优先测试多 GPU 算符 batch 并行；增大 checkpoint 间隔只能摊薄固定段启动开销，不能
消除算符 ODE 的主要计算量。

最近使用双 A100、`qmax=3`、`lmax=0.05`、`ckpt_step=1` 的首段自适应分配测试如下。
这里的 H 时间是重算时间，算符时间是该 GPU 的本地反向 batch 时间；不同配置不能直接
当作完整生产 benchmark，但可以用于判断角色分配方向：

| n | H 重算/段 | H GPU 算符/段 | 其他 GPU 算符/段 | 首段决策 |
|---:|---:|---:|---:|---|
| 16 | 0.56 s | 1.08 s | 1.08 s | 保留 H GPU 算符 |
| 25 | 1.24 s | 4.82 s | 3.30 s | 迁移 3 个 H GPU 算符 |
| 36 | 3.74 s | 31.73 s | 29.09 s | 迁移 1 个 H GPU 算符 |

因此不能固定“反向排除 H 重算 GPU”：n=16 时 H GPU与其他 GPU接近；n=25 时 H GPU
因为同时承担重算和算符演化而变慢，迁移一部分算符可以平衡负载；n=36 的算符 ODE 已
成为主瓶颈，H 重算相对较快，H GPU应保留少量算符以减少另一张卡过载。当前控制器在第一个
反向 segment 完成后，根据所有 GPU 的单位算符时间和 H 重算时间估计目标数量，并在后续
segment 边界周期性再评估；迁移通过 `reverse_batch_site_ids` 保留算符与 site 的关系。

实测峰值按 GPU 分开记录，并保留调用前的 allocated bytes 和峰值增量。多次运行中
重算 GPU 的调用前分配量有增长，测量时需保留这一基线，不能只比较单个绝对峰值。
分阶段 CUDA 时间有重叠，不能直接相加成总时间或据此推算重叠率。

### 反向阶段全 GPU 动态再分配

测试函数将 `gpu_ids[0]` 固定为 H 重算 GPU，但不会预先排除它的算符。首个反向
segment 作为 warm-up，测量每张 GPU 的算符时间 `t_i`、当前算符数量 `m_i` 和 H
重算时间 `t_H`，得到单位算符时间

\[
r_i = t_i / m_i.
\]

下一段的目标分配近似最小化

\[
T = \max(t_H, r_0m_0, r_1m_1, \ldots, r_{k-1}m_{k-1}),
\qquad \sum_i m_i=n.
\]

当 `t_H` 较小且 H GPU 的 `r_i` 较低时，它可以接收其他 GPU 的算符；当 H 重算或
H GPU 的综合负载较大时，则迁出部分算符。调整只在 segment 边界发生，保留 operator
tensor 与 site ID 的对应关系。单位算符时间使用指数平均，默认每 `adaptive_window`
个 segment 重新评估一次，避免测量抖动导致频繁迁移。

使用双 A100、`qmax=3`、`ckpt_step=1`、`adaptive_window=2`、DOPRI5、`t_val=0` 的
测试结果如下。首段包含 CUDA 首次执行开销，第二段更适合观察调整后的稳定时间。

| n | 首段 H / GPU0 / GPU1 (s) | 首段分配变化 | 第二段 GPU0 / GPU1 (s) | 最终分配 |
|---:|---:|---:|---:|---:|
| 16 | 0.872 / 1.853 / 1.851 | `[8,8] → [8,8]` | 0.244 / 0.246 | `[8,8]` |
| 25 | 1.746 / 5.692 / 5.117 | `[13,12] → [12,13]` | 0.786 / 0.803 | `[12,13]` |
| 36 | 3.435 / 55.934 / 50.042 | `[18,18] → [17,19]` | 7.447 / 7.449 | `[17,19]` |

结果表明，n=16 时均分已经足够；n=25 和 n=36 时 H GPU 的首段算符时间更高，控制器
分别迁出一个算符，使下一段两张卡的算符执行时间接近。完整逐段记录保存在
`results/reverse_dynamic_benchmark.json`，函数返回值中的
`reverse_operator_rebalance_history` 和 `reverse_segment_records` 也保留了同样的信息。

与正式 1111 的比较还包含从冻结 eta 到动态联合积分的数值方法变化。
既有物理时间演化使用截断公式；其正确性和性能改进需单独验证。

## 与参考论文的流程对照

`Time evolution of many-body localized systems with the flow equation approach.pdf`
和 `Unravelling quantum dynamics using flow equations.pdf` 给出的标准流程是：

1. 先求解 `dH/dl = [eta(l), H(l)]`，得到对角 Hamiltonian 以及随流时间变化的生成元；
2. 对每个目标算符求解 `dO/dl = [eta(l), O(l)]`；
3. 在对角 Hamiltonian 下进行海森堡时间演化，再做反向算符变换。

论文没有要求每个算符都重新积分一遍 Hamiltonian。多个算符可以串行求解各自的算符方程，
但应复用同一条 Hamiltonian/生成元轨迹；是否把算符合并成 batch 属于实现优化。
因此，原 branch 0 的“先保存 H 轨迹，再逐个算符使用 H 轨迹”更接近文献中的标准流程。

当前 `flow_imb_baseline_dynamic` 按项目约定，先保存独立 Hamiltonian 流的完整 CPU 轨迹，
再逐 site 处理算符。默认 `operator_h_mode='dynamic'` 在每个正向区间用保存的左端点 H
初始化 `(H, O)` 并联合积分；反向区间用保存的右端点 H 初始化，联合积分 `(-dH, -dO)`。
每次 RHS 都用当前 H 计算 eta，不做相邻端点的线性插值。联合积分的 H 终态不会传给
下一个区间，也不会覆盖保存的轨迹；下一步重新从已保存的 H 开始，只有算符连续传递。
`operator_h_mode='fixed'` 保留原 branch 0 区间内固定左端点 H 的对照模式。

这是项目选定的逐步锚定联合积分 baseline，并非论文要求每个算符重复积分 Hamiltonian。
其耗时包括逐算符、逐区间的 H 重积分，应在性能对比中保留这部分计算量。
baseline 和测试函数现在默认都直接使用输入网格作为锚点；长程实验需要检查
网格加密与算符往返误差。上文已有验证与性能数据针对测试函数，不代表这一 baseline 的验证结果。

2024 年论文的实现细节还给出了一个可参考的停止条件：
`max(|V^(2)|) < 1e-6` 且 `max(|V^(4)|) < 1e-3`。这可以作为严格精度实验的参考，
但为了复现本项目已有 branch 0 CPU 数据，当前仍保留 H2-only 停止规则。
