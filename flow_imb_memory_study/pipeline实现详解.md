# pipeline.py 详细实现讲解

本文按 [pipeline.py](pipeline.py) 的实际执行顺序，解释一次 `flow_imb_memory_pipeline(...)` 调用怎样从输入走到输出：每个阶段读什么、生成什么、状态在哪里、哪个线程推进它，以及怎样处理错误。

配套的 [优化实现详解](优化实现详解.md) 按优化方法展开，适合查 COO、rSVD、预取和负载均衡的原理；本文侧重把这些部件连成完整执行过程。初次阅读建议先看第 1、2 章和第 10 章的实例，再逐段对照源码。已理解主流程后，可直接阅读 [第 11 章：重要技术细节与实现边界](#technical-details)，了解影响数值判断、内存估算和长期运行的细节。

核对日期：2026-10-15。本文基于当前学习副本的函数体，不以历史源码行号代替当前位置。本次仅整理文档，没有运行新实验。代码链接使用相对路径和 `#L行号`；阅读器若不支持本地文件行号跳转，可按链接标签中的函数名定位。

文中的“主线程”指调用该函数并执行协调循环的线程；如果调用者本身是一个工作线程，它就不等于 Python 进程的全局主线程。

## 阅读导航

| 章节 | 对照内容 |
|---|---|
| [1. 文件入口与全局流程](#entry) | 为什么有两个同名函数？调用后先做什么？ |
| [2. 数据结构与状态生命周期](#state) | H、O、时间、格点编号和设备角色怎样对应？ |
| [3. 参数、设备与检查点规划](#initialization) | 网格怎么产生？选中的 `adaptive_checkpoint` 分支怎样工作？ |
| [4. 方程右端与求解器](#rhs) | 每次积分调用什么函数，正反向如何变号？ |
| [5. 正向与物理时间演化](#forward) | 多卡如何推进，检查点何时写入，O 何时变成实虚两部分？ |
| [6. 反向计划、缓冲与预取](#reverse-plan) | 外层网格怎样变为段计划和输入槽位？ |
| [7. 反向工作线程](#workers) | H 重算、复制、O 积分和完成通知怎样连接？ |
| [8. 调度、协调与清理](#coordination) | 如何收齐消息、迁移算符、处理错误并安全退出？ |
| [9. 观测量与返回字典](#outputs) | Density、Imbalance、H、诊断和计时来自哪里？ |
| [10. 完整小例与阅读检查表](#walkthrough) | 用一组具体尺寸追完所有状态与调用次数 |
| [11. 重要技术细节与实现边界](#technical-details) | 误差尺度、重放一致性、隐藏引用、预算边界、长任务统计与回调语义 |

<a id="entry"></a>

## 1. 文件入口与全局流程

### 1.1 导入模块与调用函数是两件事

包的 [__init__.py](__init__.py) 导出 `flow_imb_memory_pipeline`。导入会加载模块中的定义，不会自动执行流积分。命令行演示见 [__main__.py 的 main](__main__.py#L12)：未加 `--run` 时只显示参数，显式运行时才调用流水线。

`pipeline.py` 顶部准备三类依赖：

- NumPy 与标准库负责 CPU 网格、线程、队列、计时。
- Torch 与 torchdiffeq 负责 GPU 张量和 ODE 积分。
- 本包辅助模块负责 H/O 计算、检查点、设备信息和调度模型。

主要导入见 [文件开头](pipeline.py#L10) 和 [主体内的辅助模块导入](pipeline.py#L216)。`method='jit'` 是保留的兼容参数，这条实现里的缩并实际调用 Torch，不能从名称推断有自定义 JIT 内核。

### 1.2 两个同名定义怎样组成公开入口

文件先定义长函数主体，再保存其引用，最后定义同名包装器：

```python
_flow_imb_memory_pipeline_impl = flow_imb_memory_pipeline

@functools.wraps(_flow_imb_memory_pipeline_impl)
def flow_imb_memory_pipeline(*args, retry_joint_on_failure=True, **kwargs):
    ...
```

因此用户最终调用的是 [2173 行的包装器](pipeline.py#L2173)，包装器再调用 [40 行开始的主体](pipeline.py#L40)。`functools.wraps` 保留文档和 `__wrapped__` 等信息，所以查看签名时通常看到主体参数；包装器另接受 `retry_joint_on_failure`。

默认条件下包装器直接调用主体。只有开启算符有限值检查、当前模式是 `hamiltonian` 且允许重试时，才进入捕获 `_FlowOperatorNonFiniteError` 的路径。捕获到该异常，会从原始输入用 `joint` 完整重跑一次；第二次调用没有再套一层同样的重试，因此不会无限循环。

**实际异常类型很重要：** 当前反向主循环会把生产者的错误包装成普通 `RuntimeError`，而远端算符消费者的特定非有限异常可以原样抛出。重算卡本地 O 在生产者线程执行，所以不能笼统说“任意设备发现非有限 O 都自动 joint 重试”。具体消息和传播路径见第 8 章。包装器不会自动遍历异常的 `__cause__` 找回原类型。

### 1.3 主体的八个源码阶段

| 源码阶段 | 主要行范围 | 进入时已有 | 阶段结果 |
|---|---|---|---|
| 参数与设备 | [222–465](pipeline.py#L222) | 模型、网格/网格配置、设备选择 | 有效 grid、初始 H、设备角色、检查点计划 |
| 方程与求解器 | [467–575](pipeline.py#L467) | n、容差、掩码、计数器 | RHS 闭包与统一 `_solve` |
| 正向联合流 | [577–706](pipeline.py#L577) | 初始 H、各格点密度算符定义 | 各卡终点 H/O、CPU H 检查点、终止状态 |
| 物理时间演化 | [708–744](pipeline.py#L708) | 流终点 H/O、`t_val` | 每卡 O 的实部/虚部、site IDs |
| 反向计划与资源限额 | [746–1093](pipeline.py#L746) | 检查点和实际流终点 | 段计划、队列、流、缓冲预算、预取辅助函数 |
| 反向流水线及调度函数 | [1094–1758](pipeline.py#L1094) | 段计划和每卡 O 状态 | 生产、复制、消费、完成与迁移逻辑 |
| 主线程协调与清理 | [1760–1859](pipeline.py#L1760) | 已构造的工作线程和消息协议 | 所有反向 O 推进完毕，线程退出、资源安全排空 |
| 观测量与输出 | [1862–2163](pipeline.py#L1862) | 原基中的 O、最终 H、计时记录 | CPU 数组、标量和元数据字典 |

注意“定义嵌套函数”不等于执行该阶段工作。比如 `_producer` 在 1098 行被定义，线程对象在后面创建，直到主线程调用 `worker.start()` 才开始跑。读长函数时，要同时追定义位置和调用位置。

### 1.4 一次调用的顺序图

```mermaid
flowchart TD
    API[公开包装器] --> INIT[检查参数与初始化 H]
    INIT --> FWD[各卡正向 H 加 O 联合流]
    FWD --> TIME[各卡物理时间演化]
    FWD --> CKPT[检查点写入器生成 CPU 记录]
    TIME --> PLAN[反向段计划与线程配置]
    CKPT --> PLAN
    PLAN --> RUN[启动预取和反向工作线程]
    RUN --> MAIN[主线程收消息并结算段]
    MAIN --> CLEAN[停止 唤醒 等待线程 清空队列]
    CLEAN --> OUT[本卡观测量归约与输出]
    OUT --> RET[返回结果字典]
```

该图描述主流程依赖，不表示各阶段内部的所有工作串行。正向检查点编码/写入可与后续正向工作交叠；反向的 H2D、D2D 和各卡计算由更细的事件依赖组织。

<a id="state"></a>

## 2. 数据结构、设备角色与状态生命周期

### 2.1 三种“时间”不要混用

| 名称 | 来源 | 用途 |
|---|---|---|
| `grid` / `dl_list` 中的 l | 用户输入或自动生成的 CPU float64 数组 | 正向流外层区间和默认反向锚点位置 |
| `_solve` 内的局部 `[0, delta]` | 每次局部积分新建 | 求解器的时间坐标；方程方向在 RHS 中处理 |
| `t_val` | 用户参数 | 正向流完成后的物理时间演化 |

反向使用递增局部参数 `s=l_right-l`，所以 `delta` 仍为正，导数统一取负。求解器传进正向 RHS 的形参虽然叫 `t`，这里指的是局部流参数，不能当成 `t_val`。

`dopri5` 的内部求值节点不等于外层 grid。一个外层区间可能进行多次试步及 RHS 求值。检查点只按外层步号采样，反向重放恢复的是所需端点，不是录制和复现求解器内部每一次运算。

### 2.2 四种状态元组

用 n 表示总格点数，b 表示当前 GPU 上的算符行数。H/O 系数按当前初始化路径使用实数 float32。

| 计算位置 | 状态顺序 | 张量形状 |
|---|---|---|
| 只重算 H | `(H2,H4)` | `(n,n)`、`(n,n,n,n)` |
| 正向联合积分 | `(H2,H4,O2,O4)` | H 同上；O 为 `(b,n,n)`、`(b,n,n,n,n)` |
| 物理时间函数返回 | `(O2_real,O4_real,O2_imag,O4_imag)` | 两组实 O，分别具有 O2/O4 形状 |
| 反向一次联合积分 | `(H2,H4,O2_real,O4_real,O2_imag,O4_imag)` | 当前右端 H 加当前本卡 O 的实虚部 |

元组位置具有实际含义：`state[:2]` 是 H；正向 `state[2:]` 是 O；反向 `result[2:]` 是四个实虚 O 分量。因此读 `operator_states[rank][1]` 时，它是 O4 实部，已经不是正向 `forward_states[rank][1]` 的 H4。

### 2.3 设备角色不是三组互不相交的 GPU

| 变量 | 表示什么 |
|---|---|
| `ids` | 所有用户选中并校验过的逻辑 CUDA 编号 |
| `forward_ids` | 实际承担 O 工作的前 `min(len(ids),n)` 张卡 |
| `device_h` | `ids[0]`，负责反向 H 重算，也可拥有本地 O |
| `forward_owner_device` | 正向采样负责人，唯一保存 H 检查点；不一定是 `device_h` |
| `reverse_devices` | 初始沿用正向工作设备；算符行数可在反向迁移中改变 |
| `rank` | 某张卡在设备列表中的位置，不是 CUDA 编号，也不是矩阵秩 |

例如 `gpu_ids='1,0'`，两卡均有 O 时，重算卡是 `cuda:1`；若批次一样大，采样负责人按较小逻辑 CUDA index 选择 `cuda:0`。`CUDA_VISIBLE_DEVICES` 可以重排逻辑编号，所以这里不直接等同于主机物理编号。

### 2.4 重要容器在什么时候有意义

| 变量 | 内容与归属 | 主要存活阶段 |
|---|---|---|
| `initial_h2/initial_h4` | 重算卡上的初始 H | 初始化到正向各卡建好状态 |
| `forward_states[rank]` | 各卡 H 与实 O | 正向及物理时间阶段 |
| `checkpoints` | `Checkpoint` 对象列表，最终载荷位于 CPU | 正向写入完成到反向结束 |
| `H2,H4` | 采样负责人上的正向终点 H 引用 | 物理时间、反向最终锚点和最终输出 |
| `operator_states[rank]` | 本卡四个实虚 O 分量 | 物理时间后至最终归约 |
| `operator_site_ids[rank]` | 本卡每行对应的物理格点编号 | 与 operator_states 一起迁移 |
| `segment_h` | 一段稠密 H2/H4 历史张量 | 生产、复制及所有消费者使用期间 |
| `pending_backward_h[rank]` | 可选检查需要的跨段 H 端点等信息 | 仅检查开启且等待下一段参考时 |
| `pending_segments[pos]` | 主线程收集的生产、复制和消费消息 | 某段通知尚未收齐期间 |

Python 的 `del` 是删除一个引用，不保证底层张量立刻归还给操作系统或显卡驱动。同一数据可能仍被局部变量、队列、视图或 CUDA 工作持有；PyTorch 也可能把空闲存储保留在内存池中。后续章节会区分“放弃引用”“设备完成”和“可安全复用”。

<a id="initialization"></a>

## 3. 参数处理、设备初始化与检查点规划：222–465 行

### 3.1 先验证可执行条件，再分配大张量

[224 行开始](pipeline.py#L224) 检查 Torch/torchdiffeq 可用、进度回调可调用以及 CUDA 可用，然后用压缩参数创建 `CompressionOptions`。后者负责检查编码配置，细节见 [压缩配置类](checkpoint_compression.py#L32)。这条完整流水线没有 CPU/MPS 替代路径。

`gpu_ids` 可以是逗号分隔字符串、一个整数或可迭代对象，统一转为整数元组 `ids`；列表必须非空、无重复、编号在可用 CUDA 范围内。先验证所有选中设备，后面才剔除没有 O 可分配的多余工作卡。

随后检查 n、qmax、网格、停止阈值、求解器、容差与缓冲设置。不同参数有不同的类型处理：部分参数先转 `int` 再检查，部分会明确检查原值是否整数，不能将实现概括成“所有非整数输入都以同样方式拒绝”。

### 3.2 grid 怎样产生，qmax 截断什么

未提供 `dl_list` 时，源码生成：

```python
positive_grid = np.logspace(np.log10(float(flow_lmin)),
                           np.log10(float(flow_lmax)),
                           requested_grid_size - 1)
grid = np.concatenate((np.array([0.0], dtype=np.float64), positive_grid))
```

代码位置：[自动网格](pipeline.py#L252)。默认 `flow_grid_size=10000`，包含开头的零；其余点在 `1e-3` 到 `1000` 的正区间按对数间隔生成。对数间隔表示相邻正数的比值近似固定，而非差值固定。

显式提供 `dl_list` 时，用 `np.asarray(..., dtype=np.float64)` 转为一维数组并检查有限性和严格递增。实现保留该网格，没有自动补零或平移；调用者需要让初始 H 对应第一个网格位置。

`qmax` 限制的是保留的网格点数，不是 ODE 内部步数，也不是最大流时间。截断后又执行 `qmax=len(grid)`，让后续初始化使用实际长度。一个点的 grid 没有相邻区间，因此可能产生零次正向积分和零个反向工作段。

内部变量 `requested_grid_size`、`flow_grid_size_used`、`flow_lmax_requested`、`flow_lmax_used` 区分请求与实际使用；其中 `requested_grid_size` 对外返回的键是 `flow_grid_size_requested`。对于显式网格，源码的 `flow_lmax_requested` 已取截断后的最后一个点；最可靠的实际轨迹仍是返回的 `dl_list`。见 [截断与字段设置](pipeline.py#L269) 和 [返回字段](pipeline.py#L1990)。

### 3.3 容差、计数器、掩码与初始 H

`rtol/atol` 若未传入，分别读 `PYFLOW_ODE_RTOL`、`PYFLOW_ODE_ATOL`；没有环境覆盖时均为 `1e-6`。支持 `dopri5` 与 `rk4`。误差模式只能是 `hamiltonian` 或 `joint`，检查开关必须是布尔值。配置检查见 [297 行](pipeline.py#L297)。

选定 `device_h` 后先同步该设备，再记录主计时起点 `started`，随后检测拓扑、建立计数器并预建掩码。因此 `elapsed_s` 包含后续初始化/执行/输出，但不包含前面的参数检查与该次起始同步，也不能当成外部调用的完整墙钟时间。

`nfe` 统计 RHS 求值次数，`solves` 统计 `_solve` 调用次数，两者都有 `forward_joint/recompute_h/backward_joint` 三类。一次 solve 通常调用 RHS 多次，且各 GPU 的联合 solve 分别计数。见 [计时与计数器](pipeline.py#L351)。

掩码分两种：

- `ex` 标记 H4 的密度/交换对角结构，用于 H 对角拆分和非对角监测。
- `no` 把重复产生指标或重复湮灭指标的位置置零，用于四次缩并结果；不是按数值大小筛选，也不是完整的反对称化操作。

见 [设备掩码分配](pipeline.py#L358) 和 [掩码实现](torch_flow.py#L18)。

`_init_flow_imb_memory_gpu_state` 返回字典，主体取得 `grid/H2/H4/metadata`。参数映射直接在 GPU 构造模型；已有对象从 `H2_spinless/H4_spinless` 读取数组，拒绝复数输入，转为 float32 并保持既有无序样本而不重新抽样。float32 转换仍可能舍入原始 float64 数值。两种路径都检查形状和有限性。调用见 [381 行](pipeline.py#L381)，函数见 [operators.py](operators.py#L115)。

### 3.4 `adaptive_checkpoint` 分支逐步解释

你选中的 [440 行](pipeline.py#L440) 是这段逻辑的入口。它在正向开始前选检查点间距，使用的是计划网格和内存估算，没有使用尚未发生的反向耗时。

第一步，保留用户原请求 `ckpt_step_requested`。未指定时，初始候选为 `max(1,min(40,int(sqrt(len(grid)))))`；指定时转成整数并检查为正。见 [293 行](pipeline.py#L293)。

第二步，计算重放安全上限：

```text
dense_checkpoint_bytes = 4 × (n²+n⁴)
plan_intervals[k] = 1                              # 默认不细分
plan_intervals[k] = ceil((grid[k+1]-grid[k])/上限)    # 显式 reverse_max_step
```

无细分时，`replay_safe_step` 不超过 `replay_max_points-1`，为端点留位置。有细分时，逐个候选 K 检查真实采样边界 `0,K,2K,...`：每段 `1 + sum(plan_intervals[段内])` 不能超过点数上限。见 [398 行](pipeline.py#L398)。这只是自动计划；反向实际段构造后还会再次执行硬检查。

第三步，确定 CPU 预算。显式 `checkpoint_memory_budget_bytes` 优先；否则尝试 `psutil.virtual_memory().available × checkpoint_memory_fraction`。读取失败时预算为 `None`，继续使用重放限制。默认比例为 0.25。见 [420 行](pipeline.py#L420)。

第四步，判断是否进入自动调整：

```python
if adaptive_checkpoint and ckpt_step_requested is None:
    ckpt_step = min(int(ckpt_step), int(replay_safe_step))
```

两个条件必须同时满足。因此 `adaptive_checkpoint=False` 但没有传 K 时，仍会使用初始启发式候选，只是不再按该自动分支调整；手动传 K 时也不进入自动调整。

第五步，有预算时先按 dense 大小估算最多可保存的检查点数，至少按两份计：

```text
max_checkpoints = max(2, floor(预算 / 单份dense字节数))
required_checkpoints = ceil((网格点数-1) / K) + 1
```

若需要的份数更多，则反推能满足 CPU 数量约束的 `memory_step`。它不超过 `replay_safe_step` 时增大 K；超过时只能采用重放上限，并报告预算无法兼顾。K 因此可能超过最初的 40。

第六步，填入 `checkpoint_plan['selected_step']`，供后续写入与输出使用。结果字段的读法如下：

| 字段 | 含义 |
|---|---|
| `adaptive` | 本次是否实际进入自动规划条件 |
| `requested_step` / `initial_step` / `selected_step` | 用户值 / 初始候选 / 最终 K |
| `replay_safe_step` | 无细分时的间距上限；显式细分时是按各自边界筛出的最大可行候选，见下文限定 |
| `memory_budget_bytes` / `memory_budget_detected` | 采用预算 / 是否来自系统检测 |
| `memory_budget_satisfied` | dense 载荷估计是否满足预算，未知时为 None |
| `reason` | `manual`、`replay_limit`、`memory_and_replay_limits` 或 `replay_limit_over_memory_budget` |

`reason='manual'` 是记录初始化值，关闭自动调整时即使 K 来自启发式也可能保留该字样，不能只靠这个字符串判断用户是否亲自传了 K。应一起看 `requested_step` 和 `adaptive`。

预算估算没有计入整个进程的全部临时量，也允许 `memory_budget_satisfied=False`，所以不是强制的 CPU 内存上限。手动 K 过大导致实际段点数超限时，后面仍会报错，而不会悄悄放宽重放限制。

**显式细分时，最大可行候选不保证所有更小 K 都可行。** 不同 K 对应的采样边界不同，所以这里的可行性不一定随 K 单调变化。按当前代码可推导下面这个边界例，未执行实验：

```text
plan_intervals = [1,1,5,5,1,1]，replay_max_points = 8
K=3：两组分别为 [1,1,5] 与 [5,1,1]，计入左端点后各为 8 点，可行。
K=2：中间一组为 [5,5]，规划时计入端点为 11 点，不可行。
```

此时网格有 7 点，初始候选 K0=2；扫描得到 `replay_safe_step=3`，但 `min(K0,replay_safe_step)` 仍选 2。如果 CPU 预算分支没有进一步改动 K，且正向走到相关区间，实际反向中间段需要 10 个 H 锚点，仍超过上限 8，会在 [798 行的最终检查](pipeline.py#L798)报错。因此自动规划也不能解释为无条件保证后续点数检查通过。这是当前实现的边界，本文没有修改选 K 的算法。

<a id="rhs"></a>

## 4. 方程右端与统一求解器：470–575 行

这一段先定义内部函数，还没有开始沿网格积分。理解它们时，可以把每次计算分成两层：RHS 接收“当前状态”，返回“当前导数”；`_solve` 反复调用 RHS，把一个局部区间的起点推进到终点。

本章继续用 `n` 表示格点数、`b` 表示本卡算符数量。`ex/no` 是在前面准备好的设备掩码，`nfe` 和 `solves` 是主函数作用域中的统计字典，这些内部函数通过闭包访问它们。

### 4.1 `_operator_rhs`：已有 η 时，求整批 O 的导数

入口：[470 行](pipeline.py#L470)。输入输出如下：

| 参数/返回值 | 形状 | 作用 |
|---|---|---|
| `eta2` / `eta4` | `(n,n)` / `(n,n,n,n)` | 本次 RHS 使用的流生成元 |
| `o2` / `o4` | `(b,n,n)` / `(b,n,n,n,n)` | 当前批次的算符系数 |
| `no` | `(n**4,)` | 去掉重复费米指标对应项的掩码 |
| `d2` / `d4` | 与 `o2` / `o4` 相同 | 本批算符在当前状态的导数 |

二次项直接计算矩阵对易子：

```python
d2 = torch.matmul(eta2, o2) - torch.matmul(o2, eta2)
```

eta2 没有批次轴，Torch 将同一份 eta2 用于每一行 O2。四次项接着累加 8 项 `einsum`：前 4 项由 eta4 与 O2 得到，后 4 项由 O4 与 eta2 得到。最后将 `no` 改成 `(1,n,n,n,n)`，应用到整批结果。

例如 `'abcd,sdf->sabcf'` 的 `s` 表示算符行，`d` 是相乘后求和的指标；输出仍保留 `s`。因此这是对每个算符独立求导，不会在不同格点算符之间求和。

该函数不读取 H、不构造 η，也不负责推进时间。它只回答“在这份 η 的作用下，当前 O 的导数是什么”，所以正向、反向实部、反向虚部可以共用它。

### 4.2 `_h_rhs`：从当前 H 同时得到 η 和 H 导数

入口：[486 行](pipeline.py#L486)。输入是 `h2, h4, ex, no`，输出按顺序为：

```text
(eta2, eta4, dh2, dh4)
形状分别为 (n,n)、(n,n,n,n)、(n,n)、(n,n,n,n)
```

执行步骤只有三步：调用 `_build_eta_torch` 从当前 H 的对角/非对角部分建立 η；计算 `dh2=[eta2,h2]`；按保留的二次/四次公式计算 `dh4`。底层代数见 [torch_flow.py](torch_flow.py#L93)。

这里没有 O 参数。这意味着 H 的微分方程不依赖所跟踪的算符，后面的重放阶段可以只推进 H；同时，联合求导时可直接复用返回的 η 为 O 求导。

需要注意：H 方程独立于 O，是数学方程层面的事实。若自适应步长受 O 的误差影响，不同算符批次仍可能让数值求解器选择不同节点，不能据此断言所有 GPU 的浮点 H 轨迹逐项相同。

### 4.3 `_forward_rhs_factory`：为每张卡绑定一份正向 RHS

入口：[495 行](pipeline.py#L495)。工厂函数接收本卡的 `ex/no`，返回 `rhs(t,state)`；返回的函数记住这两个掩码，因此调用时不必再传设备掩码。

正向状态和返回导数一一对应：

```text
state = (h2, h4, o2, o4)
rhs(...) -> (dh2, dh4, do2, do4)
```

每次调用先给 `nfe['forward_joint']` 加一，再调用 `_h_rhs`，随后把得到的 η 交给 `_operator_rhs`。每一次内部试算都根据当时的 H 重建 η；没有把整个外层区间的 η 固定为起点值。

这里的 `t` 是积分器使用的局部流时间，函数体并不显式读取它。它不是用户指定的物理时间 `t_val`，物理时间演化要等第 5 章的后半段才执行。

### 4.4 `_backward_rhs_factory`：实虚共同推进，所有导数取负

入口：[507 行](pipeline.py#L507)。它同样绑定设备掩码，但接收六个状态分量：

```text
state = (h2, h4, o2r, o4r, o2i, o4i)
返回  = (-dh2, -dh4, -do2r, -do4r, -do2i, -do4i)
```

`r/i` 分别表示实部和虚部。一次 `_h_rhs` 产生共享的 H 导数与 η，再两次调用 `_operator_rhs`，分别处理实部和虚部。这里仍然联合推进 H 与 O，并不是用固定 H 只推进 O。

负号来自反向局部坐标：设当前区间右端是 `l_right`，定义 `s=l_right-l`。程序让 `s` 从 0 增长到正的区间长度，因此 `d/ds=-d/dl`。H 与 O 都要取负，不能只给算符导数变号。

每次调用同时更新全局分类统计 `nfe['backward_joint']` 和本闭包的 `rhs.calls`。后者每卡独立，消费者可以用调用前后差值统计本卡这一段的 NFE，不必从多线程共享总数里推算本卡工作量。

### 4.5 `_recompute_rhs`：可取消的 H-only 重放函数

入口：[526 行](pipeline.py#L526)。前面的 `stop = threading.Event()` 创建取消标志；这个 Event 是线程协作对象，不是 CUDA event。

`_recompute_rhs(t,state)` 只接收 `(h2,h4)`。若 `stop` 已置位，立即抛出取消异常；否则增加 `nfe['recompute_h']`，调用重算卡的 `_h_rhs`，取返回值 `[2:]`，也就是 `(dh2,dh4)`。

它与正向 H 使用同一套方程，但没有 O 状态。后续生产者从一个保存的检查点出发，用它补算反向所需的 H 轨迹。取消检查放在 RHS 内部，使长重算不必等完整一段结束才响应故障清理。

### 4.6 `_hamiltonian_norm`：控制自适应步长时只查看 H

入口：[533 行](pipeline.py#L533)。该函数不是 RHS，不返回导数，而是把状态或缩放误差概括为一个标量：

```text
RMS(x) = sqrt(mean(x²))
norm(state) = max(RMS(state[0]), RMS(state[1]))
```

无论传入两分量 H-only 状态，还是四/六分量联合状态，前两项都对应 H2/H4，剩余 O 分量被忽略。求解器用它判断局部误差时，读取的也是按容差缩放后的 H 误差。

在相同 H 锚点、方向、区间和数值执行条件下，这使 H-only 与 H+O 共享相同的步长控制依据，也避免不同批次数量直接改变误差范数。但 O 仍参与导数计算，仍占积分器工作区；它的精度没有因此得到同等保证。

`ode_error_control='joint'` 时不传入这份自定义范数，联合状态交给 torchdiffeq 的默认范数处理。不同卡的 O 状态不同，可能造成不同内部节点与 H 浮点轨迹。

### 4.7 `_solve`：统一推进一个局部区间

入口：[543 行](pipeline.py#L543)。四个参数分别是 RHS 函数、状态元组、正的局部区间长度 `delta`，以及统计分类名 `counter`。正向、H 重放、联合反向都经过这个入口。

**第一步：记录一次 solve，建立局部时间。**

```python
solves[counter] += 1
times = torch.tensor([0.0, delta], dtype=torch.float64,
                     device=state[0].device)
```

方程不显含绝对流时间，所以每段从局部 0 起步不会改变方程。反向也传正的 `delta`，方向已经由反向 RHS 的负号处理。时间坐标是 float64，不表示状态 H/O 也变成 float64。

**第二步：配置求解器。** RK4 使用 `step_size=abs(delta)/substeps`。dopri5 使用 `max_num_steps=10000`，并把局部终点传入 `step_t`；仅在 dopri5 且 H-only 控制时设置 `options['norm']`。RK4 的固定步长不走这一套自适应误差范数逻辑。

**第三步：积分并取独立终点。** `torch_odeint` 在 `torch.no_grad()` 下运行，返回各状态分量在请求时间点上的结果；这里请求的是起点和终点。随后执行：

```python
result = tuple(v[-1].detach().clone() for v in solution)
```

`v[-1]` 只选择终点，但可能仍是共享整块两时间点存储的视图；`clone()` 给终点独立存储，避免长期保留整块返回数组。`detach()` 断开梯度关系，本身不替代复制。返回元组的各分量形状与输入相同。

**第四步：可选检查 O 是否有限。** 只有 `check_operator_finite=True` 且状态含 O，才检查 `result[2:]`。正向检查 O2/O4，反向检查实虚四个分量；H-only 重放状态长度为 2，跳过此检查。

发现 NaN/Inf 时抛出专用 `_FlowOperatorNonFiniteError`。公开包装器在满足条件时才会捕获它并以 joint 模式从头重跑；`_solve` 自己不重试，也不保证发现有限但错误的算符系数。

**NFE 与 solve 不同。** `solves` 每进入 `_solve` 加一次；`nfe` 每执行相应 RHS 加一次。一次 dopri5 solve 通常有多次 RHS 调用，内部拒绝步也会增加工作。`n=4`、两卡、正向实际走两个外层区间时，正向 solve 调用共 4 次，NFE 则由求解过程决定，不是固定为 4。

### 4.8 `_offdiag`：把 owner 的 H 转成停止判据

入口：[570 行](pipeline.py#L570)。H2 的指标是去除主对角线后的最大绝对值；H4 的指标用 `1-ex` 排除定义好的对角结构，再取最大绝对值。

返回 `(off2,off4)` 两个 Python 浮点数。转成 `float` 会读取设备标量，不能把这一步当作完全不触及 CPU 同步的 GPU 运算。任一指标非有限时抛出 `RuntimeError`。

它只计算并校验指标，是否停止要由正向循环结合 `cutoff/h4_cutoff` 决定。H4 的“对角结构”由 `ex` 定义，不是仅把四个指标全相等的位置视为对角。

<a id="forward"></a>

## 5. 正向流与物理时间演化：577–744 行

从这里开始执行第一个完整计算阶段。用一个贯穿例子：`n=4`、`gpu_ids='0,1'`，两张 GPU 都已经有设备与掩码定义，初始 H 位于重算卡 GPU 0。

### 5.1 按格点分批，并选出唯一检查点 owner

入口：[584 行](pipeline.py#L584)。`divmod(n,gpu_count)` 给出平均行数和余数；前 `remainder` 张卡各多分一行，`cursor` 依次生成连续的半开区间。

| 例子中的 rank | CUDA 设备 | `forward_ranges` | 初始算符对应格点 |
|---|---|---|---|
| 0 | `cuda:0` | `(0,2)` | 0、1 |
| 1 | `cuda:1` | `(2,4)` | 2、3 |

owner 只负责正向 H 的采样与检查点保存，不是唯一执行正向积分的卡。批次等宽时选较小 CUDA 设备编号；不等宽时先选算符数最少的卡，再以设备编号打破平局，见 [592 行](pipeline.py#L592)。

本例两卡各两行，所以 owner 是 GPU 0。若输入顺序换成 `'1,0'`，两卡仍各两行，但 owner 是列表中 rank 1 的 GPU 0；反向 H 重算卡却由首个所选设备决定。这说明 `owner_rank`、设备编号、重算卡角色不能互换。

### 5.2 建立 `forward_states` 和逐卡 RHS

入口：[608 行](pipeline.py#L608)。每张卡调用 `_make_flow_gpu_batch`，得到本卡完整 H 副本与本卡算符批次，再保存为：

```text
forward_states[rank] = [local_h2, local_h4, local_o2, local_o4]
forward_rhs[rank] = 绑定本卡 ex/no 的正向 RHS
```

本例每卡状态形状依次是 `(4,4)`、`(4,4,4,4)`、`(2,4,4)`、`(2,4,4,4,4)`。GPU 1 的 O2 第 0 行在 `[2,2]` 为 1，第 1 行在 `[3,3]` 为 1；本地行号不是全局格点号。

H 初值相同，但每张卡后续独立求解 H+O，不在每个区间后广播 owner 的 H。H-only 控制有助于各卡采用一致步长依据；joint 模式下 O 批次会参与自适应控制，不能承诺各副本数值逐项相同。实际停止判断和检查点都取 owner 的 H。

### 5.3 打开 Writer，先保存第 0 个检查点

入口：[622 行](pipeline.py#L622)。`CheckpointWriter` 接收压缩配置、采样设备、重算设备、编码位置、异步开关及队列容量，然后在 `with` 作用域内管理快照、编码、D2H 和清理。

进入后立即 `add(0, *forward_states[owner_rank][:2])`，提交初始 H。这里的 0 是网格索引，不是单独保存一份 O。随后删除 `initial_h2/initial_h4/init_state` 这些初始化变量；各卡状态仍持有后续计算所需张量。

`add` 可能只是提交在途任务，不能把它等同于该检查点已完成编码并进入 CPU 集合；队列满时也可能等待。正向完成后的 `finish()` 才排空任务并按 step 返回检查点。Writer 的具体分支见 [add](checkpoint_compression.py#L757)、[finish](checkpoint_compression.py#L839)。

### 5.4 每个外层区间：先判断停止，再并行求解，再汇合

入口：[634 行](pipeline.py#L634)。程序先对初始 owner H 计算 `off2/off4`，将 `final_step` 置 0，然后创建整个正向阶段共用的线程池。

每次 `k` 循环按下列顺序执行：

1. 用当前 `off2/off4` 判断是否已达标；若达标，直接退出，不执行这个区间。
2. 计算 `delta=grid[k+1]-grid[k]`。
3. `_solve_forward` 对每张卡调用一次 `_solve`，输入为该卡完整四分量状态和本卡 RHS。
4. `list(forward_pool.map(...))` 收齐所有卡的函数返回结果。
5. 将每张卡的终点重新写入 `forward_states[rank]`，再取得 owner 的新 H。
6. 将 `final_step` 更新为 `k+1`，按间距提交检查点，重新计算 owner 非对角指标，必要时调用进度回调。

正向存在明确的**逐外层区间主机任务汇合**：不会在某张卡的本区间函数还未返回时，就开始下一外层区间的全部任务。因此不能把后面反向流水线的“无每段全卡屏障”描述照搬到这里。

这个汇合也不等于这里显式执行了每卡 `torch.cuda.synchronize()`；CUDA 操作可有异步提交语义，积分器自身也会因自适应控制等发生同步。源码能直接确认的是主线程先收齐任务返回值，再更新状态和进入下一轮。

本例执行 `grid[0]→grid[1]` 后，两张卡各得到本批 O 和本卡 H 的新状态；到 `grid[1]→grid[2]` 时，各自使用这些终点继续积分，O 不会重新初始化。

### 5.5 早停、尾检查点与正向阶段结果

默认 `h4_cutoff=None` 时，停止条件只要求 `off2<=cutoff`；设置 H4 阈值后才要求二者同时满足。若初始 H 已达标，循环可以一步也不走，保留 `final_step=0` 和初始检查点。

每完成 `ckpt_step` 个区间保存一次 H。如果实际最后一步不是固定间距的整数倍，循环结束后额外保存尾检查点，见 [671 行](pipeline.py#L671)。例如本例 `ckpt_step=2`，走到索引 3 后停止，保存的 step 为 `[0,2,3]`。

随后 `checkpoints=checkpoint_writer.finish()` 等待在途工作收尾，再同步 owner GPU，记录正向耗时。`h2_converged` 按 H2 阈值计算；未配置 H4 阈值时，`h4_converged` 为 `None`，不应读成“检查通过”。

`flow_termination_reason` 区分达到配置的停止阈值与网格上限不足等情况。即使最终 `converged=False`，程序仍会继续物理时间演化和反向阶段；这里没有因为未收敛而自动抛错。

退出 Writer 作用域后，主函数读取 D2H 字节数、事件和 pinned 暂存峰值，供最终统计使用，见 [696 行](pipeline.py#L696)。

### 5.6 保留最终 H；需要时先保存正向 O

入口：[701 行](pipeline.py#L701)。`H2,H4=forward_states[owner_rank][:2]` 保留最终 owner H 的引用，没有再次 clone。后续可用它作为最终输出，以及反向第一段的最右锚点。

若 `return_operators=True`，在改变算符之前把各卡正向 O2/O4 传回 CPU 并按 rank 拼接为 `forward_ops`。本例 rank 顺序对应格点 `[0,1,2,3]`，结果形状为 `(4,4,4)` 与 `(4,4,4,4,4)`。

这些数组保存的是**正向流终点的算符**，不是完整正向时间轨迹。开关关闭时，`forward_ops=None`，省去这次完整输出准备。保存发生在物理时间演化之前，是因为下一步会原地覆盖实部 O。

### 5.7 本卡整批执行物理时间演化，转为四分量 O 状态

入口：[715 行](pipeline.py#L715)。每个任务取本卡 `local_h2/local_h4/local_o2/local_o4`，进入该 CUDA 设备上下文，调用 `_time_evolve_memory_batch_real(..., float(t_val))`。

返回顺序固定为：

```text
[O2_real, O4_real, O2_imag, O4_imag]
```

这一步终于使用物理时间 `t_val`，与之前沿流参数 `l` 的 ODE 不同。它沿用既有截断时间演化公式，整批共享 H 相关系数，输入 O2/O4 被复用为实部输出；H 不在此函数中演化。实现见 [operators.py](operators.py#L19)。

每个任务显式同步本卡当前 stream 后返回；主线程用第二个线程池收集所有结果，因此 `time_evo_s` 包括本阶段这些 GPU 工作的完成。`t_val=0` 时实部不变、虚部置零，但后续仍使用统一的四分量结构。

本例仍是每卡两个算符，O2 实/虚各为 `(2,4,4)`，O4 实/虚各为 `(2,4,4,4,4)`。这里没有把全体算符汇总到 owner，也没有把 H 放进四分量 `forward_operator_states`。

### 5.8 转交反向状态，创建 site IDs，并结束正向变量生命周期

入口：[733 行](pipeline.py#L733)。`reverse_ranges` 复制初始区间列表；`operator_states=forward_operator_states` 是同一个状态容器的别名，不是再次复制算符张量。

随后创建 `operator_site_ids`：本例 GPU 0 为 `[0,1]`，GPU 1 为 `[2,3]`。每个 ID 与同位置的算符行对应。后续迁移可能让一张卡持有不连续格点，最终恢复密度顺序和 CDW 奇偶权重必须依据这些 ID。

`operator_redistribution_bytes=0` 初始化后续迁移统计。最后逐卡同步，再删除 `forward_operator_states`、`forward_states`、`forward_rhs` 变量，转入反向调度初始化。

删除变量不等于强制立即释放其所有张量：`operator_states` 继续持有演化后的 O，`H2/H4` 继续持有最终 H，循环中其他仍存活的引用也可能延长张量生命周期。此处应读成“去除不再需要的容器引用”，不能仅凭 `del` 断言全部旧存储已经归还。`solved` 等具体引用及构造暂态见 [11.10–11.12](#detail-ownership)。

到 744 行时，下一阶段的主要输入是：CPU 检查点列表、仍在 owner GPU 上的最终 H、分布在各卡的四分量 O、每行对应的 site IDs，以及实际停止位置 `final_step`。反向阶段将据此建立需要重放哪些 H、按什么顺序消费的计划。

<a id="reverse-plan"></a>

## 6. 反向段计划、缓冲与预取：746–1093 行

进入这一阶段时，正向流和物理时间演化已经结束：编码检查点在 CPU，各卡持有自己那批 O 的实部与虚部，最终 H 仍在正向采样卡上。
接下来的代码先建立“反向要走哪些区间”的主机计划，再准备让线程安全交换 GPU 工作的资源。
压缩格式本身参见 [检查点压缩实现](优化实现详解.md#compression)；本章只把编码检查点视为带元数据和若干 tensor 的载荷。

### 6.1 `replay_grid` 与 `checkpoint_mesh`：两套下标不能混用

[770 行开始](pipeline.py#L770)把实际走完的外层网格变成反向重放网格：

```python
replay_counts = plan_intervals[:final_step]
replay_grid = [float(grid[0])]
checkpoint_mesh = [0]
for k, count in enumerate(replay_counts):
    local_times = (grid[k:k + 2] if count == 1 else
                   np.linspace(grid[k], grid[k + 1], count + 1))
    replay_grid.extend(float(value) for value in local_times[1:])
    checkpoint_mesh.append(len(replay_grid) - 1)
```

逐句理解这一段：

1. `final_step` 是正向实际终点；提前收敛时，不把未走过的网格排入反向工作。
2. `plan_intervals[k]` 是第 k 个外层区间要拆成的重放微区间数；未显式设置 `reverse_max_step` 时为 1。
3. `local_times[1:]` 去掉当前小段左端，避免把相邻区间的公共端点重复加入。
4. 每加入一个外层区间，就把其右端在重放网格中的位置记入 `checkpoint_mesh`。

| 对象 | 下标代表什么 | 值代表什么 |
|---|---|---|
| `grid[k]` | 外层网格节点 k | 流参数 l 的数值 |
| `checkpoints[j]` | 已保存检查点列表中的第 j 项 | `step`、编码类型、tensor 等 |
| `checkpoints[j].step` | 原外层网格的节点编号 | 不是重放微网格编号 |
| `checkpoint_mesh[k]` | 原外层节点 k | 该节点对应的 `replay_grid` 下标 |
| `replay_grid[m]` | 重放网格节点 m | 反向求解实际使用的 l 数值 |

例如原网格为 `[0, 1, 3]`，两个区间的拆分数为 `[1, 2]`，则 `replay_grid=[0, 1, 2, 3]`、`checkpoint_mesh=[0, 1, 3]`。
原网格第 2 个节点对应重放网格第 3 个节点；代码必须先通过 `checkpoint_mesh` 转换，才能生成正确的段边界。
这些都是小规模 CPU 数字列表，此处没有把整条 H 轨迹存到 CPU 或 GPU。

### 6.2 `segment_plans`：一段 H 锚点与一段反向区间并不共用端点范围

[反向计划循环](pipeline.py#L782)按检查点对倒序创建工作，`pos=0` 是最先执行的反向段，不是靠近 l=0 的段。
对于一对左、右检查点，计划使用下面几个字段：

| 字段 | 含义 | 后面在哪里使用 |
|---|---|---|
| `checkpoint_idx` | 左检查点在 `checkpoints` 中的编号 | 预取并解码该检查点 |
| `start` | 左检查点在重放网格中的下标 | 从这里正向重算内部 H |
| `end` | 右检查点在重放网格中的下标 | 限定重算范围，通常不重算该端点 |
| `first` | 是否为反向执行顺序中的第一段 | 需要额外接上最终 H |
| `reverse_left` | 本段反向工作最终走到的重放节点 | `max(0, start-1)` |
| `reverse_right` | 本段反向工作开始的重放节点 | 首段为 `end`，后续为 `end-1` |
| `points` | 将构造的稠密 H 锚点数量 | `end-start+int(first)`，用于内存和通信估计 |

最关键的三行是 [787–788 行及 points 构造](pipeline.py#L787)：

```python
reverse_left = max(0, start - 1)
reverse_right = end if first else end - 1
points = end - start + int(first)
```

反向区间 `l[k] → l[k-1]` 使用右端 H[k] 起步。因此左检查点 H[start] 也能承担向左跨出本检查点区间的那一步。
前一反向段已经用过公共右检查点，所以后续段从 `end-1` 开始；只有首段需要额外放入整个正向流的最终 H。
`points` 数的是保存的 H 锚点，`reverse_right-reverse_left` 数的是 O 要走的区间，二者不应无条件当成相等。

用无细分的 `l0…l9` 演示，检查点保存在 0、3、6、9：

| `pos` / `checkpoint_idx` | `start,end,first` | 保存进 `segment_h` 的 H | `reverse_left,right` | 本段 O 实际走的区间 |
|---|---|---|---|---|
| 0 / 2 | 6,9,True | H6,H7,H8,H9，共 4 点 | 5,9 | 9→8→7→6→5，共 4 步 |
| 1 / 1 | 3,6,False | H3,H4,H5，共 3 点 | 2,5 | 5→4→3→2，共 3 步 |
| 2 / 0 | 0,3,False | H0,H1,H2，共 3 点 | 0,2 | 2→1→0，共 2 步 |

三段总共覆盖九个反向区间，没有漏掉 6→5、3→2，也没有重复积分 6、3 处已经处理过的区间。
最后一段的 H0 不是任何反向步的右锚点；它可以作为终点检查的左参考。
若某末段只有 H0、没有 O 区间，默认跳过；启用 `check_backward_h` 才保留它完成延迟诊断，见 [零工作段判断](pipeline.py#L789)。

`segments` 只保留这些计划的 `checkpoint_idx`，方便按反向使用顺序访问 CPU 检查点。
`max_segment_points` 则是所有段最大的锚点数；超过 `replay_max_points` 会报错，见 [段大小限制](pipeline.py#L796)。

### 6.3 资源上限：先估算一段有多大，再决定能有多少段在途

[803 行开始](pipeline.py#L803)计算 `per_h=(n**2+n**4)*4`，表示一份 float32 稠密 H2+H4 的数据字节数。
`max_checkpoint_bytes` 是所有实际编码检查点中最大的载荷，不能直接等同于 `per_h`。
每个段名额的预算估计为：

```text
estimated_slot_bytes = 2 × 最大编码检查点字节数
                     + 2 × 最大段锚点数 × per_h
```

这是调度上限的保守估计，包含编码暂存与源/目标轨迹余量，不是每张卡实际分配的精确公式。
代码取工作 GPU 中最小空闲显存乘 `adaptive_memory_fraction`，再用该预算限制 `max_segment_slots`，见 [显存查询与段上限](pipeline.py#L811)。
显存查询失败时退回配置上限，`memory_budget=0` 表示没有获得预算，不表示可用显存为零。

编码检查点槽另行计算：默认请求 `checkpoint_prefetch_slots=4`、至少保留 2 个，并参考预算的 5% 作容量限制。
若开启预取且有效预算连两个最大编码载荷都放不下，提前报错，见 [检查点槽限制](pipeline.py#L828)。
稠密段默认从 2 个名额开始，最大配置为 8；最终初值、最大值和估计字节数保存到 `slot_state`。

“检查点槽”可以提前装入紧凑编码，“段名额”允许生产稠密 H 轨迹，两者解决不同的内存问题。
即使输入已经预取好，生产者仍要先取得稠密段名额才能开始重建。

### 6.4 队列与条件变量：谁发送什么，谁负责归还容量

[848 行开始](pipeline.py#L848)建立的 queue 和 condition 都是 CPU 对象，不是 GPU stream。
队列负责传递 Python 元组及 tensor 引用；真正让 GPU 等数据的是后面记录和等待的 CUDA event。

| CPU 对象 | 写入/更新方 | 读取/等待方 | 保存或协调的内容 |
|---|---|---|---|
| `work_queue` | 生产者、传输者、完成者 | 主协调线程 | 段元数据、传输提交、完成或错误消息 |
| `transfer_queue` | H 生产者 | D2D 传输线程 | H 卡上的稠密段、H 就绪事件及计划 |
| `device_queues[rank]` | D2D 传输线程 | 对应远端 O 提交线程 | 本卡轨迹副本与本卡复制就绪事件 |
| `completion_queues[rank]` | 本卡 O 提交方 | 本卡完成观察线程 | 返回记录、结束事件和仍需保留的段引用 |
| `inflight_condition` | 生产者与协调线程 | 生产者 | `inflight_count` 与段名额 |
| `scheduling_condition` | 生产者与协调线程 | 生产者 | 已准入段 `started` 和迁移暂停边界 `pause_after` |
| `h_compute_condition` | H 卡本地 O 提交方 | H 生产者 | 上一段本地 O 是否已提交 |
| `prefetch_condition` | 预取者与 H 生产者 | 双方 | 已提交预取槽、读取游标、错误与槽复用进度 |

`work_queue` 不设容量，避免完成或错误通知被满队列阻塞，而这些通知恰恰可能是释放资源的必要条件。
其余这里建立的 queue 同样未指定 `maxsize`；大张量总量主要由共享段名额和预取槽限制，不由队列长度直接限制。
`resident_segments`、`completed_by_rank` 等只是主机统计/调度状态；GPU 数据仍由队列和局部变量持有引用。

[_acquire_segment_slot](pipeline.py#L863)在 `inflight_count >= active` 时等待，成功后先把计数加一。
因此名额计数也包含已准入、尚在等待后续调度条件的段，不只包含已经分配完张量的段。
[_release_segment_slot](pipeline.py#L876)由完成协调路径调用；同一段必须等最后一个消费者完成，才能归还共享名额。
这不是“每段大家等齐才允许任何 GPU 继续”；已准入范围内，快卡可以先推进，但名额耗尽后生产者仍会等待慢卡。

[_set_active_slots](pipeline.py#L883)只改变未来准入上限，不撤销现存段。
[_maybe_adjust_slots](pipeline.py#L903)要求启用预取和自适应调度、存在远端卡，并在已有记录数满足窗口条件时评估。
它观察 H 卡完整周期、远端计算/空等、生产者名额等待：双重压力时尝试增槽，长期空闲时减槽，持续 H 生产瓶颈不会靠盲目增槽修复。
初始 telemetry 只保留至多 4096 条每类详细记录，而完成计数继续累积，见 [统计记录入口](pipeline.py#L763)。记录满后对段槽策略和部分诊断覆盖范围的影响，见 [11.14](#detail-telemetry-cap)。

### 6.5 stream 与 `_copy_device_tensor`：把数据依赖写清楚

[951 行开始](pipeline.py#L951)建立的设备执行资源如下：

| stream | 所在 GPU | 通常由谁提交 | 工作 |
|---|---|---|---|
| `stream_h` | H 重算卡 R | `_producer` | 解码、重算 H、R 本地 ODE |
| `copy_h` | R | 预取线程 | 编码检查点 H2D |
| `send_h` | R | 传输线程或复制辅助函数 | R 作为源端的 D2D |
| `copy_streams[rank]` | 各工作卡 | 传输线程或复制辅助函数 | 目标接收；非 R 卡也可作为 D2D 源流 |
| `operator_streams[rank]` | 各工作卡 | 本卡 O 提交方 | R 使用 `stream_h`，远端使用独立流 |

新 stream 先等待各卡已有当前流，接续前面初始化和物理演化等设备工作，见 [初始 wait_stream](pipeline.py#L962)。
特别注意，`operator_streams[h_rank] is stream_h`：R 上 H 与本地 O 不是两条可以自由重叠的计算流。

[_copy_device_tensor](pipeline.py#L971)服务最终 H 锚点、后续迁移和结果收集；整段 H 广播在另一函数中单独实现。
它的依赖链是：

```text
源当前流记录 produced
→ 源复制流等待 produced
→ non_blocking D2D
→ 目标复制流记录 copied
→ 指定目标计算流等待 copied
```

同设备直接返回原 tensor；跨设备则为源和目标选择明确复制流，见 [跨卡复制主体](pipeline.py#L976)。
`value.record_stream(source_copy)` 告诉分配器源存储仍在异步复制中使用；`result.record_stream(target_stream)` 保护目标随后消费的存储。
这两个调用负责生命周期，事件等待负责先后依赖，二者不能互相替代。
`non_blocking=True` 返回一个 GPU tensor 对象时，不代表设备数据已复制完成；目标 stream 的等待负责保证正确读取。

### 6.6 `_stage`：循环槽如何安全装入新检查点

[stages 初始化](pipeline.py#L993)只在开启预取且存在反向段时创建固定数量的槽。
每槽含 `host`、`gpu`、`ready`、`consumed`、`index`；长期 CPU 检查点仍保留在独立的 `checkpoints` 列表中。

[_stage(pos)](pipeline.py#L1002)用 `pos % checkpoint_slot_count` 找循环槽，首先等待旧 `ready` 与 `consumed` 事件。
前者保护旧 H2D，后者保护计算流对旧编码数据的消费；等完才释放旧 `host/gpu` 并分配本次暂存。
接着它读取 `checkpoints[segments[pos]]`，分配同形状同 dtype 的 pinned CPU tensor，拷入普通 CPU 编码载荷。
在 `copy_h` 上调用 `t.to(device_h, non_blocking=True)`，记录本次 `ready`，把 CPU 与 GPU 两份编码载荷一起留在槽中。
核心代码见 [锁页分配与复制](pipeline.py#L1022)。

`with_tensors(...)` 保留 step、格式、形状等检查点元数据，只更换 tensor；此时还没有执行解码。
`checkpoint_stage_times[pos]` 保存主机准备耗时及复制计时事件，`staging_peak` 记录当前有限槽位的 host/GPU 字节峰值。
这里确实有 CPU 等待，但它通常发生在预取线程复用槽时，不是在每次 O 求解结束时强制全局同步。

### 6.7 `_prefetch_worker` 与 `_take_prefetched`：ready 字典不代表 GPU 已 ready

[_prefetch_worker](pipeline.py#L1057)按 `pos=0,1,...` 提前装入反向顺序的检查点。
在每次 `_stage` 前，它同时检查两个主机条件：

```python
pos > prefetch_progress['cursor'] + prefetch_state['ahead']
or pos - checkpoint_slot_count > prefetch_progress['completed']
```

第一个条件限制领先读取游标太远；初始 `cursor=0`、`ahead=1`，可准备第 0、1 个段输入。
第二个条件避免循环覆盖一个尚未被生产者交接完的旧槽；旧槽真实 GPU 安全性还要靠 `_stage` 等事件确认。
任一条件不满足就等待 condition；`stop` 置位则退出，异常保存到 `prefetch_progress['error']` 并唤醒等待者。

预取者把 `_stage` 返回槽写入 `prefetch_progress['ready'][pos]` 后通知生产者。
这个字典的“ready”表示槽和 H2D 提交信息已准备好，GPU 是否完成仍由槽内 `ready` event 表示。
[_take_prefetched(pos)](pipeline.py#L1082)只等待该字典项出现并取走它，同时检查异常和取消；它不替生产者等待设备数据。
真正的数据依赖在下一章的 `stream_h.wait_event(slot['ready'])` 建立。

还有一个易误读字段：`prefetch_progress['completed']` 在生产者提交 H 工作后就更新。
它不代表 H GPU 已完成；`slot['consumed']=done` 才给出了保护旧槽复用所需的设备完成标记，见 [生产者更新预取进度](pipeline.py#L1179)。
`ahead` 后续由完成协调路径根据观测延迟调整；此处只是执行给定窗口，不负责估计策略。

<a id="workers"></a>

## 7. 反向执行线程：1094–1476 行

这一段定义生产、传输、O 求解和完成观察函数，并创建部分线程对象。
Python 执行到 `def` 只注册函数体；预取线程在 [1290 行](pipeline.py#L1290)启动，`worker=Thread(...)` 只创建生产者对象，统一启动在后面的协调阶段。
理解代码顺序时，应把“函数定义的位置”“主机调用时刻”“GPU 执行完成时刻”分开。

### 7.1 先看一段数据的消息路径

下图描述主机消息交接和设备事件依赖；标有“提交”的消息到达，不等于对应 GPU 工作完成。

```mermaid
sequenceDiagram
    participant P as H生产者线程
    participant T as D2D提交线程
    participant O as 远端O提交线程
    participant C as 各卡完成观察线程
    participant M as 主协调线程
    P->>P: 取得段credit，提交解码与H重算，记录H done
    P->>M: segment：主机计划及计时事件
    P->>T: 轨迹引用、H done、replay_times、plan
    P->>P: 同一R流提交本卡O，记录compute_end
    P->>C: R结果记录与轨迹引用（已提交）
    T->>T: 复制流等待H done，提交D2D并记录ready_dev
    T->>O: 本卡轨迹副本、ready_dev与计划
    T->>M: transfers_submitted：复制事件与提交统计
    O->>O: 计算流等待ready_dev，提交O，记录compute_end
    O->>C: 结果记录与轨迹引用（已提交）
    C->>C: CPU等待本卡compute_end实际完成
    C->>M: consumer_done：完成后的计时与结果
    M->>M: 收齐同段各卡完成后，释放共享credit
```

R 的“本段 H → 本段 O → 下一段 H”在同一 stream 顺序执行；D2D 与远端 GPU 工作提供跨流、跨卡重叠机会。
共享 credit 允许若干段在途，不要求每段全卡汇合后才提交后续工作，也不允许无限向前生产。

### 7.2 `_producer` 的入口：先取得资格，再提交 H

[_producer](pipeline.py#L1098)的每轮 `pos` 对应 `segment_plans[pos]`，`checkpoint_idx` 对应它要解码的左检查点。
在真正构建轨迹前，它依次处理三类主机等待：

1. `h_compute_progress['submitted'] >= pos-1`：保证上一段 R 本地 O 已提交，下一段 H 才能接在其后。
2. `_acquire_segment_slot()`：取得共享在途段名额，避免继续分配稠密轨迹。
3. `pause_after`：若调度器安排迁移会合，不允许准入边界之后的新段。

第一项检查的是提交，不等待 O 的结束事件；当前路径中 R 本地 O 直接由同一生产者调用提交，见 [入口等待](pipeline.py#L1102)。
`scheduling_progress['started']=pos` 表示这段已经准入，不是 GPU 已开始执行它。

这里局部变量 `start/end` 来自 `checkpoints[...].step`，用于报告外层网格步数；`plan['start']/['end']` 是重放网格下标，用于计算。
同名含义不同，尤其在 `reverse_max_step` 细分时不能混用，见 [取计划与反向时间切片](pipeline.py#L1124)。
`replay_times` 包含从 `reverse_left` 到 `reverse_right` 的全部时间值，包括最终左端；H 锚点列表则从 `plan['start']` 起。

启用预取时，先取槽、查询事件用于统计、让 `stream_h` 等 H2D，再解码。
`.query()` 仅记录“此刻已完成了吗”；不论返回 True/False，正确依赖都由 `wait_event` 建立，见 [预取消费](pipeline.py#L1134)。
未启用预取时，在生产者路径直接搬编码载荷并解码；两种路径都在 H 计算流继续构建稠密状态。

### 7.3 段内 H 正向补算，段顺序反向消费

[1158 行开始](pipeline.py#L1158)保存解码的左检查点，然后只补齐内部 H：

```python
history2, history4 = [h2.clone()], [h4.clone()]
for mesh in range(plan['start'], plan['end'] - 1):
    h2, h4 = _solve(_recompute_rhs, (h2, h4),
                   replay_grid[mesh + 1] - replay_grid[mesh], 'recompute_h')
    history2.append(h2)
    history4.append(h4)
```

循环最后的 mesh 是 `end-2`，得到 H[end-1]，不会重算已经保存的 H[end]。
如果是 `first`，再接上仍驻留 GPU 的最终 H；owner 不同于 R 时用 `_copy_device_tensor` 搬过来，见 [最终锚点复用](pipeline.py#L1167)。
例如第 6.2 节首段从 H6 补算 H7、H8，再接 H9；后续段从 H3 补算 H4、H5，不重复接 H6。

`torch.stack(history2)` 和 `torch.stack(history4)` 形成 `segment_h`，形状分别为 `(points,n,n)`、`(points,n,n,n,n)`。
记录 `done` 后，这一段 H 的重建与打包命令已经提交；GPU 到达该事件时数据才真正可供其他 stream 读取。
见 [打包和 H 完成事件](pipeline.py#L1175)。

预取槽的 `consumed` 指向这个 `done`，然后生产者更新主机预取游标，允许预取线程继续准备。
用整个 H 重建结束事件保护槽是保守的生命周期边界，不表示编码载荷本身等到最后才被读。
随后生成 `producer_record` 并先发布 `('segment', record)`，避免消费者完成消息先到却没有对应元数据。

| `producer_record` 内容 | 作用 |
|---|---|
| `index`、`start_step/end_step`、`points` | 将消息与段计划及原网格关联 |
| `reverse_start_l/end_l`、`reverse_intervals` | 本段 O 反向工作量 |
| `recompute_intervals`、`recompute_nfe` | 独立 H 重算工作量 |
| `producer_credit_wait_s`、`producer_scheduling_wait_s` | 名额和迁移边界造成的主机等待 |
| `checkpoint_bytes`、预取等待与 ready 状态 | 输入准备成本 |
| 以 `_` 开头的事件字段 | 暂存 CUDA 对象，完成后由协调线程换成数值统计 |

字段构造见 [producer_record](pipeline.py#L1192)。此处主机时间不能替代实际 GPU 完成时间。

### 7.4 先投递 D2D，再由生产者直接提交 R 本地 O

[1222 行](pipeline.py#L1222)依次做三件事：

```python
transfer_queue.put((pos, segment_h, done, replay_times, plan))
local_result = _consume_operator_segment(h_rank, segment_h, done, replay_times, plan, pos)
completion_queues[h_rank].put((pos, local_result, segment_h))
```

第一行把轨迹引用和 H 完成事件交给独立传输线程，使远端复制可以尽早提交。
第二行直接调用同一个 O 消费函数处理 R 本地批次；R 没有另开一个 `_operator_worker` 来接力提交。
第三行把尚需观察结束事件的结果和段引用交给完成线程，然后本地变量才可以删除。
CPU 的 `.put()` 与函数返回不意味着 GPU O 已结束；后续 R 工作靠同一 stream 顺序保证正确。

所有段提交完后发布 `('done', None)`；这里表示生产者不再产生新段，不表示所有消费者完成。
异常发布 `('error', exc)`，`finally` 等待相关 stream，避免在设备仍访问数据时清理，见 [生产者退出](pipeline.py#L1227)。

### 7.5 `_transfer_worker`：一个远端准备好即可交给它

[_transfer_worker](pipeline.py#L1236)读取 `(pos, segment_h, h_ready, replay_times, plan)`。
先让源 `send_h` 等待 H 就绪，再按 `reverse_devices` 固定顺序遍历；R 自己不需要复制，直接跳过。
每个远端在源/目标明确的复制 stream 上调用 `value.to(dev, non_blocking=True)`，随后在目标流记录 `ready_dev`，见 [D2D 提交](pipeline.py#L1252)。
源轨迹调用 `record_stream(send_h)`，避免 Python 引用减少后分配器过早复用仍在复制的存储。

每张卡的复制命令一提交，就立即将下面这个元组交给它的 `device_queue`，不等待所有目的卡都完成复制：

```text
(pos, segment_dev, ready_dev, replay_times, plan)
```

O 消费者负责等待 `ready_dev`，因此“拿到任务”与“数据可计算”是两个不同状态。
全部远端复制都已提交后，发布 `transfers_submitted`；其中 `_d2d_events` 按 rank 存开始/结束事件，R 项为 None，见 [传输提交消息](pipeline.py#L1276)。
`producer_finished_s` 在这个消息中只是本段 D2D 主机提交结束时间，字段名不能理解成各 GPU 已执行完毕。
异常向协调队列发布 `transfer_error`；退出前同步复制流，见 [传输线程收尾](pipeline.py#L1282)。

### 7.6 `_consume_operator_segment`：每个微区间从右端 H 重新锚定

[_consume_operator_segment](pipeline.py#L1300)读取本卡四个 O 分量和本段 H2/H4 轨迹，选择 `operator_streams[rank]`。
它先记录 `wait_begin`，等待输入 ready event，再记录 `compute_begin`；以后可分别统计暴露的数据等待和计算区间。
接着对段 tensor 调用 `record_stream`，保护其被本卡计算流使用的生命周期，见 [读取输入的依赖](pipeline.py#L1313)。

反向循环从 `len(replay_times)-2` 到 0；每次要走 `replay_times[local+1] → replay_times[local]`。
关键锚点下标在 [1358 行](pipeline.py#L1358)：

```python
right_index = plan['reverse_left'] + local + 1 - plan['start']
right2, right4 = segment2[right_index], segment4[right_index]
result = _solve(rhs, (right2, right4, local_o2, local_o4, local_o2i, local_o4i),
                replay_times[local + 1] - replay_times[local], 'backward_joint')
```

`reverse_left+local+1` 是全局重放网格的右节点编号，减去 `start` 后变成段 H 张量的局部行号。
以首段 9→5 为例，`local=3,2,1,0` 对应 `right_index=3,2,1,0`，恰好依次取 H9,H8,H7,H6。
在末段 2→0，`local=1,0` 对应索引 2,1，H0 不会被误用成反向步的右锚点。

传给 `_solve` 的区间长度为正，反向方向由 `rhs` 内导数取负实现；不能再次传负时间长度。
每次联合求解后，只把 `result[2:]` 的 O 分量带入下一步；H 端点只供可选诊断，不沿反向路径连续累积漂移。
下一步总是再次从 `segment` 取对应右锚点，见 [仅保留 O 端点](pipeline.py#L1378)。

### 7.7 `pending_backward_h`：跨段左参考暂时不可见，诊断推迟到下一段

启用 `check_backward_h` 后，[check_endpoint](pipeline.py#L1328)比较联合反向积分得到的 H 端点与重建轨迹参考。
它采用 `atol + rtol*max(|expected|,|right|)` 缩放差值，记录绝对最大误差，并在缩放误差非有限或大于 100 时报告不稳定。
这会执行归约并把结果转成 CPU 标量，是明确的可选检查开销，默认关闭。

`right_index>0` 时，左参考就在本段 `segment[right_index-1]`，可以立即检查。
`right_index==0` 时，本步从本段最左检查点继续向左；目标 H[start-1] 不在本段，代码保存：

```text
pending_backward_h[rank] = (本步实际 H 端点, 右锚点副本, 左 l, 右 l)
```

下一段最高的 H 正是该左参考，于是在其 O 循环之前，用 `tuple(value[-1] for value in segment)` 补做比较并清空 pending。
见 [保存待检查端点](pipeline.py#L1374) 和 [下一段完成延迟检查](pipeline.py#L1349)。
第 6.2 节首段算完 6→5 时把实际 H5 暂存；第二段准备好 H3,H4,H5 后，使用其最后一项作为参考。
因此不必为了立刻诊断额外重算 H5，也解释了为什么某个零 O 工作的最终段在开启检查时仍有意义。

### 7.8 O 提交者与完成观察者：引用与事件一起移交

`_consume_operator_segment` 最后更新本卡 `operator_states`，记录 `compute_end`，R 还更新 `h_compute_progress['submitted']`。
返回元组见 [1391 行](pipeline.py#L1391)：

```text
(rank, None, H绝对误差, H缩放误差, 边界误差, 内部误差, metrics)
```

第二项先是 None，因为尚无完成墙钟时间；`metrics` 包含开始/提交时刻、三个 CUDA 事件、本卡 NFE 和 O 行数。
每卡 RHS 有独立 `calls` 计数，用前后差得到该卡该段 NFE，不用跨线程共享总计数相减。

[_operator_worker](pipeline.py#L1402)只服务远端卡：从本卡 FIFO 取任务、调用消费函数，再把 `(pos,result,segment)` 放入完成队列。
它不在每段尾部等待结束事件，因此可以继续提交下一段；同一卡 stream 和 FIFO 保证 O 状态的顺序依赖。
R 已由生产者直接提交，本阶段不需要第二个 R O 提交线程。

[_completion_worker](pipeline.py#L1427)独立取回上述元组，保持段引用，执行 `compute_end.synchronize()`。
事件真正完成后，才读取 elapsed time，得到 `compute_s`、`data_wait_s`、段间空隙，填写完成墙钟时间，再删除段引用并发布 `consumer_done`。
见 [完成事件等待与计时](pipeline.py#L1441)。这些 CUDA 区间可能包含主机提交空隙，不应全部当成纯 kernel 耗时。

由此，一段输入的寿命从生产者局部变量，经传输/设备/完成队列，延续到本卡 GPU 工作实际结束。
`record_stream` 处理分配器的异步使用关系，队列引用保证主机对象仍被持有，完成事件决定何时可以读取计时与释放。
主协调线程收齐 `segment`、`transfers_submitted`、所有 rank 的 `consumer_done` 后，才结算该段并释放共享 credit；具体协调循环在后续章节。

最后，[1467 行](pipeline.py#L1467)创建 `ReverseLoadBalancer`，并把各段的 O 区间数、独立 H 重算区间数整理成 `remaining_segment_work`。
此时还没有改变任何 O 归属；后续调度器必须用已完成段的测量判断收益，并在安全边界执行迁移。

<a id="coordination"></a>

## 8. 调度、主线程协调与清理：1477–1859 行

这一部分把前面独立推进的线程连接成一个完整运行过程：汇总已经完成的段，决定是否调整算符分配，并在正常结束或异常时收回资源。
其中最重要的区别是“提交了 GPU 工作”“GPU 已经完成”“主线程已经结算该段”三个时刻不同。
主线程不承担每一段的 ODE 求解，也不要求所有卡完成当前段后才能向各自队列提交下一段。
只有确认存在值得尝试的算符迁移时，才设置一个共同的暂停边界。

本章重点是 `pipeline.py` 如何调用调度器和组织线程；负载模型及整数分配原理可另见[优化文档的多 GPU 调度章节](优化实现详解.md#scheduling)。

### 8.1 先认清调度状态与两阶段入口

[_rebalance_operator_batches](pipeline.py#L1477)（1477–1597 行）是迁移入口，参数 `apply=False` 与 `apply=True` 分别对应“提出调整意向”和“在安全边界重新决定并实施”。
它首先检查 `adaptive_scheduling` 和反向 GPU 数；没有启用自适应调度或不足两张卡时直接返回 `False`。
输入 `producer_record` 说明当前结算段的位置，`consumer_results` 则包含各卡完成该段时的算符行数与测量结果。

理解下面几个状态，可以避免把“已提交”“已完成”和“已结算”混在一起：

| 状态 | 含义 | 更新位置 |
|---|---|---|
| `scheduling_progress['started']` | 生产者已经通过调度检查、准入的最新段编号 | [生产者准入](pipeline.py#L1111) |
| `scheduling_progress['pause_after']` | 拟定共同边界，生产者不得准入编号大于它的新段 | [设置与解除边界](pipeline.py#L1703) |
| `completed_by_rank[rank]` | 主线程已收到该卡 GPU 完成通知的最高段编号 | [consumer_done 处理](pipeline.py#L1813) |
| `pending_segments[pos]` | 已收到段元数据、尚未完成主线程结算的记录 | [段记录建表](pipeline.py#L1798) |
| `finalized_segments` | 已结算前缀的长度，也是下一待结算段的编号 | [按序结算](pipeline.py#L1820) |

这里的段编号 `pos=0,1,2...` 是反向流水线的处理顺序，不是原始正向检查点步号。
`started` 也不是“这一段 GPU 已经开始执行”的硬件计时标记，它表示 CPU 侧已经允许这段进入生产过程。

在 `apply=False` 时，入口把候选边界设为 `max(pos, started)`，容量上限 `caps` 暂时为 `None`。
随后调用 `load_balancer.decide(...)`，把边界之后剩余工作、各卡完成进度和本次模式传入调度器。
如果调度器没有提出迁移，返回 `False`；如果提出了迁移，此阶段仅返回 `True`，不复制算符、不替换批次。
调用代码见 [提议阶段与 apply 分支](pipeline.py#L1484)（1484–1510 行）。

`reverse_migration_done=True` 在调用 `decide` 后就设置，所以输出中的 `reverse_migration_decided` 表示做过判断，不能据此断言真的发生过迁移。
真正搬迁会在记录中设置 `moved=True`，并记录新行数、源卡与目标卡以及复制字节数。

### 8.2 apply=True：在边界重新计算容量，再决定是否搬迁

共同边界收齐所有消费者完成通知后，主线程再次调用该函数，这次使用 `apply=True`。
代码没有直接照搬先前的 `target_counts`，而是查询当时的设备可用内存、重新调用 `decide`。
因此“已有迁移提议”并不保证“到边界一定迁移”：新的容量和收益判断仍可能否决它。

容量估计只在这个已经排空到边界的阶段执行，不在每段普通结算时查询 CUDA 内存。
设 `D=per_h=4(n²+n⁴)`，一行复算符由实部、虚部两份 H 形状系数组成，系数载荷为 `2D`。
对每张卡，代码计算：

```text
reserve = active_segment_slots × max_segment_points × D
rebuild = n × 2D
budget  = max(0, int(free_memory × adaptive_memory_fraction) - reserve - rebuild)
cap     = min(n, current_count + budget // (32 × 2D))
```

`reserve` 为轨迹缓冲预留空间，`rebuild` 为替换算符批次预留空间；剩余预算再按每新增行的保守成本折算。
这里的 `32` 是源码选择的保护倍数，不是针对所有 ODE 求解器推导出的精确峰值内存公式。
`cap` 从当前行数开始增加，因此这段估计主要限制继续接收多少行，不直接要求因可用空间偏低而删减现有行数。
精确实现见 [迁移容量估计](pipeline.py#L1491)（1491–1505 行）。

调度器重新确认 `migration_requested=True` 后，代码才读取 `target_counts` 并开始替换状态。
首先对全部 `operator_streams` 调用 `synchronize()`，确保源算符不再被先前的求解任务使用。
这次主机等待属于迁移边界，不能把它描述为每段都有的全卡同步。

### 8.3 算符怎样按行迁移，site ID 为什么必须跟着走

迁移的单位是算符第一维的一整行，即某个原始格点所对应的算符系数集合。
每行包含 `O2` 实部、`O4` 实部、`O2` 虚部、`O4` 虚部四个分量，不能只搬其中一个张量。
`operator_site_ids` 保存每一行对应的原始格点编号；迁移后，本地行号不再一定是连续的原始格点号。

分配过程没有逐行重新求一个物理顺序，而是先尽量保留本地已有行，再把多余行交给缺少行的卡：

1. 对源卡保留前 `min(current_count,target_count)` 行，加入该卡的新分配列表。
2. 把剩余行记录为 `(source_rank, source_local_index)`，形成 `excess` 列表。
3. 按目标卡顺序，从 `excess` 中取行补足缺额。
4. 若分配完仍有多余行，抛出 `operator rebalance left unassigned operator rows`。

例如当前行数 `[3,1]`、目标 `[2,2]` 时，第一卡保留自己的第 0、1 行，第二卡保留自己的第 0 行，再接收第一卡的第 2 行。
如果两卡原来的 site ID 分别是 `[0,1,2]` 和 `[3]`，本例实际重建后的 ID 为 `[0,1]` 和 `[2,3]`。
虽然 assignments 先登记保留的本地行，但重建时按 `source_rank` 从小到大分组，再拼接各组；不能直接把 assignments 的登记顺序当成最终张量行序。这种按来源分组也不保证任意迁移历史下的 site ID 连续或有序。
分配实现见 [assignments 与 excess](pipeline.py#L1519)（1519–1532 行）。

随后按来源卡收集索引，用 `index_select(0, index_tensor)` 提取四个分量和 site ID。
跨设备的部分通过 [_copy_device_tensor](pipeline.py#L971) 提交复制；来自多个来源的部分在目标卡按第一维 `torch.cat` 拼接。
完全没有变化的卡直接复用原状态；目标行数为零时，构造形状正确的空批次，保证后续数据结构仍一致。
相关代码见 [提取与复制](pipeline.py#L1534)（1534–1567 行）、[空批次与拼接](pipeline.py#L1568)（1568–1581 行）。

复制辅助函数会记录源数据产生事件，让复制流等待；再记录复制完成事件，让目标流等待，并用 `record_stream` 保护存储生命周期。
`operator_states[:]` 和 `operator_site_ids[:]` 最后整体替换，随后各算符计算流等待本设备普通当前流，确保后续求解读取新批次之前，复制和拼接的依赖已经建立。
这里的 `wait_event`、`wait_stream` 是安排 GPU 侧先后关系，并非每一行复制都由主线程同步等待结束。
同步与依赖衔接见 [源计算完成等待](pipeline.py#L1514) 和 [替换后的计算流依赖](pipeline.py#L1580)。

统计中的 `operator_redistribution_bytes` 按跨卡的四个系数分量累计；site ID 虽然也复制，却未加入这个计数。
`migration_submit_s` 是迁移协调和提交路径的墙钟耗时，包含前面的同步等待，但不等同于严格测量的全部 GPU 复制完成时间。
涉及重算卡的跨卡行搬运才会更新 `reverse_h_batch_migrated`；任意实际迁移都会令当前调度记录 `moved=True`。
最终通过 `load_balancer.migrated(pos, migration_submit_s)` 告知调度器，见 [迁移记录](pipeline.py#L1586)（1586–1597 行）。

### 8.4 线程怎样创建，为什么重算卡没有第二个算符线程

[线程创建](pipeline.py#L1599)（1599–1613 行）为每张远端卡创建一个 `_operator_worker`，为每张反向卡创建一个 `_completion_worker`，并创建一个 `_transfer_worker`。
H 重算卡的本地算符工作已经由 `_producer` 在同一个计算 stream 上直接提交，因此不再为它创建额外的 `_operator_worker`。
这样可以让同一个生产者连续提交“本段 H → 本卡 O → 下一段 H”，减少本卡计算之间的 CPU 线程交接。

`worker` 即重算生产者在 [1294 行](pipeline.py#L1294)创建；可选预取线程更早在 [1290–1293 行](pipeline.py#L1290)创建并启动。
主协调块先等待第一个检查点预取到位，并同步其 H2D 完成事件，因为启动阶段尚无更早的 H 工作可隐藏第一次传输。
随后按“完成观察线程 → 传输线程 → 远端算符线程 → 生产者”的顺序启动其余线程，见 [启动和预热](pipeline.py#L1762)（1762–1780 行）。

这些线程都设置了 `daemon=True`。**daemon 线程**不会单独阻止解释器退出，但这不代表它能安全地自动清理 CUDA 任务。
本实现仍然显式发出停止信号、唤醒等待、调用 `join()`，并等待相关 stream，才能释放仍被异步计算引用的数据。

### 8.5 _finish_segment：从完成事件得到可报告的测量

[_finish_segment](pipeline.py#L1616)（1616–1758 行）只在一个段的传输元数据和所有消费者完成结果都已收齐后调用。
“消费者完成”由独立完成线程等待 `compute_end.synchronize()` 后通知，因此这里读取 CUDA event 时间已有完成依据。
此前其他卡可以独立提交后续段，普通的 `_finish_segment` 不会给它们追加逐段全局屏障。

函数先取出带下划线的内部 CUDA 对象，计算公开的数字测量，再移除事件引用：

| 测量 | 代码中的时间区间 | 阅读时的含义 |
|---|---|---|
| `h_prepare_gpu_s` | `prepare_begin → h_done` | 包含检查点等待、解码与 H 重算的流上区间 |
| `h_gpu_cycle_s` | `prepare_begin → 本卡 O compute_end` | 重算卡完成一轮准备及本地算符的完整周期 |
| `h_recompute_gpu_s` | `h_recompute_begin → h_done` | H 轨迹重建区间 |
| `checkpoint_decode_gpu_s` | `checkpoint_on_compute → h_recompute_begin` | 检查点解码区间 |
| `checkpoint_exposed_wait_gpu_s` | `prepare_begin → checkpoint_on_compute` | 进入准备后仍暴露出来的检查点等待 |
| `d2d_gpu_s` | 各卡 D2D begin/end event | 各传输流记录的时间区间 |
| `checkpoint_prepare_h2d_s` | host 准备时间 + H2D event 时间 | 后续预取提前量估计所用的输入准备成本 |

计算见 [完成后读取事件](pipeline.py#L1625)（1625–1659 行）。这些是流上时间区间，可能包含等待和提交间隙，不能一律当作纯内核算术耗时。
`recompute_wall_s` 是兼容保留的字段名，此处赋值为 `h_prepare_gpu_s`；不能仅凭名字把它解释为 CPU 墙钟计时。
`previous_r_end_event` 用于计算重算卡相邻段之间的 GPU 间隔，保存当前本卡算符结束事件后，再从各消费者记录中移除私有事件字段。

各消费者最晚完成时间减去最早开始时间，得到 `consumer_elapsed`，累加到 `reverse_ode_s`。
不同段可能重叠，因此这种按段累加值不一定等于整个反向阶段的端到端墙钟时间，也不应与所有 GPU 时间直接相加。

### 8.6 用测量调整预取、更新模型，再选择共同边界

同时启用 `prefetch` 与 `adaptive_scheduling` 时，函数以本段输入准备成本更新 `lead_s_ema`。
**EMA（指数移动平均）**是把旧估计与新测量按固定权重混合；这里权重各为 0.5，首次直接使用新测量。
设平滑后的准备成本为 `lead`，重算卡完整周期为 `h_cycle`，目标提前量为：

```text
desired = min(checkpoint_slot_count - 1,
              max(1, ceil(1.25 × lead / max(h_cycle, 1e-9))))
```

因此提前量按“输入需要多久准备”和“本卡多久消费下一段”共同确定，并受紧凑检查点槽位数限制。
改变后写入 `prefetch_state['ahead']` 并通知预取线程，见 [预取提前量更新](pipeline.py#L1663)（1663–1676 行）。

启用自适应调度时，`load_balancer.observe(...)` 接收各卡算符数、计算时间、NFE、反向区间数，以及 H 重算、解码和 D2D 成本。
**NFE** 是右端导数函数被调用的次数，用来帮助调度器区别“这段工作更多”和“某卡单位工作更慢”。
这里记录的是完成后的证据，不是在段开始前猜测硬件速度；调用见 [observe](pipeline.py#L1682)（1682–1693 行）。

接下来在 `scheduling_condition` 的锁内做短小的提议与边界选择，避免生产者在预测和确定边界之间又准入新段。
只有当前没有待处理暂停、后面仍有工作，且 `_rebalance_operator_batches(..., apply=False)` 请求迁移时，才设置 `pause_after`。
边界取 `max(当前已结算段, 生产者已准入最新段)`，因此不会试图撤回已经开始生产的段。
提议及其原因记录在 `rebalance_rendezvous` 中；**rendezvous** 在这里指多卡到达同一段边界后共同协调。

例如结算段 2 时，生产者已准入段 4，则暂停边界设为 4；段 3、4 继续执行，段 5 的生产被阻止。
生产者在[调度等待](pipeline.py#L1111)检查 `pos > pause_after` 时暂停；远端算符线程没有这一条件，而是继续排空已收到的 FIFO 队列。
**FIFO（先入先出）**保证同一卡按段顺序更新其持续演化的算符状态。完成观察线程、传输线程和主协调线程也继续工作。
预取线程按自身窗口继续准备紧凑输入，调度会合并不等于所有线程立刻暂停。

当按序结算推进到边界段，所有卡都已完成到该边界，且生产者没有准入之后的段，主线程才执行 `apply=True`。
无论重新判断后实际迁移还是取消提议，正常返回后都会清空 `pause_after` 并 `notify_all()`，允许生产者继续。
该流程见 [提出、落实与解除边界](pipeline.py#L1703)（1703–1721 行）；若实施过程中抛异常，则转入总清理而非继续生产。

### 8.7 收尾本段：更新误差、释放 credit、报告进度

函数随后汇总 H 端点误差、各卡计算与等待、算符数量等信息，写入消费者 telemetry。
`operator_batch_sizes` 是本段实际计算时的批次大小；有迁移时，`operator_batch_sizes_after` 另记迁移后的大小。
此处段记录的 `h_batch_migrated=bool(migrated)` 表示本次是否实施了批次迁移，不能只凭字段名认为一定有行经过 H 重算卡；全局 `reverse_h_batch_migrated` 才另行跟踪是否涉及该卡。
汇总代码见 [consumer_record](pipeline.py#L1722)（1722–1749 行）。

**credit（名额）**在这里是一段稠密轨迹占用的共享容量许可。生产者开始准备前取得它，直到所有卡的消费者都真正完成后才归还。
完成线程此前已在 GPU 工作结束后丢弃自己持有的段引用，主线程此时调用 `_release_segment_slot()`，让后续段有机会生产。
接着 `_maybe_adjust_slots()` 根据已有测量决定是否调整允许的在途段数；它不会因为队列里有更多控制消息就无限增加 GPU 存储。
最后在主线程调用可选 `progress_callback`，报告 `completed_segments=pos+1`、当前容量和完整段记录，见 [名额归还与回调](pipeline.py#L1750)（1750–1758 行）。

这里的回调在调用 pipeline 的协调线程中同步执行，并不自动转交后台线程。耗时 I/O 会推迟后续消息处理；尽管本段名额已先释放，后续仍可能因此出现容量等待。源码建议回调只把记录放入外部队列，让其他执行者处理 I/O。

### 8.8 主 while：把不同来源的消息汇成按序完成前缀

[主消息循环](pipeline.py#L1781)一直运行到生产者宣布提交结束，并且全部段都已完成结算。
`work_queue` 是无界的控制消息队列；实际稠密段内存由 credit 限制，避免“完成消息被满队列堵住，名额又无法释放”的循环等待。
队列建立见 [848–860 行](pipeline.py#L848)。每次 `get()` 的等待时间会计入协调侧等待统计，这不等于 GPU 空闲时间。

| 消息 `kind` | 谁发送 | 主线程怎样处理 |
|---|---|---|
| `segment` | `_producer`，在派发传输与本卡消费之前 | 建立 `pending_segments[pos]`，初始化各卡结果槽和驻留统计 |
| `transfers_submitted` | `_transfer_worker`，提交各远端传输后 | 合并 D2D 事件及提交时间，标记传输元数据到齐；不是 GPU 复制完成通知 |
| `consumer_done` | 每卡 `_completion_worker`，等 compute_end 后 | 更新该卡完成进度，减少其驻留计数，把结果填入对应 rank 槽 |
| `done` | `_producer`，完成全部段的生产和本卡 O 提交后 | 置 `producer_finished=True`，仍等待尚未完成的消费者与结算 |
| `error` | `_producer` 捕获异常后 | 包装成重算 worker 的 `RuntimeError`，原异常成为 cause |
| `transfer_error` | `_transfer_worker` 捕获异常后 | 包装成 D2D 提交 worker 的 `RuntimeError` |
| `consumer_error` | 远端 `_operator_worker` 或任意 `_completion_worker` | 原样 `raise packet`，保留异常具体类型 |

元数据先发布，再把段交给传输和消费者，因此对应完成消息出现时，主线程已有该段条目。
不过 `transfers_submitted` 与最后一个 `consumer_done` 谁先到并不固定，循环必须同时检查两类条件。
只要下一待结算编号存在、传输元数据到齐、每张卡的结果都非 `None`，就弹出该条目，调用 `_finish_segment`，再把 `finalized_segments` 加一。
内部 `while` 能一次结算多个已经齐备的段，见 [1820–1825 行](pipeline.py#L1820)。

这里“按序结算”由主线程维护；各卡仍按自己的 FIFO 提交与观察完成，快卡无需在每段结算前暂停提交。
`pending_segments` 保存协调记录和事件，不能把字典长度直接当成稠密 GPU 轨迹的真实内存使用量；容量限制另由 `inflight_count` 管理。

### 8.9 finally：取消、唤醒、哨兵、join，最后才丢弃队列引用

正常退出和主协调块中的异常都会进入 [finally](pipeline.py#L1826)（1826–1858 行），执行同一套资源收尾：

1. `stop.set()` 设置合作式取消标志。
2. 通知 H 提交条件、预取条件、在途名额条件、调度会合条件，唤醒可能阻塞的线程。
3. 向传输队列、所有设备队列、所有完成队列投递 `None` 哨兵。
4. 依次 `join()` 已启动的远端算符线程、预取线程、生产者、传输线程和完成观察线程。
5. 线程退出并完成其同步职责后，排空上述队列以及主消息队列，丢弃仍由消息持有的张量引用。

**Condition（条件变量）**让线程在某个共享条件不满足时释放锁并等待；`notify_all()` 只是通知重新检查，不自动让条件变真。
所以代码用 `while` 重查容量、边界或停止状态，而不是收到一次通知就无条件往下运行。
`stop` 是 `threading.Event`，即跨 CPU 线程共享的布尔信号；它不同于标记 GPU 工作完成位置的 `torch.cuda.Event`。
`stop.set()` 不会强制终止线程，也不会撤销已经排入 GPU stream 的 kernel，只能让工作线程在检查点合作退出。

**sentinel（哨兵）**是队列中专门表示结束的特殊值，本实现选 `None`；它不是一个有效的空轨迹段。
**join** 是等待线程函数结束，不是直接等待某个 CUDA event；之所以能安全清队列，还依赖各线程自己的 stream 同步。
用 `ident is not None` 检查是否启动，允许“预热失败，部分线程尚未 start”时仍走清理。

具体同步职责分布在其他函数的退出路径：预取线程同步 `copy_h`；生产者同步 H 计算及复制流；传输线程同步 D2D 流；远端算符线程同步自己的计算流。
完成观察线程正常处理每项任务时等待结束事件；它提前退出时，其他提交线程的退出同步仍覆盖相关设备工作。
实现依据分别为 [预取 finally](pipeline.py#L1078)、[生产者 finally](pipeline.py#L1230)、[传输 finally](pipeline.py#L1284)、[算符 finally](pipeline.py#L1423)。

“先同步后释放”保护的是仍被 DMA 或 GPU kernel 使用的源/目标存储；仅删除 Python 变量不能证明异步工作已结束。
因此取消时可以不再计算未提交的任务，但不能在在途设备工作结束之前，贸然丢弃队列中承担生命周期保护的缓冲。
该 `finally` 覆盖 1762 行开始的主协调块，并不是整个长函数所有初始化步骤的统一异常处理器。

### 8.10 异常传播的实际层级与重试边界

预取失败先写入 `prefetch_progress['error']` 并通知等待者；启动预热会在主线程包装为 `Checkpoint prefetch warmup failed`。
运行中 `_take_prefetched` 会包装为 `Checkpoint prefetch worker failed`，再由生产者发布 `error`，主线程进一步包装为 `Hamiltonian recomputation worker failed`。
这些 `raise ... from ...` 保留异常原因链，方便追到原始原因，却不会让外层 `except` 自动按 cause 的类型匹配。

这一点影响公开包装器的 joint 自动重试：它只捕获顶层 `_FlowOperatorNonFiniteError`，见 [公开包装器](pipeline.py#L2173)（2173–2198 行）。
远端算符线程遇到该异常时，经 `consumer_error` 原样抛出，在启用检查、原模式为 hamiltonian 且允许重试时，可以进入包装器的重试分支。
重算卡本地 O 由生产者直接调用；若同样异常发生在那里，会经 `error` 被包装为普通 `RuntimeError`，当前包装器不会穿透 cause 自动重试。
这描述的是现有异常路径，不能概括为“任意卡的非有限算符都一定自动重试”。

主线程中的迁移失败、测量处理异常或 `progress_callback` 抛错也会触发这段 `finally`，之后继续向调用方传播。
另外，工作线程的 `except Exception` 捕获主体工作；其 `finally` 中的 `stream.synchronize()` 若自身再抛异常，没有额外同层代码把它重新转换成控制消息。
因此文档只能按已有捕获路径说明传播机制，不能承诺所有后台错误都被统一包装成相同异常。

<a id="outputs"></a>

## 9. 观测量、诊断与返回字典：1862–2163 行

### 9.1 从每卡 O 得到局部密度与贡献标量

反向线程完成并清理后，`operator_states[rank]` 保存每卡在初始表示基中的 O 实部和虚部。主线程对每卡调用 `_memory_batch_cdw_contribution(state[0], state[1], site_ids)`，即把 O2/O4 的实部交给观测量函数。

这段代码采用 CDW（电荷密度波）初态：从零编号的偶数格点占据、奇数格点为空。令 `occupation[k]` 为该 0/1 向量，两格点权重 `pairs[k,l]` 是占据数乘积，并把 k=l 清零。

局部每行 s 的计算是：

```text
density2[s] = sum_k O2_real[s,k,k] × occupation[k]
density4[s] = sum_(k,l) (O4_real[s,k,k,l,l] - O4_real[s,k,l,l,k]) × pairs[k,l]
density[s] = density2[s] + density4[s]
contribution = 2/n × sum_s (-1)^site_ids[s] × density[s]
```

代码位置：[主流程调用](pipeline.py#L1870)、[观测量辅助函数](operators.py#L85)。这说明 Density/Imbalance 只检查完整算符中的特定组合，不能单凭这些观测量接近预期来证明所有 O 系数准确。

### 9.2 汇总卡接收小结果，按 site ID 恢复顺序

每卡的 contribution 通过 `_copy_device_tensor` 送到 `device_h`，用 `torch.stack(...).sum()` 得到总不平衡度，再转为 Python `float`。密度则先在 `device_h` 创建长度 n 的数组，再执行：

```python
density.index_copy_(0, copied_site_ids, copied_local_density)
```

这相当于 `density[全局格点编号]=本卡行密度`。即使迁移后某卡的 site IDs 为 `[0,3]`、另一卡为 `[2,1]`，最后也会恢复成 `[0,1,2,3]` 的全局顺序。见 [标量归约与密度组装](pipeline.py#L1878)。

这里没有把所有完整 O 汇集到一张卡。H 重算卡也承担输出归约，但最终 H 本身仍保留在正向 owner 上；角色不同的数据按各自路径输出。

### 9.3 最终 H 与 `LIOM Interactions` 来自哪里

最终 `H2,H4` 是正向 owner 保留的终点值，不是反向自由积分得到的 H。主流程从 H4 提取：

```text
hfint[i,j] = H4[i,i,j,j] - H4[i,j,j,i]
```

将这个 n×n 矩阵转为 CPU 数组后，对每个距离 q=1,...,n−1，取上下偏移 q 的对角线，配对平均、取绝对值、以 `1e-30` 截住零，再做 `log10` 并取中位数，得到长度 n−1 的 `lbits`。代码见 [1890 行](pipeline.py#L1890)。

返回字典的历史字段名 `'LIOM Interactions'` 对应的是这个对数统计数组。**LIOM** 通常指局域守恒量；在读当前实现时，应先按上述实际计算公式理解输出。它不是完整相互作用矩阵，也不是单凭这个字段就已证明构造出精确的守恒量。

`H0_diag` 也是历史字段名：实际返回终点 H2。若短网格没有达到停止阈值，它仍可能含非对角项，字段名不构成对角化完成的保证。

### 9.4 主要返回字段的形状与类型

主输出从 [1978 行](pipeline.py#L1978) 开始构造。

| 字段 | 类型/形状 | 实际意义 |
|---|---|---|
| `H0_diag` | NumPy float32，`(n,n)` | 正向终点 H2 |
| `Hint` | NumPy float32，`(n,n,n,n)` | 正向终点 H4 |
| `LIOM Interactions` | NumPy float64，`(n-1,)` | 上节按距离计算的对数中位数 |
| `Density` | NumPy float32，`(n,)` | 按物理格点排序的密度 |
| `Imbalance` | Python float | 当前实现的 `2/n × sum_i (-1)^i Density[i]` |
| `steps_evolved` | int | 实际正向推进的外层区间数 |
| `dl_list` | NumPy float64 | 从起点到实际终点的外层网格 |
| `converged` / `h2_converged` / `h4_converged` | bool 或部分 None | 配置的 H 停止条件是否满足 |
| `checkpoint_plan` | dict | 初始化阶段选 K 的过程与预算信息 |
| `checkpoint_compression_records` | list[dict] | 每个检查点的格式、字节、误差和候选 |
| `reverse_segment_records` | list[dict] | 已记录反向段的耗时、行数、检查等信息 |
| `nfe` / `ode_solves` | dict | RHS 次数 / 局部 solve 次数 |
| `timing` / `transfers` / `telemetry` | dict | 耗时、搬运量和调度过程记录 |

其中默认 `h4_cutoff=None` 时 `h4_converged=None`。未启用 `check_backward_h` 时，`backward_h_check_passed` 及相关误差字段也为 None。None 表示没有相应检查结果，不是数值零或检查通过。

初始分配看 `forward_batch_ranges`、`forward_batch_sizes`；反向最终分配优先看 `reverse_batch_sizes`、`reverse_batch_site_ids`。源码中的 `reverse_batch_ranges` 沿用初始区间信息，迁移后行可能不连续，不能把它当成最终连续格点范围。见 [设备和分配字段](pipeline.py#L2004)。

### 9.5 `diagnostics=True` 增加什么

[2112 行](pipeline.py#L2112) 添加 `output['diagnostics']`。H 的诊断主要汇总已经采集的端点误差，并不会因此自动启用逐步 H 检查。

`recompute_endpoint_max_abs=None` 是有意的：已保存端点直接复用，没有重新算出另一份端点作对照，因此不能将“同一份值减自身得到零”报告成精度验证。

只有 `t_val==0` 时，代码额外做完整算符往返检查。它在各卡按 site IDs 建立预期初始 O2：相应格点的对角系数为 1，其他系数为零；预期 O4 及两组虚部都为零。然后取以下差值的整体最大值：

```text
max(abs(O2_real-expected_O2), abs(O4_real), abs(O2_imag), abs(O4_imag))
```

得到 `diagnostics.operator_roundtrip_max_abs`。这是验证“t=0 正反向变换能否恢复完整初态”的指标，区别于只看 I(0)。非零物理时间没有这个简单恒等关系，因此该字段不在该分支生成，不能用 `.get(...,0)` 把缺失结果误读成误差为零。

当前分支只报告该误差，没有设置自动失败阈值；各类验收尺度见 [11.1](#detail-errors)。迁移后若出现空批次，这个诊断分支还有 [11.18 所述的边界](#detail-empty-batch)。

### 9.6 `return_operators=True` 的前后两次保存

这个开关在两处生效：

1. 正向完成、物理时间演化之前，在 [703 行](pipeline.py#L703) 把各卡实 O2/O4 复制到 CPU 并按初始分卡顺序拼接。保存的是正向终点，不是整条正向历史。
2. 反向完成，在 [2142 行](pipeline.py#L2142) 用实虚部创建复数张量，逐卡复制到 CPU，拼接后按 site IDs 排序。

输出 `operators` 包含 `forward2/forward4/backward2/backward4`。形状分别为 `(n,n,n)` 与 `(n,n,n,n,n)`，前者是所有 n 个算符的二次项，后者是四次项。正向输出为实数，反向输出按当前实现组合成 complex64。

因此启用后会增加正向阶段 CPU 常驻数据，以及反向结尾的复数临时量和传输；并不只是多返回几个标量字段。

### 9.7 计时和内存统计的精确边界

`_event_seconds` 将各对 CUDA event 的毫秒差累加并转成秒；`_metric_summary` 为已有记录计算数量、均值、中位数、95 分位数和最大值，空记录返回零值统计。见 [1900 行](pipeline.py#L1900)。

计时字段可能重叠。例如 CPU 等待完成通知时 GPU 正在计算，传输又可能与远端 ODE 同时发生。所以 `timing` 各项相加通常不等于总时间；`segment_wait_s` 也不是 GPU 闲置时长。

`telemetry_record_limit=4096` 限制保存的逐段记录数，计数器仍继续增加。因此 `producer_completed/consumer_completed` 与保留列表长度可能不同，汇总统计基于实际保留的记录，而非必然覆盖所有后续段。见 [记录入口](pipeline.py#L760)。

输出末尾同步相关设备，再读取 `max_memory_allocated` 与 `memory_allocated`，最后更新 `elapsed_s`。注意：

- 函数没有重置 CUDA 峰值统计，`peak_allocated_bytes` 可能包含同进程此前分配。
- `current_allocated_bytes` 是返回前读取的活跃张量分配，读取时函数局部状态尚在，不能当成调用返回后已清理完的进程占用。
- 张量分配量不同于 PyTorch 内存池预留量，也不同于 NVML 看到的整卡占用。
- 总计时包含输出组装和按需完整算符导出，所以比较性能时需要统一输出开关。

代码位置：[计时字典](pipeline.py#L2102)、[末尾同步与统计](pipeline.py#L2154)。

<a id="walkthrough"></a>

## 10. 用一个小例子追完整条实现

### 10.1 固定阅读条件，不冒充实际运行结果

下面是用于手工追踪的调用配置，本次没有执行。假设两张 CUDA GPU 可用，正向没有提前收敛并走完所有区间；关闭自适应迁移以固定每卡行数。

```python
result = flow_imb_memory_pipeline(
    n=4,
    hamiltonian=dict(dim=1, dis_type='linear', d=2.0,
                     J=0.2, delta=0.1, seed=42),
    dl_list=[0.0, 0.01, 0.02, 0.04, 0.08],
    gpu_ids='0,1',
    ckpt_step=2,
    checkpoint_compression='dense',
    t_val=0.3,
    adaptive_scheduling=False,
    check_backward_h=False,
    return_operators=True,
)
```

选择非零 `t_val` 是为了看到 O 的实虚状态衔接，不承诺这个短网格完成对角化。单卡阅读可以把 `gpu_ids` 改为 `'0'`；本章下面的形状和次数按双卡计算。仓库已有可运行小示例见 [__main__.py](__main__.py#L27)。

### 10.2 初始化与正向状态

grid 有 5 点、4 个区间；每卡分到 2 行。`device_h=cuda:0`，均分时 owner 也选 `cuda:0`。

| 设备 | site IDs | H2 / H4 | O2 / O4 |
|---|---|---|---|
| cuda:0 | `[0,1]` | `(4,4)` / `(4,4,4,4)` | `(2,4,4)` / `(2,4,4,4,4)` |
| cuda:1 | `[2,3]` | 同样形状的完整 H | 同样形状的本卡 O |

开始先保存 step 0。每个外层区间两卡各调用一次联合 solve；走完 4 个区间一共 8 次 `forward_joint` solve。owner 在 step 2 和 step 4 再存检查点，所以共有 3 个，位置为 `[0,2,4]`。

一份 dense H 的张量载荷是 `4×(4²+4⁴)=1088` 字节；三份合计 3264 字节。这个数字不包含 Python 对象、GPU 活跃状态、求解器、线程队列和临时缓冲。

正向结束，`forward_ops` 拼成 `(4,4,4)` 与 `(4,4,4,4,4)` 的 CPU 数组。之后两卡分别做物理时间演化，`operator_states[rank]` 各变为四个实数张量：O2/O4 实部及 O2/O4 虚部。

### 10.3 反向段计划的实际数字

默认没有反向细分，所以 `replay_grid=grid`，`checkpoint_mesh=[0,1,2,3,4]`。下表的 Hk 表示 l 网格第 k 点的 H。

| pos | 检查点区间 | start / end | reverse_left / reverse_right | points | 段内提供的 H | 本段 O 推进 |
|---:|---|---|---|---:|---|---|
| 0 | step 2 到 4 | 2 / 4 | 1 / 4 | 3 | H2、补算 H3、复用 H4 | `4→3→2→1` |
| 1 | step 0 到 2 | 0 / 2 | 0 / 1 | 2 | H0、补算 H1 | `1→0` |

为什么 pos=0 会多推进 `2→1`？因为该区间需要的右端 H2 就是本段左检查点，已经可用；不需要等 H1 才能先推进 O。若启用 H 端点比较，则需要推迟这一次比较，等下一段 H1 到达。

重算只执行 `H2→H3` 与 `H0→H1`，所以 `recompute_h` solve 为 2；H2/H4 已经保存，避免再次积分得到。每张卡的 O 共走 4 个反向区间，所以双卡 `backward_joint` solve 为 8。

```text
ode_solves.forward_joint = 8
ode_solves.recompute_h = 2
ode_solves.backward_joint = 8
```

这些是给定假设下可由循环推导的调用次数，不是运行测量。NFE 不能据此写死，因为自适应求解器每次 solve 的 RHS 次数取决于当前状态、方向、区间和容差。

### 10.4 一段数据怎样从 CPU 走到完成消息

以 pos=0 为例：

1. 预取线程把 step 2 的 CPU 检查点准备到 pinned 缓冲，提交 H2D，产生 ready event。
2. producer 取得一个段名额，计算流等 ready，解码 H2，重算 H3，并接上终点 H4；记录 H done event。
3. producer 先发布 `segment` 元数据，再把传输任务交给 transfer 线程，同时在 H 卡同一计算流提交本卡 O 的三个反向区间。
4. transfer 线程等 H done，将 H 轨迹复制到 cuda:1，并把其 ready event 与段计划放入远端 FIFO 队列。
5. cuda:1 的算符线程等待数据，按相同右锚点序列推进自己的两行 O，提交结束 event。
6. 各卡 completion 线程等待自己的结束 event，释放持有的段引用，向主线程发送 `consumer_done`。
7. 主线程同时确认 `transfers_submitted` 和两卡完成结果都到齐，再结算 pos=0、记录统计并归还共享段名额。

“段名额已取得”“H 已提交”“H 已就绪”“O 已提交”“O 已完成”“主线程已结算”是不同状态。某个计数器更新并不自动意味着所有后续状态都已发生。

### 10.5 完成后的对象与可验证关系

所有反向工作结束，函数把四个格点的密度按 ID 组合成长度 4 的数组，并返回一个 Imbalance 标量。`return_operators=True` 还会返回所有格点的终点 O，反向部分组合成 complex64。

本例 `t_val=0.3`，不能要求输出恢复初始密度；若改为 `t_val=0` 并开启 `diagnostics=True`，则可检查完整算符往返误差。对 n=4 的初始偶格点占据关系，理想密度是 `[1,0,1,0]`、I(0)=1，但有限精度和当前算法近似是否满足，需要实际数值验证。

已有验证记录表明：小系统短网格通过过独立参考；n=30 的一次运行虽完成，但完整算符往返误差严重超限；多 GPU 迁移尚未由该记录验证。参见 [VALIDATION.md](VALIDATION.md#L51)。这些限制影响如何使用结果，不改变本章对源码控制流的追踪。

### 10.6 函数与问题对照表

| 想弄清的问题 | 阅读位置 |
|---|---|
| 为什么当前调用进入包装器？ | [同名主体保存](pipeline.py#L2168)、[包装器](pipeline.py#L2173) |
| `adaptive_checkpoint` 为什么没生效？ | [条件与 requested_step](pipeline.py#L430) |
| 哪一部分产生 η？ | [_h_rhs](pipeline.py#L486)、[底层生成元](torch_flow.py#L93) |
| ODE 实际接收到什么状态？ | [正向 RHS](pipeline.py#L495)、[反向 RHS](pipeline.py#L507)、[_solve](pipeline.py#L543) |
| 谁写检查点、什么时候补最后一个？ | [writer 上下文](pipeline.py#L622)、[尾检查点](pipeline.py#L672) |
| O 的实虚部从哪里来？ | [_evolve_physical_batch](pipeline.py#L715) |
| 某段为什么向左多负责一个区间？ | [segment_plans](pipeline.py#L782)、[右锚点索引](pipeline.py#L1358) |
| 预取槽什么时候可以覆盖？ | [_stage](pipeline.py#L1002)、[记录 consumed 事件](pipeline.py#L1179) |
| 本卡 O 和远端 O 分别由谁提交？ | [_producer](pipeline.py#L1098)、[_operator_worker](pipeline.py#L1402) |
| CUDA 完成后谁通知主线程？ | [_completion_worker](pipeline.py#L1427) |
| 动态迁移何时真正复制张量？ | [_rebalance_operator_batches](pipeline.py#L1477) |
| 收齐哪些通知才结算一个段？ | [消息循环](pipeline.py#L1781)、[完成条件](pipeline.py#L1820) |
| 异常发生后怎样唤醒正在等待的线程？ | [finally 清理](pipeline.py#L1826) |
| 密度为什么用 site IDs 写回？ | [最终归约](pipeline.py#L1862) |
| 输出里的某个 None 是否表示误差为零？ | [诊断构造](pipeline.py#L2112) |

### 10.7 读完后应能独立解释的十件事

- 输入 H 怎样到达各卡，为什么 O 只按行分配。
- grid、求解器内部节点和物理时间各自是什么。
- 正向、重算、反向三种 RHS 的输入输出分别是什么。
- 为什么 η 每次 RHS 都重建，而同次计算可供整批 O 共享。
- 为什么只保存 H 就能重建反向所需轨迹，但仍要保存当前 O 状态。
- 为什么反向 H 每步重新取右锚点，O 却连续延续。
- 一个段的 GPU 张量、CUDA event、CPU 消息、共享名额何时可以释放。
- 为什么生产者 done 不代表所有算符积分已经完成。
- 为什么开关相同，错误发生在不同线程仍可能有不同的外层异常类型。
- 为什么函数成功返回、H2 达到 cutoff、I(0) 接近 1，与完整算符精度通过是不同结论。

需要查某个优化的数学或性能原理时，转到 [优化实现详解](优化实现详解.md)；需要完整函数名索引时，查看 [CODE_INDEX.md](CODE_INDEX.md)。

<a id="technical-details"></a>

## 11. 重要技术细节与实现边界

本章补充跨越多个阶段才看得清的实现细节。下面三种结论需要分开理解：

- **源码确认**：当前代码直接体现的行为，例如只保留前 4096 条记录。
- **公式或控制流推导**：根据当前实现推导出的条件性结果，例如奇数 n 的初始不平衡度；不代表已经运行过对应配置。
- **需要实验验证**：误差实际放大多少、显存峰值增加多少、某个边界在目标 GPU 上是否触发。

本次补充属于静态阅读与文档整理，没有修复计算代码，也没有新增 CUDA 实验。特别是长任务调度、空批次诊断等边界，以下会列出触发条件，不写成已在实机复现的故障。

| 优先了解的细节 | 为什么重要 | 位置 |
|---|---|---|
| 多种“误差”并非同一个验收标准 | `converged=True` 和完整 O 精度合格是不同结论 | [11.1–11.2](#detail-errors) |
| 重放不是逐项恢复原正向计算 | 压缩、重新积分、分卡都可能改变数值轨迹 | [11.5–11.6](#detail-replay) |
| 删除容器后仍可能保留大张量 | 末轮 `solved`、循环变量和别名影响实际显存 | [11.10–11.12](#detail-ownership) |
| 4096 条记录上限影响段槽调度 | 满后可能重复使用旧窗口，不能只理解为报告裁剪 | [11.14](#detail-telemetry-cap) |
| 自动重试改变日志和计时的含义 | 回调会重新开始，返回计时只来自成功的第二次调用 | [11.15](#detail-callback) |
| 迁移后空批次与诊断的组合边界 | 空张量的最大值归约缺少保护 | [11.18](#detail-empty-batch) |

<a id="detail-errors"></a>

### 11.1 先区分：模型误差、积分误差、压缩误差和观测误差

一次调用经过截断方程、float32 运算、ODE 积分、检查点编码/解码、反向积分和观测量归约。不同阶段的误差检查各有对象，不能把某一层通过当作整个算法通过。

| 层次 | 当前实现检查或保留什么 | 不能据此推出什么 |
|---|---|---|
| 方程截断 | 只保留代码中的二次、四次缩并项 | 不代表完整多体对易子或精确多体动力学 |
| 浮点表示 | H/O 主要采用 float32；局部积分时间采用 float64 | 时间精度高不代表所有状态计算都是 float64 |
| ODE 自适应 | H-only 控制 H2/H4 的缩放误差 RMS；joint 让联合状态参与控制 | 局部控制不等于最终 O 的逐元素全局误差上界 |
| 检查点压缩 | 编码时比较原 H4 与解码 H4，要求最大逐元素缩放误差 ≤ 1 | 不保证这些误差经过重算和反向流后仍 ≤ 同一容差 |
| 正向停止 | owner 的 H2 非对角最大绝对值；可选再约束 H4 | 不检查完整 O，也不等同于 ODE 局部误差验收 |
| 反向 H 端点检查 | 比较积分端点与锚点；缩放误差非有限或 > 100 才抛错 | “通过”不意味着逐元素误差 ≤ 1 倍容差 |
| O 有限值检查 | solve 结束后检查 O 是否含 NaN/Inf | 很大的有限错误也会通过 |
| `t=0` 完整 O 诊断 | 报告四个 O 分量相对初态的最大绝对误差 | 当前代码没有给这个数设置自动失败阈值 |
| Density / Imbalance | 只抽取和收缩 O 的部分分量 | 部分观测量准确不能证明所有算符系数准确 |

代码对应：[截断生成元](torch_flow.py#L93)、[ODE 配置](pipeline.py#L543)、[压缩验收](checkpoint_compression.py#L229)、[正向停止](pipeline.py#L645)、[反向 H 检查](pipeline.py#L1328)、[完整 O 诊断](pipeline.py#L2127)。

**一个明确的接口行为：** `diagnostics.operator_roundtrip_max_abs` 即使很大，当前分支仍只是把数值写入字典，不会据此抛异常，也不会把 `converged` 改为 False。`check_operator_finite=True` 也只阻止非有限 O；它不能识别所有数值失真。

压缩容差与 ODE 容差也不能简单相加，作为最终 O 的误差上界。代码没有提供这种误差传播定理或逐段累计上界。已有大系统验证中“观测量较接近初值、完整 O 严重超限”的情况见 [VALIDATION.md](VALIDATION.md#L51)，其原因尚未由对照实验分离。

### 11.2 H-only 的 RMS 怎样稀释少量异常系数

[_hamiltonian_norm](pipeline.py#L533)分别对 H2 与 H4 求 RMS，再取两者最大值。令传给范数的缩放误差张量为 E2、E4，则：

```text
RMS(E2) = sqrt(sum(E2²) / n²)
RMS(E4) = sqrt(sum(E4²) / n⁴)
norm    = max(RMS(E2), RMS(E4))
```

如果 H4 的缩放误差只有一个元素非零，且该元素为 e，那么它对 RMS 的贡献是 `|e|/n²`。H2 中单个非零误差的贡献则是 `|e|/n`。

例如 n=30，某个 H4 元素的缩放误差为 90，其他元素为 0，则 H4 的 RMS 只有 `90/900=0.1`。这说明**RMS 小可以与少数元素误差大同时发生**。这是范数定义的算术例子，不是在报告某次真实积分误差，也不能据此单独断定求解器某一步必然接受。

还应注意：这里不是把 H2/H4 全部拼起来取一个均值。二者分别平均再取最大值，可以避免 H2 的整体误差仅因 H4 元素数多而被统一平均稀释，但每个张量内部仍有上述效应。O 则被完全排除在该自适应范数之外。

### 11.3 张量形状正确，不代表已经验证物理结构；调紧容差也不会补回截断项

[已有模型对象的输入路径](operators.py#L144)拒绝复数 H2/H4；它与参数映射构造路径随后都接受形状与有限性检查，但没有在这里验证 H2 是否实对称、H4 是否满足全部交换关系，或输入是否符合目标模型的所有约束。

[no_mask](torch_flow.py#L33)只规定某些重复指标位置为零；它被用于缩并结果/导数，见 [四次缩并](torch_flow.py#L79) 和 [_operator_rhs](pipeline.py#L483)。这与对输入 H4 做完整的结构投影不同。例如某个被掩掉的 H4 位置初值非零，仅把该位置导数乘为零，不会自动把原状态的这个系数清零。

[生成元](torch_flow.py#L98)以及 [_h_rhs](pipeline.py#L486)遵循现有截断公式，没有加入四次×四次的完整对易子贡献。因此要区分两类改进：

- 收紧 ODE 容差：目标是减小**当前已经写出的方程**的积分误差；在有限精度下，不保证调得越小，最终结果就单调改善。
- 改变保留项与物理时间公式：改变正在求解的近似模型，需要另行验证。

前者不会自动实现后者。文中“精度通过”必须同时注明参考的是当前截断方程、独立实现，还是更完整的物理模型。

### 11.4 网格是计算边界，不只是输出采样点

[_solve](pipeline.py#L543)每次重新建立 `[0,delta]`，重新调用 `torch_odeint`，只把上一段端点作为初始状态传入。调用接口没有保留并传递上一段积分器的内部步长、阶段斜率或控制器历史。

因此，把一个外层区间拆成多个区间，会增加 solve 次数，并改变积分器重新初始化的次数。即使数学区间总长度不变，也不能假定 NFE、耗时和舍入结果不变。

| 参数或边界 | 代码的实际含义 |
|---|---|
| dopri5 的 `max_num_steps=10000` | 每次 `torch_odeint` 调用的配置，不是整个流水线的总步数上限 |
| RK4 的 `substeps` | 每次局部 solve 使用 `abs(delta)/substeps`，不是全流程均摊的步数 |
| `reverse_max_step` | 先增加重放/反向微区间；每个微区间又独立调用 solve |
| `qmax=1` 或只有一个有效 grid 点 | 可以没有任何流积分区间；仍可能继续物理时间演化和结果计算 |
| 自动网格 `flow_grid_size=2` | 只产生一个正网格点；按 `logspace` 的单点规则该点为 `flow_lmin`，不会到达 `flow_lmax` |

来源：[网格构造](pipeline.py#L252)、[细分数量](pipeline.py#L399)、[求解器配置](pipeline.py#L549)、[反向微区间循环](pipeline.py#L1358)。

例如一个原区间被细分成 m 个微区间，RK4 的名义固定步数会按每段 `substeps` 重复使用，合计约为 `m×substeps`；不能把 `substeps=32` 解读为不论如何细分都只有 32 步。具体实现的端点处理与 RHS 次数仍以实际统计为准。

<a id="detail-replay"></a>

### 11.5 重放得到一条新数值轨迹，不是原正向内部步骤的录像

反向准备从 [检查点解码](pipeline.py#L1134)得到 H，再在 [内部网格上重新积分](pipeline.py#L1158)。原正向 ODE 的内部自适应节点、每次 RHS 的 η、阶段斜率没有被完整保存。

重放与原轨迹可能不同的原因至少有四项：

1. COO/rSVD 解码的左锚点可能含有已验收的压缩扰动。
2. `reverse_max_step` 可以增加原正向没有使用的外层分段边界。
3. joint 模式中，原正向是 H+O，而重算只含 H，误差控制对象不同。
4. 多卡正向各自推进 H；joint 模式下不同 O 批次可能影响各卡选步，但只有 owner 的 H 被保存。

物理时间演化使用各卡自己的终点 H，见 [_evolve_physical_batch](pipeline.py#L715)；反向锚点则统一来自 owner 的检查点和最终 H。这不是对“所有 H 副本数值完全相同”的显式校验或强制同步。

在 joint 模式下，后续迁移还会改变某卡联合状态中的 O 批次，因而可能改变其数值选步。不能把分卡和迁移一概当作对浮点结果完全透明的排列操作。H-only 减少了 O 批次对误差控制的直接影响，但没有消除压缩、重启求解或不同执行条件造成的全部差异。

`check_backward_h` 对比的是**保存/重放得到的左锚点**，不是每一个原正向内部状态，见 [端点检查调用](pipeline.py#L1371)。它通过说明当前反向端点与当前参考相容，不能证明原正向轨迹逐项复现。

另一个容易忽略的区别是：最终输出的 `H0_diag/Hint` 来自仍驻留的正向 owner H，[701 行](pipeline.py#L701)取引用、[1979 行](pipeline.py#L1979)输出；并非把压缩检查点解码后作为最终 H 返回。因此只查看最终 H 正常，也不能验收压缩重算路径上的 O。

### 11.6 反向重新锚定限制 H 漂移，但不会清除已经进入 O 的误差

用一个说明机制的标量方程看反向放大：

```text
正向：dx/dl = -γx，γ>0
跨越 Δl 后：x_right = exp(-γΔl) × x_left

反向：x_left = exp(+γΔl) × x_right
若右端有扰动 ε，反向扰动变为 exp(+γΔl) × ε
```

这是用于理解误差放大的简化模型，不是完整 H/O 方程的误差证明。它说明：正向变化看起来平稳，不代表从近似端点反向积分也同样稳定。

当前实现每个反向微区间重新取右锚点 H，舍弃这次积分得到的 H；O 则接着上一微区间的结果继续走，见 [消费循环](pipeline.py#L1358)。因此：

- H 不会把上一微区间反向积分的全部端点偏差直接延续到下一微区间。
- 锚点自身仍可能含压缩与重算误差。
- 本区间中由 H/η 偏差引入的 O 误差，不会因为下一次替换 H 就被撤销。

这解释了为什么“逐步重新锚定”有数值上的作用，却不能替代完整 O 的往返检查。哪一层主导实际误差，需要固定其他选项后逐项对照。

### 11.7 物理时间阶段有自己的精度和公式约定

ODE 使用 float64 的局部时间，是为了表示流积分区间；[物理时间函数](operators.py#L19)仍从 float32 H2 取能量，构造 float32 能差、相位和系数。两者不应混为一谈。

需要单独理解的细节有：

- **能差的舍入**：`delta=Ei-Ej` 在已经转为 float32 的能量上计算；相近能量的差可能受前面的表示误差影响。
- **绝对简并阈值**：`abs(delta)<1e-12` 判断的是能差本身，不是相对于能量尺度的相对误差，也不是判断 `abs(delta*t_val)`，见 [57 行](operators.py#L57)。
- **相消风险**：`1-cos(delta*t)` 在相位很小时可能损失相对精度；代码直接使用这个表达式，见 [59 行](operators.py#L59)。
- **相位精度**：四次相位通过 `mul_(float(t_val))` 原地写回原有张量，Python 的 `float` 标量不会将这个存储整体变成 float64，见 [48 行](operators.py#L48)。

这些是值得用近简并能量、小相位和较长物理时间做独立对照的点；本次没有测量其误差大小，也不把它们认定为已有大系统误差的原因。调紧 ODE 的 `rtol/atol` 不会直接对这些三角函数表达式增加独立验收。

公式方面，`o2i` 初始化为零，二次实部最后乘 `cos2`；源码明确保留旧公式的二次余弦约定，[32 行](operators.py#L32)、[79 行](operators.py#L79)。不能把它改述成对所有分量统一乘完整复指数。是否适用于目标物理近似，应结合原公式验证。

物理时间阶段也不会因为 `converged=False` 自动跳过；它主要读取对角能量和特定相互作用结构。因此“函数仍返回非零时间结果”不等于“短网格未消掉的所有非对角项已由完整动力学处理”。

### 11.8 `t=0` 检查覆盖有限；奇数 n 的 I(0) 预期也不同

`t_val=0` 时，[时间演化函数提前返回](operators.py#L34)，保留 O 实部并产生零虚部，绕过了非零时间的相位、简并极限和四次修正。它适合检查流变换的往返，但不能单独验证非零时间公式。

当前 CDW 初态占据零编号的偶数格点，数量是 `ceil(n/2)`；不平衡度归一化固定为 `2/n`，见 [占据定义](operators.py#L96) 与 [贡献计算](operators.py#L109)。若完整初态被精确恢复，则：

```text
I(0) = 2 × ceil(n/2) / n
     = 1        （n 为偶数）
     = 1 + 1/n  （n 为奇数）
```

例如 n=5 的理想初值为 1.2；n=1 则为 2。输入校验只要求 n 为正整数，没有要求偶数，见 [247 行](pipeline.py#L247)。因此验证脚本若对所有 n 都把 I(0) 与 1 比较，会把公式本身的归一化差异误判为数值错误。

### 11.9 这里的 checkpoint 不是断点续跑文件，也不是自动微分检查点

[Checkpoint 数据类](checkpoint_compression.py#L67)保存 step、n、H 的编码载荷与压缩诊断。它没有保存当前 O、每卡 site IDs、未完成队列、线程/事件状态，或积分器内部状态。

当前 Writer 将这些记录保存在进程内；`checkpoint_storage='cpu'` 表示 CPU 内存中的载荷，不表示已写入磁盘。返回字典给出检查点统计和格式记录，见 [检查点输出](pipeline.py#L2023)，没有提供完整载荷的保存/恢复接口。

因此，程序退出后不能仅靠这个字段“从上次跑到的位置继续”。即便另存了 H，继续当前算符演化仍需要相应 O 和执行位置等状态；目前公开入口总是从初始化开始。

这里的重算也不是深度学习中为了反向传播梯度而使用的 activation checkpointing。[_solve](pipeline.py#L557)在 `torch.no_grad()` 下积分并返回 `detach().clone()`，最终主要输出 NumPy 数组。当前 API 没有提供贯穿流水线的自动微分计算图，不能直接把它当作可求参数梯度的训练层。

<a id="detail-ownership"></a>

### 11.10 对象不可重新赋值，不等于 Tensor 不可修改；解码也不总是复制

[Checkpoint](checkpoint_compression.py#L66)使用 `@dataclass(frozen=True)`，限制的是数据类字段重新赋值。字段内的 Tensor 仍有自己的可变存储；不能据此认为记录中的数值天然只读。

| 操作 | 当前存储语义 |
|---|---|
| `with_tensors(...)` | 构造替换载荷的记录；本身不复制传入 Tensor 的数值 |
| dense 解码 | 直接返回载荷中的 H2/H4 |
| COO / rSVD 解码 | H2 仍引用载荷；H4 新建为稠密结果 |
| `.detach()` | 断开梯度关系，仍可共享存储 |
| `.clone()` | 分配并复制张量数据 |
| 同设备 `.to(device)` | 可能返回原张量，不保证获得新副本 |

来源：[with_tensors / decode](checkpoint_compression.py#L89)、[初始 H 副本](operators.py#L170)、[端点复制](pipeline.py#L561)。

预取槽可以循环复用，依赖的是生产者复制左锚点、构造独立段，以及复用前等待 consumed 事件这些条件共同成立，见 [槽等待](pipeline.py#L1002)、[左锚点 clone](pipeline.py#L1158)、[consumed 事件](pipeline.py#L1179)。删除某个 Python 变量，或将 dataclass 标为 frozen，都不能替代这些依赖。

物理时间演化还有一个读写顺序约束：[四次修正](operators.py#L68)必须读取演化前的 O2，所以代码在完成修正后才 [原地覆盖 O2](operators.py#L79)。把这条 `mul_` 提前看似只是移动一行，实际上会改变公式中的输入。

### 11.11 显存生命周期要追所有引用；`stack` 时还会同时保留输入和输出

第 5.8 节所说的“删除容器不保证释放所有张量”，可以落实到以下具体变量：

| 引用 | 产生位置 | 为什么删除 `forward_states` 后仍可能占用存储 |
|---|---|---|
| `local_h2/local_h4/local_o2/local_o4` | [初始化循环](pipeline.py#L613) | 普通 for 循环没有独立局部作用域，最后一张卡的初始化结果仍被这些名字引用 |
| `solved` | [正向 map 结果](pipeline.py#L658) | 至少执行一个正向区间时，末轮列表仍持有所有卡的 H/O 结果 |
| `result` | [拆包循环](pipeline.py#L660) | 循环结束后仍持有最后一个结果元组 |
| `H2/H4`、owner 引用 | [最终 H 保留](pipeline.py#L701) | 有意保留用于最终锚点和输出 |

[744 行](pipeline.py#L744)删除 `forward_states/forward_rhs`，没有同时删除表中所有引用。物理时间演化又会原地修改其中 O 的实部；反向 O 被新结果替换后，末轮 `solved` 仍可保留旧实部存储。内层函数中同名的 `local_h2` 等是另一个作用域，不会自动覆盖主体中的这些名字。

**引用存活由源码可确认；额外显存多少仍要按底层存储去重并实测。** 多个名字可能指向同一 Tensor，不能按变量名个数直接乘张量大小。这些已存活分配也会反映在后续空闲显存查询中。

段轨迹的构造还存在另一种暂态重复：

| 时刻 | 同时存活的主要对象 |
|---|---|
| 逐点重算 | 解码状态、左锚点 clone、history 中各个独立端点；solve 期间还有积分器工作区 |
| `torch.stack(history)` | 原有端点列表中的数据，以及新分配的连续段张量 |
| 删除 history 后 | 独立段张量继续交给计算/复制线程；可释放的旧数据还受引用和 stream 使用影响 |

见 [1158–1176 行](pipeline.py#L1158)。`stack` 不是把列表“改个名字”变成张量；`_solve` 在 [561 行](pipeline.py#L561)复制终点时，原两时间点输出也尚未离开函数。因而 `P×per_h` 描述一段最终 H 载荷，不能代表构造过程总峰值。

### 11.12 压缩率、槽位预算和实际峰值显存是三个口径

检查点压缩率只计算最终载荷。编码过程中，[accept](checkpoint_compression.py#L229)先生成完整解码 H4，随后 [_error_metrics](checkpoint_compression.py#L128)生成差值、缩放尺度和归一化误差等临时张量；rSVD 有矩阵分解工作区。auto 在试另一个候选时，也可能仍持有之前的 COO 候选，见 [211–224 行](checkpoint_compression.py#L211)。

因此“检查点只剩 dense 的 6%”不能直接转换为“压缩阶段只使用原来 6% 的显存”。Writer 的 snapshot、encoded、pinned 各类峰值统计只覆盖各自受控载荷；峰值发生时刻未必相同，底层存储也可能共享，不能把它们简单相加当作全进程峰值。

GPU 段槽预算还有两个明确边界：

1. [820 行](pipeline.py#L820)采用 `max(1, budget//estimated_slot_bytes)`。即使估计的一段超过预算，仍保留至少一个名额，不会仅因这项比较直接拒绝执行。
2. [828 行](pipeline.py#L828)用预算的 5% 估算预取槽数量，但又强制至少 2 个槽。5% 是估算依据，不是严格字节上限；预检查只在两份载荷超过整个有效预算时拒绝。

举例：预算为 100 MiB、最大编码检查点为 4 MiB，按 5% 只能容纳一份，但最低仍为两份，即 8 MiB。此例只是演示公式，不是测量值。

`mem_get_info` 查询时已经存活的 O、H 和旧引用会减少可用内存；未来的 ODE 工作区、解码暂态、stack、迁移重建和分配碎片没有被逐项精确建模。因此“通过预算预检查”不能解释为一定不会 OOM。CPU 检查点规划同样是载荷估算，而不是对整个进程 RAM 的硬限制，见 [398–458 行](pipeline.py#L398)。

### 11.13 四类自适应机制的观测对象与生效时间不同

| 机制 | 主要决定 | 何时执行 | 使用什么信息 |
|---|---|---|---|
| `adaptive_checkpoint` | 检查点间距 K | 正向积分开始前 | 网格、重放点数限制、CPU 预算估算 |
| 预取提前量 | 编码检查点提前多少段装入 | 反向段完成时 | 准备/H2D 时间的 EMA，以及当前段 H 卡完整周期 |
| 段槽容量 | 最多允许多少稠密段在途 | 满足窗口条件时 | 最近保存的消费者记录、等待、名额压力与容量上限 |
| O 行迁移 | 每卡持有多少行算符 | 提议后，在共同安全边界重新评估并应用 | 当前段计算/NFE、近期模型、迁移成本与容量 |

上表中后三项都受 `adaptive_scheduling` 影响，但各自不是同一个策略函数；预取提前量与段槽调整还受 `prefetch` 影响。对应代码：[检查点规划](pipeline.py#L430)、[段槽策略](pipeline.py#L903)、[提前量与模型更新](pipeline.py#L1663)、[迁移应用](pipeline.py#L1477)。

这也解释了为何“开启自适应”不是一个足够精确的实验配置描述。检查点 K 不会在一次反向运行中随着计时重新排列；迁移改变的是 O 行归属，不会把 H 重算角色迁到另一张卡。

<a id="detail-telemetry-cap"></a>

### 11.14 4096 条记录上限会影响调度，也会改变部分诊断的覆盖范围

这是当前实现中值得特别记住的长任务边界。[记录函数](pipeline.py#L763)只在列表长度小于 4096 时 append，但完成计数每次都增加。保存的是**最早的 4096 条**，不是一直滚动更新的最近 4096 条。

[_maybe_adjust_slots](pipeline.py#L908)却用下面两个值判断是否调整以及用什么窗口：

```python
len(records) % adaptive_window
records[-adaptive_window:]
```

超过上限后，可直接由控制流推出：

- 默认 `adaptive_window=4`：4096 能被 4 整除。以后每完成一段，策略都可能再次执行，但读到的始终是那最后四条旧记录，而非新完成的四段。
- 若窗口为 3：4096 不能被 3 整除。后续检查会一直提前返回，段槽策略不再更新。
- 若窗口大于 4096：列表始终达不到窗口长度，段槽策略不会进入评估。

这些条件还要求开启自适应调度与预取，并有远端消费者。它们不意味着槽位一定发生变化：策略还要判断压力、瓶颈，并受上下限约束。但不能再把该窗口视作实时观测。

**影响没有扩展到所有自适应机制。** [预取提前量](pipeline.py#L1663)和 [load_balancer.observe](pipeline.py#L1682)直接读取当前段测量，不依赖这份被截断的窗口，因此不能说整个负载均衡都在 4096 段后停止。

诊断也有口径差别：

| 指标 | 超过 4096 段后是否继续纳入后续段 |
|---|---|
| 完成计数 | 是，每次记录调用都会增加 |
| `h_step_roundtrip_max_abs/scaled` | 启用 H 检查时，是；[1722 行](pipeline.py#L1722)按每个完成段更新 |
| 逐段列表及由其计算的均值、分位数 | 否，只覆盖已保存前缀 |
| `h_saved_boundary_max_abs` / `h_replay_interior_max_abs` 汇总 | 否，[2122 行](pipeline.py#L2122)只遍历保存的消费者记录 |

后两项可能遗漏后半程更大的值；若 `check_backward_h=True`，逐步 H 检查仍会执行。这里记录的是源码可推出的边界，本次没有运行超过 4096 段的 CUDA 实验，也没有修改统计或调度实现。

<a id="detail-callback"></a>

### 11.15 进度回调有同步、共享数据和重试三层语义

首先，`progress_callback` 是由主体同步调用的普通函数，[正向调用](pipeline.py#L667)、[反向调用](pipeline.py#L1754)。写大文件、绘图或其他耗时操作，会占用调用线程；反向主协调线程被占用时，后续消息结算也会推迟。内部没有为任意用户回调提供后台执行保证。

其次，反向回调拿到的是 `dict(consumer_record)`，只有顶层字典被复制。每卡耗时、批次大小等嵌套列表仍可能与已经写入 telemetry 的记录共享引用，见 [1725–1758 行](pipeline.py#L1725)。

例如对回调 payload 中的 `record['consumer_gpu_compute_s'][0]` 原地赋值，可能同时修改后续汇总或段槽策略读取的历史数据。回调应按只读数据使用；确需修改时应先复制嵌套结构。单纯读取和序列化不会产生这个修改问题。

最后，joint 自动重试会保留原回调，完整再调用主体，[2192 行](pipeline.py#L2192)。由此得到：

- 外部日志可能先收到一次失败尝试的进度，再收到从头开始的另一组进度。
- 当前回调数据没有 attempt ID，不能仅靠 step 或 completed_segments 唯一标识整次外部调用中的事件。
- 每次主体重新建立 `started/nfe/solves`，[353 行](pipeline.py#L353)。成功返回的主要耗时、NFE 和段统计属于第二次执行，不会自动累加失败尝试的全部成本。
- CUDA 峰值统计没有在主体入口重置，因此峰值内存又可能包含之前的尝试；它与上述计时不是同一重置范围。

如需比较用户实际等待时间，应在公开入口外层计时。回调里观察到重复的前期进度，也不一定是重复计算同一段的调度错误，可能来自包装器的整次重试。

### 11.16 “观察到完成”的主机时间与 CUDA event 区间要分开

[完成线程](pipeline.py#L1427)先等待结束 event，再读取 `time.perf_counter()`。若设备早已完成，但观察线程因主机调度或前面任务而较晚执行，读取到的时间就是“主机现在确认完成”的时刻。

| 字段 | 计量边界 |
|---|---|
| `consumer_gpu_compute_s` | CUDA compute begin/end 事件之间的 stream 时间区间 |
| `consumer_gpu_data_wait_s` | wait begin 到 compute begin 的 CUDA event 区间 |
| `consumer_gpu_wall_s` | 主机观察到完成的时刻减消费函数开始的时刻 |
| `consumer_wall_s` | 一段各卡最早开始到最晚被观察完成的跨度 |

来源：[1444–1457 行](pipeline.py#L1444)、[跨卡段跨度](pipeline.py#L1660)。CUDA event 的区间也不是所有 kernel 纯执行时间的逐项相加；它测的是指定 stream 上两个标记之间经过的时间。

因此，`gpu_wall` 名字含 GPU，不代表它排除了主机观察延迟。主机线程、回调、日志负载可能使它和 event 指标出现差异。共享段名额又要等主线程收齐完成消息才释放，所以“GPU 已做完”与“生产者拿回 credit”之间还可能存在控制路径延迟。

跨卡工作和相邻段可以重叠，累加各卡 event 时间或各段跨度不等于流水线墙钟时间。比较瓶颈时，应同时看实际总耗时、计算区间、数据等待和名额等待，而不是只选一个名字像“GPU 时间”的字段。

### 11.17 合作式取消不保证当前 O 段立即停止

`stop.set()` 发出停止请求；已经提交的 CUDA 工作不会因此自动撤销。更细的取消粒度取决于代码在哪些位置检查 stop。

- [_recompute_rhs](pipeline.py#L526)每次 H 重算 RHS 都检查 stop，因此重算求解器可在后续 RHS 调用处收到取消异常。
- [_backward_rhs_factory](pipeline.py#L507)没有对应的 stop 检查；[段内反向循环](pipeline.py#L1358)也没有逐微区间检查。
- 一个已经进入 O 段消费的线程，可能继续提交当前段余下工作，返回外围 worker 后才看到停止状态。
- 主清理阶段的 [join](pipeline.py#L1840)没有超时；工作线程还承担相关 stream 的同步职责。

所以“异常已经报告”之后清理仍可能花时间；不能仅凭等待较长就断言发生死锁，也不能把这个接口理解成即时抢占式取消。这里描述的是当前取消检查位置，本次没有做取消延迟实测。

<a id="detail-empty-batch"></a>

### 11.18 迁移允许 0 行，但 `t=0` 完整 O 诊断缺少空批次保护

这是由多个独立分支组合形成的边界：

1. 初始分卡限制 GPU 数不超过 n，所以初始批次非空，见 [362 行](pipeline.py#L362)。
2. 后续 [_partition](memory_pipeline_scheduling.py#L166)从每卡 0 行开始分配，没有规定所有卡至少保留一行。
3. [迁移应用](pipeline.py#L1568)显式支持 `value[:0].clone()`，构造形状正确的空批次。
4. 若结束时仍有空批次，同时 `diagnostics=True` 且 `t_val==0`，[2138–2140 行](pipeline.py#L2138)会对其中各个 O 分量无条件执行 `.abs().max()`，没有先检查 `numel()` 或批次数。

对没有元素的张量做这种无维度最大值归约没有可返回的最大元素，会进入错误路径。因此“迁移状态能表示空批次”不等于“所有后处理都兼容空批次”。前面的密度归约保留空批次维、贡献求 sum，[operators.py](operators.py#L100)，不是同一个最大值归约入口。

本次将其记录为**静态审查发现的条件性风险**：没有运行多 GPU 迁移来触发它，也没有修改诊断代码。它尤其适合加入未来的“迁移后某卡为 0 行 + t=0 诊断”边界验证。

### 11.19 后续改代码时，应保持哪些跨阶段不变量

**不变量**指某个执行阶段必须一直成立的关系。它比“某个函数返回正确形状”更能说明修改会影响哪些下游代码。

| 不变量 | 失守后的影响 | 对照位置 |
|---|---|---|
| 所有卡 site IDs 合起来恰好覆盖 0…n−1，每个出现一次 | 密度回填可能遗漏/覆盖，CDW 权重归错格点 | [迁移分配](pipeline.py#L1520)、[最终回填](pipeline.py#L1885) |
| 四个 O 分量第一维与本卡 IDs 数量一致 | 实虚部或格点身份错配 | [迁移组装](pipeline.py#L1534) |
| 正向/反向状态前两项始终是 H2/H4 | H-only norm 和 RHS 拆包读错数据 | [范数](pipeline.py#L533)、[反向 RHS](pipeline.py#L512) |
| 每个反向微区间恰好覆盖一次，且 H 索引是右锚点 | 漏步、重复推进或用错 H | [段计划](pipeline.py#L782)、[索引计算](pipeline.py#L1358) |
| 一个段的所有消费者使用同一逻辑段与对应 O 版本 | 某些 O 跳段或重复段，迁移边界不一致 | [FIFO 消费](pipeline.py#L1402)、[共同边界](pipeline.py#L1703) |
| ready 在写入后记录，消费者使用前等待 | GPU 可能读到尚未产生的数据 | [跨卡复制](pipeline.py#L971)、[消费等待](pipeline.py#L1318) |
| 槽位覆写发生在上轮使用完成之后 | 异步消费者可能读到下一轮数据 | [stage 等待](pipeline.py#L1002)、[consumed](pipeline.py#L1179) |
| 控制/错误消息不能被数据容量反向堵住 | 释放名额所需的消息也发不出去 | [无界消息队列与 credit](pipeline.py#L844) |
| 共享 credit 在所有消费者完成后才归还 | 提前放行会突破计划中的驻留段上限 | [结算与归还](pipeline.py#L1749) |

上表是维护时需要核对的关系，不表示当前代码对每条都执行了完整运行时断言。尤其是 IDs 唯一性、跨组件顺序和事件时机，阅读时应追数据怎样产生，而不能只依赖最终数组的形状。

### 11.20 分层验证与对照设计

下面是后续验证的分层顺序，属于建议的对照设计，本次没有执行。每次对照应保存完整配置和实际停止位置；若开启提前收敛，不同运行走到的网格终点不同，也会改变耗时与误差比较。

| 验证目标 | 对照设计 | 主要查看什么 |
|---|---|---|
| 当前截断方程的积分实现 | 小 n、单卡、dense；与同一方程的独立较高精度实现对照 | H/O 逐元素差异、NFE、实际终点 |
| O 是否被误差控制充分约束 | 固定其他参数，对照 hamiltonian 与 joint | 完整 O 误差、H 端点、耗时；不要只看 I |
| 检查点压缩影响 | 固定网格和 K，对照 dense / COO / rSVD | 实际选中格式、局部压缩误差、最终完整 O 误差 |
| 重放与反向步长影响 | 固定原正向配置与显式 `ckpt_step`，改变 `reverse_max_step` | H 内部/边界误差、O 误差、重算与反向 NFE |
| 非零物理时间公式 | 使用 `t_val≠0` 的独立参考，并包含近简并案例 | 实部/虚部、四次修正；t=0 通过不能代替此项 |
| 多卡与迁移 | 同一输入，对照单卡、多卡固定分片、多卡自适应 | site IDs、实际迁移、完整 O、0 行批次 |
| 内存与重叠收益 | 在相同数值标准下对照同步/异步、预取和槽位 | 总墙钟、实际峰值、等待分解；不能只看压缩率 |
| 长任务与接口边界 | 超过 4096 段、不同窗口、触发重试与取消 | 统计覆盖范围、调度窗口、回调序列、清理结束 |

注意区分“请求 rSVD”与“实际每个检查点使用 rSVD”：候选不满足大小或误差条件时会回退。没有查看实际格式记录，就不能把 dense 回退后的结果称为纯 rSVD 对照。

`reverse_max_step` 还参与前置的自动检查点规划，见 [399 行](pipeline.py#L399)。若没有显式固定 K，需先确认各次运行的 `selected_step` 一致，否则一次对照同时改变了微区间长度和检查点间距，无法只归因于反向细分。

当前仓库已有验证及其范围见 [VALIDATION.md](VALIDATION.md)。它可以证明记录中那些配置的结果，不能替代尚未执行的多卡迁移、长任务或非零时间边界实验。

### 11.21 本章补充术语速查

| 名词 | 在这里怎样理解 |
|---|---|
| RMS，均方根 | 先平方、取平均、再开方；强调整体大小，不等于最大元素 |
| 缩放误差 | 用允许误差尺度除过的误差；比较时必须先看分母定义 |
| 局部误差 / 全局误差 | 一步或一次编码的偏差，与一路传播到最终输出的偏差 |
| 模型截断 | 方程主动只保留部分项；与积分器精度不足是不同来源 |
| 锚点，anchor | 某个流位置上用于启动当前微区间的 H 参考值 |
| 重放，replay | 从保存的 H 重新积分中间轨迹；不必逐项重现原内部计算 |
| 相消，cancellation | 两个接近的浮点数相减后，结果的有效数字可能减少 |
| 别名，alias | 多个对象/变量指向同一底层存储，修改或保留其中一个会影响共享关系 |
| 浅拷贝，shallow copy | 只复制外层容器，内部列表/Tensor 仍可能共享 |
| 暂态峰值 | 构造、复制或替换过程中短暂出现的最高内存占用 |
| 运行快照 | 足够恢复执行的完整状态；通常比这里仅含 H 的检查点内容更多 |
| 观测窗口 | 策略用于判断近期行为的一组测量；本实现的段槽窗口受记录上限影响 |
| EMA，指数移动平均 | 将新观测与上一次平滑值加权合并；这里用来平滑预取准备时间 |
| 墙钟时间，wall time | 主机观察的经过时间，包含可能的等待、提交和调度延迟 |
| 合作式取消 | 工作代码主动检查停止标志并退出，不是强制撤销正在运行的 GPU 工作 |
| 不变量，invariant | 需要跨阶段持续成立的关系，例如每个 site ID 恰好归属一行 O |

COO、rSVD、pinned memory、CUDA stream/event、NFE 等基础名词及算法步骤，继续参见 [优化实现详解](优化实现详解.md)。
