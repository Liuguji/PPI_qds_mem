# flow_imb_memory_pipeline 学习副本

本次工作的完整技术报告：[非零时间显存优化报告（2026-11-04）](非零时间显存优化报告_20261104.md)，
包含实现原理、三种实验口径、显存与精度结果、全部异常轮次、统计修正和复现命令。

2026-11-04 更新：按非零物理时间重新评估优化，所有后端均保留和积分 O2/O4 的实部、虚部。
新增显式 `ode_backend='lowmem'`，评估 RK 工作区优化，不依赖零虚部分量。
已实现并在 A100 上对照实验的优化见
[RHS 与峰值显存实验](RHS_MEMORY_OPTIMIZATION.md)。默认 `rhs_backend='optimized'`；
`reference` 保留原计算和状态布局，`compiled` 与 `fused` 为显式可选后端。
2026-11-05 新增 `rhs_backend='axis_tail'`：连续 O4 使用按轴矩阵乘法直接累加后四项，
非连续或空批量输入回退 `optimized`。该可选后端用于 no-grad 积分，保留全部实虚部，
允许浮点舍入差异；默认后端仍为 `optimized`。
`ode_backend='lowmem'` 已集成两端点、显式终点边界下的全部未用中间插值跳过。
组合测试与适用范围见 [49 格点组合测试](49格点算子与求解器组合测试_20261105.md)。
随后已将终点专用入口与 H-only 误差缩放接入 lowmem：取消局部 `[2,N]` 输出区，
H-only 仅生成 H2/H4 的缩放工作缓冲，joint/自定义范数保留通用缩放。
49 格点单次反向的消融、逐阶段峰值和同一峰值时刻账本见
[消峰一、二显存明细](49格点消峰一二显存明细_20261105.md)。本轮未执行完整正反向测试。
以下“算法语句保留”的提取说明属于历史快照；原版已独立存档，`SOURCE_MAP.json`
继续保留原始溯源，不会为通过旧哈希检查而改写。

学习入口：[十次学习计划与阅读笔记](学习计划.md)。核心模块及配套工具、测试源码已补充中文教学注释，当前核心函数位置见 [CODE_INDEX.md](CODE_INDEX.md)。

主流程详解：[pipeline.py 详细实现讲解](pipeline实现详解.md)，按执行顺序解释参数与检查点规划、状态变化、正反向积分、线程消息、调度清理和返回结果，包含完整小例与源码位置。

优化专题：[优化实现详解](优化实现详解.md)，逐项说明批量计算、检查点与重算、COO、rSVD、异步传输、预取和多 GPU 调度，包含源码位置、术语解释、参数与验证边界。

内存分析：[49 格点的逐项计算与优化比较](MEMORY_N49.md)，包含 RHS、dopri5 中间张量、CPU 检查点、分卡/分批预算，以及[纯算术计算器](tools/memory_estimate.py)。这是源码估算，尚未执行 49 格点完整积分。

四格点 H/O 逐步记录脚本：[tests/matrix_trace.py](tests/matrix_trace.py)。它在独立测试进程包装现有求解器，记录外层流网格端点、物理时间演化后状态、H 重放和反向 H 锚点，输出完整 NPZ/JSON/CSV、中文报告和可逐步查看的矩阵热图。H4/O4 可展开为 16×16，或固定两个指标查看 4×4 切片。该测试需要 CUDA；采集引入同步开销，不能作为性能基准。

```bash
python flow_imb_memory_study/tests/matrix_trace.py \
  --output flow_imb_memory_study/validation_results/n4_matrix_trace
```

测试固定 n=4、l=0～1 的 21 点、物理时间 t=0.3，另用 t=0 往返和独立 SciPy float64 参考验证。脚本仅在数值断言通过后生成报告；具体运行结果以输出目录为准。

2026-10-14 已在 lab A100 上运行通过：交互矩阵查看器（历史归档）、中文变化记录（历史归档）、完整数组（历史归档）。保存了 42 个 H/O 状态和 16 次 H 重放；t=0 的完整算符往返最大绝对误差为 1.049e-5，独立 SciPy 对照通过，开启记录与关闭记录的结果相同。短网格的 H2 非对角项从 0.2 降到 0.07356，尚未达到对角化停止阈值。

2026-10-15 注释更新：以下提取说明与验证记录描述原始快照；当前核心模块及配套源码已补充学习注释，文本不同于原始哈希。`SOURCE_MAP.json` 保留原始来源和提取行范围，快照核对会报告这一预期差异，详见学习笔记末尾。

这个目录从当前工作区的 `flow_imb_memory_pipeline` 出发，收集运行所需的项目内代码。可以整目录复制到其他位置学习或实验，不需要导入原项目的 `core`、`models` 或大型 copy 文件。

提取保留了当前未提交的源码修改，不是只复制 Git 的 HEAD。具体提交、源文件 SHA256、每段原始位置和目标位置见 [SOURCE_MAP.json](SOURCE_MAP.json)。原始代码作者与许可说明保留在 [SOURCE_NOTICE.txt](SOURCE_NOTICE.txt)。

## 文件和阅读顺序

| 顺序 | 文件 | 读什么 |
|---|---|---|
| 1 | [pipeline.py](pipeline.py) | 主流程；末尾同名函数是公开重试包装器，前面的长函数是流水线主体 |
| 2 | [torch_flow.py](torch_flow.py) | 掩码、对角/非对角分解、二次与四次缩并、生成元 η |
| 3 | [operators.py](operators.py) | H 与本卡算符初始化、对角基物理时间演化、CDW 密度与不平衡度 |
| 4 | [checkpoint_compression.py](checkpoint_compression.py) | dense/COO/rSVD 编解码、误差验收、后台编码和 D2H 写入 |
| 5 | [memory_pipeline_devices.py](memory_pipeline_devices.py) | 参数字典直接构造 GPU H，以及 GPU 拓扑检测 |
| 6 | [memory_pipeline_scheduling.py](memory_pipeline_scheduling.py) | 成本模型、整数分配、两段观测确认、迁移成本和收益判断 |

[CODE_INDEX.md](CODE_INDEX.md) 列出核心模块中全部顶层函数、嵌套函数和类方法的位置，便于从调用点跳到定义。三个配套模块在提取时整文件原样复制；copy 文件只提取所需的 14 个定义（包括同名主体和包装器）。

当前学习版已为目录下的核心模块、包入口、`tools/` 与 `tests/` 源码补充中文教学注释，说明模块职责、函数输入输出、张量形状、关键算法和验证边界；原有算法语句与 docstring 保持不变。历史验证结果和 `tested_sources/` 中的归档源码保留当时版本。代码索引的学习副本行号随注释更新，`SOURCE_MAP.json` 继续记录最初提取的文本位置与哈希。

## 依赖关系

```mermaid
flowchart TD
    API[公开 flow_imb_memory_pipeline 包装器] --> IMPL[流水线主体]
    API --> ERR[非有限算符异常与 joint 重试]
    IMPL --> TF[torch_flow：η 与缩并]
    IMPL --> OP[operators：初始化、时间演化、密度]
    IMPL --> CP[checkpoint_compression：后台检查点]
    IMPL --> DV[memory_pipeline_devices：设备拓扑]
    IMPL --> SC[memory_pipeline_scheduling：负载均衡]
    OP --> DV
    TF --> NP[NumPy 与 PyTorch]
    OP --> NP
    CP --> PT[PyTorch]
    DV --> PT
    IMPL --> ODE[torchdiffeq]
    IMPL --> PS[可选 psutil：主机内存预算]
```

标准库的线程、队列、future、dataclass、统计和子进程工具由 Python 提供。设备检测可调用 `nvidia-smi`；不可用时按原逻辑报告拓扑未知。第三方库列在 [requirements.txt](requirements.txt)，没有把这些库的源码复制进来。

## 主体内部怎么读

1. **输入与配置**：检查 GPU、构造 `dl_list`、确定容差和检查点间隔。`l` 是流时间，`t_val` 是物理时间。
2. **ODE 右端**：先看 `_operator_rhs`、`_h_rhs`，再看正向/反向 RHS 工厂、`_hamiltonian_norm`、`_solve`。
3. **正向联合积分**：每卡保存自己的 H 和局部算符批次，采样负责人把 H 送入 `CheckpointWriter`。
4. **物理时间演化**：调用 `_time_evolve_memory_batch_real`，沿用项目已有截断公式。
5. **反向计划与预取**：确定重放区间、检查点缓冲和稠密轨迹段的在途限额。
6. **生产者和消费者**：看 `_producer`、`_transfer_worker`、`_consume_operator_segment`、`_operator_worker`、`_completion_worker`，理解 H 重算、D2D 传输、算符反向积分和完成事件。
7. **调度和收尾**：观察段缓冲调整、算符迁移、异常清理，再看密度归约、最终输出与 telemetry。
8. **公开包装器**：末尾先把主体保存成 `_flow_imb_memory_pipeline_impl`，再定义同名入口。启用算符有限值检查且发生指定异常时，整个运行从头用 joint 模式重试一次。

反向每个区间都从右端 H 重新锚定，区间内积分得到的 H 不传给下一次 solve。默认误差控制仅读取 H，有限值检查默认关闭；这些配置与原源码相同。研究精度时需要收紧容差、加密网格，并使用原项目的串行动态基线或独立参考验证。

## 使用方式

在这个目录的父目录运行，使用你为项目配置的 Python 解释器：

```bash
python -m flow_imb_memory_study
```

这个命令仅展示参数。显式启动小规模 CUDA 示例：

```bash
python -m flow_imb_memory_study --run --gpu-ids 0
```

示例使用 4 个格点、短网格和 dense 检查点，方便跟踪流程；它不保证对角化收敛，也不是性能基准。完整流水线需要支持 CUDA 的 NVIDIA GPU，不能在 CPU 或 Apple MPS 上运行。

也可以直接调用：

```python
from flow_imb_memory_study import flow_imb_memory_pipeline

result = flow_imb_memory_pipeline(
    n=4,
    hamiltonian=dict(dim=1, dis_type='linear', d=2.0, J=0.2, delta=0.1),
    gpu_ids='0',
    t_val=0.3,
    check_operator_finite=True,
)
```

若你已经有 H2/H4，传入含 `H2_spinless`、`H4_spinless` 属性的对象即可，原数组不会重新采样。参数字典和数组两种输入路径都已包含在这个目录中。

## 提取时做了什么调整

- 所选函数、类、嵌套函数及算法语句保留原样，只把三个 `from ..模块` 导入调整成包内的 `from .模块`。
- 将 Torch 底层函数和算符函数拆到独立文件，在主体中补上对应导入。
- 保留同名包装器、`functools.wraps`、主体别名和非有限算符异常。
- 没有复制原大模块中仅供旧 JAX 分支使用的导入、线程环境初始化等副作用；本学习包也不强制修改全局线程数。计时时应自行统一线程配置。
- `dyn_exact` 的调用不属于这条运行依赖链；此入口实际使用的是已提取的 `_time_evolve_memory_batch_real`。旧版 `flow_imb` 和 `flow_imb_baseline_dynamic` 也不被该入口调用，所以没有加入运行包。

原项目的验证入口仍在 `test_memory_pipeline/scripts/`，包括 `smoke_test.py`、`baseline_test.py`、`compression_test.py` 和异步流水线测试；它们是外部验证材料，不是这个函数运行时的依赖。

本学习包已在 lab 的单张 A100 上通过源码核对、CPU 检查、10 个 GPU 场景及独立 SciPy 数值对照。详见 [验证记录](VALIDATION.md)。

## 完整性检查与来源

Python 标准库逐段文本和哈希检查：

```bash
python flow_imb_memory_study/tools/verify_snapshot.py
```

Python AST 和可选 CPU 运行检查：

```bash
python -m flow_imb_memory_study.verify_extraction
python -m flow_imb_memory_study.verify_extraction --runtime
```

也可直接运行 `python flow_imb_memory_study/verify_extraction.py`：默认检查只使用标准库，不会导入 NumPy 或 PyTorch。模块形式会先加载包入口，因此需要 NumPy。

默认检查语法、模块全局引用、包内导入、目标哈希及与原源码的 AST 一致性；`--runtime` 再检查独立导入、CPU 缩并、t=0/CDW、压缩还原和重试包装器。移动整个目录后可加 `--skip-source` 跳过原项目来源比较；六个提取模块的哈希仍然检查。若有意修改学习副本，哈希一致性检查会提示变化，这是预期行为。

提取脚本 [tools/extract.py](tools/extract.py) 使用 Python AST 定位定义、保留源代码原文，并拒绝覆盖已经存在的六个学习模块。核对它能否重新生成一致的代码：

```bash
python flow_imb_memory_study/tools/extract.py --check
```

新目录提取可用 `--output 新目录`。学习目录不再需要 Ruby。

GPU 检查 [tests/gpu_smoke.py](tests/gpu_smoke.py) 改编自原项目的 smoke test，直接导入学习包，用独立的 SciPy float64 积分结果对照 H 和算符：

```bash
python flow_imb_memory_study/tests/gpu_smoke.py --gpu-ids 0 --output gpu_result.json
```

该测试需要 SciPy，检查零时间往返、非零时间演化、同步/异步传输、检查点边界、RK4 和异常清理。长期反向稳定性、多 GPU 迁移及性能需要另行测试。

一次运行全部检查并保存环境、源码哈希和日志：

```bash
python flow_imb_memory_study/tests/run_lab_validation.py --gpu-ids 0
```

此次实际执行的检查和环境限制见 [VALIDATION.md](VALIDATION.md)。

## 较大规模与 GPU 监控

[tests/scale_monitor.py](tests/scale_monitor.py) 运行全部格点的算符，按秒采集 GPU 利用率、显存读写活动率、显存占用、功耗、温度和时钟，同时保存本进程 CPU 使用率与内存。

```bash
python flow_imb_memory_study/tests/scale_monitor.py \
  --n 30 --grid-points 2001 --lmax 10 \
  --output flow_imb_memory_study/validation_results/lab_n30_dense_20261013
```

默认模型为一维线性势链，d=1、J=1、delta=0.1；流网格均匀覆盖 0～10，间隔 0.005；物理时间 t=0 用于往返检查。输出包含配置、进度 JSONL、监控 CSV、结果 JSON 和可选 Matplotlib 曲线。GPU 利用率是整张设备的忙碌时间比例，不是 SM/warp occupancy；显存读写活动率也不等同于带宽达到峰值的比例。

该 n=30 实验已实际运行完成：总耗时约 105.5 分钟，GPU 平均利用率 97.3%，设备显存峰值约 15.6 GiB。但完整算符往返最大绝对误差约 5.98e4，数值验证失败；I(0) 接近 1 无法排除其他算符系数的严重误差。详见 [验证记录](VALIDATION.md) 和 监控曲线（历史归档）。

## 正向终点快照

`save_forward_to` / `resume_forward_from` 可省去重复正向积分；`forward_only=True` 保存后退出。
使用方法与验证范围见 [正向快照与反向验证](../test_memory_pipeline/FORWARD_SNAPSHOT.md)。

恢复默认采用 `snapshot_mode="equivalent"`，沿用并校验原配置，比较六分量入口和全部最终系数。
正式验收设置 `require_snapshot_reference=True`；完整流程首次需在保存快照后继续反向以建立参考。
