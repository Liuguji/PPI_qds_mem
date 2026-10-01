# 四个优化模块：框架图与流程图

更新时间：2026-09-30。对应当前独立测试函数 `flow_imb_memory_pipeline`。
每个模块提供一张框架图 A 和一张流程图 B，共八张。原总体框架图及三张细节图保留。

- **框架图**说明资源、数据归属及模块之间的关系。
- **流程图**说明处理顺序、条件分支及运行依赖；模块③采用设备执行泳道。
- 统一使用细线外框、CPU 浅蓝、GPU 浅绿、传输缓冲浅橙、编码/判定浅黄。
- 实线箭头表示数据或执行方向，虚线表示控制或依赖。图例不把异步等同于零等待。
- 图中文字已精简；各图均为机制示意，不以形状面积或条长代表实测性能。

[八页 PDF 合集](figures/modules/all_modules_zh.pdf) ·
[八图总览 PNG](figures/modules/modules_overview.png)

## 图片索引

| 模块 | 框架图 | 流程图 |
|---|---|---|
| ① 两层存储优化 | [PDF](figures/modules/01_storage_framework_zh.pdf) · [SVG](figures/modules/01_storage_framework_zh.svg) · [PNG](figures/modules/01_storage_framework_zh.png) | [PDF](figures/modules/01_storage_flow_zh.pdf) · [SVG](figures/modules/01_storage_flow_zh.svg) · [PNG](figures/modules/01_storage_flow_zh.png) |
| ② GPU 算符批量并行演化 | [PDF](figures/modules/02_compute_framework_zh.pdf) · [SVG](figures/modules/02_compute_framework_zh.svg) · [PNG](figures/modules/02_compute_framework_zh.png) | [PDF](figures/modules/02_compute_flow_zh.pdf) · [SVG](figures/modules/02_compute_flow_zh.svg) · [PNG](figures/modules/02_compute_flow_zh.png) |
| ③ CPU–多 GPU 异步流水线 | [PDF](figures/modules/03_pipeline_framework_zh.pdf) · [SVG](figures/modules/03_pipeline_framework_zh.svg) · [PNG](figures/modules/03_pipeline_framework_zh.png) | [PDF](figures/modules/03_pipeline_flow_zh.pdf) · [SVG](figures/modules/03_pipeline_flow_zh.svg) · [PNG](figures/modules/03_pipeline_flow_zh.png) |
| ④ 基于实测成本的自适应调度 | [PDF](figures/modules/04_adaptive_framework_zh.pdf) · [SVG](figures/modules/04_adaptive_framework_zh.svg) · [PNG](figures/modules/04_adaptive_framework_zh.png) | [PDF](figures/modules/04_adaptive_flow_zh.pdf) · [SVG](figures/modules/04_adaptive_flow_zh.svg) · [PNG](figures/modules/04_adaptive_flow_zh.png) |

## ① 两层存储优化

![两层存储优化：框架与流程](figures/modules/01_storage_pair.png)

**图 01A 图注：两层轨迹存储与按段恢复。** 第一层仅保留初始流时间网格上的采样点，
减少长期保存的 H 状态数；第二层对每个采样点的 H4 选择满足重构误差要求的紧凑表示，
H2 保持稠密。编码采样点长期驻留 CPU 内存，反向按需传入 GPU、解压并补算缺失点，
形成有限长度的稠密 H 轨迹。已保存端点直接复用。

**图 01B 图注：采样点的生成、编码选择与恢复流程。** 初始点、固定间隔点和实际最终点
进入采样链路；快照入队后正向可继续推进。编码首先比较 dense 与有效 COO 候选，只有
rSVD 存储下界仍可能胜出时才计算低秩候选，最后选择最小有效载荷并记录恢复元数据。
正向结束后，反向按保存位置恢复采样点及缺失轨迹。

说明：

- N 为完整轨迹点数，M 为保存的采样点数。等距圆点表示索引顺序，不表示流时间等距。
- 格式示例不代表每次运行三种格式都会被选中；候选并排也不表示三种编码并行计算。
- 存储关系只描述轨迹载荷，不包含算符、ODE 工作空间、编码暂存和多段缓冲。
- 采样间隔在运行中固定；未绘入尚在讨论的离线加启动校准选择算法。

## ② GPU 算符批量并行演化

![GPU 算符批量并行演化：框架与流程](figures/modules/02_compute_pair.png)

**图 02A 图注：从逐算符串行执行到多 GPU 批量共享。** Baseline 先独立建立完整 H 轨迹，
再逐 site 完成算符的正向、物理时间和反向演化。优化路径在 GPU 初始化状态，每卡处理
自己的算符批次；一次联合 RHS 内，H 的求导与生成元计算由本地全部算符共享。
正向轨迹生成与算符演化合并，物理时间阶段采用本地批量实数运算，反向结束后仅归约
小型观测量，无需集中完整算符。

**图 02B 图注：批量演化的完整执行流程。** 各 GPU 沿同一外层网格推进动态 H 与本地
算符，只有采样 GPU S 写入采样点。正向终止后，各卡在对角基下批量执行物理时间演化，
直接生成实部与虚部浮点张量，再利用模块③提供的轨迹和模块④维护的分配完成反向。
各卡生成局部观测量，R 汇总后返回 CPU，最终 H 由 S 返回。

说明：

- 图中的局部算符下标区分所属 GPU，不表示各卡重复处理相同 site。
- 动态 H+O 积分、逐步轨迹重锚定和实虚分离本身在动态 baseline 中已有。
- 实部、虚部两组 float32 与 complex64 的元素载荷相当，不能宣称仅凭分离表示存储减半。
- 当前测试函数默认 H-only 误差控制，baseline 默认联合状态误差控制；这是独立的数值
  策略差异，论文性能比较需要说明。本组图没有将它混作四模块的纯性能收益。
- 图中采用当前函数的“阈值达到或网格耗尽即结束正向”路径；网格耗尽不意味着已经收敛。

## ③ CPU–多 GPU 异步流水线

![CPU–多 GPU 异步流水线：框架与泳道](figures/modules/03_pipeline_pair.png)

**图 03A 图注：分层缓冲和独立复制路径。** CPU 普通内存保存编码采样点，pinned 缓冲
承担 D2H/H2D 中转。正向采样 GPU S 使用独立编码与回传流；反向 GPU R 在同一计算流
顺序执行采样点解压、H 重算和本地算符演化。独立 D2D 流向其他 GPU 分发轨迹，各卡
保留有限的当前段和后续段，并仅依据本地算符及轨迹就绪依赖推进。

**图 03B 图注：可行稳态下的执行与传输重叠。** R 按段串行执行解压、H 重算和本地
算符反向；D2D 在 H-ready 后按目标卡顺序发送，同时可与 R 的算符计算重叠。CPU/H2D
提前准备后续采样点；其他 GPU 在当前段算符计算期间接收后续轨迹，轨迹提前就绪时
可连续推进。底部列出采样点不足、段额度回压、目标卡数据未就绪和迁移对齐等条件性等待。

说明：

- S、R 为角色，可能是同一张卡；图中 GPU 1/2 仅用于展示多卡依赖，不固定 GPU 总数。
- 泳道按设备执行顺序绘制，CPU 行汇总暂存/H2D 路径，不表示 DMA 由 CPU 执行。
- 段 j、j+1、j+2 按反向消费顺序编号，不表示流时间递增。
- D2D 的两个相邻小块代表同一源发送流按序复制给两张目标卡，不表示两个并行源发送流。
- R 的解压/H/O 处于同一计算流，不画成同卡三个计算流彼此并行。
- 主图是无数据饥饿时的一种合法机制示意，未使用计时刻度，不是实测性能图或零空闲保证。
- 现有代码采用直连分发，没有绘入链式 relay，也没有绘入常规逐段全卡屏障。

## ④ 基于实测成本的自适应调度

![自适应调度：框架与决策流程](figures/modules/04_adaptive_pair.png)

**图 04A 图注：全 GPU 观测、成本建模与任务分配。** CPU 调度器按段采集各卡算符耗时、
RHS 次数以及 R 的解压/H 重算负担，并建立每卡固定成本和算符增量成本模型。整数分配
以降低最慢卡预测周期为目标；算符可在任意参与 GPU 间迁移，状态与 site 映射共同更新。
预取提前量和稠密段容量根据对应的实测周期、等待及显存限制调整。

**图 04B 图注：连续确认和成本约束下的重分配。** 每段结束更新模型后，生成满足显存
约束的候选分配。只有连续两段均确认收益、且预计节省时间覆盖额外边界等待、算符复制、
重建和安全余量时，才请求共同流时间边界；到达后重新验收，成立则迁移差额算符，否则
取消迁移并继续原分配。普通段保持独立推进。

说明：

- 式中 b_g 为本卡算符数，F_g 为预测 RHS 次数，a_g/c_g 为每 RHS 固定/增量成本。
- R 的预测周期额外包含解压和 H 重算，独立复制成本作为流水线周期下界处理。
- 初始成本形状借助理论先验，随后用实测校准；图中没有将先验写成恒定精确比例。
- R 固定为输入 GPU 列表第一卡，调用者决定可用卡数；不宣称已实现自动选择最优卡数。
- 正向回传队列容量启动时固定；预取提前量和稠密段容量是不同的控制对象。
- 流时间上限与网格在启动时确定，未绘入运行中扩展网格或调整采样间隔。

## 排版与维护

- 论文优先使用单图 PDF（字体嵌入）或 SVG（文字已转为轮廓）；建议跨双栏排版。
- PNG 用于预览、PPT 和快速插入。成对预览图仅供对照，正式排版使用单图文件。
- 合集 PDF 共八页，顺序为 01A、01B、02A、02B、03A、03B、04A、04B。
- 统一图源：[render_module_figures.py](scripts/render_module_figures.py)。
- 新图沿用既有调色板和基本绘图元素，采用单独的中文字体子集，不覆盖原图字体。
- 只修改文档与绘图资源，没有修改模拟实现、baseline、实验参数或正在执行的测试。

重新生成（`qds_venv_torch` 环境）：

```bash
python test_memory_pipeline/scripts/render_module_figures.py
python test_memory_pipeline/scripts/render_module_figures.py --module storage
```

单模块参数还支持 `compute`、`pipeline`、`adaptive`。完整重建会更新八页 PDF 合集。
