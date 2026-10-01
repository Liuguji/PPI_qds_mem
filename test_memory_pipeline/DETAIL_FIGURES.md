# 测试函数的三张设计细节图

更新时间：2026-09-24。三图对应当前 `flow_imb_memory_pipeline` 的机制；第三图展示
以 GPU R 为主线的设备执行泳道和条件性等待，未确认的时长单独标注。三图沿用
[总体框架图](FRAMEWORK.md) 的细线外框、CPU 浅蓝、GPU 浅绿、传输缓冲浅橙和编码浅黄。
图为机制示意，不使用虚构的性能测量值；PDF 嵌入字体，SVG 文字转轮廓。

## 1. 两层压缩存储

![两层压缩存储](figures/memory_pipeline_storage_layers_zh.png)

[PDF](figures/memory_pipeline_storage_layers_zh.pdf) ·
[SVG](figures/memory_pipeline_storage_layers_zh.svg) ·
[PNG](figures/memory_pipeline_storage_layers_zh.png)

**图注：两层存储优化及按需恢复。** 第一层沿初始流时间网格选取 H 采样点，以减少
长期保存的状态数；第二层对单个采样点的 H4 选择稠密、COO 或 rSVD 表示，保留 H2
及恢复所需的格式信息。编码结果经异步 D2H 存入 CPU；反向预取到 GPU 后先解压，
再补算采样点之间缺失的 H，形成短段轨迹。

- `H(ℓ_i)` 表示第 i 个网格点的完整 H，与 H2/H4 的二阶、四阶张量下标不同。
  等距图标只表示网格点顺序，不表示实际流时间等间距。
- N 为实际正向轨迹点数，M 为保存的采样点数；`B_H` 为单个稠密 H 的载荷字节数，
  `B_k` 为第 k 个编码采样点的张量载荷。图底公式不包含 Python 元数据、暂存、
  ODE 工作空间和短段轨迹，不能直接作为进程峰值内存。
- 三种候选并列展示的是表示方式。当前实现先比较 dense/COO；rSVD 存储下界无法
  胜出时跳过，否则才计算低秩候选。有效压缩候选须满足重构误差约束；最终选最小
  有效载荷，dense 始终是回退选项。COO 存平坦索引与数值，rSVD 还保留结构项。
- 只恢复未保存的轨迹点，已保存的端点直接复用；当前采样位置在启动时确定，
  不应从此图推断为运行中按带宽重新选择采样位置。

## 2. 物理时间演化的实虚部分离

![物理时间演化与实虚部分离](figures/memory_pipeline_physical_real_imag_zh.png)

[PDF](figures/memory_pipeline_physical_real_imag_zh.pdf) ·
[SVG](figures/memory_pipeline_physical_real_imag_zh.svg) ·
[PNG](figures/memory_pipeline_physical_real_imag_zh.png)

**图注：GPU 本地批量物理时间演化及分离表示。** 每张 GPU 使用自己的最终 H 和
本地算符批次，共享相位因子与相互作用相关系数，直接计算实部和虚部四组 float32
张量。四组结果进入后续 H 与算符联合反向积分，实部和虚部共用当前 H 的生成元。

- `b_g` 为该 GPU 的本地算符数。二阶张量形状为 `(b_g,n,n)`，四阶为
  `(b_g,n,n,n,n)`；虚部与实部形状相同。
- 当前函数直接返回 `(O2_real, O4_real, O2_imag, O4_imag)`，实部复用输入空间。
  图中的分叉表示直接生成两组结果，不是先分配复数 batch 再转换。
- `O2_imag=0` 是当前项目保留的二阶 cos 演化约定，不是任意算符物理演化的普遍结论。
  其余截断公式也沿用项目实现。本图不额外宣称这些近似等于通用精确海森堡演化。
- 两组 float32 与同形状 complex64 的元素存储量相当；收益在于实数计算路径与输入
  空间复用，不能宣称仅凭实虚分离就使算符存储减半。
- 图中的 i 只用于数学表示；实际存储张量中没有复数元素。当前 H、生成元为实值，
  算符 RHS 对 O 线性，因此实部和虚部分别计算导数，共同进入一个联合 ODE 状态。

## 3. 反向流：以 GPU R 为主线的执行与传输

![反向任务分配和时间泳道](figures/memory_pipeline_reverse_schedule_zh.png)

[PDF](figures/memory_pipeline_reverse_schedule_zh.pdf) ·
[SVG](figures/memory_pipeline_reverse_schedule_zh.svg) ·
[PNG](figures/memory_pipeline_reverse_schedule_zh.png)

**图注：以 H 重算 GPU 为主线的多 GPU 反向流水线。** 中央突出 R 的计算泳道，
按“解压 → H 重算 → 本卡算符反向”逐段展开。上方为 CPU 暂存与 H2D，下方为
D2D 路径和其他 GPU 的算符计算。独立复制流允许传输与计算重叠；灰纹与问号标注
启动等待、可能的主机衔接、缓存回压和数据等待。该图按当前代码的依赖绘制一种
合法执行时序，**不是主机调用计时图，也不是实测 GPU 时间线**；没有时间数值刻度，
条长及等待宽度不代表测量结果。

### 如何沿 GPU R 主线读图

- 首个 checkpoint 的 H2D 完成后才启动反向工作线程。后续 CPU 预取可与 GPU 工作
  重叠，但槽仍被使用时预取线程会等待；不能将该 CPU 等待直接等同于 GPU 空闲。
- R 的解压、重算与本卡反向在同一个计算 stream 上串行。H 重算提交后记录
  `H-ready` event，并立即把本卡 O 放入该 stream；独立发送线程在设备端等待 event
  后按固定 GPU 顺序提交 D2D。R 不执行 `done.synchronize()`，也不等待 D2D 提交或完成。
- 每卡有独立完成观察线程等待 O 的 CUDA event，再释放本段引用并记录指标；观察线程
  不阻塞下一段的算符提交。R 的下一段仍由同一 compute stream 保持解压→H→O 顺序。
- D2D 的两行表示 `R → GPU 1` 和 `R → GPU 2` 的传输路径。当前源端共用一个
  `send_h` stream，按代码中的设备遍历顺序发送；各目标有自己的复制 stream。
  两行不表示 R 有两个并行发送 stream。更多 GPU 同理，图中三张卡只作示例。
- 当前没有画 `R→GPU1→GPU2` 的链式路径：中继 GPU 仍需保留轨迹完成本卡 ODE，不能
  在转发后释放全局 segment credit；多跳复制也不保证比 NVLink 直连更快。
- 非 R GPU 的本卡算符状态与对应轨迹均就绪后才能继续。队列空时线程等待；任务已
  收到但复制未完成时，计算 stream 等待该轨迹事件。轨迹先到时可缓存多段。

### 等待、缓存与重叠的表示

- **实线灰纹**：反向启动时先等待首点 H2D；非 R 卡还需等待首段 H 重算和 D2D。
  表示该阶段尚无反向计算可执行，不是对 GPU 其他进程的空闲测量。
- **①? 提交开销**：H-ready 后由 CPU 线程提交本卡 O 和 D2D；事件依赖不要求 CPU
  等 H 完成。提交调用是否在 GPU R 上暴露为可见间隙、间隙多长，需要设备时间线测量，
  不能画成必然等待。
- **②? 缓存回压**：图用两个稠密段额度举例。R 完成本卡段 1 时，GPU 2 仍在处理
  段 0，两个额度尚未归还，因此 R 暂停段 2 的生产。GPU 2 完成段 0 后释放额度，
  R 即可继续，**无需等 GPU 2 完成段 1**。若槽容量更大或慢卡更早完成，此等待消失。
- **③? 数据等待**：图示 GPU 1 完成段 0 时，段 1 尚未传完，只暂停 GPU 1 的计算；
  R 和 GPU 2 仍可执行各自任务。CPU 队列迟到也可能造成类似空隙，图中不展开。
- **轨迹提前到达**：段 2 在 GPU 1/2 当前段结束前到达，可以留在当地显存，下一段
  再消费。同卡多个轨迹段共存受段额度和显存预算约束，不能无限积压。
- **复制与计算重叠**：D2D 可覆盖在 R 本卡反向和其他卡当前段反向中。H2D 先把
  后续采样点放到编码槽；若预取不足，R 在解压前仍需等采样点，本图选取预取充分的示例。

段 0/1/2 按反向处理顺序编号；不是流时间递增顺序。R 的 H 重算是真实计算任务，
不能画成 R 的空闲。复制泳道的空白只表示该流未画任务，不表示整个 GPU 没有工作。
各卡 ODE 内部的小步、主机衔接以及最终收尾未逐项展开。

### 自适应迁移与不确定项

底部保留“实测 → EMA → 整数分配 → 共同边界 → 迁移”的机制。只有预测有迁移收益
才暂停更后段生产，让各卡运行至共同流时间边界；快卡可能等慢卡，随后迁移算符和
site 编号。主时间图展示未触发迁移的阶段，不再画每段固定的“等段边界”。

全部彩色条和灰纹宽度都是机制示意。现有主机时间戳不能直接当作 GPU kernel/DMA
时间线；①/②/③ 的实际发生频率、持续时间、传输重叠比例与 SM 利用率尚需设备
时间线测量。问号表示具体发生情况与时长不确定，代码中的依赖关系是已确认的。
本次只更新图与说明，没有新增模拟或改变调度代码。

## 图源及实现对应

在仓库根目录、`qds_venv_torch` 环境运行：

```bash
python test_memory_pipeline/scripts/render_detail_figures.py
# 或仅更新其中一张：--figure storage / physical / pipeline
```

- [细节图源](scripts/render_detail_figures.py)：只绘图，不运行模拟。
- [压缩实现](../code/core/checkpoint_compression.py)：`encode_checkpoint`、
  `decode_checkpoint`、`CheckpointWriter`。
- [测试函数实现](../code/core/diag_routines/spinless_fermion%20copy.py)：
  `_time_evolve_memory_batch_real`；测试函数中的 `_stage`、`_prefetch_worker`、
  `_producer`、`_operator_worker`、`_consume_operator_segment`、`_rebalance_operator_batches`。

三图已核对上述代码路径；第三图采用以 R 为主线的 GPU 执行泳道，
条件性等待及未测量时长分别标注。
解除逐段全卡屏障及 R/D2D 独立派发由 [短测试](results/async_reverse.json) 和
[事件派发测试](results/event_dispatch_dependencies.json) 验证：
人为拖慢一张卡时，R 和另一消费者仍可进入下一段。这证明独立性，不代表无等待。
