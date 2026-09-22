# 联合流方程与 CPU 采样点实验

入口是 `code/core/diag_routines/spinless_fermion copy.py` 中独立的
`flow_imb_memory_pipeline(...)`。正式 `flow_imb` 未修改，也不会被这个函数调用。

当前待讨论和待实现事项见 [`TODO.md`](TODO.md)，自适应调度的数学模型见
[`ADAPTIVE_DESIGN.md`](ADAPTIVE_DESIGN.md)。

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

baseline 按输入网格端点重锚定，未使用测试函数的反向细分机制；过宽的输入区间仍可能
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
测试函数保留算符批处理和双 GPU pipeline，新增 CPU 检查点的 COO/rSVD 压缩；没有磁盘 checkpoint。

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

1. 校验 CPU 输入数组和流时间网格，然后将活动的 H2/H4 以及全部初始密度算符
   直接创建在算符 GPU 上。CPU 只保留输入的 NumPy 数据和初始 checkpoint。
2. 在算符 GPU 上，每个相邻 `dl_list` 区间调用一次 ODE，联合积分
   `(H2, H4, O2_batch, O4_batch)`。每次 RHS 求值都从当前 H 计算 eta。
3. 每隔 `ckpt_step` 个输入网格区间保存 H，保留初始点和最终点。H2 保持稠密，H4 按
   检查点选择 dense/COO/rSVD；CPU 长期保存编码后的数据。默认使用有界 pinned CPU
   队列异步 D2H，CPU 压缩使用一个有界后台 worker。`async_checkpoint_d2h=False`
   可退回同步 D2H 对照；CPU 编码仍可以后台执行。
4. 在 GPU 上执行项目已有的对角基物理时间演化；反向状态将算符实部和虚部分开。
5. 重算 GPU 按逆序读取 CPU 采样点，正向重建一个区间；算符 GPU 使用重建的
   **右端点**作为每个反向小步的 H 初态，联合积分 `(-dH, -dO)`。
6. 在 GPU 上计算密度和 imbalance，结果以 NumPy 数组/标量返回 CPU。
   `return_operators=True` 可额外返回正向和反向算符，默认关闭以避免大规模输出复制。

`gpu_ids='0,1'` 的第一张卡负责重算，第二张卡负责正向联合积分、物理时间演化和
反向联合积分。反向阶段，下一段重算与当前段联合积分重叠。`gpu_ids='0'` 可在单卡运行。
当前一个实例使用一张或两张卡，不会自动使用四张卡。

单卡模式下 `device_h == device_n`。重算、反向演化和预取使用不同 CUDA stream，
但它们共享同一张 GPU；能否完全重叠取决于 GPU 资源占用。当前实现不把反向联合积分
得到的 Hamiltonian 用作下一个小区间的输入，而是每个小区间都从重算轨迹的右端点重新锚定。
反向积分得到的 Hamiltonian 只用于端点误差检查。

多个 mini-batch 在同一个正向网格区间都从相同的 H 开始，第一批的 H 终态作为下一步
和 CPU 采样点。`batch_size` 限制 ODE 中间变量规模；全体算符的当前状态仍常驻算符 GPU。
默认 `batch_size=n`，所有算符在同一批中。

## 反向精度：重锚定与积分器内部子步不同

缩小 RK4 内部子步不能消除反向 Hamiltonian 对数值误差的放大。早期实验中，
`n=16` 的 `I(0)` 接近 1，但算符张量误差超过 `1e9`，因此不能只检查 imbalance。

当前默认使用误差控制的 `dopri5`。重算时会细分过宽的输入网格区间；反向积分在
**每个细分端点重新设置 H**，算符状态连续传递。检查点间距仍按原始输入网格计数，
细分轨迹只在当前/待处理区间的 GPU 缓冲中存在。

- `reverse_max_step=None`：取 `1 / (4 * spectral_span(H2_initial)^2)`，
  根据近对角化时四阶项的衰减率估计锚点间距。这是启发式选择，不是完整稳定性证明。
- 每个反向小步实际检查 H 左端点误差，按 `atol + rtol * max(abs(H_left), abs(H_right))`
  逐元素缩放。超过 100 或遇到非有限值会抛出异常，阻止返回已经失效的结果。
- `reverse_max_step` 可手动减小，检验锚点加密后的结果是否收敛。
- `solver='rk4', substeps=32` 可用于对照；固定 RK4 不使用 `rtol/atol` 控制局部截断误差，
  这两个参数仍用于反向端点检查。
- `replay_max_points=1024` 限制每段重建轨迹的点数。超限会提示缩小 `ckpt_step` 或加密
  `dl_list`，不会静默分配无限增长的区间轨迹。

`converged` 按 H2 非对角元判断，H4 非对角元仅作为诊断输出。`qmax` 是输入网格点数上限，最多进行
`qmax-1` 个正向网格区间。未收敛的短测试会标记 `converged=False`；其物理时间结果
不能作为完整对角化模拟的精度证明。

## 检查点压缩与设备选择

`checkpoint_compression` 默认 `auto`，支持 `dense`、`coo`、`rsvd`、`auto`。
仅压缩 H4；H2 始终使用稠密 float32。auto 优先接受足够小且通过误差检查的 COO，
否则尝试随机化低秩，仍不满足就保存稠密数据。显式 coo/rsvd 也会回退，避免为了
压缩而放宽误差或保存比原始张量更大的结果。

- COO 保存展平索引和值，通常采用 int32 索引，超出索引范围时使用 int64。
  `compression_eps=1e-8` 控制筛选阈值；密度/交换项精确保留。eps=0 只删除精确零。
- rSVD 使用局部随机数生成器、随机投影、QR、幂迭代和小矩阵 SVD，是真正的随机化
  SVD，不调用分支 11 的“完整 SVD 后截断”路径。秩从最多 8 开始增长，受
  `compression_max_rank=64` 和实际存储收益限制。`compression_oversample=8`、
  `compression_niter=1`、`compression_seed=42` 可调，不改变全局 Torch RNG。
  解码时精确恢复密度/交换项；输入满足费米子禁止指标零掩码时，解码也保持该零掩码。
- 每个候选实际解码，并要求逐元素满足
  `abs(H4 - decoded) <= compression_atol + compression_rtol * abs(H4)`，
  默认 `compression_atol=1e-8`、`compression_rtol=1e-6`。
  `compression_min_savings=0.05` 要求整个 H2/H4 记录至少节省 5% 的张量字节。
  局部重建界限不是动力学误差保证，仍需完整算符往返与网格收敛验证。

`compression_device` 支持：

| 值 | 写入路径 |
|---|---|
| `cpu` | 稠密 H 回传 CPU，后台压缩 |
| `gpu` | 算符 GPU 压缩，编码数据回传 CPU |
| `recompute` | H 传到重算 GPU 压缩，编码数据回传 CPU |
| `auto`（默认） | 优先在算符 GPU 做 COO；首次需要低秩时，测量 CPU/算符 GPU/重算 GPU 编码及回传耗时，并缓存选择 |

自动选择仅是一次局部测量，不代表并发整段运行的全局最优；首个低秩检查点的特性也
不代表全部轨迹。校准计入总耗时并单独记录，常规传输统计与校准传输分开。
初始检查点直接使用已有 CPU 输入编码，不产生额外 GPU 回传。

`compression_queue_size=2` 分别限制待完成 D2H 记录和待完成 CPU 编码任务；队列满时
等待，防止密集采样造成无界积压。长期记录使用普通 pageable CPU 内存，不把整条轨迹
锁在 pinned 内存。工作线程和传输缓冲在正常结束或异常退出时回收。

当前只压缩长期检查点，活动 H、算符和重建段仍为稠密张量。压缩不会修改正在正向
积分的 H；H2-only 停止规则不变。采样和补算调度也沿用现有实现，这一改动没有实现
完整的采样密度/GPU 分工自适应系统。

## CPU → GPU 预取

默认使用两个可容纳不同格式的 pinned host / GPU payload 槽。预取按反向消费顺序
搬运编码后的张量，随后在重算 GPU 解码为 H2/H4。复用 host 槽前等待 H2D，复用
GPU 槽前等待对应重算完成。`prefetch=False` 使用同步 payload 搬运，仍在 GPU 解码。
队列和 semaphore 将同时处理的重建段限制为两个，包括正在消费的段。

`checkpoint_gpu_bytes=0` 指长期检查点集合不驻留 GPU，临时压缩工作空间、编码缓冲、
解码后的 H 和重建段仍然占显存。诊断时额外读取段末检查点的流量单独计入
`transfers.diagnostic_h2d_bytes`。

## 运行时 telemetry 与自适应 slot

反向阶段默认从两个 segment slot 启动。`adaptive_scheduling=True` 时，在每个
`adaptive_window` 个 segment 完成后，用生产者（H2D/重算/D2D）和消费者（反向 H+O）
的实测时间比较两侧速度：生产者明显更快时增加 slot，消费者明显更快时减少 slot。
调整只在 segment 边界发生，并受 `max_segment_slots`、GPU 可用显存和
`adaptive_memory_fraction` 限制。可以通过 `segment_slots` 指定初始值，或设置
`adaptive_scheduling=False` 使用固定 slot 数。

返回结果中的 `telemetry` 包含：

- producer/consumer 的平均、p50、p95 和最大 segment 时间；
- `queue_full_puts`、`queue_empty_gets`、credit 等待和 slot event 等待；
- 初始/最终/最大 slot 数、每次调整的原因和测量值；
- 估计的单 slot 字节数和用于调度限制的显存预算。

这些数据用于后续 checkpoint 间隔、D2H 队列和 GPU 分工的自适应控制。当前版本已经
实现 slot 自适应，但 GPU 数量分配仍是后续任务。

当未显式传入 `ckpt_step` 且 `adaptive_checkpoint=True` 时，函数会在正向流开始前根据
`replay_max_points`、`reverse_max_step` 和可用 CPU 内存估算选择安全间隔。该选择优先
满足重建轨迹上限；CPU 内存预算通过 `checkpoint_memory_budget_bytes` 指定，未指定时
使用可用内存的 `checkpoint_memory_fraction`。显式 `ckpt_step` 保持手动覆盖。返回的
`checkpoint_plan` 记录初始间隔、选中间隔、重建上限、内存预算和选择原因。当前一次调用
中反向阶段的实测传输/计算速度会记录在 `telemetry`，用于后续调用进一步调整间隔。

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

```bash
python test_memory_pipeline/scripts/benchmark.py \
  --config test_memory_pipeline/configs/smoke.json --gpu-ids 0,1 \
  --output test_memory_pipeline/results/benchmark_smoke.json
python test_memory_pipeline/scripts/benchmark.py \
  --gpu-ids 0,1 --n 16 --qmax 8 --ckpt-step 3 --diagnostics \
  --output test_memory_pipeline/results/n16_checked.json
python test_memory_pipeline/scripts/analyze_results.py \
  test_memory_pipeline/results/n16_checked.json
```

`--checkpoint-compression dense` 关闭压缩；`--checkpoint-compression coo --compression-device gpu`
在 GPU 压缩，`--checkpoint-compression rsvd --compression-device cpu` 在 CPU 做低秩编码。
benchmark 同时支持上述 compression 参数的同名连字符选项。
`--no-prefetch` 比较同步搬运；`--compare-original` 额外运行正式 1111。
正式版本使用步内冻结 H/eta，新版使用联合动态积分，因此它们的差异不再只是采样点
存储位置，不能将时间差直接归因为内存优化。物理时间阶段沿用已有
`_time_evolve_n2_n4_torch` 的截断公式（包括二阶项的 cos 约定），本次未重新推导。

## 指标与结果

- `checkpoint_cpu_bytes` / `checkpoint_gpu_bytes`：实际采样点张量的字节数。
- `pinned_staging_bytes` / `gpu_staging_bytes`：反向两个编码传输槽的最大有效载荷字节数。
- `checkpoint_pinned_staging_bytes`：正向异步 D2H 队列的最大 pinned 有效载荷字节数。
- `checkpoint_dense_bytes` / `checkpoint_compression_ratio`：稠密对照字节数与实际/稠密比值。
- `checkpoint_formats` / `checkpoint_compression_records`：格式数量及每点设备、秩、误差和回退原因。
- `compression_cpu_pending_peak_bytes`：待完成 CPU 编码任务的输入字节峰值，不含 SVD 工作空间。
- `compression_d2d_bytes`：将待压缩稠密 H 送往重算 GPU 的流量，与重建段分发分开。
- `compression_calibration`：自动低秩设备选择的实测耗时和传输量；校准不计入常规复制统计。
- `timing.checkpoint_encode_s`：常规编码累计时间，可能与演化重叠，不应直接加到总时间。
- `segment_trajectory_max_bytes`：单段重建轨迹大小，不是程序显存峰值。
- benchmark 的 `peak_allocated_bytes`：逐 GPU 实测的 PyTorch 分配峰值。
- `timing`：联合正向、反向 pipeline、区间等待，以及 CUDA event 测得的重算/复制时间。
  并发阶段的时长不能直接相加；也不能用两阶段耗时之比推断实际重叠率。
- `nfe` / `ode_solves` / `replay_steps`：求导次数、积分器调用次数和重锚定步数。
- `diagnostics=True`：额外记录重算端点差异，`t_val=0` 时记录整个算符张量的往返误差。

`results/exploratory_unvalidated/` 保存早期失稳或验证不完整的探索数据，不作为正确性
或性能结论。当前通过的检查见 `coupled_smoke.json`、`stability.json` 和分析文档。
