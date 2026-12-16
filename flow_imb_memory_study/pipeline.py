"""学习副本：从 code/core/diag_routines/spinless_fermion copy.py 提取，含可选 RHS 优化。
作者与许可见 SOURCE_NOTICE.txt；原始位置见 SOURCE_MAP.json。"""

# 中文学习导航：配套阅读《学习计划.md》，再用 CODE_INDEX.md 跳到具体函数。
# 计算主线：初始化 → 正向 H+O 流 → 物理时间演化 → 重算 H 并反向流 O → 密度与不平衡度。
# l 是改变表示基的“流时间”；t_val 是物理演化时间。反向流不是让物理时间倒退。
# 本文件末尾还有同名公开包装器；下面的长函数先被保存为 _flow_imb_memory_pipeline_impl。
# 原始提取哈希见 SOURCE_MAP.json；2026-11 RHS 优化及实验见 RHS_MEMORY_OPTIMIZATION.md。

import numpy as np
try:
    import torch
except Exception:
    torch = None

try:
    from torchdiffeq import odeint as torch_odeint
except Exception:
    torch_odeint = None

import os, functools, time, threading, queue
from concurrent.futures import ThreadPoolExecutor
from .torch_flow import (
    _ex_helper_torch, _no_helper_torch,
)
from .operators import (
    _time_evolve_memory_batch_real, _memory_batch_cdw_contribution,
    _init_flow_imb_memory_gpu_state, _make_flow_gpu_batch,
)
from .rhs_kernels import get_kernels


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:44-45
class _FlowOperatorNonFiniteError(RuntimeError):
    """Raised when H-only adaptive control produces a non-finite operator."""


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:11580-13627
# 函数作用：独立的 GPU 联合 H+算符流：CPU 压缩检查点、反向重算、批处理、多卡传输与自适应调度，输出密度及 I(t)。
def flow_imb_memory_pipeline(
    n,
    hamiltonian,
    dl_list=None,
    qmax=None,
    cutoff=1e-6,
    t_val=0.0,
    method='jit',
    ckpt_step=None,
    gpu_ids='0,1',
    *,
    # 数值控制：rtol/atol 控制积分局部误差；cutoff 控制 H 非对角项的停止阈值。
    # hamiltonian 模式仅让 H 参与自适应误差范数，不能据此断言 O 也达到相同精度。
    rtol=None,
    atol=None,
    ode_error_control='hamiltonian',
    check_operator_finite=False,
    check_backward_h=False,
    prefetch=True,
    async_checkpoint_d2h=True,
    diagnostics=False,
    return_operators=False,
    # dopri5 自适应选取内部步长；rk4 按 substeps 细分每次 solve 的局部区间。
    # dl_list 是外层流网格，不等于自适应求解器实际访问的全部内部节点。
    solver='dopri5',
    substeps=32,
    reverse_max_step=None,
    replay_max_points=1024,
    # 压缩只用于 H 的检查点表示；活跃计算仍使用稠密 H2/H4 张量。
    # 压缩误差验收与 ODE 积分误差控制是两套独立机制。
    checkpoint_compression='auto',
    compression_device='auto',
    compression_eps=1e-8,
    compression_atol=1e-8,
    compression_rtol=1e-6,
    compression_max_rank=64,
    compression_oversample=8,
    compression_niter=1,
    compression_min_savings=0.05,
    compression_seed=42,
    compression_queue_size=2,
    flow_lmax=1000.0,
    flow_grid_size=10000,
    flow_lmin=1e-3,
    h4_cutoff=None,
    # 两类缓冲分别限额：checkpoint_prefetch_slots 管编码检查点，segment_slots 管稠密 H 轨迹。
    # adaptive_scheduling 调整缓冲/分配策略，不修改积分容差或自动放宽数值稳定性条件。
    checkpoint_prefetch_slots=4,
    segment_slots=None,
    max_segment_slots=8,
    adaptive_scheduling=True,
    adaptive_window=4,
    adaptive_memory_fraction=0.80,
    adaptive_hysteresis=0.10,
    adaptive_checkpoint=True,
    checkpoint_memory_fraction=0.25,
    checkpoint_memory_budget_bytes=None,
    progress_callback=None,
    rhs_backend='optimized',
    ode_backend='standard',
    save_forward_to=None,
    resume_forward_from=None,
    forward_only=False,
    snapshot_mode='equivalent',
    snapshot_compare_atol=1e-6,
    snapshot_compare_rtol=1e-6,
    require_snapshot_reference=False,
    _snapshot_resume_report=None,
):
    """使用 CPU 检查点的实验性耦合流计算；独立于 flow_imb。

    save_forward_to writes a lossless snapshot before physical-time evolution.
    forward_only=True saves that snapshot and returns without running reverse.
    resume_forward_from restores H/O and encoded H checkpoints, skipping forward
    initialization/integration; pass hamiltonian=None and the same active GPU
    count. The saved grid, stopping metadata and checkpoint layout are reused.
    t_val and reverse solver/scheduling options can change. Snapshot modes do
    not perform the wrapper's automatic joint retry; validation is explicit.


    若 ``hamiltonian`` 传入映射对象，则直接在 CUDA 上构建最近邻哈密顿量 H，
    使用 dim、d、J、delta、dis_type、x、seed 以及可选的 onsite 参数。
    对于已有的数组或张量模型对象，精确保留其输入值。每张 GPU 只创建分配给
    自己的密度算符行；规模较小的流参数网格保留在 CPU 上。

    dl_list 中每对相邻节点都会启动一次新的 ODE 求解。正向状态为
    (H2, H4, O2_batch, O4_batch)，每次计算方程右端项（RHS）都重新构建 eta。
    反向状态包含 H 以及算符的实部和虚部。每个反向微区间都以重算或保存的
    右端点 H 为锚点。已保存的检查点端点不会重算：每个块只重建内部的 H，
    同时处理从其左检查点出发、继续向左的反向区间。最终 H 直接复用负责
    正向采样的 GPU 上的结果。

    gpu_ids 选择一张或多张 GPU。正向阶段将算符格点分配给所有选中的 GPU，
    每个副本动态演化自己的 H+O 批次。反向阶段由第一张选中的 GPU 重算 H，
    并在初始时保留其正向算符批次，因此在 H 工作量较轻时也参与算符积分。
    每完成一个分段，就更新所有 GPU 的 H 固定成本和算符边际成本估计。
    迁移需要连续两个分段给出一致判断，且预计节省的时间超过等待在途任务
    完成、复制和重建的成本；较慢设备可以移出部分算符行，恢复后也可重新接收。
    重算 GPU 将每段重建的 H 轨迹广播给正在处理算符的 GPU，各卡并行积分
    本地批次；反向积分开始前不汇集完整算符。

    负责正向采样的 GPU 将最终 H 直接返回 CPU。每张反向计算 GPU 按格点权重
    计算自身对不平衡度的贡献，再在 H 重算 GPU 上归约这些标量。本地密度向量
    也按格点编号放置到该 GPU 上，随后将完整的 Density 数组直接返回 CPU，
    无需单独设置输出 GPU。

    检查点保存在可分页的 CPU 内存中。H2 保持稠密形式；H4 在通过逐元素
    重建误差检查后，可采用稠密形式、扁平索引 COO 或随机化 SVD。
    auto 根据有效编码的数据字节数比较 COO、低秩和稠密候选。
    compression_device 可选择 cpu、gpu（联合流 GPU）、recompute 或 auto。
    默认的 auto/gpu 在负责采样的 GPU 上为 H 创建快照，并通过容量受限的
    后台工作线程和流评估编码。只有当字节数下界表明 rSVD 不可能优于稠密或
    COO 时才跳过它，否则会测试两种压缩编码。只有最小的有效候选会传往 CPU。
    仍可显式选择其他压缩位置或单一编码模式，以便进行对比。

    默认启用的 async_checkpoint_d2h 持续向独立的设备到主机（D2H）传输流
    提交已编码检查点；完成处理线程将页锁定内存中的数据复制到可分页 CPU
    内存，并回收数量受限的传输槽位。正向调用方只负责创建快照并入队，
    快照槽位已满时才等待。队列等待时间、占用情况和可分页内存复制耗时
    通过 checkpoint_writer_metrics 返回。显式选择 CPU 压缩时，使用一个
    待处理任务容量受限的后台工作线程。
    独立的 CPU 预取线程准备页锁定数据，并在重算前提前提交主机到设备（H2D）
    传输；解码仍在 H 重算流上执行。压缩始终不会修改正在正向演化的 H。

    每张选中的 GPU 在一次 ODE 求解中处理完整的本地算符批次。GPU 之间的
    划分本身决定本地批次大小，因此改变 GPU 数量即可调整算符工作分配，
    无需额外的硬编码分块策略。
    物理时间演化沿用项目现有的截断 dyn_exact 公式，在每张 GPU 的本地批次上
    向量化计算，共享系数，并以浮点数分别输出实部和虚部。各 GPU 并发提交
    这部分工作。保留 method 参数以兼容已有调用；张量缩并使用 Torch。
    diagnostics 和 return_operators 需显式启用，以避免默认承担验证和输出成本。
    rhs_backend='optimized' 默认使用原地临时量与对角 eta 化简。
    rhs_backend='axis_tail' 在连续 O4 上以按轴矩阵乘法直接累加后四项，
    非连续 O4 回退 optimized；保留全部实虚部，浮点舍入可能略有不同。
    'reference' 保留原 RHS 算法及六分量反向状态；'compiled' 编译优化张量函数。
    'fused' 是节省临时显存的实验性 CUDA float32 Triton 内核，可能明显慢于 GEMM。
    所有后端均保留并积分 O2/O4 的实部与虚部。
    ode_backend='lowmem' 为 torchdiffeq 0.2.5 的可选低显存 dopri5 工作区适配；
    保留原步长控制和误差范数。默认 standard 继续使用安装版求解器。

    若省略 ``dl_list``，则生成以 ``l=0`` 开始、随后从 ``flow_lmin`` 到
    ``flow_lmax`` 按对数间隔分布的网格。``flow_grid_size`` 是包含零点在内的
    总节点数；这三个参数的默认值依次为 1e-3、1000 和 10000。
    ``qmax`` 是兼容旧接口的可选网格长度限制，适用于自动生成或显式传入的网格。
    H2 达到 ``cutoff`` 时即停止流演化；H4 默认仅作为诊断量报告。若提供
    ``h4_cutoff``，则必须同时满足两个停止条件。结果会报告实际终点，以及
    配置的上限是否足够。传入 ``dl_list`` 时保留已有的显式网格行为。

    默认情况下，重算和反向求解严格使用原始流网格区间，不采用谱估计或自动
    细分。``reverse_max_step`` 用于显式启用区间细分以进行对比，不会自动选取。
    每个轨迹重放点都会重新设置 H 的锚点。支持 dopri5 和固定步长 rk4。
    replay_max_points 限制每个重建分段的节点数，包含端点。
    checkpoint_prefetch_slots 单独限制紧凑编码检查点的缓冲槽位数，默认容量
    为四、最少为二，与保存稠密轨迹的 segment_slots 分开管理。

    解码、H 轨迹重放和本地 O 反向求解共享同一个计算流，并在每个块内依次执行。
    H 重算侧（R）的生产者线程在同一流上紧接 H 计算提交本地 ODE；独立传输
    线程按固定设备顺序提交设备间（D2D）传输，并等待 H 就绪事件后开始传输。
    生产者只需等待 O 的提交完成，就可将下一个 H 块入队；共享流保证执行
    完成的顺序，无需主机等待。
    独立的完成监测器保留缓冲区并通过事件计时，不阻塞本地 O 的提交。
    每张 GPU 有独立的先进先出（FIFO）消费者，不会在每个分段设置要求所有
    GPU 同步的屏障来限制本地进度。在共享的在途分段数和内存限制内，
    稠密轨迹可在各 GPU 上排队。只有所有消费者都完成某个分段后，才归还
    该分段占用的额度。
    实测有收益的算符迁移会请求一个共同的后续分段边界；只有到达这一会合点
    时才暂停各卡的本地推进。源设备和目标设备的 D2D 复制流均与所有算符
    计算流分离。预取初始提前一个检查点，随后根据实测主机/H2D 延迟和 H
    所在 GPU 的工作耗时调整，并为编码数据采用保守的显存预算。

    segment_slots 指定初始在途反向分段数，省略时从二开始。启用
    adaptive_scheduling 后，根据 R 侧完整的解码、重放、本地 O 计算的设备
    耗时，以及远端计算、缺少任务导致的空等和额度压力调整分段数；上限受
    max_segment_slots 和可用内存共同约束。仅凭 R 侧吞吐不足，不能决定增加
    槽位。此策略始终不会改变数值容差或反向稳定性限制。
    算符分配使用独立的连续两个分段确认机制；adaptive_window 设置历史统计
    和预测的窗口尺度，不改变采样频率。使用每张 GPU 实际的 RHS 调用次数
    对不同长度的分段做归一化。固定成本与边际成本的 1.9:1.7 比例仅为先验，
    待不同批次大小下的观测足以确定拟合结果后，就由观测结果取代。

    若省略 ckpt_step，adaptive_checkpoint 会根据轨迹重放点数限制和可选的
    CPU 内存预算选择安全的检查点间隔。checkpoint_memory_budget_bytes
    覆盖检测得到的可用内存估计；未提供时，由 checkpoint_memory_fraction
    控制可使用的内存比例。

    默认的 ``ode_error_control='hamiltonian'`` 使每次 ODE 求解的自适应误差
    控制只读取 H2/H4。这样，在方向、区间和 H 锚点相同的条件下，仅重算 H
    与联合求解 H+算符可以保持一致的自适应节点和 RHS 调用次数。
    只有设置 ``check_operator_finite=True`` 才检查算符状态是否含有非有限值，
    默认关闭此检查。``'joint'`` 恢复 torchdiffeq 默认的混合状态范数，用于
    对比或失败后的恢复运行。正向和反向积分仍可能选择不同节点，因为二者
    从不同锚点出发，且积分方向相反。
    默认的 ``check_backward_h=False`` 跳过每个微步的 H 端点比较，包括相关
    归约及其主机同步。设为 True 可启用按容差缩放的端点稳定性检查；
    单独启用 ``diagnostics`` 不会开启此检查。跨块端点检查会推迟到下一块
    提供其左端参考值时进行。积分得到的 H 始终不会传入后续求解；关闭检查
    时会立即丢弃。
    检测到非有限算符时，公开包装函数会使用 ``'joint'`` 从头完整重试一次；
    传入 ``retry_joint_on_failure=False`` 可禁用该恢复机制。
    可选的 ``progress_callback`` 在正向检查点和反向分段完成时接收仅含主机端
    数据的进度字典，不引入额外的 CUDA 同步。回调应将记录放入队列，避免
    直接执行 I/O。
    """
    from .memory_pipeline_devices import detect_gpu_link_topology
    from .memory_pipeline_scheduling import ReverseLoadBalancer
    from .checkpoint_compression import (
        CompressionOptions, CheckpointWriter, decode_checkpoint, tensor_bytes,
    )

    # 【阶段 1：参数与设备】先确认 CUDA、网格和内存约束，再分配大张量。
    # 学习时先固定单卡、短网格、dense 检查点，后续再逐项打开优化选项。
    from .forward_snapshot import (
        ForwardSnapshot, save_forward_snapshot, check_snapshot_destination,
        restored_writer_metrics, capture_run_config, device_environment,
        save_reverse_reference, compare_reverse_reference, verify_reverse_entry, SnapshotEquivalenceError,
    )
    if snapshot_mode not in ('equivalent', 'experiment'):
        raise ValueError("snapshot_mode must be 'equivalent' or 'experiment'")
    if any(not np.isfinite(value) or value < 0 for value in (snapshot_compare_atol,snapshot_compare_rtol)):
        raise ValueError('snapshot comparison tolerances must be finite and nonnegative')
    if not isinstance(require_snapshot_reference, (bool, np.bool_)):
        raise ValueError('require_snapshot_reference must be boolean')
    if resume_forward_from is not None and _snapshot_resume_report is None:
        raise ValueError('Use the public flow_imb_memory_pipeline wrapper to restore frozen snapshot options')
    if not isinstance(forward_only, (bool, np.bool_)):
        raise ValueError('forward_only must be boolean')
    if forward_only and save_forward_to is None:
        raise ValueError('forward_only requires save_forward_to')
    if save_forward_to is not None and resume_forward_from is not None:
        raise ValueError('save_forward_to and resume_forward_from are mutually exclusive')
    if save_forward_to is not None:
        check_snapshot_destination(save_forward_to)
    forward_snapshot = None
    if resume_forward_from is not None:
        if hamiltonian is not None:
            raise ValueError('Use hamiltonian=None when resuming a forward snapshot')
        forward_snapshot = ForwardSnapshot(resume_forward_from)
        if n != forward_snapshot.n:
            raise ValueError('n differs from forward snapshot')
        if dl_list is not None and not np.array_equal(dl_list, forward_snapshot.grid):
            raise ValueError('Cannot change the saved forward grid')
        if qmax is not None and qmax != len(forward_snapshot.grid):
            raise ValueError('Cannot truncate the saved forward grid')
        dl_list = forward_snapshot.grid
        cutoff = forward_snapshot.metadata['cutoff']
        h4_cutoff = forward_snapshot.metadata['h4_cutoff']

    if torch is None or torch_odeint is None:
        raise ImportError('flow_imb_memory_pipeline requires torch and torchdiffeq')
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError('progress_callback must be callable or None')
    if not torch.cuda.is_available():
        raise RuntimeError('flow_imb_memory_pipeline requires CUDA')
    compression_options = CompressionOptions(
        mode=checkpoint_compression, coo_eps=compression_eps,
        atol=compression_atol, rtol=compression_rtol, max_rank=compression_max_rank,
        oversample=compression_oversample, niter=compression_niter,
        min_savings=compression_min_savings, seed=compression_seed,
    )
    if isinstance(gpu_ids, str):
        raw_ids = gpu_ids.split(',')
    elif isinstance(gpu_ids, (int, np.integer)):
        raw_ids = (gpu_ids,)
    else:
        raw_ids = gpu_ids
    ids = tuple(int(i) for i in raw_ids)
    if len(ids) < 1 or len(set(ids)) != len(ids):
        raise ValueError('gpu_ids must contain at least one distinct GPU index')
    if any(i < 0 or i >= torch.cuda.device_count() for i in ids):
        raise ValueError('gpu_ids contains an unavailable GPU')
    if int(n) != n or n < 1:
        raise ValueError('n and qmax must be positive integers')
    n = int(n)
    if qmax is not None and (int(qmax) != qmax or qmax < 1):
        raise ValueError('qmax must be a positive integer when provided')
    generated_grid = dl_list is None
    if generated_grid:
        # 自动网格包含 l=0：初始 H 对应这一点，不能把它直接当作 l=flow_lmin 的 H。
        if not np.isfinite(flow_lmin) or flow_lmin <= 0:
            raise ValueError('flow_lmin must be finite and positive')
        if not np.isfinite(flow_lmax) or flow_lmax <= flow_lmin:
            raise ValueError('flow_lmax must be finite and greater than flow_lmin')
        if int(flow_grid_size) != flow_grid_size or flow_grid_size < 2:
            raise ValueError('flow_grid_size must be an integer >= 2')
        requested_grid_size = int(flow_grid_size)
        # The supplied Hamiltonian is the l=0 state.  Keep zero explicitly and
        # distribute the remaining points logarithmically over positive flow
        # time so the initial interval is not silently omitted.
        positive_grid = np.logspace(np.log10(float(flow_lmin)),
                                    np.log10(float(flow_lmax)),
                                    requested_grid_size - 1)
        grid = np.concatenate((np.array([0.0], dtype=np.float64), positive_grid))
        if qmax is not None:
            grid = grid[:int(qmax)]
    else:
        grid = np.asarray(dl_list, dtype=np.float64)
        if grid.ndim != 1 or not len(grid):
            raise ValueError('dl_list must be a nonempty one-dimensional grid')
        requested_grid_size = len(grid) if qmax is None else int(qmax)
        grid = grid[:requested_grid_size]
    if not len(grid):
        raise ValueError('the flow grid must contain at least one point')
    if not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError('dl_list must be finite and strictly increasing')
    if not np.isfinite(cutoff) or cutoff < 0 or not np.isfinite(t_val):
        raise ValueError('cutoff must be finite and nonnegative; t_val must be finite')
    if h4_cutoff is not None and (not np.isfinite(h4_cutoff) or h4_cutoff < 0):
        raise ValueError('h4_cutoff must be finite and nonnegative when provided')
    # qmax is an optional legacy limit.  After slicing, the effective value is
    # always the number of usable grid points and can safely be passed to the
    # GPU initializer.
    qmax = len(grid)
    flow_grid_size_used = len(grid)
    flow_lmax_requested = float(flow_lmax) if generated_grid else float(grid[-1])
    flow_lmax_used = float(grid[-1])
    stop_on_h4 = h4_cutoff is not None
    ckpt_step_requested = ckpt_step
    ckpt_step = max(1, min(40, int(np.sqrt(len(grid))))) if ckpt_step is None else int(ckpt_step)
    if ckpt_step < 1:
        raise ValueError('ckpt_step must be positive')
    solver = str(solver).lower()
    rhs_backend = str(rhs_backend).lower()
    forward_kernel, backward_kernel, h_kernel = get_kernels(rhs_backend)
    ode_backend = str(ode_backend).lower()
    if ode_backend not in ('standard', 'lowmem'):
        raise ValueError("ode_backend must be 'standard' or 'lowmem'")
    ode_method = solver
    if ode_backend == 'lowmem':
        if solver != 'dopri5':
            raise ValueError("ode_backend='lowmem' requires solver='dopri5'")
        from .ode_lowmem import register_lowmem_dopri5, odeint_endpoint, hamiltonian_norm
        ode_method = register_lowmem_dopri5()
    if solver not in ('rk4', 'dopri5'):
        raise ValueError("solver must be 'rk4' or 'dopri5'")
    substeps = int(substeps)
    if substeps < 1:
        raise ValueError('substeps must be a positive integer')
    if int(replay_max_points) != replay_max_points or replay_max_points < 2:
        raise ValueError('replay_max_points must be an integer >= 2')
    replay_max_points = int(replay_max_points)
    rtol = float(os.environ.get('PYFLOW_ODE_RTOL', '1e-6') if rtol is None else rtol)
    atol = float(os.environ.get('PYFLOW_ODE_ATOL', '1e-6') if atol is None else atol)
    if not (np.isfinite(rtol) and np.isfinite(atol) and rtol > 0 and atol > 0):
        raise ValueError('rtol and atol must be finite and positive')
    ode_error_control = str(ode_error_control).lower()
    if ode_error_control not in ('hamiltonian', 'joint'):
        raise ValueError("ode_error_control must be 'hamiltonian' or 'joint'")
    if not isinstance(check_operator_finite, (bool, np.bool_)):
        raise ValueError('check_operator_finite must be boolean')
    check_operator_finite = bool(check_operator_finite)
    if not isinstance(check_backward_h, (bool, np.bool_)):
        raise ValueError('check_backward_h must be boolean')
    check_backward_h = bool(check_backward_h)
    if reverse_max_step is not None and (not np.isfinite(reverse_max_step) or reverse_max_step <= 0):
        raise ValueError('reverse_max_step must be finite and positive')
    initial_segment_slots = 2 if segment_slots is None else int(segment_slots)
    if (isinstance(checkpoint_prefetch_slots, bool)
            or int(checkpoint_prefetch_slots) != checkpoint_prefetch_slots
            or checkpoint_prefetch_slots < 2):
        raise ValueError('checkpoint_prefetch_slots must be an integer >= 2')
    checkpoint_prefetch_slots = int(checkpoint_prefetch_slots)
    max_segment_slots = int(max_segment_slots)
    adaptive_window = int(adaptive_window)
    if initial_segment_slots < 1 or max_segment_slots < 1:
        raise ValueError('segment_slots and max_segment_slots must be positive')
    if initial_segment_slots > max_segment_slots:
        raise ValueError('segment_slots cannot exceed max_segment_slots')
    if adaptive_window < 2:
        raise ValueError('adaptive_window must be at least 2')
    if not (np.isfinite(adaptive_memory_fraction) and 0 < adaptive_memory_fraction <= 1):
        raise ValueError('adaptive_memory_fraction must be in (0, 1]')
    if not (np.isfinite(adaptive_hysteresis) and 0 <= adaptive_hysteresis < 1):
        raise ValueError('adaptive_hysteresis must be in [0, 1)')
    if not isinstance(adaptive_checkpoint, (bool, np.bool_)):
        raise ValueError('adaptive_checkpoint must be boolean')
    if not (np.isfinite(checkpoint_memory_fraction) and 0 < checkpoint_memory_fraction <= 1):
        raise ValueError('checkpoint_memory_fraction must be in (0, 1]')
    if checkpoint_memory_budget_bytes is not None:
        if (int(checkpoint_memory_budget_bytes) != checkpoint_memory_budget_bytes or
                checkpoint_memory_budget_bytes < 1):
            raise ValueError('checkpoint_memory_budget_bytes must be a positive integer')
        checkpoint_memory_budget_bytes = int(checkpoint_memory_budget_bytes)

    # device_h 是反向 H 重算卡，仍可同时持有本卡 O；它不一定是正向采样负责人。
    # rank 是所选设备列表中的位置，GPU 编号则是 dev.index，阅读时不要混用。
    device_h = torch.device(f'cuda:{ids[0]}')
    torch.cuda.synchronize(device_h)
    started = time.perf_counter()
    gpu_topology = detect_gpu_link_topology(ids)
    # solves 计一次局部积分调用，nfe 计 RHS 求值次数；一次 solve 通常包含多次 RHS。
    nfe = dict(forward_joint=0, recompute_h=0, backward_joint=0)
    solves = dict(forward_joint=0, recompute_h=0, backward_joint=0)
    ex_h, no_h = _ex_helper_torch(n, device_h), _no_helper_torch(n, device_h)
    # There is no useful operator batch for more GPUs than sites.  Only launch
    # forward/reverse operator workers for GPUs that receive a non-empty batch;
    # the remaining selected IDs are validated but do not get an output role.
    forward_ids = ids[:min(len(ids), n)]
    forward_devices = tuple(torch.device(f'cuda:{i}') for i in forward_ids)
    forward_masks = tuple((_ex_helper_torch(n, dev), _no_helper_torch(n, dev))
                          for dev in forward_devices)
    # Reverse roles are different from forward roles.  The first selected GPU
    # performs H recomputation, while all selected GPUs initially retain their
    # forward operator batches.  This lets the H GPU also integrate operators
    # when a recomputed segment is short.  The first completed reverse segment
    # can migrate part of that batch if telemetry shows that H recomputation
    # plus local operator work is the bottleneck.
    reverse_ids = forward_ids
    reverse_devices = tuple(torch.device(f'cuda:{i}') for i in reverse_ids)
    reverse_masks = tuple((_ex_helper_torch(n, dev), _no_helper_torch(n, dev))
                          for dev in reverse_devices)
    devices = tuple(dict.fromkeys((device_h, *forward_devices, *reverse_devices)))
    if forward_snapshot is not None:
        current_devices = device_environment(forward_devices)
        if current_devices != forward_snapshot.manifest['devices']:
            if snapshot_mode == 'equivalent':
                raise ValueError('Equivalent snapshot resume requires the same devices in the same rank order')
            _snapshot_resume_report['device_changes'] = dict(
                saved=forward_snapshot.manifest['devices'], current=current_devices)

    # Initialize the live Hamiltonian/operator state directly on the selected
    # GPU.  Only the deliberate CPU checkpoint representation is created on the
    # host; no CPU Torch state is used as an intermediate flow state.
    if forward_snapshot is None:
        init_state = _init_flow_imb_memory_gpu_state(
            n, hamiltonian, grid, len(grid), cutoff, t_val, device_h)
        grid = init_state['grid']
        initial_h2, initial_h4 = init_state['H2'], init_state['H4']
        initialization_metadata = init_state['metadata']
    else:
        initialization_metadata = forward_snapshot.metadata['initialization_metadata']
    # Preserve the user's original external grid in all three solve phases.
    # Keep only an explicit subdivision override for numerical comparisons.
    if reverse_max_step is not None:
        reverse_max_step = float(reverse_max_step)

    # Choose a safe automatic checkpoint interval before the forward solve.
    # The choice uses hard replay/memory bounds only; measured reverse timings
    # are collected later and reported for the next invocation.  This avoids
    # changing the checkpoint index space after a reverse segment has started.
    # H2.shape=(n,n)，H4.shape=(n,n,n,n)，float32 每元素 4 字节。
    # 检查点间距越大，保存的 H 越少，但每段需要重算/驻留的轨迹越长。
    # 这里在正向开始前确定间距；运行中不会重新安排已经建立的检查点索引。
    dense_checkpoint_bytes = (n**2 + n**4) * 4
    plan_intervals = [1 if reverse_max_step is None else
                      max(1, int(np.ceil((grid[k + 1] - grid[k]) / reverse_max_step)))
                      for k in range(len(grid) - 1)]
    replay_safe_step = max(1, len(plan_intervals))
    if reverse_max_step is None:
        replay_safe_step = max(1, min(len(plan_intervals), replay_max_points - 1))
    elif plan_intervals:
        # Check candidate checkpoint widths at the actual schedule boundaries
        # (0, m, 2m, ...), including the shortened final segment.  Checking
        # every possible start would be unnecessarily conservative because a
        # non-boundary point is never used as a checkpoint by this schedule.
        replay_safe_step = 1
        for candidate in range(1, len(plan_intervals) + 1):
            feasible = True
            for start in range(0, len(plan_intervals), candidate):
                points = 1 + sum(plan_intervals[start:start + candidate])
                if points > replay_max_points:
                    feasible = False
                    break
            if feasible:
                replay_safe_step = candidate
    memory_budget_requested = checkpoint_memory_budget_bytes
    memory_budget_detected = False
    if memory_budget_requested is None:
        try:
            import psutil
            memory_budget_requested = int(
                psutil.virtual_memory().available * float(checkpoint_memory_fraction))
            memory_budget_detected = True
        except Exception:
            memory_budget_requested = None
    checkpoint_plan = {
        'adaptive': bool(adaptive_checkpoint and ckpt_step_requested is None),
        'requested_step': None if ckpt_step_requested is None else int(ckpt_step_requested),
        'initial_step': int(ckpt_step),
        'replay_safe_step': int(replay_safe_step),
        'memory_budget_bytes': None if memory_budget_requested is None else int(memory_budget_requested),
        'memory_budget_detected': bool(memory_budget_detected),
        'memory_budget_satisfied': None,
        'reason': 'manual',
    }
    if adaptive_checkpoint and ckpt_step_requested is None:
        ckpt_step = min(int(ckpt_step), int(replay_safe_step))
        checkpoint_plan['reason'] = 'replay_limit'
        if memory_budget_requested is not None and dense_checkpoint_bytes:
            max_checkpoints = max(2, int(memory_budget_requested // dense_checkpoint_bytes))
            required_checkpoints = int(np.ceil(max(0, len(grid) - 1) / max(1, ckpt_step))) + 1
            if required_checkpoints > max_checkpoints:
                memory_step = int(np.ceil(max(1, len(grid) - 1) /
                                          max(1, max_checkpoints - 1)))
                if memory_step <= replay_safe_step:
                    ckpt_step = max(ckpt_step, memory_step)
                    checkpoint_plan['reason'] = 'memory_and_replay_limits'
                else:
                    ckpt_step = int(replay_safe_step)
                    checkpoint_plan['reason'] = 'replay_limit_over_memory_budget'
            final_checkpoint_count = int(np.ceil(max(0, len(grid) - 1) /
                                                 max(1, ckpt_step))) + 1
            checkpoint_plan['memory_budget_satisfied'] = (
                final_checkpoint_count * dense_checkpoint_bytes <= memory_budget_requested)
        else:
            checkpoint_plan['memory_budget_satisfied'] = None
    elif memory_budget_requested is not None:
        estimated_count = int(np.ceil(max(0, len(grid) - 1) / max(1, ckpt_step))) + 1
        checkpoint_plan['memory_budget_satisfied'] = (
            estimated_count * dense_checkpoint_bytes <= memory_budget_requested)
    checkpoint_plan['selected_step'] = int(ckpt_step)

    # 【阶段 2：方程与求解器】先读 _h_rhs，再回看 _operator_rhs 和正反向 RHS 工厂。
    # 这里使用二次/四次项截断的流方程；不是在完整多体 Hilbert 空间里构造矩阵。
    # 函数作用：从当前 H 计算 η 和二次/四次哈密顿量导数。
    def _h_rhs(h2, h4, ex, no):
        # eta=[H_diag,H_offdiag] 由当前 H 构造；dH/dl 的保留项对应 [eta,H]。
        # H 的方程不读取 O，所以反向准备阶段可以只重算 H，不必重算正向 O。
        return h_kernel(h2, h4, ex, no)

    # 函数作用：返回绑定当前设备掩码的 H+算符联合正向流函数。
    def _forward_rhs_factory(ex, no):
        # 函数作用：计算联合正向流的 H2/H4 和整批算符导数，每次求导重新生成 η。
        def rhs(t, state):
            # 这里的 t 是求解器传入的局部流参数，不是外部参数 t_val。
            # 每次 RHS 都从当前 h2/h4 重建 eta，不能把 eta 固定为区间起点的值。
            nfe['forward_joint'] += 1
            return forward_kernel(state, ex, no)
        return rhs

    # 函数作用：返回 H+算符实部/虚部联合反向流函数，同时对 H 和 O 导数取负。
    def _backward_rhs_factory(ex, no):
        # 函数作用：计算联合反向流的 H 和算符实部/虚部导数，对所有导数取负。
        def rhs(s, state):
            nfe['backward_joint'] += 1
            rhs.calls += 1  # One RHS closure per GPU; no cross-thread deltas.
            # 六个状态分量全部保留；反向符号已吸收到本次生成的 eta 中。
            return backward_kernel(state, ex, no)
        rhs.calls = 0
        return rhs

    stop = threading.Event()

    # 函数作用：只计算 H 的流导数供段轨迹重算，同时检查取消状态并累计求导次数。
    def _recompute_rhs(t, state):
        if stop.is_set():
            raise RuntimeError('Hamiltonian recomputation cancelled')
        nfe['recompute_h'] += 1
        return _h_rhs(*state, ex_h, no_h)[2:]

    # 函数作用：只依据 H2/H4 的 RMS 范数控制 ODE 误差，忽略算符状态。
    def _hamiltonian_norm(state):
        """RMS norm for adaptive control using only the Hamiltonian state."""
        # 求解器也会将缩放后的误差交给此范数；state[:2] 刻意排除了所有 O 分量。
        # 这有利于同锚点、同方向的 H-only 与 H+O 积分选择一致节点，但不保证 O 精度。
        h2, h4 = state[:2]
        h2_norm = h2.reshape(-1).pow(2).mean().sqrt()
        h4_norm = h4.reshape(-1).pow(2).mean().sqrt()
        return torch.maximum(h2_norm, h4_norm)

    # 函数作用：对一个局部时间区间调用 Torch ODE，按配置选择求解器并返回独立的端点状态。
    def _solve(rhs, state, delta, counter):
        # 每个外层网格区间重新启动一次 solve。方程不显含 l，所以可使用局部 [0,delta]。
        # 反向调用仍传正的区间长度，方向已经通过 backward RHS 的负号表达。
        solves[counter] += 1
        # Autonomous equations: local time avoids loss of precision at large l.
        times = torch.tensor([0.0, delta], dtype=torch.float64, device=state[0].device)
        if solver == 'rk4':
            options = {'step_size': abs(delta) / substeps}
        else:
            options = {'max_num_steps': 10000, 'step_t': times[1:]}
            if ode_error_control == 'hamiltonian':
                # torchdiffeq adapts this tuple-state norm internally after
                # flattening/unflattening the user supplied ODE state.
                options['norm'] = hamiltonian_norm if ode_backend == 'lowmem' else _hamiltonian_norm
        with torch.no_grad():
            if ode_backend == 'lowmem':
                endpoint = odeint_endpoint(rhs, state, times, rtol=rtol, atol=atol,
                    options=options, hamiltonian_only=ode_error_control == 'hamiltonian')
            else:
                solution = torch_odeint(rhs, state, times, rtol=rtol, atol=atol,
                                       method=ode_method, options=options)
                endpoint = tuple(v[-1] for v in solution)
        # Keep independent component ownership while avoiding a lowmem time axis.
        result = tuple(v.detach().clone() for v in endpoint)
        if check_operator_finite and len(result) > 2:
            if not all(bool(torch.isfinite(value).all()) for value in result[2:]):
                raise _FlowOperatorNonFiniteError(
                    'Nonfinite operator state detected after ODE solve; '
                    "retrying with ode_error_control='joint' or reduce the flow/reverse step")
        return result

    # 函数作用：计算 H2/H4 的最大非对角幅值，并检查是否出现非有限值。
    def _offdiag(h2, h4, ex):
        values = (float((h2 - torch.diag(torch.diag(h2))).abs().max()),
                  float((h4.reshape(-1) * (1 - ex)).abs().max()))
        if not np.isfinite(values).all():
            raise RuntimeError('Nonfinite forward Hamiltonian; refine the grid or solver settings')
        return values

    # 【阶段 3：正向联合流】按格点拆分 O，各卡保留完整 H 副本；不是把 H 的指标切开。
    # 每卡初始 O2[b,i,i]=1（i 为该行对应格点），O4=0，随后与 H 一起演化。
    # 只有 owner 写检查点，避免保存相同 H 的多个副本。
    # Forward scheme A: split operator sites across all selected GPUs.  Each
    # replica owns a private H and evolves H+O dynamically.  H is independent
    # of O, so replicas starting from the same H are mathematically identical;
    # only the selected sampling owner writes checkpoints.
    gpu_count = len(forward_devices)
    base_batch, remainder = divmod(n, gpu_count)
    forward_ranges = []
    cursor = 0
    for rank in range(gpu_count):
        width = base_batch + (1 if rank < remainder else 0)
        forward_ranges.append((cursor, cursor + width))
        cursor += width
    widths = [hi - lo for lo, hi in forward_ranges]
    min_width = min(widths, default=0)
    owner_candidates = [rank for rank, width in enumerate(widths)
                        if width == min_width]
    if len(set(widths)) == 1:
        # Equal batches use the smallest physical GPU ID, independent of the
        # order in which the caller supplied ``gpu_ids``.
        # 匿名函数作用：为选择正向采样负责人提供 GPU 物理编号排序键。
        owner_rank = min(range(gpu_count),
                         key=lambda rank: int(forward_devices[rank].index))
    else:
        # Unequal batches use a least-loaded GPU; ties are deterministic.
        # 匿名函数作用：为等负载情况下选择正向采样负责人提供 GPU 编号排序键。
        owner_rank = min(owner_candidates,
                         key=lambda rank: int(forward_devices[rank].index))
    forward_owner_device = forward_devices[owner_rank]
    if forward_snapshot is None:
        forward_states = []
        for rank, dev in enumerate(forward_devices):
            lo, hi = forward_ranges[rank]
            # Replicate the same initial H, but create operator rows locally.
            # Never allocate a full all-site operator tensor on an intermediate GPU.
            local_h2, local_h4, local_o2, local_o4 = _make_flow_gpu_batch(
                n, initial_h2, initial_h4, lo, hi, dev)
            forward_states.append([local_h2, local_h4, local_o2, local_o4])
        # The state list owns these; loop locals otherwise retain the initial batch.
        del local_h2, local_h4, local_o2, local_o4
        forward_rhs = tuple(_forward_rhs_factory(*forward_masks[rank])
                            for rank in range(gpu_count))

        # CheckpointWriter 接收 H 的快照，负责编码及 GPU→CPU（D2H）传输。
        # 后台工作有容量限制；队列满时正向线程会等待，异步并不代表无上限积压。
        async_checkpoint_d2h = bool(async_checkpoint_d2h)
        with CheckpointWriter(
            compression_options, forward_owner_device, device_h, placement=compression_device,
            asynchronous=async_checkpoint_d2h, queue_size=compression_queue_size,
        ) as checkpoint_writer:
            checkpoint_writer.add(0, *forward_states[owner_rank][:2])
            del initial_h2, initial_h4, init_state
            # Each GPU carries its own evolving H replica. Only the designated
            # sampling owner writes checkpoints; no per-interval H broadcast.
            print(f'[memory joint] forward={list(forward_devices)}, owner={forward_owner_device}, '
                  f'recompute={device_h}, reverse={list(reverse_devices)}, '
                  f'batches={[hi - lo for lo, hi in forward_ranges]}')
            fwd_started = time.perf_counter()
            owner_h2, owner_h4 = forward_states[owner_rank][:2]
            off2, off4 = _offdiag(owner_h2, owner_h4, forward_masks[owner_rank][0])
            final_step = 0
            with ThreadPoolExecutor(max_workers=gpu_count,
                                    thread_name_prefix='forward-flow') as forward_pool:
              for k in range(len(grid) - 1):
                # 默认仅以 H2 达到 cutoff 为停止条件；指定 h4_cutoff 后才同时约束 H4。
                # 走完短网格也能返回结果，但 converged=False 表示未达到所配置的收敛条件。
                # Match branch-0's stopping convention: the flow grid terminates when
                # the quadratic Hamiltonian is diagonal.  H4 is diagnostic by
                # default; supplying h4_cutoff opts into a joint H2/H4 criterion.
                h2_ok = off2 <= cutoff
                h4_ok = h4_cutoff is None or off4 <= h4_cutoff
                if h2_ok and h4_ok:
                    break
                delta = float(grid[k + 1] - grid[k])
                # 函数作用：在指定 GPU/stream 上推进本卡 H+算符批次，并记录该次求导开销。
                def _solve_forward(item):
                    rank, state = item
                    # The complete local site batch is integrated together once for
                    # this interval.  The GPU partition, rather than a second fixed
                    # chunk-size parameter, controls the amount of operator work.
                    return rank, _solve(forward_rhs[rank], tuple(state), delta,
                                        'forward_joint')
                solved = list(forward_pool.map(_solve_forward,
                                               enumerate(forward_states)))
                for rank, result in solved:
                    forward_states[rank] = list(result)
                # Physical-time evolution later replaces these states in place.
                # Keep no stale result tuple holding the whole forward batch.
                del solved, result
                owner_h2, owner_h4 = forward_states[owner_rank][:2]
                final_step = k + 1
                if final_step % ckpt_step == 0:
                    checkpoint_writer.add(final_step, owner_h2, owner_h4)
                off2, off4 = _offdiag(owner_h2, owner_h4, forward_masks[owner_rank][0])
                if progress_callback is not None and final_step % ckpt_step == 0:
                    progress_callback(dict(phase='forward', step=final_step,
                        flow_time=float(grid[final_step]), h2_offdiag_max=off2,
                        elapsed_s=time.perf_counter() - started))
            # 提前收敛或网格末端可能不在固定采样间隔上，仍需保存实际终点。
            if final_step and final_step % ckpt_step:
                checkpoint_writer.add(final_step, owner_h2, owner_h4)
            checkpoints = checkpoint_writer.finish()
            torch.cuda.synchronize(forward_owner_device)
            forward_s = time.perf_counter() - fwd_started
            h2_converged = bool(off2 <= cutoff)
            # Without an explicit H4 threshold there is no H4 convergence claim;
            # H4_offdiag_max remains available for the caller's own criterion.
            h4_converged = None if h4_cutoff is None else bool(off4 <= h4_cutoff)
            converged = h2_converged and (h4_converged is not False)
            reached_grid_end = final_step >= len(grid) - 1
            if converged:
                flow_termination_reason = 'h2_h4_cutoff' if stop_on_h4 else 'h2_cutoff'
            elif reached_grid_end:
                flow_termination_reason = 'flow_lmax_insufficient'
            else:
                flow_termination_reason = 'flow_grid_exhausted'
            print(f'[memory joint] steps={final_step}, H2_offdiag={off2:.3e}, '
                  f'H4_offdiag={off4:.3e}, converged={converged}, '
                  f'reason={flow_termination_reason}')
            if progress_callback is not None:
                progress_callback(dict(phase='forward_complete', step=final_step,
                    flow_time=float(grid[final_step]), h2_offdiag_max=off2,
                    converged=converged, elapsed_s=time.perf_counter() - started))
        checkpoint_d2h_bytes = checkpoint_writer.d2h_bytes
        checkpoint_d2h_events = checkpoint_writer.events
        checkpoint_staging_bytes = checkpoint_writer.pinned_peak_bytes
    else:
        restored = forward_snapshot.metadata
        owner_rank = restored['owner_rank']
        forward_owner_device = forward_devices[owner_rank]
        checkpoint_compression = restored['checkpoint_compression']
        forward_states = forward_snapshot.load_states(forward_devices, forward_ranges)
        checkpoints = forward_snapshot.load_checkpoints()
        forward_rhs = ()
        async_checkpoint_d2h = bool(async_checkpoint_d2h)
        final_step = restored['final_step']
        ckpt_step = restored['ckpt_step']
        ckpt_step_requested = restored['ckpt_step_requested']
        checkpoint_plan = restored['checkpoint_plan']
        off2, off4 = restored['off2'], restored['off4']
        converged = restored['converged']
        h2_converged, h4_converged = restored['h2_converged'], restored['h4_converged']
        flow_termination_reason = restored['flow_termination_reason']
        checkpoint_writer = restored_writer_metrics()
        checkpoint_d2h_bytes, checkpoint_d2h_events, checkpoint_staging_bytes = 0, [], 0
        forward_s = 0.0
        if progress_callback is not None:
            progress_callback(dict(phase='forward_restored', step=final_step,
                flow_time=float(grid[final_step]), forward_skipped=True,
                elapsed_s=time.perf_counter() - started))
    if save_forward_to is not None:
        snapshot_metadata = dict(final_step=int(final_step), ckpt_step=int(ckpt_step),
            owner_rank=int(owner_rank), run_config=capture_run_config(locals()),
            t_val=float(t_val), gpu_ids=list(ids),
            ckpt_step_requested=None if ckpt_step_requested is None else int(ckpt_step_requested),
            checkpoint_plan=checkpoint_plan,
            off2=float(off2), off4=float(off4), cutoff=float(cutoff), h4_cutoff=h4_cutoff,
            converged=bool(converged), h2_converged=bool(h2_converged), h4_converged=h4_converged,
            flow_termination_reason=flow_termination_reason,
            initialization_metadata=initialization_metadata,
            checkpoint_compression=checkpoint_compression,
            compression_parameters=dict(eps=compression_eps, atol=compression_atol, rtol=compression_rtol,
                max_rank=compression_max_rank, oversample=compression_oversample, niter=compression_niter,
                min_savings=compression_min_savings, seed=compression_seed),
            original_forward_s=forward_s, forward_nfe=nfe['forward_joint'],
            forward_solves=solves['forward_joint'], rtol=rtol, atol=atol,
            ode_error_control=ode_error_control, solver=solver, substeps=substeps)
        save_forward_snapshot(save_forward_to, n=n, grid=grid, states=forward_states,
            ranges=forward_ranges, checkpoints=checkpoints, metadata=snapshot_metadata)
        if progress_callback is not None:
            progress_callback(dict(phase='forward_saved', snapshot=str(save_forward_to),
                step=final_step, elapsed_s=time.perf_counter() - started))
        if forward_only:
            return dict(forward_snapshot=str(save_forward_to), forward_only=True,
                full_pipeline_completed=False, steps_evolved=final_step, converged=converged,
                nfe=nfe, ode_solves=solves, elapsed_s=time.perf_counter() - started)
    # The sampling owner keeps final H for its direct CPU return. Operator
    # batches remain on their own GPUs; no output-only GPU copy is needed.
    H2, H4 = forward_states[owner_rank][:2]
    # Capture the flow-only operator trajectory before physical-time evolution.
    forward_ops = (
        np.concatenate([state[2].cpu().numpy() for state in forward_states], axis=0),
        np.concatenate([state[3].cpu().numpy() for state in forward_states], axis=0),
    ) if return_operators else None

    # 【阶段 4：物理时间演化】此处才使用 t_val，沿用 operators.py 中的截断公式。
    # t_val=0 时这一阶段保持 O 不变，可用于检查正向/反向流的数值往返误差。
    # 所有后端保留 O2/O4 的实部、虚部四个算符分量。
    # Share H-dependent coefficients across the complete local batch. Each
    # worker submits only to its own GPU; full operators never move here.
    evo_started = time.perf_counter()
    # 函数作用：在本卡计算整批算符的物理时间演化，返回分离的实部/虚部。
    def _evolve_physical_batch(rank):
        dev = forward_devices[rank]
        local_h2, local_h4, local_o2, local_o4 = forward_states[rank]
        with torch.cuda.device(dev):
            result = _time_evolve_memory_batch_real(
                local_o2, local_o4, local_h2, local_h4, float(t_val))
            torch.cuda.current_stream(dev).synchronize()
        return list(result)

    with ThreadPoolExecutor(max_workers=gpu_count,
                            thread_name_prefix='physical-time') as physical_pool:
        forward_operator_states = list(physical_pool.map(
            _evolve_physical_batch, range(gpu_count)))
    time_evo_s = time.perf_counter() - evo_started
    # Keep the forward placement initially.  ``operator_site_ids`` is
    # explicit because a later adaptive migration may append non-contiguous
    # sites to a GPU; tensor row position is never used as the physical site
    # identity.
    reverse_ranges = list(forward_ranges)
    operator_states = forward_operator_states
    # 行位置可能随多卡迁移改变，site_ids 才是格点身份；最终 CDW 权重也必须按它计算。
    operator_site_ids = [
        torch.arange(lo, hi, device=reverse_devices[rank], dtype=torch.long)
        for rank, (lo, hi) in enumerate(reverse_ranges)
    ]
    operator_redistribution_bytes = 0
    for dev in reverse_devices:
        torch.cuda.synchronize(dev)
    reverse_entry_report = None
    if save_forward_to is not None or forward_snapshot is not None:
        reverse_entry_report = verify_reverse_entry(
            save_forward_to if save_forward_to is not None else resume_forward_from,
            h_states=[state[:2] for state in forward_states], operator_states=operator_states,
            t_val=t_val, saving=save_forward_to is not None, mode=snapshot_mode)
        if _snapshot_resume_report is not None:
            _snapshot_resume_report['reverse_entry'] = reverse_entry_report
        if progress_callback is not None:
            progress_callback(dict(phase='reverse_entry_verified', **reverse_entry_report,
                elapsed_s=time.perf_counter() - started))
    del forward_operator_states
    del forward_states, forward_rhs

    # 【阶段 5：反向计划与资源限额】CPU 保存少量 H，GPU 按需重建局部稠密轨迹。
    # “段”是一批可供反向积分使用的 H 锚点，不是把整条流轨迹永久留在显存。
    # A worker recomputes on device_h while reverse consumers integrate their
    # local operator batches. Compact checkpoint prefetch has its own slots;
    # large dense reconstructed segments keep a separate VRAM-bounded limit.
    telemetry_lock = threading.Lock()
    telemetry = {
        'producer_records': [], 'consumer_records': [],
        'queue_full_puts': 0, 'queue_empty_gets': 0,
        'producer_credit_waits': 0, 'producer_credit_wait_s': 0.0,
        'consumer_queue_wait_s': 0.0,
        'slot_event_waits': 0, 'slot_event_wait_s': 0.0,
        'producer_done': 0, 'consumer_done': 0,
    }
    telemetry_record_limit = 4096

    # 函数作用：在锁保护下写入流水线事件或统计记录。
    def _telemetry_record(kind, record):
        with telemetry_lock:
            records = telemetry[f'{kind}_records']
            if len(records) < telemetry_record_limit:
                records.append(record)
            telemetry[f'{kind}_done'] += 1

    replay_counts = plan_intervals[:final_step]
    # Index every external replay endpoint once. Checkpoints are reusable H
    # anchors, not endpoints that must be recomputed from the previous one.
    replay_grid = [float(grid[0])]
    checkpoint_mesh = [0]
    for k, count in enumerate(replay_counts):
        local_times = (grid[k:k + 2] if count == 1 else
                       np.linspace(grid[k], grid[k + 1], count + 1))
        replay_grid.extend(float(value) for value in local_times[1:])
        checkpoint_mesh.append(len(replay_grid) - 1)
    # 从最后一个检查点区间向前排段。非首段不重复提供右端检查点：上一段已用过它。
    # 每段还负责从自身左检查点出发的反向区间，避免跨段边界漏掉一步。
    segment_plans = []
    for checkpoint_idx in range(len(checkpoints) - 2, -1, -1):
        start = checkpoint_mesh[checkpoints[checkpoint_idx].step]
        end = checkpoint_mesh[checkpoints[checkpoint_idx + 1].step]
        first = checkpoint_idx == len(checkpoints) - 2
        reverse_left = max(0, start - 1)
        reverse_right = end if first else end - 1
        # H0 is not a right anchor. A final zero-work segment is needed only
        # to finish an explicitly requested deferred H endpoint diagnostic.
        if reverse_right == reverse_left and not check_backward_h:
            continue
        segment_plans.append(dict(checkpoint_idx=checkpoint_idx, start=start, end=end,
                                  reverse_left=reverse_left, reverse_right=reverse_right,
                                  first=first, points=end - start + int(first)))
    segments = [plan['checkpoint_idx'] for plan in segment_plans]
    max_segment_points = max((plan['points'] for plan in segment_plans), default=0)
    if max_segment_points > replay_max_points:
        raise ValueError(
            f'Reconstructed segment needs {max_segment_points} points, exceeding '
            f'replay_max_points={replay_max_points}. Reduce ckpt_step or refine dl_list; '
            'increase replay_max_points only if GPU memory allows.')
    per_h = (n**2 + n**4) * 4
    per_operator = 2 * per_h
    max_checkpoint_bytes = max((c.nbytes for c in checkpoints), default=per_h)
    # A conservative per-slot estimate includes one encoded host payload, one
    # encoded device payload, and the source/destination replay trajectories.
    # It is used only to cap the scheduler; actual allocations are measured in
    # staging_peak and peak_allocated_bytes later.
    estimated_slot_bytes = max(1, 2 * max_checkpoint_bytes
                                  + 2 * max_segment_points * per_h)
    try:
        with torch.cuda.device(device_h):
            free_h, _ = torch.cuda.mem_get_info(device_h)
        free_by_device = [free_h]
        for dev in reverse_devices:
            if dev != device_h:
                free_dev, _ = torch.cuda.mem_get_info(dev)
                free_by_device.append(free_dev)
        memory_budget = int(min(free_by_device) * adaptive_memory_fraction)
        memory_slot_limit = max(1, memory_budget // estimated_slot_bytes)
    except Exception:
        memory_budget = 0
        memory_slot_limit = max_segment_slots
    effective_max_slots = max(1, min(max_segment_slots, int(memory_slot_limit)))
    initial_segment_slots = min(initial_segment_slots, effective_max_slots)
    # Compact encoded payload slots do not imply additional dense segments.
    # Cap this separate allocation by a small fraction of the measured budget.
    checkpoint_slot_limit = (max(2, int(memory_budget * .05) // max_checkpoint_bytes)
                             if memory_budget else checkpoint_prefetch_slots)
    if prefetch and segments and memory_budget and 2 * max_checkpoint_bytes > memory_budget:
        raise ValueError('Available GPU budget cannot hold the required two checkpoint prefetch slots')
    checkpoint_slot_count = max(2, min(checkpoint_prefetch_slots, checkpoint_slot_limit))
    prefetch_state = {'ahead': min(1, checkpoint_slot_count - 1),
                      'lead_s_ema': None, 'changes': []}
    checkpoint_stage_times = {}
    slot_state = {
        'active': int(initial_segment_slots),
        'initial': int(initial_segment_slots),
        'maximum': int(effective_max_slots),
        'memory_budget_bytes': int(memory_budget),
        'estimated_slot_bytes': int(estimated_slot_bytes),
        'changes': [],
    }
    # The event inbox must never block completion/error notifications behind
    # a full segment queue. Actual GPU allocations are bounded by slot credits.
    # work_queue 是控制/完成消息收件箱；显存由 inflight_count 的段名额限制。
    # 若用满载的数据队列堵住错误/完成通知，就可能使释放名额的消息也无法送达。
    work_queue = queue.Queue()
    device_queues = [queue.Queue() for _ in reverse_devices]
    completion_queues = [queue.Queue() for _ in reverse_devices]
    transfer_queue = queue.Queue()
    scheduling_condition = threading.Condition()
    scheduling_progress = {'started': -1, 'pause_after': None}
    completed_by_rank = [-1] * len(reverse_devices)
    resident_segments = [0] * len(reverse_devices)
    peak_resident_segments = [0] * len(reverse_devices)
    peak_inflight_count = 0
    rebalance_rendezvous = []
    inflight_condition = threading.Condition()
    inflight_count = 0

    # 函数作用：等待并占用在途段名额，限制同时驻留的稠密轨迹段数量。
    def _acquire_segment_slot():
        nonlocal inflight_count, peak_inflight_count
        wait_started = time.perf_counter()
        with inflight_condition:
            while inflight_count >= slot_state['active'] and not stop.is_set():
                inflight_condition.wait(timeout=0.1)
            if stop.is_set():
                return False, time.perf_counter() - wait_started
            inflight_count += 1
            peak_inflight_count = max(peak_inflight_count, inflight_count)
        return True, time.perf_counter() - wait_started

    # 函数作用：归还在途段名额并唤醒等待生产的线程。
    def _release_segment_slot():
        nonlocal inflight_count
        with inflight_condition:
            inflight_count = max(0, inflight_count - 1)
            inflight_condition.notify_all()

    # 函数作用：在容量范围内调整允许的在途段数量，记录原因和观测数据。
    def _set_active_slots(new_value, reason, measured):
        new_value = max(1, min(slot_state['maximum'], int(new_value)))
        old_value = slot_state['active']
        if new_value == old_value:
            return False
        with inflight_condition:
            slot_state['active'] = new_value
            inflight_condition.notify_all()
        # Existing packets remain valid after shrink; new production waits
        # for credits. Control/completion messages are always deliverable.
        slot_state['changes'].append({
            'old': int(old_value), 'new': int(new_value),
            'reason': str(reason), 'measured': dict(measured),
            'segment_consumed': int(telemetry['consumer_done']),
        })
        return True

    slot_policy_history = []

    # 函数作用：依据重算周期、消费者等待与名额压力，调整流水线段缓冲容量。
    def _maybe_adjust_slots():
        # 段名额用于重叠准备、传输和计算；增加名额也会增加稠密轨迹占用。
        # 调整要结合消费者等待、名额压力和内存预算，不能仅凭重算卡较慢就扩容。
        if not adaptive_scheduling or not prefetch:
            return
        records = telemetry['consumer_records']
        if len(records) < adaptive_window or len(records) % adaptive_window:
            return
        recent = records[-adaptive_window:]
        h_rank = reverse_devices.index(device_h)
        remote = [rank for rank in range(len(reverse_devices)) if rank != h_rank]
        if not remote:
            return  # There is no remote consumer whose jitter needs buffering.
        # R produces one trajectory per FULL decode/replay/local-O cycle.
        # H-only submission time is not its sustainable production period.
        r_times = np.asarray([r['h_gpu_cycle_s'] for r in recent])
        other_times = np.asarray([max(r['consumer_gpu_compute_s'][g] for g in remote)
                                  for r in recent])
        starvation = float(np.mean([max(
            r['consumer_gpu_between_segments_gpu_s'][g] + r['consumer_gpu_data_wait_s'][g]
            for g in remote) for r in recent]))
        credit_wait = float(np.mean([r['producer_credit_wait_s'] for r in recent]))
        r_mean, other_mean = float(r_times.mean()), float(other_times.mean())
        measured = dict(r_cycle_mean_s=r_mean, remote_compute_mean_s=other_mean,
                        r_cycle_p95_s=float(np.percentile(r_times, 95)),
                        remote_compute_p95_s=float(np.percentile(other_times, 95)),
                        remote_starvation_mean_s=starvation,
                        producer_credit_wait_mean_s=credit_wait)
        current = slot_state['active']
        noise_floor = max(1e-4, .01 * max(r_mean, other_mean))
        target, reason = current, 'balanced_or_no_buffer_pressure'
        if current < 2 and (credit_wait > noise_floor or starvation > noise_floor):
            target, reason = 2, 'restore_overlap_capacity'
        elif r_mean > other_mean * (1.0 + adaptive_hysteresis):
            # More cache cannot fix a sustained R throughput deficit.
            reason = 'r_full_cycle_bottleneck'
        elif credit_wait > noise_floor and starvation > noise_floor:
            target, reason = current + 1, 'credit_pressure_with_consumer_starvation'
        elif current > 2 and credit_wait <= noise_floor and all(
                r['peak_resident_segments'] < current - 1 for r in recent):
            target, reason = current - 1, 'unused_buffer_capacity'
        changed = _set_active_slots(target, reason, measured)
        slot_policy_history.append(dict(segment=int(telemetry['consumer_done']),
            old=current, new=int(slot_state['active']), changed=changed,
            reason=reason, **measured))
    transfer_stats = dict(h2d_bytes=0, d2d_bytes=0, d2h_bytes=checkpoint_d2h_bytes,
                          operator_redistribution_bytes=int(operator_redistribution_bytes))
    h2d_events, recompute_events, d2d_events = [], [], []
    stream_h = torch.cuda.Stream(device=device_h)
    # R's producer thread submits H and the local ODE to this same stream in
    # one host-side sequence.  Remote ODEs still have independent workers;
    # their D2D inputs are submitted by the transfer worker.
    h_compute_condition = threading.Condition()
    h_compute_progress = {'submitted': -1}
    copy_h = torch.cuda.Stream(device=device_h)
    send_h = torch.cuda.Stream(device=device_h)
    copy_streams = [torch.cuda.Stream(device=dev) for dev in reverse_devices]
    operator_streams = [stream_h if dev == device_h else torch.cuda.Stream(device=dev)
                        for dev in reverse_devices]
    stream_h.wait_stream(torch.cuda.current_stream(device_h))
    copy_h.wait_stream(torch.cuda.current_stream(device_h))
    send_h.wait_stream(torch.cuda.current_stream(device_h))
    for dev, copy_stream in zip(reverse_devices, copy_streams):
        copy_stream.wait_stream(torch.cuda.current_stream(dev))
    for dev, compute_stream in zip(reverse_devices, operator_streams):
        compute_stream.wait_stream(torch.cuda.current_stream(dev))

    # 函数作用：在显式复制 stream 上把张量复制到目标卡，用于锚点、迁移和结果。
    def _copy_device_tensor(value, target_rank, target_stream):
        """D2D for anchors/migrations/results, with both copy streams explicit."""
        target_dev = reverse_devices[target_rank]
        if value.device == target_dev:
            return value
        source_rank = reverse_devices.index(value.device)
        source_copy = send_h if value.device == device_h else copy_streams[source_rank]
        destination_copy = copy_streams[target_rank]
        produced = torch.cuda.Event()
        produced.record(torch.cuda.current_stream(value.device))
        with torch.cuda.stream(source_copy), torch.cuda.stream(destination_copy):
            source_copy.wait_event(produced)
            result = value.to(target_dev, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record(destination_copy)
        value.record_stream(source_copy)
        target_stream.wait_event(copied)
        result.record_stream(target_stream)
        return result
    backward_rhs = tuple(_backward_rhs_factory(*reverse_masks[rank])
                         for rank in range(len(reverse_devices)))
    pending_backward_h = [None] * len(reverse_devices)
    stages = []
    prefetch_condition = threading.Condition()
    prefetch_progress = {'cursor': 0, 'completed': -1, 'ready': {}, 'error': None}
    staging_peak = dict(host=0, gpu=0)
    if prefetch and segments:
        stages = [dict(host=None, gpu=None, ready=None, consumed=None, index=None)
                  for _ in range(checkpoint_slot_count)]

    # 函数作用：把 CPU 编码检查点装入有界锁页缓冲并异步送到 H 重算 GPU，记录就绪事件。
    def _stage(pos):
        # CPU 编码载荷 → 锁页暂存 → GPU 编码载荷；真正解码在重算 compute stream 上进行。
        # ready 事件标记 H2D 传输可用，consumed 事件保护槽位复用时的数据生命周期。
        slot = stages[pos % checkpoint_slot_count]
        if slot['index'] == pos:
            return slot
        for event in (slot['ready'], slot['consumed']):
            if event is not None:
                wait_started = time.perf_counter()
                event.synchronize()
                wait_elapsed = time.perf_counter() - wait_started
                with telemetry_lock:
                    telemetry['slot_event_wait_s'] += wait_elapsed
                    if wait_elapsed > 1e-7:
                        telemetry['slot_event_waits'] += 1
        # Formats/ranks may differ. Only bounded slots own pinned/device
        # payloads; the full checkpoint collection remains pageable on CPU.
        stage_started = time.perf_counter()
        slot.update(host=None, gpu=None)
        checkpoint = checkpoints[segments[pos]]
        host = checkpoint.with_tensors(
            torch.empty(t.shape, dtype=t.dtype, device='cpu', pin_memory=True)
            for t in checkpoint.tensors)
        for dst, src in zip(host.tensors, checkpoint.tensors):
            dst.copy_(src)
        with torch.cuda.stream(copy_h):
            begin, ready = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record(copy_h)
            gpu = checkpoint.with_tensors(t.to(device_h, non_blocking=True) for t in host.tensors)
            ready.record(copy_h)
        slot.update(host=host, gpu=gpu, ready=ready, consumed=None, index=pos)
        checkpoint_stage_times[pos] = {
            'host_prepare_s': time.perf_counter() - stage_started,
            'begin': begin, 'ready': ready,
        }
        staging_peak['host'] = max(staging_peak['host'], sum(
            st['host'].nbytes for st in stages if st['host'] is not None))
        staging_peak['gpu'] = max(staging_peak['gpu'], sum(
            st['gpu'].nbytes for st in stages if st['gpu'] is not None))
        h2d_events.append((begin, ready))
        transfer_stats['h2d_bytes'] += checkpoint.nbytes
        return slot

    # 函数作用：向完成协调队列发布段元数据、结束或错误消息。
    def _publish(item):
        while not stop.is_set():
            try:
                work_queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                with telemetry_lock:
                    telemetry['queue_full_puts'] += 1
        return False

    # 函数作用：按预取窗口提前准备 CPU 检查点和 H2D 传输，减少 H 重算等待。
    def _prefetch_worker():
        # 预取线程只提前准备后续检查点；ahead 控制领先量，不提前执行反向 O 积分。
        """Prepare pinned buffers/H2D ahead without blocking H recompute CPU work."""
        try:
            with torch.cuda.device(device_h), torch.no_grad():
                for pos in range(len(segments)):
                    with prefetch_condition:
                        while not stop.is_set() and (
                                pos > prefetch_progress['cursor'] + prefetch_state['ahead']
                                or pos - checkpoint_slot_count > prefetch_progress['completed']):
                            prefetch_condition.wait(timeout=0.1)
                        if stop.is_set():
                            return
                    slot = _stage(pos)
                    with prefetch_condition:
                        prefetch_progress['ready'][pos] = slot
                        prefetch_condition.notify_all()
        except Exception as exc:
            with prefetch_condition:
                prefetch_progress['error'] = exc
                prefetch_condition.notify_all()
        finally:
            copy_h.synchronize()

    # 函数作用：等待并取得指定段的预取检查点；传播预取失败或取消状态。
    def _take_prefetched(pos):
        started_wait = time.perf_counter()
        with prefetch_condition:
            while pos not in prefetch_progress['ready']:
                if prefetch_progress['error'] is not None:
                    raise RuntimeError('Checkpoint prefetch worker failed') from prefetch_progress['error']
                if stop.is_set():
                    raise RuntimeError('Checkpoint prefetch cancelled')
                prefetch_condition.wait(timeout=0.1)
            slot = prefetch_progress['ready'].pop(pos)
        return slot, time.perf_counter() - started_wait

    # 【阶段 6：反向流水线】按下面的提交关系阅读，最后再看主线程的完成消息循环：
    # prefetch → producer（解码/重算 H）→ 本卡 O；transfer → 远端 operator → completion。
    # 本卡 H 与 O 共用计算 stream；远端卡用各自的 FIFO 队列独立推进。
    # 函数作用：逆序解码检查点、重算未保存 H、发布轨迹段并提交本卡反向算符工作。
    def _producer():
        try:
            with torch.cuda.device(device_h), torch.no_grad():
                for pos, checkpoint_idx in enumerate(segments):
                    with h_compute_condition:
                        while h_compute_progress['submitted'] < pos - 1 and not stop.is_set():
                            h_compute_condition.wait(timeout=0.1)
                        if stop.is_set():
                            return
                    acquired, credit_elapsed = _acquire_segment_slot()
                    if not acquired:
                        return
                    scheduling_wait_started = time.perf_counter()
                    with scheduling_condition:
                        while (scheduling_progress['pause_after'] is not None and
                               pos > scheduling_progress['pause_after'] and not stop.is_set()):
                            scheduling_condition.wait(timeout=0.1)
                        if stop.is_set():
                            return
                        scheduling_progress['started'] = pos
                    scheduling_wait_s = time.perf_counter() - scheduling_wait_started
                    if credit_elapsed > 1e-5:
                        with telemetry_lock:
                            telemetry['producer_credit_waits'] += 1
                            telemetry['producer_credit_wait_s'] += credit_elapsed
                    producer_started = time.perf_counter()
                    start = checkpoints[checkpoint_idx].step
                    end = checkpoints[checkpoint_idx + 1].step
                    plan = segment_plans[pos]
                    replay_times = replay_grid[plan['reverse_left']:plan['reverse_right'] + 1]
                    recompute_started = time.perf_counter()
                    prefetch_wait_s = 0.0
                    checkpoint_ready = None
                    with torch.cuda.stream(stream_h):
                        prepare_begin = torch.cuda.Event(enable_timing=True)
                        prepare_begin.record(stream_h)
                        if prefetch:
                            slot, prefetch_wait_s = _take_prefetched(pos)
                            checkpoint_ready = bool(slot['ready'].query())
                            stream_h.wait_event(slot['ready'])
                            checkpoint_on_compute = torch.cuda.Event(enable_timing=True)
                            checkpoint_on_compute.record(stream_h)
                            h2, h4 = decode_checkpoint(slot['gpu'])
                        else:
                            begin, ready = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            begin.record(stream_h)
                            checkpoint = checkpoints[checkpoint_idx]
                            encoded = checkpoint.with_tensors(t.to(device_h) for t in checkpoint.tensors)
                            ready.record(stream_h)
                            checkpoint_on_compute = ready
                            h2d_events.append((begin, ready))
                            transfer_stats['h2d_bytes'] += checkpoint.nbytes
                            h2, h4 = decode_checkpoint(encoded)
                            del encoded
                        begin = torch.cuda.Event(enable_timing=True)
                        done = torch.cuda.Event(enable_timing=True)
                        begin.record(stream_h)
                        recompute_nfe_before = nfe['recompute_h']
                        # 各段按反向顺序消费，但段内 H 从已保存的左检查点正向重算。
                        # 只补齐中间 H；已保存的检查点端点无需再次积分得到。
                        # Allocate final segment storage once. A list followed by
                        # stack retains a second complete trajectory at this peak.
                        segment_h = tuple(value.new_empty((plan['points'], *value.shape))
                                          for value in (h2, h4))
                        segment_h[0][0].copy_(h2)
                        segment_h[1][0].copy_(h4)
                        # Stop BEFORE the next saved checkpoint: it has already
                        # been used as a right anchor by the preceding block.
                        for mesh in range(plan['start'], plan['end'] - 1):
                            h2, h4 = _solve(_recompute_rhs, (h2, h4),
                                           replay_grid[mesh + 1] - replay_grid[mesh],
                                           'recompute_h')
                            point = mesh + 1 - plan['start']
                            segment_h[0][point].copy_(h2)
                            segment_h[1][point].copy_(h4)
                        if plan['first']:
                            # Final H is already live after physical evolution.
                            # Reuse it directly; no final-checkpoint H2D or solve.
                            h_rank = reverse_devices.index(device_h)
                            segment_h[0][-1].copy_(_copy_device_tensor(H2, h_rank, stream_h))
                            segment_h[1][-1].copy_(_copy_device_tensor(H4, h_rank, stream_h))
                            transfer_stats['final_anchor_d2d_bytes'] = (
                                per_h if forward_owner_device != device_h else 0)
                        del h2, h4
                        done.record(stream_h)
                        recompute_events.append((begin, done))
                        if prefetch:
                            slot['consumed'] = done
                    # H has been submitted, not host-synchronized. Its event
                    # protects both the local O solve and source D2D stream.
                    # Publish metadata before workers can post completions.
                    # 走到这里表示 CPU 已提交 H 工作；GPU 是否完成由 done 事件约束。
                    h_submitted = time.perf_counter()
                    if prefetch:
                        with prefetch_condition:
                            prefetch_progress['completed'] = pos
                            prefetch_progress['cursor'] = pos + 1
                            prefetch_condition.notify_all()
                    stage_time = checkpoint_stage_times.pop(pos, None)
                    producer_record = {
                        'index': int(pos), 'start_step': int(start), 'end_step': int(end),
                        'points': int(plan['points']),
                        'reverse_start_l': float(replay_times[-1]),
                        'reverse_end_l': float(replay_times[0]),
                        'reverse_intervals': len(replay_times) - 1,
                        'recompute_intervals': max(0, plan['end'] - plan['start'] - 1),
                        'recompute_nfe': int(nfe['recompute_h'] - recompute_nfe_before),
                        'reused_checkpoint_anchor': int(start) if start else None,
                        'recompute_submit_wall_s': float(h_submitted - recompute_started),
                        'producer_credit_wait_s': float(credit_elapsed),
                        'producer_scheduling_wait_s': float(scheduling_wait_s),
                        'checkpoint_bytes': int(checkpoints[checkpoint_idx].nbytes),
                        'checkpoint_prefetch_host_wait_s': float(prefetch_wait_s),
                        'checkpoint_ready_before_recompute': checkpoint_ready,
                        'producer_started_s': producer_started - reverse_started,
                        'h_submitted_s': h_submitted - reverse_started,
                        '_prepare_begin': prepare_begin, '_h_done': done,
                        '_h_recompute_begin': begin,
                        '_checkpoint_on_compute': checkpoint_on_compute,
                        '_checkpoint_stage': stage_time,
                    }
                    if not _publish(('segment', producer_record)):
                        return
                    # The R thread submits both sides of the same-stream handoff.
                    # Put D2D in its independent worker first so remote copies
                    # can overlap the local ODE submission and execution.
                    h_rank = reverse_devices.index(device_h)
                    # 先交给独立传输线程，再直接提交本卡 O。D2D 与本卡 O 可并行等待 H 就绪。
                    # 下一段 H 接在同一 stream 的本卡 O 后面，无需 CPU 等待本卡 O 完成。
                    transfer_queue.put((pos, segment_h, done, replay_times, plan))
                    local_result = _consume_operator_segment(
                        h_rank, segment_h, done, replay_times, plan, pos)
                    completion_queues[h_rank].put((pos, local_result, segment_h))
                    del segment_h
                _publish(('done', None))
        except Exception as exc:
            _publish(('error', exc))
        finally:
            # In particular, never release pinned buffers with outstanding DMA.
            for stream in (stream_h, copy_h, send_h, *copy_streams):
                stream.synchronize()

    # 函数作用：以固定设备顺序独立提交 H 段 D2D 广播，使传输与本卡 ODE 提交重叠。
    def _transfer_worker():
        """Fixed device-order D2D, submitted independently of R compute."""
        # D2D 是卡间复制；每张远端卡拿到自己的 ready_dev 即可推进，不必等所有卡收齐。
        # record_stream 让分配器知道张量仍被异步 stream 使用，避免内存提前复用。
        try:
            with torch.cuda.device(device_h), torch.no_grad():
                while not stop.is_set():
                    try:
                        task = transfer_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if task is None:
                        return
                    pos, segment_h, h_ready, replay_times, plan = task
                    started = time.perf_counter()
                    segment_copy_events = [None] * len(reverse_devices)
                    send_h.wait_event(h_ready)
                    for rank, dev in enumerate(reverse_devices):
                        if dev == device_h:
                            continue
                        if stop.is_set():
                            return
                        copy_stream = copy_streams[rank]
                        # .to uses the source current stream; select both ends.
                        with torch.cuda.stream(send_h), torch.cuda.stream(copy_stream):
                            begin_copy = torch.cuda.Event(enable_timing=True)
                            ready_dev = torch.cuda.Event(enable_timing=True)
                            begin_copy.record(copy_stream)
                            segment_dev = tuple(value.to(dev, non_blocking=True)
                                                for value in segment_h)
                            ready_dev.record(copy_stream)
                        for value in segment_h:
                            value.record_stream(send_h)
                        del value
                        d2d_events.append((begin_copy, ready_dev))
                        segment_copy_events[rank] = (begin_copy, ready_dev)
                        transfer_stats['d2d_bytes'] += plan['points'] * per_h
                        # This card need not wait for later cards' submissions.
                        device_queues[rank].put((pos, segment_dev, ready_dev, replay_times, plan))
                        del segment_dev
                    _publish(('transfers_submitted', (pos, dict(
                        _d2d_events=segment_copy_events,
                        d2d_submit_wall_s=time.perf_counter() - started,
                        d2d_submit_started_s=started - reverse_started,
                        producer_finished_s=time.perf_counter() - reverse_started))))
                    del task, segment_h, h_ready, replay_times, plan
        except Exception as exc:
            work_queue.put(('transfer_error', exc))
        finally:
            for copy_stream in (send_h, *copy_streams):
                copy_stream.synchronize()

    reverse_started = time.perf_counter()
    prefetch_worker = None
    if prefetch and segments:
        prefetch_worker = threading.Thread(
            target=_prefetch_worker, name='memory-flow-prefetch', daemon=True)
        prefetch_worker.start()
    worker = threading.Thread(target=_producer, name='memory-flow-recompute', daemon=True)
    prefetch_warmup_s = 0.0
    wait_s, reverse_ode_s = 0.0, 0.0
    h_error = 0.0
    h_scaled_error = 0.0
    # 函数作用：在算符所属 GPU 上消费一段 H 轨迹；按右端点重置 H 后联合反向积分算符。
    def _consume_operator_segment(rank, segment, ready_event, replay_times, plan, pos):
        """Reverse-integrate one operator batch on its owning GPU."""
        # segment2=(段内点数,n,n)，segment4=(段内点数,n,n,n,n)。
        # 算符状态跨区间连续传递，H 则每个区间都从轨迹中的右端参考重新加载。
        dev = reverse_devices[rank]
        segment2, segment4 = segment
        local_operators = tuple(operator_states[rank])
        local_h_error = 0.0
        local_scaled_error = 0.0
        local_boundary_error = 0.0
        local_interior_error = 0.0
        started_local = time.perf_counter()
        compute_stream = operator_streams[rank]
        with torch.cuda.device(dev), torch.cuda.stream(compute_stream):
            stream = compute_stream
            wait_begin = torch.cuda.Event(enable_timing=True)
            compute_begin = torch.cuda.Event(enable_timing=True)
            compute_end = torch.cuda.Event(enable_timing=True)
            ready_at_start = bool(ready_event.query())
            wait_begin.record(stream)
            stream.wait_event(ready_event)
            # wait_event 建立 GPU stream 的依赖；它不等于在此处阻塞 CPU 等待 GPU 完成。
            compute_begin.record(stream)
            for tensor in segment:
                tensor.record_stream(stream)
            rhs = backward_rhs[rank]
            rhs_calls_before = rhs.calls
            # 函数作用：按缩放误差比较积分 H 端点与参考锚点，过大或非有限时报告稳定性失败。
            def check_endpoint(actual_h, left_h, right_h, left_l, right_l, saved_anchor=False):
                nonlocal local_h_error, local_scaled_error, local_boundary_error, local_interior_error
                defects = []
                for actual, expected, right in zip(actual_h, left_h, right_h):
                    difference = (actual - expected).abs()
                    scale = atol + rtol * torch.maximum(expected.abs(), right.abs())
                    defects.append((difference / scale).max())
                    absolute = float(difference.max())
                    local_h_error = max(local_h_error, absolute)
                    if saved_anchor:
                        local_boundary_error = max(local_boundary_error, absolute)
                    else:
                        local_interior_error = max(local_interior_error, absolute)
                defect = float(torch.stack(defects).max())
                local_scaled_error = max(local_scaled_error, defect)
                if not np.isfinite(defect) or defect > 100.0:
                    raise RuntimeError(
                        f'Unstable backward Hamiltonian on [{left_l}, {right_l}]: '
                        f'scaled endpoint error={defect:.3g}. Refine dl_list, '
                        'set reverse_max_step explicitly, or tighten rtol/atol.')

            if check_backward_h and pending_backward_h[rank] is not None:
                # The previous block also consumed its checkpoint's outgoing
                # reverse interval. Its left reference only becomes available
                # now; defer this diagnostic instead of recomputing that H.
                actual_h, right_h, left_l, right_l = pending_backward_h[rank]
                check_endpoint(actual_h, tuple(value[-1] for value in segment),
                               right_h, left_l, right_l, saved_anchor=True)
                pending_backward_h[rank] = None
                del actual_h, right_h
            for local in range(len(replay_times) - 2, -1, -1):
                # 例如 l2→l1 必须使用 H(l2) 起步；下一步 l1→l0 改用轨迹里的 H(l1)。
                # 前一步反向积分得到的 H 只可用于诊断，不能带入下一步累积反向漂移。
                # H(l_{k+1}) is the anchor for an inverse step, NOT H(l_k).
                right_index = plan['reverse_left'] + local + 1 - plan['start']
                right2, right4 = segment2[right_index], segment4[right_index]
                result = _solve(
                    rhs,
                    (right2, right4, *local_operators),
                    replay_times[local + 1] - replay_times[local],
                    'backward_joint')
                if check_backward_h:
                    if right_index > 0:
                        check_endpoint(result[:2], tuple(value[right_index - 1] for value in segment),
                                       (right2, right4), replay_times[local], replay_times[local + 1],
                                       saved_anchor=(plan['first'] and right_index == len(segment2) - 1))
                    else:
                        pending_backward_h[rank] = (
                            result[:2], (right2.clone(), right4.clone()),
                            replay_times[local], replay_times[local + 1])
                # Optional operator finite checking is centralized in _solve.
                # Keep only the operator endpoint.  The integrated H endpoint
                # is an optional diagnostic; the next step is re-anchored
                # from segment again.
                local_operators = result[2:]
                del result
            operator_states[rank] = list(local_operators)
            compute_end.record(stream)
        if dev == device_h:
            with h_compute_condition:
                h_compute_progress['submitted'] = pos
                h_compute_condition.notify_all()
        submitted_local = time.perf_counter()
        return (rank, None, local_h_error,
                local_scaled_error, local_boundary_error, local_interior_error,
                dict(started_s=started_local - reverse_started,
                     submitted_s=submitted_local - reverse_started,
                     _wait_begin=wait_begin, _compute_begin=compute_begin,
                     _compute_end=compute_end,
                     ready_at_start=ready_at_start,
                     nfe=int(rhs.calls - rhs_calls_before),
                     operator_count=int(local_operators[0].shape[0])))

    # 函数作用：按本卡 FIFO 队列提交反向算符段，不逐段等待其他 GPU。
    def _operator_worker(rank):
        """Ordered local solves; other GPUs' progress is not a dependency."""
        # 此工作线程服务远端卡；重算卡的 O 已由 producer 在同一计算 stream 提交。
        # 同卡 FIFO 保证 O 的先后依赖，跨卡正常推进不设置逐段全局屏障。
        try:
            with torch.cuda.device(reverse_devices[rank]), torch.no_grad():
                while not stop.is_set():
                    try:
                        task = device_queues[rank].get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if task is None:
                        return
                    pos, segment, ready, times, plan = task
                    result = _consume_operator_segment(rank, segment, ready, times, plan, pos)
                    # Retain dense storage until the completion observer sees
                    # the event. Submission can continue independently.
                    completion_queues[rank].put((pos, result, segment))
                    del segment, task, ready, times, plan
        except Exception as exc:
            work_queue.put(('consumer_error', exc))
        finally:
            operator_streams[rank].synchronize()

    # 函数作用：在独立线程观察 CUDA 完成事件，保留缓冲并把完成结果交给协调队列。
    def _completion_worker(rank):
        """Observe CUDA completion off the ODE/transfer submission paths."""
        # 此线程可以等待 CUDA 结束事件，同时持有 segment 引用保护输入轨迹。
        # 将“提交”和“等待完成”分开，避免提交线程在每段末尾被 host 同步挡住。
        previous_end, previous_finished = None, None
        try:
            with torch.cuda.device(reverse_devices[rank]):
                while not stop.is_set():
                    try:
                        task = completion_queues[rank].get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if task is None:
                        return
                    pos, result, segment = task
                    metrics = result[6]
                    end = metrics['_compute_end']
                    end.synchronize()
                    finished = time.perf_counter() - reverse_started
                    wait_begin = metrics.pop('_wait_begin')
                    begin = metrics.pop('_compute_begin')
                    metrics.update(
                        finished_s=finished,
                        compute_s=begin.elapsed_time(end) / 1000.0,
                        data_wait_s=wait_begin.elapsed_time(begin) / 1000.0,
                        between_segments_gpu_s=(0.0 if previous_end is None else
                            max(0.0, previous_end.elapsed_time(wait_begin) / 1000.0)),
                        between_segments_s=(0.0 if previous_finished is None else
                            max(0.0, metrics['started_s'] - previous_finished)))
                    previous_end, previous_finished = end, finished
                    result = (rank, finished - metrics['started_s'], *result[2:])
                    del task, segment
                    _publish(('consumer_done', (pos, rank, result)))
        except Exception as exc:
            work_queue.put(('consumer_error', exc))

    reverse_migration_done = False
    reverse_h_batch_migrated = False
    reverse_h_recompute_short = None
    reverse_h_recompute_short_first_segment = None
    load_balancer = ReverseLoadBalancer(
        len(reverse_devices), reverse_devices.index(device_h),
        window=adaptive_window, hysteresis=adaptive_hysteresis,
        operator_bytes=per_operator)
    reverse_rebalance_history = load_balancer.history
    remaining_segment_work = [
        (plan['reverse_right'] - plan['reverse_left'],
         max(0, plan['end'] - plan['start'] - 1)) for plan in segment_plans]

    # 函数作用：根据各卡固定/增量成本规划格点迁移；安全边界上实施复制与批次调整。
    def _rebalance_operator_batches(producer_record, consumer_results, *, apply=False):
        """Plan all-GPU moves from two observations; apply only at a safe boundary."""
        # apply=False 做收益预测；apply=True 在约定边界落实迁移。
        # 迁移成本包含排空/复制/重建，必须由后续段的预计收益抵消；不是总让每卡行数相等。
        # 搬运的是 O 的整行及 site_ids，H 仍由重算卡提供轨迹。
        nonlocal reverse_migration_done, reverse_h_batch_migrated
        nonlocal operator_redistribution_bytes
        if not adaptive_scheduling or len(reverse_devices) < 2:
            return False
        pos = int(producer_record['index'])
        counts_before = [int(result[6]['operator_count']) for result in consumer_results]
        h_rank = reverse_devices.index(device_h)
        boundary = pos if apply else max(pos, scheduling_progress['started'])
        caps = None
        if apply:
            # No per-segment CUDA query. At the already-drained boundary leave
            # room for trajectories, replacement rows and ODE intermediates.
            # 32 row equivalents is a conservative allocation guard, not an
            # exact peak-memory formula for every solver.
            caps = []
            for rank, dev in enumerate(reverse_devices):
                free, _ = torch.cuda.mem_get_info(dev)
                reserve = slot_state['active'] * max_segment_points * per_h
                rebuild = n * per_operator
                budget = max(0, int(free * adaptive_memory_fraction) - reserve - rebuild)
                caps.append(min(n, counts_before[rank] + budget // (32 * per_operator)))
        record = load_balancer.decide(
            boundary=boundary, remaining=remaining_segment_work[boundary + 1:],
            completed=completed_by_rank, caps=caps, apply=apply)
        reverse_migration_done = True
        if record is None or not record['migration_requested']:
            return False
        if not apply:
            return True
        target_counts = record['target_counts']
        migration_started = time.perf_counter()
        bytes_before = operator_redistribution_bytes
        # Ensure all source tensors are no longer in flight before replacing
        # their storage.  This synchronization is restricted to a rebalance
        # boundary and is not part of every reverse segment.
        for compute_stream in operator_streams:
            compute_stream.synchronize()
        assignments = [[] for _ in reverse_devices]
        excess = []
        for source_rank, count in enumerate(counts_before):
            keep = min(count, target_counts[source_rank])
            assignments[source_rank].extend((source_rank, index)
                                            for index in range(keep))
            excess.extend((source_rank, index) for index in range(keep, count))
        for target_rank, target_count in enumerate(target_counts):
            deficit = target_count - len(assignments[target_rank])
            if deficit > 0:
                assignments[target_rank].extend(excess[:deficit])
                del excess[:deficit]
        if excess:
            raise RuntimeError('operator rebalance left unassigned operator rows')

        new_states = []
        new_site_ids = []
        moved_h_row = False
        for target_rank, rows in enumerate(assignments):
            if rows == [(target_rank, i) for i in range(counts_before[target_rank])]:
                new_states.append(operator_states[target_rank])
                new_site_ids.append(operator_site_ids[target_rank])
                continue
            target_dev = reverse_devices[target_rank]
            component_parts = [[] for _ in operator_states[target_rank]]
            id_parts = []
            for source_rank in range(len(reverse_devices)):
                source_indices = [index for source, index in rows if source == source_rank]
                if not source_indices:
                    continue
                source_dev = reverse_devices[source_rank]
                index_tensor = torch.as_tensor(source_indices, device=source_dev,
                                               dtype=torch.long)
                if source_rank != target_rank:
                    if source_rank == h_rank or target_rank == h_rank:
                        moved_h_row = True
                for component, values in enumerate(operator_states[source_rank]):
                    part = values.index_select(0, index_tensor)
                    if part.device != target_dev:
                        operator_redistribution_bytes += int(
                            part.numel() * part.element_size())
                        part = _copy_device_tensor(
                            part, target_rank, torch.cuda.current_stream(target_dev))
                    component_parts[component].append(part)
                ids_part = operator_site_ids[source_rank].index_select(0, index_tensor)
                if ids_part.device != target_dev:
                    ids_part = _copy_device_tensor(
                        ids_part, target_rank, torch.cuda.current_stream(target_dev))
                id_parts.append(ids_part)
            if not rows:
                # Keep a correctly shaped empty batch on GPUs that are not
                # selected by the new load split.
                source_state = operator_states[target_rank]
                new_states.append([value[:0].clone() for value in source_state])
                new_site_ids.append(operator_site_ids[target_rank][:0].clone())
            else:
                new_states.append([
                    torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
                    for parts in component_parts])
                new_site_ids.append(
                    torch.cat(id_parts, dim=0) if len(id_parts) > 1 else id_parts[0])
        operator_states[:] = new_states
        operator_site_ids[:] = new_site_ids
        # Migration builds replacement tensors on the ordinary device stream.
        # The H GPU's next local solve now uses the shared compute stream.
        for dev, compute_stream in zip(reverse_devices, operator_streams):
            compute_stream.wait_stream(torch.cuda.current_stream(dev))
        reverse_h_batch_migrated = reverse_h_batch_migrated or moved_h_row
        record['counts_after'] = [int(state[0].shape[0]) for state in operator_states]
        record['redistribution_bytes'] = int(operator_redistribution_bytes)
        record['migration_bytes'] = int(operator_redistribution_bytes - bytes_before)
        record['migration_submit_s'] = time.perf_counter() - migration_started
        record['moved'] = True
        record['transfers'] = [dict(source_rank=src, target_rank=dst,
            operators=sum(source == src for source, _ in rows))
            for dst, rows in enumerate(assignments) for src in range(len(reverse_devices))
            if src != dst and any(source == src for source, _ in rows)]
        load_balancer.migrated(pos, record['migration_submit_s'])
        return True

    pending_segments = {}
    finalized_segments = 0
    producer_finished = False
    previous_r_end_event = None
    # R's local ODE is submitted by _producer; launching a second R operator
    # worker would reintroduce the host handoff this path is designed to avoid.
    h_rank = reverse_devices.index(device_h)
    operator_workers = [threading.Thread(
        target=_operator_worker, args=(rank,), name=f'memory-flow-operator-{rank}', daemon=True)
        for rank in range(len(reverse_devices)) if rank != h_rank]
    completion_workers = [threading.Thread(
        target=_completion_worker, args=(rank,), name=f'memory-flow-completion-{rank}', daemon=True)
        for rank in range(len(reverse_devices))]
    transfer_worker = threading.Thread(
        target=_transfer_worker, name='memory-flow-transfer', daemon=True)

    # 函数作用：汇总段完成测量、归还名额，并触发缓冲、预取和算符分配的自适应调整。
    def _finish_segment(pos, entry):
        """Collect measurements after completion without gating other cards."""
        # 所有消费者完成后才能读本段 CUDA 计时并归还共享名额。
        # 其他卡可在此前独立提交后续段；只有发生迁移时才安排共同暂停边界。
        nonlocal reverse_ode_s, h_error, h_scaled_error, previous_r_end_event
        nonlocal reverse_h_recompute_short, reverse_h_recompute_short_first_segment
        producer_record, results = entry['producer'], entry['results']
        measurements = [result[6] for result in results]
        h_rank = reverse_devices.index(device_h)
        prepare_begin = producer_record.pop('_prepare_begin')
        h_done = producer_record.pop('_h_done')
        h_recompute_begin = producer_record.pop('_h_recompute_begin')
        copy_events = producer_record.pop('_d2d_events')
        checkpoint_on_compute = producer_record.pop('_checkpoint_on_compute')
        stage_time = producer_record.pop('_checkpoint_stage')
        r_between_segments_gpu_s = (0.0 if previous_r_end_event is None else
                                    max(0.0, previous_r_end_event.elapsed_time(prepare_begin) / 1000.0))
        previous_r_end_event = measurements[h_rank]['_compute_end']
        h_prepare_s = prepare_begin.elapsed_time(h_done) / 1000.0
        h_cycle_s = prepare_begin.elapsed_time(measurements[h_rank]['_compute_end']) / 1000.0
        checkpoint_lead = 0.0 if stage_time is None else (
            stage_time['host_prepare_s'] +
            stage_time['begin'].elapsed_time(stage_time['ready']) / 1000.0)
        # All consumers have actually completed. Only now may timing events
        # be read and public JSON records replace the private CUDA objects.
        producer_record.update(
            h_prepare_gpu_s=h_prepare_s, h_gpu_cycle_s=h_cycle_s,
            h_recompute_gpu_s=max(0.0, h_recompute_begin.elapsed_time(h_done) / 1000.0),
            checkpoint_decode_gpu_s=max(0.0,
                checkpoint_on_compute.elapsed_time(h_recompute_begin) / 1000.0),
            d2d_gpu_s=[0.0 if pair is None else pair[0].elapsed_time(pair[1]) / 1000.0
                       for pair in copy_events],
            r_between_segments_gpu_s=r_between_segments_gpu_s,
            checkpoint_exposed_wait_gpu_s=max(0.0,
                prepare_begin.elapsed_time(checkpoint_on_compute) / 1000.0),
            r_post_h_gpu_gap_s=max(0.0, h_cycle_s - h_prepare_s -
                                  measurements[h_rank]['compute_s']),
            recompute_wall_s=h_prepare_s,  # compatibility: now a CUDA interval
            producer_wall_s=producer_record['producer_finished_s'] -
                            producer_record['producer_started_s'],
            checkpoint_prepare_h2d_s=checkpoint_lead)
        for measurement in measurements:
            measurement.pop('_compute_end')
        _telemetry_record('producer', dict(producer_record))
        consumer_elapsed = (max(m['finished_s'] for m in measurements) -
                            min(m['started_s'] for m in measurements))
        reverse_ode_s += consumer_elapsed
        if prefetch and adaptive_scheduling:
            lead = producer_record['checkpoint_prepare_h2d_s']
            previous = prefetch_state['lead_s_ema']
            lead = lead if previous is None else .5 * previous + .5 * lead
            prefetch_state['lead_s_ema'] = lead
            h_cycle = h_cycle_s
            desired = min(checkpoint_slot_count - 1,
                          max(1, int(np.ceil(1.25 * lead / max(h_cycle, 1e-9)))))
            if desired != prefetch_state['ahead']:
                prefetch_state['changes'].append(dict(
                    segment=pos + 1, ahead=desired, prepare_h2d_s=lead, h_gpu_work_s=h_cycle))
                prefetch_state['ahead'] = desired
                with prefetch_condition:
                    prefetch_condition.notify_all()

        # A useful measured change schedules ONE rendezvous at the newest
        # segment already admitted by R. Ordinary segment completion never
        # holds up the independent device queues.
        migrated = False
        if adaptive_scheduling:
            load_balancer.observe(segment=pos,
                counts=[m['operator_count'] for m in measurements],
                compute_s=[m['compute_s'] for m in measurements],
                nfe=[m['nfe'] for m in measurements],
                intervals=producer_record['reverse_intervals'],
                h_recompute_s=producer_record['h_recompute_gpu_s'],
                h_nfe=producer_record['recompute_nfe'],
                h_intervals=producer_record['recompute_intervals'],
                decode_s=producer_record['checkpoint_decode_gpu_s'],
                copy_s=sum(producer_record['d2d_gpu_s']),
                copy_bytes=producer_record['points'] * per_h * (len(reverse_devices)-1))
        other_times = [m['compute_s'] for rank, m in enumerate(measurements)
                       if rank != h_rank and m['operator_count'] > 0]
        if other_times:
            reverse_h_recompute_short = bool(
                h_prepare_s <= min(other_times) * (1.0 - adaptive_hysteresis))
            if pos == 0:
                reverse_h_recompute_short_first_segment = reverse_h_recompute_short
        # Hold only the small host planning section under this lock so R cannot
        # admit another segment between the cost forecast and boundary choice.
        with scheduling_condition:
            if scheduling_progress['pause_after'] is None and pos < len(segments) - 1:
                boundary = max(pos, scheduling_progress['started'])
                if boundary < len(segments) - 1:
                    if _rebalance_operator_batches(producer_record, results):
                        scheduling_progress['pause_after'] = boundary
                        rebalance_rendezvous.append(dict(
                            requested_after=pos, boundary=boundary,
                            requested_s=time.perf_counter() - reverse_started,
                            proposal=dict(reverse_rebalance_history[-1])))
        if scheduling_progress['pause_after'] == pos:
            migrated = _rebalance_operator_batches(
                producer_record, results, apply=True)
            rebalance_rendezvous[-1].update(
                completed_s=time.perf_counter() - reverse_started, moved=bool(migrated),
                resolution=dict(reverse_rebalance_history[-1]))
            with scheduling_condition:
                scheduling_progress['pause_after'] = None
                scheduling_condition.notify_all()
        h_error = max(h_error, *(result[2] for result in results))
        h_scaled_error = max(h_scaled_error, *(result[3] for result in results))
        counts = [m['operator_count'] for m in measurements]
        consumer_record = {
            **producer_record,
            'consumer_wall_s': float(consumer_elapsed),
            'consumer_gpu_wall_s': [float(result[1]) for result in results],
            'consumer_gpu_compute_s': [m['compute_s'] for m in measurements],
            'consumer_gpu_nfe': [m['nfe'] for m in measurements],
            'consumer_gpu_data_wait_s': [m['data_wait_s'] for m in measurements],
            'consumer_gpu_started_s': [m['started_s'] for m in measurements],
            'consumer_gpu_submitted_s': [m['submitted_s'] for m in measurements],
            'consumer_gpu_finished_s': [m['finished_s'] for m in measurements],
            'consumer_gpu_between_segments_s': [m['between_segments_s'] for m in measurements],
            'consumer_gpu_between_segments_gpu_s': [m['between_segments_gpu_s'] for m in measurements],
            'consumer_gpu_ready_at_start': [m['ready_at_start'] for m in measurements],
            'peak_resident_segments': entry['peak_resident_segments'],
            'h_saved_boundary_max_abs': (max(result[4] for result in results)
                                         if check_backward_h else None),
            'h_replay_interior_max_abs': (max(result[5] for result in results)
                                          if check_backward_h else None),
            'operator_batch_sizes': counts,
            'operator_batch_sizes_after': ([int(state[0].shape[0]) for state in operator_states]
                                            if migrated else counts),
            'h_batch_migrated': bool(migrated),
            'queue_wait_s': float(entry['queue_wait_s']),
        }
        _telemetry_record('consumer', consumer_record)
        # Completion observers dropped their dense segments after GPU work.
        # A shared segment credit lasts until the last consumer has finished.
        _release_segment_slot()
        _maybe_adjust_slots()
        if progress_callback is not None:
            progress_callback(dict(phase='reverse', completed_segments=pos + 1,
                total_segments=len(segments), elapsed_s=time.perf_counter() - started,
                active_slots=int(slot_state['active']),
                record=dict(consumer_record)))

    # 【阶段 7：协调与清理】主线程接收元数据、完成通知和异常，按序结算已完成的段。
    # 各工作线程独立推进，因此段元数据、传输提交与完成消息要在这里汇合。
    try:
        if prefetch_worker is not None:
            # Startup has no earlier H work to hide the first transfer behind.
            # Warm the first checkpoint before starting the recompute worker.
            warmup_started = time.perf_counter()
            with prefetch_condition:
                while 0 not in prefetch_progress['ready']:
                    if prefetch_progress['error'] is not None:
                        raise RuntimeError('Checkpoint prefetch warmup failed') from prefetch_progress['error']
                    prefetch_condition.wait(timeout=0.1)
                initial_ready = prefetch_progress['ready'][0]['ready']
            initial_ready.synchronize()
            prefetch_warmup_s = time.perf_counter() - warmup_started
        for observer in completion_workers:
            observer.start()
        transfer_worker.start()
        for consumer in operator_workers:
            consumer.start()
        worker.start()
        while not producer_finished or finalized_segments < len(segments):
            wait_started = time.perf_counter()
            queue_empty_before = work_queue.empty()
            kind, packet = work_queue.get()
            queue_wait = time.perf_counter() - wait_started
            wait_s += queue_wait
            if queue_empty_before:
                telemetry['queue_empty_gets'] += 1
                telemetry['consumer_queue_wait_s'] += queue_wait
            if kind == 'error':
                raise RuntimeError('Hamiltonian recomputation worker failed') from packet
            if kind == 'consumer_error':
                raise packet
            if kind == 'transfer_error':
                raise RuntimeError('Trajectory D2D submission worker failed') from packet
            if kind == 'done':
                producer_finished = True
            elif kind == 'segment':
                producer_record = packet
                pos = producer_record['index']
                pending_segments[pos] = dict(producer=producer_record,
                    results=[None] * len(reverse_devices), queue_wait_s=queue_wait,
                    transfers_submitted=False, peak_resident_segments=inflight_count)
                for rank in range(len(reverse_devices)):
                    resident_segments[rank] += 1
                    peak_resident_segments[rank] = max(
                        peak_resident_segments[rank], resident_segments[rank])
                del packet
            elif kind == 'transfers_submitted':
                pos, transfer_record = packet
                pending_segments[pos]['producer'].update(transfer_record)
                pending_segments[pos]['transfers_submitted'] = True
            elif kind == 'consumer_done':
                pos, rank, result = packet
                completed_by_rank[rank] = max(completed_by_rank[rank], pos)
                resident_segments[rank] -= 1
                pending_segments[pos]['results'][rank] = result
            # Per-device FIFO order means fully completed segments form a
            # prefix. Either transfer metadata or completion can arrive last.
            while (finalized_segments in pending_segments and
                   pending_segments[finalized_segments]['transfers_submitted'] and
                   all(item is not None for item in pending_segments[finalized_segments]['results'])):
                entry = pending_segments.pop(finalized_segments)
                _finish_segment(finalized_segments, entry)
                finalized_segments += 1
    finally:
        # 正常结束和异常都走这里：通知取消、唤醒条件等待、投递终止哨兵，再 join 工作线程。
        # 各工作线程在退出路径中同步相关 stream，随后才清理队列持有的张量引用。
        stop.set()
        with h_compute_condition:
            h_compute_condition.notify_all()
        with prefetch_condition:
            prefetch_condition.notify_all()
        with inflight_condition:
            inflight_condition.notify_all()
        with scheduling_condition:
            scheduling_condition.notify_all()
        for local_queue in [transfer_queue, *device_queues, *completion_queues]:
            local_queue.put(None)
        for consumer in operator_workers:
            if consumer.ident is not None:
                consumer.join()
        if prefetch_worker is not None:
            prefetch_worker.join()
        if worker.ident is not None:
            worker.join()
        if transfer_worker.ident is not None:
            transfer_worker.join()
        for observer in completion_workers:
            if observer.ident is not None:
                observer.join()
        # Consumers may have exited early with queued transfers in flight.
        # Drain tensors only after every associated CUDA stream is finished.
        for local_queue in [transfer_queue, *device_queues, *completion_queues]:
            while not local_queue.empty():
                local_queue.get_nowait()
        while not work_queue.empty():
            work_queue.get_nowait()
    backward_s = time.perf_counter() - reverse_started
    transfer_stats['operator_redistribution_bytes'] = int(operator_redistribution_bytes)

    # 【阶段 8：观测量与输出】先在各卡将大算符收缩为密度和一个不平衡度贡献标量。
    # CDW 初态占据偶数格点；当前实现 I(t)=2/n * sum_i((-1)^i * Density[i])。
    # 对偶数 n 的初始 CDW，t=0 往返结果应接近 I=1；有限精度和截断会带来误差。
    # Each GPU reduces its own operators to one site-weighted contribution.
    # The H-recompute GPU sums the scalars and assembles the small Density
    # vector by site ID before returning it to CPU. Site IDs remain valid
    # after arbitrary reverse operator migration.
    local_observables = []
    for rank, state in enumerate(operator_states):
        with torch.cuda.device(reverse_devices[rank]):
            local_observables.append(_memory_batch_cdw_contribution(
                state[0], state[1], operator_site_ids[rank]))
    contributions = []
    imbalance_d2d_bytes = 0
    result_rank = reverse_devices.index(device_h)
    result_stream = torch.cuda.current_stream(device_h)
    for _, contribution in local_observables:
        if contribution.device != device_h:
            imbalance_d2d_bytes += contribution.numel() * contribution.element_size()
        contributions.append(_copy_device_tensor(contribution, result_rank, result_stream))
    imbalance = float(torch.stack(contributions).sum())
    transfer_stats['imbalance_d2d_bytes'] = int(imbalance_d2d_bytes)
    density = torch.empty(n, dtype=H2.dtype, device=device_h)
    for site_ids, (local_density, _) in zip(operator_site_ids, local_observables):
        density.index_copy_(0, _copy_device_tensor(site_ids, result_rank, result_stream),
                           _copy_device_tensor(local_density, result_rank, result_stream))
    del local_observables, contributions

    # Final Hamiltonian-derived outputs are computed on the sampling owner.
    idx = torch.arange(n, device=forward_owner_device)
    hfint = (H4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]]
             - H4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]])
    hf_cpu = hfint.cpu().numpy()
    lbits = np.array([np.median(np.log10(np.maximum(
        np.abs((np.diag(hf_cpu, q) + np.diag(hf_cpu, -q)) / 2), 1e-30)))
        for q in range(1, n)], dtype=np.float64)

    # 函数作用：计算一对 CUDA 事件之间的时间并换算成秒。
    def _event_seconds(events):
        return sum(begin.elapsed_time(end) for begin, end in events) / 1000.0

    # 函数作用：从记录提取指定指标，返回均值、分位数等统计。
    def _metric_summary(records, key):
        values = np.asarray([record[key] for record in records if key in record], dtype=np.float64)
        if not len(values):
            return dict(count=0, mean_s=0.0, p50_s=0.0, p95_s=0.0, max_s=0.0)
        return dict(count=int(len(values)), mean_s=float(values.mean()),
                    p50_s=float(np.percentile(values, 50)),
                    p95_s=float(np.percentile(values, 95)), max_s=float(values.max()))

    producer_records = telemetry['producer_records']
    consumer_records = telemetry['consumer_records']
    consumer_gpu_times = []
    for rank in range(len(reverse_devices)):
        values = [record['consumer_gpu_wall_s'][rank] for record in consumer_records
                  if len(record.get('consumer_gpu_wall_s', ())) > rank]
        consumer_gpu_times.append(_metric_summary(
            [{'consumer_gpu_wall_s': value} for value in values], 'consumer_gpu_wall_s'))
    with work_queue.mutex:
        queue_maxsize_final = int(work_queue.maxsize)
    telemetry_report = {
        'queue_maxsize_initial': 0,
        'queue_maxsize_final': queue_maxsize_final,
        'queue_policy': 'unbounded_control_inbox_bounded_gpu_segment_credits',
        'reverse_dispatch_policy': 'per_gpu_fifo_local_dependencies',
        'r_dispatch_policy': 'same_thread_h_then_local_operator_before_independent_d2d',
        'd2d_destination_order': 'fixed_reverse_device_order',
        'completion_policy': 'cuda_events_with_separate_observer_threads',
        'per_segment_global_barrier': False,
        'peak_inflight_segments': int(peak_inflight_count),
        'peak_resident_segments_per_gpu': list(peak_resident_segments),
        'rebalance_rendezvous': list(rebalance_rendezvous),
        'stream_roles': [dict(
            gpu_id=int(dev.index), compute=int(operator_streams[rank].cuda_stream),
            d2d_receive=int(copy_streams[rank].cuda_stream),
            d2d_send=int(send_h.cuda_stream if dev == device_h else copy_streams[rank].cuda_stream))
            for rank, dev in enumerate(reverse_devices)],
        'segment_slots_initial': int(slot_state['initial']),
        'segment_slots_final': int(slot_state['active']),
        'segment_slots_max': int(slot_state['maximum']),
        'segment_slots_adaptive': bool(adaptive_scheduling and prefetch),
        'segment_slot_changes': list(slot_state['changes']),
        'segment_slot_policy_history': list(slot_policy_history),
        'segment_slot_service_model': 'r_decode_replay_and_local_operators',
        'checkpoint_prefetch_slots': checkpoint_slot_count,
        'checkpoint_prefetch_ahead': prefetch_state['ahead'],
        'checkpoint_prefetch_changes': list(prefetch_state['changes']),
        'checkpoint_prefetch_warmup_s': float(prefetch_warmup_s),
        'estimated_slot_bytes': int(slot_state['estimated_slot_bytes']),
        'slot_memory_budget_bytes': int(slot_state['memory_budget_bytes']),
        'segment_count': int(len(segments)),
        'producer_completed': int(telemetry['producer_done']),
        'consumer_completed': int(telemetry['consumer_done']),
        'recorded_segment_limit': telemetry_record_limit,
        'producer': {
            'wall': _metric_summary(producer_records, 'producer_wall_s'),
            'recompute': _metric_summary(producer_records, 'recompute_wall_s'),
            'h_prepare_gpu': _metric_summary(producer_records, 'h_prepare_gpu_s'),
            'h_gpu_cycle': _metric_summary(producer_records, 'h_gpu_cycle_s'),
            'r_post_h_gpu_gap': _metric_summary(producer_records, 'r_post_h_gpu_gap_s'),
            'd2d_submit': _metric_summary(producer_records, 'd2d_submit_wall_s'),
        },
        'consumer': _metric_summary(consumer_records, 'consumer_wall_s'),
        'consumer_gpu': consumer_gpu_times,
        'queue_full_puts': int(telemetry['queue_full_puts']),
        'queue_empty_gets': int(telemetry['queue_empty_gets']),
        'producer_credit_waits': int(telemetry['producer_credit_waits']),
        'producer_credit_wait_s': float(telemetry['producer_credit_wait_s']),
        'consumer_queue_wait_s': float(telemetry['consumer_queue_wait_s']),
        'slot_event_waits': int(telemetry['slot_event_waits']),
        'slot_event_wait_s': float(telemetry['slot_event_wait_s']),
    }

    # 首轮阅读先看 Density/Imbalance、converged、实际流终点与 H2/H4 非对角幅值。
    # H0_diag 是历史字段名：返回终点 H2；短网格未收敛时它不保证已经完全对角化。
    # 后续性能学习再看 checkpoint_cpu_bytes、peak_allocated_bytes 与流水线 telemetry。
    output = {
        'H0_diag': H2.cpu().numpy(), 'Hint': H4.cpu().numpy(),
        'LIOM Interactions': lbits, 'Imbalance': imbalance,
        'Density': density.cpu().numpy(), 'steps_evolved': final_step,
        'dl_list': grid[:final_step + 1].copy(), 'ckpt_step': ckpt_step,
        'ckpt_step_requested': ckpt_step_requested,
        'adaptive_checkpoint': bool(adaptive_checkpoint),
        'checkpoint_plan': checkpoint_plan,
        'converged': converged, 'h2_converged': h2_converged,
        'h4_converged': h4_converged, 'flow_sufficient': converged,
        'H2_offdiag_max': off2, 'H4_offdiag_max': off4,
        'h2_cutoff': float(cutoff), 'h4_cutoff': None if h4_cutoff is None else float(h4_cutoff),
        'flow_lmax_requested': flow_lmax_requested,
        'flow_lmax_used': flow_lmax_used,
        'flow_lmax_reached': float(grid[final_step]),
        'flow_time_reached': float(grid[final_step]),
        'flow_grid_size_requested': int(requested_grid_size),
        'flow_grid_size_used': int(flow_grid_size_used),
        'flow_grid_generated': bool(generated_grid),
        'flow_termination_reason': flow_termination_reason,
        'checkpoint_storage': 'cpu', 'checkpoint_count': len(checkpoints),
        'initialization': ('forward_snapshot' if forward_snapshot is not None else 'gpu_per_device'),
        'initialization_metadata': initialization_metadata,
        'hamiltonian_initialization_device': str(device_h),
        'live_state_devices': [str(dev) for dev in forward_devices],
        'gpu_topology': gpu_topology,
        'reverse_operator_gpu_ids': [int(dev.index) for dev in reverse_devices],
        'reverse_initial_batch_ranges': [list(pair) for pair in reverse_ranges],
        'reverse_batch_ranges': [list(pair) for pair in reverse_ranges],
        'reverse_batch_sizes': [int(state[0].shape[0]) for state in operator_states],
        'reverse_batch_site_ids': [ids.cpu().numpy().tolist() for ids in operator_site_ids],
        'reverse_h_recompute_gpu_id': int(device_h.index),
        'reverse_h_recompute_gpu_rank': int(reverse_devices.index(device_h)),
        'reverse_h_gpu_operator_count': int(operator_states[reverse_devices.index(device_h)][0].shape[0]),
        'reverse_h_gpu_handles_operators': bool(
            operator_states[reverse_devices.index(device_h)][0].shape[0] > 0),
        'reverse_h_recompute_short_first_segment': reverse_h_recompute_short_first_segment,
        'reverse_h_recompute_short_latest': reverse_h_recompute_short,
        'reverse_h_batch_migrated': bool(reverse_h_batch_migrated),
        'reverse_migration_decided': bool(reverse_migration_done),
        'reverse_operator_rebalance_history': [dict(record)
                                               for record in reverse_rebalance_history],
        'reverse_operator_scheduling_policy': load_balancer.policy,
        'reverse_scheme': 'h_recompute_with_conditional_operator_batch',
        'flow_grid_storage': 'cpu_control',
        'async_checkpoint_d2h': async_checkpoint_d2h,
        'checkpoint_d2h': 'async_pinned_queue' if async_checkpoint_d2h else 'sync_pageable',
        'checkpoint_d2h_bytes': checkpoint_d2h_bytes,
        'checkpoint_pinned_staging_bytes': checkpoint_staging_bytes,
        'checkpoint_cpu_bytes': sum(c.nbytes for c in checkpoints),
        'checkpoint_gpu_bytes': sum(tensor_bytes((t,)) for c in checkpoints for t in c.tensors if t.is_cuda),
        'checkpoint_steps': [c.step for c in checkpoints],
        'checkpoint_dense_bytes': len(checkpoints) * per_h,
        'checkpoint_compression_ratio': sum(c.nbytes for c in checkpoints) / (len(checkpoints) * per_h),
        'checkpoint_compression': checkpoint_compression,
        'compression_device': compression_device,
        'compression_queue_size': compression_queue_size,
        'compression_cpu_pending_peak_bytes': checkpoint_writer.cpu_pending_peak_bytes,
        'compression_d2d_bytes': checkpoint_writer.compression_d2d_bytes,
        'compression_calibration': checkpoint_writer.calibrations,
        'compression_snapshot_gpu_peak_bytes': checkpoint_writer.snapshot_gpu_peak_bytes,
        'checkpoint_writer_metrics': checkpoint_writer.telemetry(),
        'compression_parameters': (forward_snapshot.metadata['compression_parameters']
            if forward_snapshot is not None else dict(eps=compression_eps, atol=compression_atol,
                                       rtol=compression_rtol, max_rank=compression_max_rank,
                                       oversample=compression_oversample, niter=compression_niter,
                                       min_savings=compression_min_savings, seed=compression_seed)),
        'checkpoint_formats': {kind: sum(c.kind == kind for c in checkpoints)
                               for kind in ('dense', 'coo', 'rsvd')},
        'checkpoint_compression_records': [dict(
            step=c.step, format=c.kind, bytes=c.nbytes, device=c.compression_device,
            max_abs_error=c.max_abs_error, max_scaled_error=c.max_scaled_error,
            relative_fro_error=c.relative_fro_error, fallback=c.fallback,
            selection_policy=c.selection_policy, candidates=list(c.candidates),
            rank=int(c.tensors[2].numel()) if c.kind == 'rsvd' else None,
        ) for c in checkpoints],
        'segment_trajectory_max_bytes': max_segment_points * per_h,
        'replay_max_points': replay_max_points,
        'replay_steps': sum(replay_counts),
        'h_recompute_steps': solves['recompute_h'],
        'h_recompute_steps_saved': sum(replay_counts) - solves['recompute_h'],
        'reverse_compute_policy': 'serial_decode_recompute_local_operators',
        'reverse_dispatch_policy': 'per_gpu_fifo_local_dependencies',
        'per_segment_global_barrier': False,
        'checkpoint_boundary_policy': 'reuse_saved_right_anchors',
        # Per-segment reverse timing is retained separately from the aggregate
        # telemetry summary so scheduling decisions can be inspected after a
        # run without rerunning the simulation.
        'reverse_segment_records': [dict(record) for record in consumer_records],
        'pinned_staging_bytes': staging_peak['host'],
        'gpu_staging_bytes': staging_peak['gpu'],
        'segment_slots': int(slot_state['active']),
        'checkpoint_prefetch_slots': checkpoint_slot_count,
        'segment_slots_initial': int(slot_state['initial']),
        'segment_slots_max': int(slot_state['maximum']),
        'adaptive_scheduling': bool(adaptive_scheduling),
        'adaptive_window': int(adaptive_window),
        'adaptive_memory_fraction': float(adaptive_memory_fraction),
        'adaptive_hysteresis': float(adaptive_hysteresis),
        'gpu_ids': list(ids),
        'forward_gpu_ids': [int(i) for i in forward_ids],
        'forward_batch_ranges': [list(pair) for pair in forward_ranges],
        'forward_batch_sizes': [int(hi - lo) for lo, hi in forward_ranges],
        'forward_sampling_owner': int(forward_owner_device.index),
        'forward_sampling_owner_rank': int(owner_rank),
        'forward_scheme': 'replicated_dynamic_H_operator_batch_split',
        'rtol': rtol, 'atol': atol, 'prefetch': bool(prefetch),
        'ode_error_control': ode_error_control,
        'ode_error_control_retry': None,
        'check_operator_finite': check_operator_finite,
        'check_backward_h': check_backward_h,
        'physical_time_scheme': 'per_gpu_vectorized_real_imag',
        'rhs_backend': rhs_backend,
        'ode_backend': ode_backend,
        'reverse_operator_components': len(operator_states[0]),
        'reverse_operator_layout': 'real2_real4_imag2_imag4',
        'solver': solver, 'substeps': substeps,
        'reverse_max_step': reverse_max_step,
        'reverse_grid_mode': ('input_grid' if reverse_max_step is None
                              else 'explicit_subdivision'),
        'backward_h_check_passed': True if check_backward_h else None,
        'h_step_roundtrip_max_abs': float(h_error) if check_backward_h else None,
        'h_step_roundtrip_max_scaled': float(h_scaled_error) if check_backward_h else None,
        'flow_mode': 'coupled_dynamic',
        'forward_skipped': forward_snapshot is not None,
        'forward_snapshot': (str(resume_forward_from) if forward_snapshot is not None
                             else None if save_forward_to is None else str(save_forward_to)),
        'saved_forward_metadata': (forward_snapshot.metadata if forward_snapshot is not None else None),
        'reverse_anchor': 'each_step_right_endpoint',
        'reverse_h_policy': 'recomputed_trajectory_anchor_discard_integrated_h',
        'nfe': nfe, 'ode_solves': solves,
        'transfers': transfer_stats,
        'telemetry': telemetry_report,
        'timing': {
            'forward_joint_s': forward_s, 'time_evo_s': time_evo_s,
            'backward_pipeline_s': backward_s, 'backward_joint_s': reverse_ode_s,
            'segment_wait_s': wait_s, 'h_recompute_gpu_s': _event_seconds(recompute_events),
            'h2d_copy_gpu_s': _event_seconds(h2d_events),
            'd2d_copy_gpu_s': _event_seconds(d2d_events),
            'checkpoint_d2h_gpu_s': _event_seconds(checkpoint_d2h_events),
            'checkpoint_encode_s': checkpoint_writer.encode_s,
        },
    }
    if diagnostics:
        output['diagnostics'] = {
            'check_backward_h': check_backward_h,
            'h_step_roundtrip_max_abs': output['h_step_roundtrip_max_abs'],
            # Saved endpoints are reused rather than recomputed. Do not report
            # an identically zero difference as a measured accuracy check.
            'recompute_endpoint_max_abs': None,
            'recompute_endpoint_check': 'not_applicable_saved_endpoints_reused',
            'backward_h_check_passed': output['backward_h_check_passed'],
            'h_step_roundtrip_max_scaled': output['h_step_roundtrip_max_scaled'],
            'h_saved_boundary_max_abs': (max((row['h_saved_boundary_max_abs']
                for row in consumer_records), default=0.0) if check_backward_h else None),
            'h_replay_interior_max_abs': (max((row['h_replay_interior_max_abs']
                for row in consumer_records), default=0.0) if check_backward_h else None),
        }
        if float(t_val) == 0.0:
            operator_error = 0.0
            for rank, state in enumerate(operator_states):
                lo, hi = reverse_ranges[rank]
                dev = reverse_devices[rank]
                expected_local = torch.zeros_like(state[0])
                expected_idx = operator_site_ids[rank]
                local_rows = torch.arange(expected_idx.numel(), device=dev)
                expected_local[local_rows, expected_idx, expected_idx] = 1.0
                operator_error = max(
                    operator_error,
                    float((state[0] - expected_local).abs().max()),
                    *(float(value.abs().max()) for value in state[1:]))
            output['diagnostics']['operator_roundtrip_max_abs'] = operator_error
    if return_operators:
        all_site_ids = np.concatenate([ids.cpu().numpy() for ids in operator_site_ids])
        order = np.argsort(all_site_ids)
        def complex_output(state, order):
            real = state[order].cpu().numpy()
            imag = state[order + 2].cpu().numpy()
            return real.astype(np.complex64) + 1j * imag

        output['operators'] = {
            'forward2': forward_ops[0], 'forward4': forward_ops[1],
            'backward2': np.concatenate([
                complex_output(state, 0)
                for state in operator_states], axis=0)[order],
            'backward4': np.concatenate([
                complex_output(state, 1)
                for state in operator_states], axis=0)[order],
        }
    for dev in devices:
        torch.cuda.synchronize(dev)
    peak_allocated = {str(dev.index): int(torch.cuda.max_memory_allocated(dev)) for dev in devices}
    current_allocated = {str(dev.index): int(torch.cuda.memory_allocated(dev)) for dev in devices}
    output['elapsed_s'] = time.perf_counter() - started
    output['timing']['total_s'] = output['elapsed_s']
    output['peak_allocated_bytes'] = peak_allocated
    output['current_allocated_bytes'] = current_allocated
    output['peak_memory_bytes'] = max(peak_allocated.values(), default=0)
    snapshot_check_started = time.perf_counter()
    if save_forward_to is not None:
        save_reverse_reference(save_forward_to, states=operator_states, site_ids=operator_site_ids,
            density=density, imbalance=imbalance, t_val=t_val, hamiltonian=(H2,H4))
        output['snapshot_equivalence'] = dict(status='continuous_reference_saved', verified=False)
    elif forward_snapshot is not None:
        comparison = compare_reverse_reference(forward_snapshot, states=operator_states,
            site_ids=operator_site_ids, density=density, imbalance=imbalance, t_val=t_val,
            atol=snapshot_compare_atol, rtol=snapshot_compare_rtol,
            require_reference=require_snapshot_reference, hamiltonian=(H2,H4))
        _snapshot_resume_report['numerical_result_verified'] = comparison['verified']
        comparison['configuration'] = _snapshot_resume_report
        entry_matches = _snapshot_resume_report.get('reverse_entry', {}).get('bitwise_match') is True
        if snapshot_mode == 'equivalent' and require_snapshot_reference and comparison['verified'] and not entry_matches:
            raise ValueError('A matching continuous reverse-entry reference is required for equivalence certification')
        comparison['equivalence_certified'] = bool(
            snapshot_mode == 'equivalent' and comparison['verified'] and entry_matches)
        output['snapshot_equivalence'] = comparison
        if snapshot_mode == 'equivalent' and comparison['status'] == 'failed':
            raise SnapshotEquivalenceError(comparison)
    output['timing']['snapshot_reference_io_s'] = (time.perf_counter() - snapshot_check_started
        if save_forward_to is not None or forward_snapshot is not None else 0.)
    output['elapsed_s'] = time.perf_counter() - started
    output['timing']['total_s'] = output['elapsed_s']
    return output


# 保存主体后再定义公开重试包装器；顺序与原源码一致。
# 【公开入口】模块导入完成后，调用同名函数会先到下面的包装器，再进入上面的主体。
_flow_imb_memory_pipeline_impl = flow_imb_memory_pipeline

# 原始位置：code/core/diag_routines/spinless_fermion copy.py:13637-13661
# 函数作用：调用已保存的流水线主体；启用有限值检查且发现非有限算符时，可改用 joint 误差控制从头重试一次。
@functools.wraps(_flow_imb_memory_pipeline_impl)
def flow_imb_memory_pipeline(*args, retry_joint_on_failure=True, **kwargs):
    # 只有显式启用 check_operator_finite 且当前使用 hamiltonian 模式时才尝试该恢复路径。
    # 捕获的是指定的非有限算符异常，不会吞掉所有 RuntimeError，也不会无限重试。
    if kwargs.get('resume_forward_from') is not None:
        from .forward_snapshot import prepare_snapshot_resume
        args, kwargs = prepare_snapshot_resume(_flow_imb_memory_pipeline_impl, args, kwargs)
    if kwargs.get('save_forward_to') is not None or kwargs.get('resume_forward_from') is not None:
        try:
            return _flow_imb_memory_pipeline_impl(*args, **kwargs)
        except Exception as exc:
            if kwargs.get('_snapshot_resume_report') is not None:
                if hasattr(exc, 'snapshot_entry_report'):
                    kwargs['_snapshot_resume_report']['reverse_entry'] = exc.snapshot_entry_report
                exc.snapshot_resume_report = kwargs['_snapshot_resume_report']
            raise
    requested_mode = str(kwargs.get('ode_error_control', 'hamiltonian')).lower()
    if (not retry_joint_on_failure or requested_mode != 'hamiltonian' or
            not kwargs.get('check_operator_finite', False)):
        return _flow_imb_memory_pipeline_impl(*args, **kwargs)
    try:
        return _flow_imb_memory_pipeline_impl(*args, **kwargs)
    except _FlowOperatorNonFiniteError:
        # The implementation synchronizes and joins its worker threads during
        # exception unwinding. Drop cached blocks before rebuilding all state.
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass
        # 用原始输入完整重跑一次，并让 O 也参与误差控制；不是从失败区间继续算。
        retry_kwargs = dict(kwargs)
        retry_kwargs['ode_error_control'] = 'joint'
        print("[memory joint] nonfinite operator detected; restarting with "
              "ode_error_control='joint'", flush=True)
        result = _flow_imb_memory_pipeline_impl(*args, **retry_kwargs)
        result['ode_error_control_retry'] = 'joint'
        return result


