"""独立的优化版流水线；优化配置见 optimization.py 和 README.md。
作者与许可见 SOURCE_NOTICE.txt；输入来源见 SOURCE_MANIFEST.json。"""

# 包说明、开关和验证范围见 README.md。
# 计算主线：初始化 → 正向 H+O 流 → 物理时间演化 → 重算 H 并反向流 O → 密度与不平衡度。
# l 是改变表示基的“流时间”；t_val 是物理演化时间。反向流不是让物理时间倒退。
# 本文件末尾还有同名公开包装器；下面的长函数先被保存为 _flow_imb_memory_pipeline_impl。
# 整理前输入哈希见 SOURCE_MANIFEST.json；实验依据见 docs/VALIDATION.md。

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
from contextlib import contextmanager, nullcontext
from .torch_flow import (
    _ex_helper_torch, _no_helper_torch,
)
from .operators import (
    _time_evolve_memory_batch_real, _memory_batch_cdw_contribution,
    _init_flow_imb_memory_gpu_state, _make_flow_gpu_batch,
)
from .rhs_kernels import get_kernels
from .optimization import OptimizationOptions


# CUDA graph capture is process-wide. Overlapping pipeline calls keep eager
# execution, and a new caller waits only for a capture already in progress.
_capture_lock = threading.Lock()
_active_pipelines = 0


@contextmanager
def _pipeline_call():
    global _active_pipelines
    with _capture_lock:
        _active_pipelines += 1
    try:
        yield
    finally:
        with _capture_lock:
            _active_pipelines -= 1



# 原始位置：code/core/diag_routines/spinless_fermion copy.py:44-45
class _FlowOperatorNonFiniteError(RuntimeError):
    """Raised when H-only adaptive control produces a non-finite operator."""


def _raise_recompute_worker_error(error):
    # The recompute worker also advances its own operator shard in joint mode.
    if isinstance(error, _FlowOperatorNonFiniteError):
        raise error
    raise RuntimeError('Hamiltonian recomputation worker failed') from error


def _forward_spans(grid_size, ckpt_step, checkpoint_end_step):
    """Original grid indices for forward solves, including a partial final span."""
    last = grid_size - 1
    width = 1
    if checkpoint_end_step is not None:
        if (isinstance(checkpoint_end_step, (bool, np.bool_))
                or not isinstance(checkpoint_end_step, (int, np.integer))
                or not 0 <= checkpoint_end_step <= last):
            raise ValueError('forward_checkpoint_end_step must index the effective flow grid')
        last = int(checkpoint_end_step)
        width = ckpt_step
    return ((left, min(left + width, last)) for left in range(0, last, width))


def _overlap_h_recompute(reverse_eta_broadcast, segment_slots, operator_counts):
    """Use the spare capacity of a lighter H owner, with bounded lookahead."""
    return (reverse_eta_broadcast and segment_slots > 1
            and operator_counts[0] < max(operator_counts))


def _handoff_operator_states(devices, streams, states):
    """Keep the original physical-time tensors live through their reverse-stream reads."""
    for device, stream, local_state in zip(devices, streams, states, strict=True):
        stream.wait_stream(torch.cuda.current_stream(device))
        for value in local_state:
            value.record_stream(stream)


def _make_interval_solver(*, solver, substeps, ode_backend, ode_error_control, rtol, atol,
                          optimization_settings, check_operator_finite, solves,
                          previous_first_steps, previous_derivatives, derivative_cache_hits):
    """Build the same stateful interval solver for local and spawned CUDA ranks."""
    ode_method = solver
    if ode_backend == 'lowmem':
        from .ode_lowmem import register_lowmem_dopri5, solve_endpoint, hamiltonian_norm
        ode_method = register_lowmem_dopri5(optimization_settings)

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
        # 每次调用推进一个细区间或一整个正向检查点段。自治方程可使用局部 [0,delta]。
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
            reuse_first_step = bool(optimization_settings.reuse_first_step and ode_backend == 'lowmem')
            step_key = (counter, str(state[0].device))
            if reuse_first_step and step_key in previous_first_steps:
                options['first_step'] = previous_first_steps[step_key]
        with torch.no_grad():
            if ode_backend == 'lowmem':
                reuse_derivative = bool(optimization_settings.reuse_endpoint_derivative
                    and optimization_settings.endpoint_output
                    and optimization_settings.endpoint_shortcut
                    and counter in ('forward_joint', 'recompute_h'))
                initial_f0 = previous_derivatives.pop(step_key, None) if reuse_derivative else None
                if reuse_first_step or reuse_derivative:
                    result = None
                    if counter == 'recompute_h' and initial_f0 is not None and ode_error_control == 'hamiltonian':
                        from .stage_eta import try_recompute_step
                        result = try_recompute_step(rhs, state, delta, rtol, atol,
                                                    optimization_settings, initial_f0, options)
                    if result is None:
                        result = solve_endpoint(
                            rhs, state, times, rtol=rtol, atol=atol,
                            options=options, hamiltonian_only=ode_error_control == 'hamiltonian',
                            optimizations=optimization_settings, return_metadata=True,
                            initial_f0=initial_f0, return_f1=reuse_derivative,
                            autonomous=reuse_derivative)
                    endpoint, metadata = result
                    del result
                    if initial_f0 is not None:
                        derivative_cache_hits[counter] += 1
                    if reuse_derivative:
                        previous_derivatives[step_key] = metadata.pop('accepted_f1')
                    if reuse_first_step and metadata.get('last_dt') is not None:
                        previous_first_steps[step_key] = metadata['last_dt']
                    del metadata, initial_f0
                else:
                    endpoint = solve_endpoint(
                        rhs, state, times, rtol=rtol, atol=atol,
                        options=options, hamiltonian_only=ode_error_control == 'hamiltonian',
                        optimizations=optimization_settings)
            else:
                solution = torch_odeint(rhs, state, times, rtol=rtol, atol=atol,
                                       method=ode_method, options=options)
                endpoint = tuple(v[-1] for v in solution)
        # Endpoint views from the lowmem path are disjoint slices of one owned
        # flat endpoint. The pipeline is read-only across intervals, so the
        # extra component clones can be disabled for endpoint_output=True.
        if (ode_backend == 'lowmem' and optimization_settings.endpoint_output
                and not optimization_settings.endpoint_clone):
            result = tuple(v.detach() for v in endpoint)
        else:
            result = tuple(v.detach().clone() for v in endpoint)
        if check_operator_finite and len(result) > 2:
            if not all(bool(torch.isfinite(value).all()) for value in result[2:]):
                raise _FlowOperatorNonFiniteError(
                    'Nonfinite operator state detected after ODE solve; '
                    "retrying with ode_error_control='joint' or reduce the flow/reverse step")
        return result

    return _solve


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
    forward_checkpoint_end_step=None,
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
    compression_coo_encoding='sliced',
    compression_phase_aware=True,
    flow_lmax=1000.0,
    flow_grid_size=10000,
    flow_lmin=1e-3,
    h4_cutoff=None,
    # 两类缓冲分别限额：checkpoint_prefetch_slots 管编码检查点，segment_slots 管稠密 H 轨迹。
    # 在开始积分前选择分片、在途段数和预取距离；反向不重新分配。
    checkpoint_prefetch_slots=4,
    checkpoint_group_size=1,
    recompute_lanes=1,
    segment_slots=None,
    max_segment_slots=8,
    operator_counts=None,
    checkpoint_prefetch_ahead=1,
    adaptive_scheduling=False,
    h_recompute_policy='current',
    operator_audit_dir=None,
    adaptive_window=4,
    adaptive_memory_fraction=0.80,
    adaptive_hysteresis=0.10,
    adaptive_checkpoint=True,
    checkpoint_memory_fraction=0.25,
    checkpoint_memory_budget_bytes=None,
    progress_callback=None,
    optimizations=True,
    rhs_backend=None,
    ode_backend=None,
    save_forward_to=None,
    resume_forward_from=None,
    forward_only=False,
    snapshot_mode='equivalent',
    snapshot_compare_atol=1e-6,
    snapshot_compare_rtol=1e-6,
    require_snapshot_reference=False,
    _snapshot_resume_report=None,
    multigpu_trial_graph=True,
    forward_executor='thread',
    reverse_eta_broadcast=False,
):
    """使用 CPU 检查点的实验性耦合流计算；独立于 flow_imb。

    reverse_eta_broadcast=True uses the fixed first GPU to build inverse DOPRI5
    stage generators and streams them to resident operator shards. It requires
    H-only control, the default kernel optimizations and current H placement.
    forward_executor="process" runs one eager forward shard per CUDA process.
    The sampling rank runs in the caller and keeps its checkpoint writer. Other
    ranks return their final tensors once, before physical-time evolution.
    forward_executor="eta" integrates H on the same sampling rank and streams
    its DOPRI5 stage generators to the fixed O shards. The original grid,
    convergence checks and checkpoint writer observe every owner H endpoint.
    Both eta options also support a single GPU. The local operator shard uses
    the owner's packets directly, without a peer copy or a second H solve.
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

    默认在 dl_list 每对相邻节点之间启动一次 ODE 求解。指定 forward_checkpoint_end_step
    时，DOPRI5 正向在相邻检查点之间连续积分，直到指定的原网格索引（包含该点）。
    此模式按固定终点停止，并在终点报告收敛性。H 重播和反向仍使用原细网格。正向状态为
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
    optimizations=True 默认启用已验证的优化组合；False 全部关闭；也接受
    OptimizationOptions 或字典，逐项选择。默认后端自动解析为 axis_tail/lowmem。
    显式 rhs_backend/ode_backend 优先于相应开关，实际配置写入返回值。
    rhs_backend='optimized' 使用原地临时量与对角 eta 化简。
    rhs_backend='axis_tail' 在连续 O4 上以按轴矩阵乘法直接累加后四项，
    非连续 O4 回退 optimized；保留全部实虚部，浮点舍入可能略有不同。
    'reference' 保留原 RHS 算法及六分量反向状态；'compiled' 编译优化张量函数。
    所有后端均保留并积分 O2/O4 的实部与虚部。
    ode_backend='lowmem' 为 torchdiffeq 0.2.5 的可选低显存 dopri5 工作区适配；
    保留原步长控制和误差范数。standard 使用安装版求解器。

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
    operator_counts 按 GPU 顺序指定正反向共用的固定算符分片，默认均分。
    checkpoint_group_size 表示每个反向段合并的连续检查点区间上限。
    每个预取槽暂存一组，recompute_lanes 控制组内 H 重算的最大并发链数。
    两者默认为一。多区间分组仅用于共享反向 η 的静态重放。
    segment_slots 固定在途反向分段数（默认二）；checkpoint_prefetch_ahead
    固定紧凑检查点预取距离（默认一）。adaptive_scheduling 仅用于兼容旧调用。
    h_recompute_policy='current' 由第一张卡固定生产 H；'fixed_low' 和
    'rotate_low' 从最小分片的卡中固定选择或按预定顺序轮换 H 生产者。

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
    from .h_recompute_schedule import HRecomputeSchedule
    from .memory_pipeline_devices import detect_gpu_link_topology
    from .memory_pipeline_scheduling import _integer, static_buffer_settings, static_operator_counts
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
    if not isinstance(reverse_eta_broadcast, (bool, np.bool_)):
        raise ValueError('reverse_eta_broadcast must be boolean')
    if forward_executor not in ('thread', 'process', 'eta'):
        raise ValueError("forward_executor must be 'thread', 'process' or 'eta'")
    if not isinstance(multigpu_trial_graph, (bool, np.bool_)):
        raise ValueError("multigpu_trial_graph must be boolean")
    optimization_settings = OptimizationOptions.from_value(optimizations)
    # Store plain, frozen switch values in snapshot metadata and result records.
    optimizations = optimization_settings.to_dict()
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
        coo_encoding=compression_coo_encoding, phase_aware=bool(compression_phase_aware),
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
    if forward_snapshot is None and forward_checkpoint_end_step is not None and solver != 'dopri5':
        raise ValueError('checkpoint-span forward integration requires dopri5')
    rhs_backend, ode_backend = optimization_settings.resolve_backends(rhs_backend, ode_backend, solver)
    forward_kernel, backward_kernel, h_kernel = get_kernels(
        rhs_backend, direct_out=optimization_settings.operator_out)
    if ode_backend not in ('standard', 'lowmem'):
        raise ValueError("ode_backend must be 'standard' or 'lowmem'")
    if ode_backend == 'lowmem' and solver != 'dopri5':
        raise ValueError("ode_backend='lowmem' requires solver='dopri5'")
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
    eta_forward = forward_executor == 'eta' and forward_snapshot is None
    if eta_forward and (ode_error_control != 'hamiltonian' or solver != 'dopri5'
            or ode_backend != 'lowmem' or rhs_backend != 'axis_tail_k'
            or optimization_settings != OptimizationOptions()):
        raise ValueError("forward_executor='eta' requires H-only lowmem DOPRI5, axis_tail_k "
                         "and the default optimization switches")
    if not isinstance(check_backward_h, (bool, np.bool_)):
        raise ValueError('check_backward_h must be boolean')
    check_backward_h = bool(check_backward_h)
    if reverse_eta_broadcast and (ode_error_control != 'hamiltonian' or solver != 'dopri5'
            or ode_backend != 'lowmem' or rhs_backend != 'axis_tail_k'
            or optimization_settings != OptimizationOptions() or h_recompute_policy != 'current'
            or check_backward_h):
        raise ValueError('reverse_eta_broadcast requires H-only lowmem DOPRI5, axis_tail_k, '
                         'default optimization switches, fixed current H owner and check_backward_h=False')
    if reverse_max_step is not None and (not np.isfinite(reverse_max_step) or reverse_max_step <= 0):
        raise ValueError('reverse_max_step must be finite and positive')
    checkpoint_group_size = _integer(checkpoint_group_size, 1, 'checkpoint_group_size')
    recompute_lanes = _integer(recompute_lanes, 1, 'recompute_lanes')
    if recompute_lanes > checkpoint_group_size:
        raise ValueError('recompute_lanes cannot exceed checkpoint_group_size')
    grouped = checkpoint_group_size > 1
    if grouped and not reverse_eta_broadcast:
        raise ValueError('Grouped checkpoint replay requires reverse_eta_broadcast')
    segment_slots, checkpoint_prefetch_slots, checkpoint_prefetch_ahead = static_buffer_settings(
        2 if segment_slots is None else segment_slots, checkpoint_prefetch_slots,
        checkpoint_prefetch_ahead)
    max_segment_slots = int(max_segment_slots)
    adaptive_window = int(adaptive_window)
    if segment_slots > max_segment_slots:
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
    if h_recompute_policy not in ('current', 'fixed_low', 'rotate_low'):
        raise ValueError('Unknown h_recompute_policy')
    if adaptive_scheduling:
        import warnings
        warnings.warn('adaptive_scheduling is ignored; select a static schedule before running',
                      DeprecationWarning, stacklevel=2)
    adaptive_scheduling = False
    detached_h = h_recompute_policy != 'current'
    device_h = torch.device(f'cuda:{ids[0]}')
    torch.cuda.synchronize(device_h)
    started = time.perf_counter()
    gpu_topology = detect_gpu_link_topology(ids)
    # solves 计一次局部积分调用，nfe 计 RHS 求值次数；一次 solve 通常包含多次 RHS。
    nfe = dict(forward_joint=0, recompute_h=0, backward_joint=0)
    solves = dict(forward_joint=0, recompute_h=0, backward_joint=0)
    previous_first_steps = {}
    previous_derivatives = {}
    derivative_cache_hits = dict(forward_joint=0, recompute_h=0, backward_joint=0)
    # There is no useful operator batch for more GPUs than sites.  Only launch
    # forward/reverse operator workers for GPUs that receive a non-empty batch;
    # the remaining selected IDs are validated but do not get an output role.
    forward_ids = ids[:min(len(ids), n)]
    forward_devices = tuple(torch.device(f'cuda:{i}') for i in forward_ids)
    forward_masks = tuple((_ex_helper_torch(n, dev), _no_helper_torch(n, dev))
                          for dev in forward_devices)
    operator_counts = static_operator_counts(n, len(forward_devices), operator_counts)
    h_schedule = HRecomputeSchedule(operator_counts, h_recompute_policy)
    reverse_devices = forward_devices
    # Identical rank order and read-only masks throughout all three solve phases.
    reverse_masks = forward_masks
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
        # Grouped replay holds B neighboring checkpoint intervals in the same
        # dense buffer, plus a terminal anchor on the first reverse group.
        safe = (replay_max_points - 1) // checkpoint_group_size
        replay_safe_step = max(1, min(len(plan_intervals), safe))
    elif plan_intervals:
        # Check candidate checkpoint widths at the actual schedule boundaries
        # (0, m, 2m, ...), including the shortened final segment.  Checking
        # every possible start would be unnecessarily conservative because a
        # non-boundary point is never used as a checkpoint by this schedule.
        replay_safe_step = 1
        for candidate in range(1, len(plan_intervals) + 1):
            feasible = True
            for start in range(0, len(plan_intervals), candidate):
                # Early convergence can end a group at any saved boundary.
                points = 1 + sum(plan_intervals[start:start + candidate * checkpoint_group_size])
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
    memory_budget = int(min(torch.cuda.mem_get_info(dev)[0] for dev in reverse_devices)
                        * adaptive_memory_fraction)

    # 【阶段 2：方程与求解器】先读 _h_rhs，再回看 _operator_rhs 和正反向 RHS 工厂。
    # 这里使用二次/四次项截断的流方程；不是在完整多体 Hilbert 空间里构造矩阵。
    # 函数作用：从当前 H 计算 η 和二次/四次哈密顿量导数。
    def _h_rhs(h2, h4, ex, no):
        # eta=[H_diag,H_offdiag] 由当前 H 构造；dH/dl 的保留项对应 [eta,H]。
        # H 的方程不读取 O，所以反向准备阶段可以只重算 H，不必重算正向 O。
        return h_kernel(h2, h4, ex, no)

    # Small joint solves dispatch many short CUDA kernels from concurrent host
    # threads. Capture a single trial on each rank before those threads start.
    use_graph = (multigpu_trial_graph and len(forward_devices) > 1 and len(grid) >= 65
                 and rhs_backend == 'axis_tail_k' and ode_backend == 'lowmem'
                 and solver == 'dopri5' and ode_error_control == 'hamiltonian'
                 and torch.version.hip is None
                 and optimization_settings.stage_major_k and optimization_settings.rhs_out
                 and optimization_settings.h_only_error and optimization_settings.h_only_vector
                 and optimization_settings.skip_unused_interpolation
                 and optimization_settings.endpoint_output and optimization_settings.endpoint_shortcut
                 and optimization_settings.rk_gemv and not optimization_settings.six_column_k)
    if (reverse_eta_broadcast or eta_forward) and use_graph:
        from .trial_graph import trial_graph_shapes
        if eta_forward and any(trial_graph_shapes(n, width, False) is not None for width in operator_counts):
            raise ValueError("forward_executor='eta' replaces a graph-eligible forward joint solve; "
                             "select multigpu_trial_graph=False for this combination")
        if reverse_eta_broadcast and any(trial_graph_shapes(n, width, True) is not None for width in operator_counts):
            raise ValueError('reverse_eta_broadcast replaces a graph-eligible reverse joint solve; '
                             'select multigpu_trial_graph=False for this combination')
    graph_ranks = dict(forward_joint=[], backward_joint=[])
    graph_setup_s = dict(forward_joint=0., backward_joint=0.)

    from .forward_process import CountedJointRHS

    class JointRHS(CountedJointRHS):
        def __init__(self, counter, rank, kernel, masks):
            super().__init__(counter, kernel, masks, nfe)
            if use_graph and (counter != 'forward_joint' or forward_executor == 'thread'):
                from .trial_graph import capture_joint_trial
                with _capture_lock:
                    if _active_pipelines == 1:
                        start = time.perf_counter()
                        self._joint_graph = capture_joint_trial(kernel, masks, n, operator_counts[rank],
                            counter == 'backward_joint', optimization_settings)
                        graph_setup_s[counter] += time.perf_counter() - start
                if self._joint_graph is not None:
                    graph_ranks[counter].append(rank)

    stop = threading.Event()

    # 函数作用：只计算 H 的流导数供段轨迹重算，同时检查取消状态并累计求导次数。
    def _recompute_rhs(t, state):
        if stop.is_set():
            raise RuntimeError('Hamiltonian recomputation cancelled')
        nfe['recompute_h'] += 1
        rank = reverse_devices.index(state[0].device)
        return _h_rhs(*state, *reverse_masks[rank])[2:]

    interval_options = dict(solver=solver, substeps=substeps, ode_backend=ode_backend,
        ode_error_control=ode_error_control, rtol=rtol, atol=atol,
        optimization_settings=optimization_settings, check_operator_finite=check_operator_finite)
    _solve = _make_interval_solver(**interval_options, solves=solves,
        previous_first_steps=previous_first_steps, previous_derivatives=previous_derivatives,
        derivative_cache_hits=derivative_cache_hits)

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
    forward_ranges = []
    cursor = 0
    for width in operator_counts:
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
    process_forward = forward_executor == 'process' and gpu_count > 1 and forward_snapshot is None
    forward_worker_metrics = {}
    forward_eta_metrics = None
    process_startup_s = process_handoff_s = 0.0
    if forward_snapshot is None:
        forward_states = [None] * gpu_count
        for rank, dev in enumerate(forward_devices):
            if process_forward and rank != owner_rank:
                continue
            lo, hi = forward_ranges[rank]
            # Replicate the same initial H, but create operator rows locally.
            # Never allocate a full all-site operator tensor on an intermediate GPU.
            local_h2, local_h4, local_o2, local_o4 = _make_flow_gpu_batch(
                n, initial_h2, initial_h4, lo, hi, dev)
            forward_states[rank] = [local_h2, local_h4, local_o2, local_o4]
        # The state list owns these; loop locals otherwise retain the initial batch.
        del local_h2, local_h4, local_o2, local_o4
        forward_rhs = () if eta_forward else tuple(
            JointRHS('forward_joint', rank, forward_kernel, forward_masks[rank])
            if not process_forward or rank == owner_rank else None for rank in range(gpu_count))

        if graph_ranks['forward_joint']:
            print(f"[memory joint] forward DOPRI5 trial graphs on ranks {graph_ranks['forward_joint']}, setup {graph_setup_s['forward_joint']:.3f} s")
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
            if process_forward:
                process_start = time.perf_counter()
                from .forward_process import ForwardProcesses
                executor = ForwardProcesses(forward_devices, forward_ranges, owner_rank,
                    owner_h2, owner_h4, rhs_backend, interval_options)
            elif eta_forward:
                from .forward_eta import ForwardEtaBroadcast
                executor = ForwardEtaBroadcast(forward_devices, owner_rank, forward_masks, forward_states,
                    optimizations=optimization_settings, rtol=rtol, atol=atol, check_finite=check_operator_finite)
            else:
                executor = ThreadPoolExecutor(max_workers=gpu_count, thread_name_prefix='forward-flow')
            with executor as forward_pool:
              if process_forward:
                process_startup_s = time.perf_counter() - process_start
              for k, end in _forward_spans(len(grid), ckpt_step, forward_checkpoint_end_step):
                # 默认仅以 H2 达到 cutoff 为停止条件；指定 h4_cutoff 后才同时约束 H4。
                # 走完短网格也能返回结果，但 converged=False 表示未达到所配置的收敛条件。
                # Match branch-0's stopping convention: the flow grid terminates when
                # the quadratic Hamiltonian is diagonal.  H4 is diagnostic by
                # default; supplying h4_cutoff opts into a joint H2/H4 criterion.
                h2_ok = off2 <= cutoff
                h4_ok = h4_cutoff is None or off4 <= h4_cutoff
                if forward_checkpoint_end_step is None and h2_ok and h4_ok:
                    break
                delta = float(grid[end] - grid[k])
                # 函数作用：在指定 GPU/stream 上推进本卡 H+算符批次，并记录该次求导开销。
                def _solve_forward(item):
                    rank, state = item
                    # The complete local site batch is integrated together once for
                    # this interval.  The GPU partition, rather than a second fixed
                    # chunk-size parameter, controls the amount of operator work.
                    # CUDA's current device is thread-local. Tensor placement
                    # alone does not select the device/stream for Triton launches.
                    with torch.cuda.device(state[0].device):
                        return rank, _solve(forward_rhs[rank], tuple(state), delta,
                                            'forward_joint')
                if eta_forward:
                    forward_pool.advance(delta)
                else:
                    if process_forward:
                        forward_pool.start_interval(delta)
                        solved = [forward_pool.solve_owner(_solve_forward, (owner_rank, forward_states[owner_rank]))]
                        forward_pool.finish_interval()
                    else:
                        solved = list(forward_pool.map(_solve_forward, enumerate(forward_states)))
                    for rank, result in solved:
                        forward_states[rank] = list(result)
                    del solved, result
                owner_h2, owner_h4 = forward_states[owner_rank][:2]
                final_step = end
                if final_step % ckpt_step == 0:
                    if eta_forward:
                        # Publish this checkpoint and its progress only after all
                        # shard endpoint checks through this step have passed.
                        forward_pool.wait_for_operators()
                    checkpoint_writer.add(final_step, owner_h2, owner_h4)
                # An H error exits the executor before any further observation;
                # its context exit joins the preceding O checks first.
                off2, off4 = _offdiag(owner_h2, owner_h4, forward_masks[owner_rank][0])
                if progress_callback is not None and final_step % ckpt_step == 0:
                    progress_callback(dict(phase='forward', step=final_step,
                        flow_time=float(grid[final_step]), h2_offdiag_max=off2,
                        elapsed_s=time.perf_counter() - started))
              if process_forward:
                handoff_start = time.perf_counter()
                for rank, state, metrics in forward_pool.final_states():
                    forward_states[rank] = state
                    nfe['forward_joint'] += metrics['nfe']
                    solves['forward_joint'] += metrics['solves']
                    derivative_cache_hits['forward_joint'] += metrics['derivative_cache_hits']
                    forward_worker_metrics[str(forward_devices[rank].index)] = metrics
                    del state
                process_handoff_s = time.perf_counter() - handoff_start
            if eta_forward:
                # Worker completion and final H distribution belong to the forward
                # wall time. Joint NFE stays zero: only the owner advances H, and
                # replay on each shard counts actual local operator RHS evaluations.
                forward_eta_metrics = forward_pool.metrics
                nfe.update(forward_eta_h=forward_eta_metrics['h_rhs_nfe'],
                           forward_eta_o=sum(forward_eta_metrics['o_rhs_nfe_by_rank']))
                intervals = forward_eta_metrics['intervals']
                solves.update(forward_eta_h=intervals, forward_eta_o=intervals * gpu_count)
                derivative_cache_hits['forward_eta_h'] = forward_eta_metrics['derivative_cache_hits']
                # The executor may still own FSAL or endpoint tensors. Release it
                # before allocating physical-time and reverse-stage working sets.
                del executor, forward_pool
            # 提前收敛或网格末端可能不在固定采样间隔上，仍需保存实际终点。
            if final_step and final_step % ckpt_step:
                checkpoint_writer.add(final_step, owner_h2, owner_h4)
            checkpoints = checkpoint_writer.finish()
            torch.cuda.synchronize(forward_owner_device)
            forward_s = time.perf_counter() - fwd_started
            # Physical evolution changes O; no forward derivative survives it.
            previous_derivatives.clear()
            h2_converged = bool(off2 <= cutoff)
            # Without an explicit H4 threshold there is no H4 convergence claim;
            # H4_offdiag_max remains available for the caller's own criterion.
            h4_converged = None if h4_cutoff is None else bool(off4 <= h4_cutoff)
            converged = h2_converged and (h4_converged is not False)
            reached_grid_end = final_step >= len(grid) - 1
            if forward_checkpoint_end_step is not None:
                flow_termination_reason = 'fixed_forward_endpoint'
            elif converged:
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
                min_savings=compression_min_savings, seed=compression_seed,
                coo_encoding=compression_coo_encoding, phase_aware=bool(compression_phase_aware)),
            original_forward_s=forward_s, forward_nfe=nfe['forward_joint'],
            forward_solves=solves['forward_joint'], rtol=rtol, atol=atol,
            ode_error_control=ode_error_control, solver=solver, substeps=substeps)
        if eta_forward:
            snapshot_metadata.update(forward_nfe=nfe['forward_eta_h'], forward_solves=solves['forward_eta_h'],
                forward_counter_semantics='single_h_controller', forward_eta_metrics=forward_eta_metrics)
        save_forward_snapshot(save_forward_to, n=n, grid=grid, states=forward_states,
            ranges=forward_ranges, checkpoints=checkpoints, metadata=snapshot_metadata)
        if progress_callback is not None:
            progress_callback(dict(phase='forward_saved', snapshot=str(save_forward_to),
                step=final_step, elapsed_s=time.perf_counter() - started))
        if forward_only:
            return dict(forward_snapshot=str(save_forward_to), forward_only=True,
                full_pipeline_completed=False, steps_evolved=final_step, converged=converged,
                forward_executor=forward_executor, forward_eta_metrics=forward_eta_metrics,
                forward_process_workers=forward_worker_metrics,
                forward_process_startup_s=process_startup_s, forward_process_handoff_s=process_handoff_s,
                optimization_config=optimizations,
                optimization_effective=optimization_settings.effective(rhs_backend, ode_backend, ode_error_control),
                rhs_backend=rhs_backend, ode_backend=ode_backend,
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
    if progress_callback is not None:
        progress_callback(dict(phase='physical', elapsed_s=time.perf_counter() - started))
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
    # The forward site assignment stays fixed for the entire reverse pass.
    reverse_ranges = list(forward_ranges)
    initial_site_coverage = [list(range(lo, hi)) for lo, hi in forward_ranges]
    operator_states = forward_operator_states
    # 行位置可能随多卡迁移改变，site_ids 才是格点身份；最终 CDW 权重也必须按它计算。
    operator_site_ids = [
        torch.arange(lo, hi, device=reverse_devices[rank], dtype=torch.long)
        for rank, (lo, hi) in enumerate(reverse_ranges)
    ]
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
    del forward_rhs  # graph pools are exclusive to their integration phase
    if optimization_settings.release_forward_state:
        # H2/H4 are views into the forward flat; clone them so dropping the
        # forward batch and owner aliases releases the whole allocation.
        H2, H4 = H2.clone(), H4.clone()
        owner_h2 = owner_h4 = None
        del forward_states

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
    from ._checkpoint_groups import build_checkpoint_groups
    segment_plans = build_checkpoint_groups(
        [checkpoint_mesh[c.step] for c in checkpoints], checkpoint_group_size,
        check_backward_h=check_backward_h)
    if grouped:
        from ._group_replay import AnchorBatch, GroupReplay
        batches = [AnchorBatch(tuple(checkpoints[i] for i in plan['indices'])) for plan in segment_plans]
    else:
        batches = [checkpoints[plan['checkpoint_idx']] for plan in segment_plans]
    segments = [plan['checkpoint_idx'] for plan in segment_plans]
    max_segment_points = max((plan['points'] for plan in segment_plans), default=0)
    if max_segment_points > replay_max_points:
        raise ValueError(
            f'Reconstructed segment needs {max_segment_points} points, exceeding '
            f'replay_max_points={replay_max_points}. Reduce ckpt_step or refine dl_list; '
            'increase replay_max_points only if GPU memory allows.')
    per_h = (n**2 + n**4) * 4
    max_checkpoint_bytes = max((c.nbytes for c in (batches if grouped else checkpoints)), default=per_h)
    # A conservative per-slot estimate includes one encoded host payload, one
    # encoded device payload, and the source/destination replay trajectories.
    # It is used only to check the frozen schedule; actual allocations are measured in
    # staging_peak and peak_allocated_bytes later.
    estimated_slot_bytes = max(1, 2 * max_checkpoint_bytes
                                  + 2 * max_segment_points * per_h)
    checkpoint_slot_count = checkpoint_prefetch_slots
    required_buffer_bytes = segment_slots * estimated_slot_bytes
    eta_payload_budget = 0
    if reverse_eta_broadcast:
        # Allow 18 transmitted stages plus the retained endpoint eta and 3*21 weights.
        # Include one packet being assembled in addition to two GPU credits.
        eta_payload_budget = 3 * (19 * per_h + 63 * 8)
        required_buffer_bytes += eta_payload_budget
    if prefetch:
        required_buffer_bytes += checkpoint_slot_count * max_checkpoint_bytes
    if segments and required_buffer_bytes > memory_budget:
        raise ValueError('Static reverse buffers exceed the GPU budget measured at startup; '
                         'select smaller checkpoint spans or fewer slots before running')
    checkpoint_stage_times = {}
    # The event inbox must never block completion/error notifications behind
    # a full segment queue. Actual GPU allocations are bounded by slot credits.
    # work_queue 是控制/完成消息收件箱；显存由 inflight_count 的段名额限制。
    # 若用满载的数据队列堵住错误/完成通知，就可能使释放名额的消息也无法送达。
    work_queue = queue.Queue()
    device_queues = [queue.Queue() for _ in reverse_devices]
    completion_queues = [queue.Queue() for _ in reverse_devices]
    transfer_queue = queue.Queue()
    resident_segments = [0] * len(reverse_devices)
    peak_resident_segments = [0] * len(reverse_devices)
    peak_inflight_count = 0
    inflight_condition = threading.Condition()
    inflight_count = 0

    # 函数作用：等待并占用在途段名额，限制同时驻留的稠密轨迹段数量。
    def _acquire_segment_slot():
        nonlocal inflight_count, peak_inflight_count
        wait_started = time.perf_counter()
        with inflight_condition:
            while inflight_count >= segment_slots and not stop.is_set():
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

    transfer_stats = dict(h2d_bytes=0, d2d_bytes=0, d2h_bytes=checkpoint_d2h_bytes,
                          operator_redistribution_bytes=0)
    h2d_events, recompute_events, d2d_events = [], [], []
    stream_h = torch.cuda.Stream(device=device_h)
    # With two or more segment credits, stage-eta replay can consume the
    # previous segment on an independent stream while H is reconstructed.
    # Both eta production and local replay wait for that segment's H event.
    # Joint replay retains the original same-stream submission order.
    h_compute_condition = threading.Condition()
    h_compute_progress = {'submitted': -1}
    h_submitted_through = {'position': -1}
    compute_locks = [threading.Lock() for _ in reverse_devices]
    h_streams = [stream_h if dev == device_h else torch.cuda.Stream(device=dev)
                 for dev in reverse_devices]
    h_copy_streams = [torch.cuda.Stream(device=dev) for dev in reverse_devices]
    h_send_streams = [torch.cuda.Stream(device=dev) for dev in reverse_devices]
    copy_h = torch.cuda.Stream(device=device_h)
    send_h = torch.cuda.Stream(device=device_h)
    copy_streams = [torch.cuda.Stream(device=dev) for dev in reverse_devices]
    overlap_h = _overlap_h_recompute(reverse_eta_broadcast, segment_slots, operator_counts)
    operator_streams = [h_streams[rank] if detached_h else
                        (stream_h if dev == device_h and not overlap_h else torch.cuda.Stream(device=dev))
                        for rank, dev in enumerate(reverse_devices)]
    for rank, dev in enumerate(reverse_devices):
        for local_stream in (h_streams[rank], h_copy_streams[rank], h_send_streams[rank]):
            local_stream.wait_stream(torch.cuda.current_stream(dev))
    stream_h.wait_stream(torch.cuda.current_stream(device_h))
    copy_h.wait_stream(torch.cuda.current_stream(device_h))
    send_h.wait_stream(torch.cuda.current_stream(device_h))
    for dev, copy_stream in zip(reverse_devices, copy_streams):
        copy_stream.wait_stream(torch.cuda.current_stream(dev))
    _handoff_operator_states(reverse_devices, operator_streams, operator_states)

    # 函数作用：在显式复制 stream 上把张量复制到目标卡，用于锚点、迁移和结果。
    def _copy_device_tensor(value, target_rank, target_stream):
        """D2D for anchors/results, with both copy streams explicit."""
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
    eta_exchange = None
    eta_d2d_gpu_s = 0.0
    if reverse_eta_broadcast:
        from .eta_pipeline import ReverseEtaBroadcast
        eta_exchange = ReverseEtaBroadcast(reverse_devices, operator_streams, copy_streams, send_h,
            reverse_masks, optimization_settings, rtol, atol, check_operator_finite, stop)
    backward_rhs = () if reverse_eta_broadcast else tuple(
        JointRHS('backward_joint', rank, backward_kernel, reverse_masks[rank])
        for rank in range(len(reverse_devices)))
    if graph_ranks['backward_joint']:
        print(f"[memory joint] reverse DOPRI5 trial graphs on ranks {graph_ranks['backward_joint']}, setup {graph_setup_s['backward_joint']:.3f} s")
    pending_backward_h = [None] * len(reverse_devices)
    stages = []
    prefetch_condition = threading.Condition()
    prefetch_progress = {'cursor': 0, 'completed': -1, 'ready': {}, 'peak_ready': 0, 'error': None}
    staging_peak = dict(host=0, gpu=0)
    if prefetch and segments:
        stages = [dict(host=None, gpu=None, ready=None, consumed=None, index=None)
                  for _ in range(checkpoint_slot_count)]

    # 函数作用：把 CPU 编码检查点装入有界锁页缓冲并异步送到 H 重算 GPU，记录就绪事件。
    def _stage(pos):
        # CPU 编码载荷 → 锁页暂存 → GPU 编码载荷；真正解码在重算 compute stream 上进行。
        # ready 事件标记 H2D 传输可用，consumed 事件保护槽位复用时的数据生命周期。
        stage_rank = h_schedule.producer(pos)
        stage_device = reverse_devices[stage_rank]
        stage_stream = h_copy_streams[stage_rank] if detached_h else copy_h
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
        checkpoint = batches[pos]
        host = checkpoint.with_tensors(
            torch.empty(t.shape, dtype=t.dtype, device='cpu', pin_memory=True)
            for t in checkpoint.tensors)
        for dst, src in zip(host.tensors, checkpoint.tensors):
            dst.copy_(src)
        with torch.cuda.device(stage_device), torch.cuda.stream(stage_stream):
            begin, ready = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record(stage_stream)
            gpu = checkpoint.with_tensors(t.to(stage_device, non_blocking=True) for t in host.tensors)
            ready.record(stage_stream)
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
                                pos > prefetch_progress['cursor'] + checkpoint_prefetch_ahead
                                or pos - checkpoint_slot_count > prefetch_progress['completed']):
                            prefetch_condition.wait(timeout=0.1)
                        if stop.is_set():
                            return
                    slot = _stage(pos)
                    with prefetch_condition:
                        prefetch_progress['ready'][pos] = slot
                        prefetch_progress['peak_ready'] = max(
                            prefetch_progress['peak_ready'], len(prefetch_progress['ready']))
                        prefetch_condition.notify_all()
        except Exception as exc:
            with prefetch_condition:
                prefetch_progress['error'] = exc
                prefetch_condition.notify_all()
        finally:
            for local_stream in (copy_h, *h_copy_streams):
                local_stream.synchronize()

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
    # 共享阶段 η 时，多槽允许下一段 H 与当前段 O 分流执行，算符始终按 FIFO 推进。
    # 函数作用：逆序解码检查点、重算未保存 H、发布轨迹段并提交本卡反向算符工作。
    group_runner = None
    if grouped and segment_plans:
        group_runner = GroupReplay(min(recompute_lanes, len(segment_plans[0]['indices'])),
            device_h, _make_interval_solver, interval_options, _h_rhs, reverse_masks[0], stop,
            decode_checkpoint, replay_grid, [checkpoint_mesh[c.step] for c in checkpoints])

    def _producer():
        h_seed_dt = None
        try:
            with torch.no_grad():
                for pos, checkpoint_idx in enumerate(segments):
                    h_rank = h_schedule.producer(pos)
                    producer_device = reverse_devices[h_rank]
                    stream_h = h_streams[h_rank]
                    torch.cuda.set_device(producer_device)
                    with h_compute_condition:
                        while (not (overlap_h or detached_h) and h_compute_progress['submitted'] < pos - 1
                               and not stop.is_set()):
                            h_compute_condition.wait(timeout=0.1)
                        if stop.is_set():
                            return
                    acquired, credit_elapsed = _acquire_segment_slot()
                    if not acquired:
                        return
                    if credit_elapsed > 1e-5:
                        with telemetry_lock:
                            telemetry['producer_credit_waits'] += 1
                            telemetry['producer_credit_wait_s'] += credit_elapsed
                    producer_started = time.perf_counter()
                    start = checkpoints[checkpoint_idx].step
                    plan = segment_plans[pos]
                    end = checkpoints[plan['indices'][0] + 1].step
                    replay_times = replay_grid[plan['reverse_left']:plan['reverse_right'] + 1]
                    recompute_started = time.perf_counter()
                    prefetch_wait_s = 0.0
                    checkpoint_ready = None
                    lock_started = time.perf_counter()
                    with (nullcontext() if overlap_h else compute_locks[h_rank]), torch.cuda.stream(stream_h):
                        compute_lock_wait_s = time.perf_counter() - lock_started
                        prepare_begin = torch.cuda.Event(enable_timing=True)
                        prepare_begin.record(stream_h)
                        if prefetch:
                            slot, prefetch_wait_s = _take_prefetched(pos)
                            checkpoint_ready = bool(slot['ready'].query())
                            stream_h.wait_event(slot['ready'])
                            checkpoint_on_compute = torch.cuda.Event(enable_timing=True)
                            checkpoint_on_compute.record(stream_h)
                            encoded = slot['gpu']
                        else:
                            begin, ready = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            begin.record(stream_h)
                            checkpoint = batches[pos]
                            encoded = checkpoint.with_tensors(t.to(producer_device) for t in checkpoint.tensors)
                            ready.record(stream_h)
                            checkpoint_on_compute = ready
                            h2d_events.append((begin, ready))
                            transfer_stats['h2d_bytes'] += checkpoint.nbytes
                        if not grouped:
                            h2, h4 = decode_checkpoint(encoded)
                            del encoded
                        begin = torch.cuda.Event(enable_timing=True)
                        done = torch.cuda.Event(enable_timing=True)
                        begin.record(stream_h)
                        recompute_nfe_before = nfe['recompute_h']
                        # Each segment starts at a newly decoded checkpoint.
                        previous_derivatives.pop(('recompute_h', str(producer_device)), None)
                        if detached_h:
                            # Preserve the same sequential H first-step history when ownership changes.
                            # A host scalar avoids carrying a CUDA tensor from the old producer.
                            seed_key = ('recompute_h', str(producer_device))
                            if h_seed_dt is None:
                                previous_first_steps.pop(seed_key, None)
                            else:
                                previous_first_steps[seed_key] = h_seed_dt
                        if grouped:
                            # Decode each chain on its own stream. A common
                            # terminal event protects all slices and the slot.
                            segment_h = group_runner.run(plan, encoded, stream_h, nfe, solves,
                                                         derivative_cache_hits)
                            del encoded
                        else:
                            # 各段按反向顺序消费，但段内 H 从已保存的左检查点正向重算。
                            # 只补齐中间 H；已保存的检查点端点无需再次积分得到。
                            # Allocate final segment storage once. A list followed by
                            # stack retains a second complete trajectory at this peak.
                            if optimization_settings.preallocate_replay:
                                segment_h = tuple(value.new_empty((plan['points'], *value.shape))
                                                  for value in (h2, h4))
                                segment_h[0][0].copy_(h2)
                                segment_h[1][0].copy_(h4)
                            else:
                                history2, history4 = [h2], [h4]
                            # Stop BEFORE the next saved checkpoint: it has already
                            # been used as a right anchor by the preceding block.
                            for mesh in range(plan['start'], plan['end'] - 1):
                                h2, h4 = _solve(_recompute_rhs, (h2, h4),
                                               replay_grid[mesh + 1] - replay_grid[mesh],
                                               'recompute_h')
                                point = mesh + 1 - plan['start']
                                if optimization_settings.preallocate_replay:
                                    segment_h[0][point].copy_(h2)
                                    segment_h[1][point].copy_(h4)
                                else:
                                    history2.append(h2)
                                    history4.append(h4)
                        if plan['first']:
                            # Final H is already live after physical evolution.
                            # Reuse it directly; no final-checkpoint H2D or solve.
                            if optimization_settings.preallocate_replay:
                                segment_h[0][-1].copy_(_copy_device_tensor(H2, h_rank, stream_h))
                                segment_h[1][-1].copy_(_copy_device_tensor(H4, h_rank, stream_h))
                            else:
                                history2.append(_copy_device_tensor(H2, h_rank, stream_h))
                                history4.append(_copy_device_tensor(H4, h_rank, stream_h))
                            transfer_stats['final_anchor_d2d_bytes'] = (
                                per_h if forward_owner_device != producer_device else 0)
                        if not optimization_settings.preallocate_replay:
                            segment_h = (torch.stack(history2), torch.stack(history4))
                            del history2, history4
                        if not grouped:
                            del h2, h4
                        previous_derivatives.pop(('recompute_h', str(producer_device)), None)
                        if detached_h and seed_key in previous_first_steps:
                            h_seed_dt = float(previous_first_steps[seed_key])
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
                        'producer_rank': h_rank,
                        'producer_gpu_id': int(producer_device.index),
                        'producer_compute_lock_wait_s': compute_lock_wait_s,
                        'active_slots_at_admission': segment_slots,
                        'index': int(pos), 'start_step': int(start), 'end_step': int(end),
                        'points': int(plan['points']),
                        'reverse_start_l': float(replay_times[-1]),
                        'reverse_end_l': float(replay_times[0]),
                        'reverse_intervals': len(replay_times) - 1,
                        'recompute_intervals': plan['end'] - plan['start'] - len(plan['indices']),
                        'checkpoint_count': len(plan['indices']),
                        'recompute_nfe': int(nfe['recompute_h'] - recompute_nfe_before),
                        'reused_checkpoint_anchor': int(start) if start else None,
                        'recompute_submit_wall_s': float(h_submitted - recompute_started),
                        'producer_credit_wait_s': float(credit_elapsed),
                        'producer_scheduling_wait_s': 0.0,
                        'checkpoint_bytes': int(batches[pos].nbytes),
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
                    if detached_h:
                        # Publish the priority handoff only after the whole H solve is submitted.
                        # O_s on the next producer waits here so H_(s+1) precedes it.
                        with h_compute_condition:
                            h_submitted_through['position'] = pos
                            h_compute_condition.notify_all()
                    transfer_queue.put((pos, h_rank, segment_h, done, replay_times, plan))
                    if not detached_h and not reverse_eta_broadcast:
                        local_result = _consume_operator_segment(
                            h_rank, segment_h, done, replay_times, plan, pos)
                        completion_queues[h_rank].put((pos, local_result, segment_h))
                    del segment_h
                _publish(('done', None))
        except Exception as exc:
            _publish(('error', exc))
        finally:
            if group_runner is not None:
                group_runner.close()
            # In particular, never release pinned buffers with outstanding DMA.
            for stream in (copy_h, send_h, *h_streams, *h_copy_streams, *h_send_streams, *copy_streams):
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
                    pos, producer_rank, segment_h, h_ready, replay_times, plan = task
                    producer_device = reverse_devices[producer_rank]
                    torch.cuda.set_device(producer_device)
                    if eta_exchange is not None:
                        # H stays on the producer. Each FIFO receives only stage packets.
                        inboxes = [queue.Queue() for _ in reverse_devices]
                        for rank, inbox in enumerate(inboxes):
                            device_queues[rank].put((pos, inbox, h_ready, replay_times, plan))
                        eta_started = time.perf_counter()
                        record = eta_exchange.submit_segment(segment_h, h_ready, replay_times, plan, inboxes)
                        transfer_stats['d2d_bytes'] += record['eta_d2d_bytes']
                        record.update(eta_plan_and_dispatch_wall_s=time.perf_counter() - eta_started,
                                      d2d_submit_started_s=eta_started - reverse_started,
                                      producer_finished_s=time.perf_counter() - reverse_started)
                        _publish(('transfers_submitted', (pos, record)))
                        del task, segment_h, inboxes
                        continue
                    source_send = h_send_streams[producer_rank] if detached_h else send_h
                    started = time.perf_counter()
                    segment_copy_events = [None] * len(reverse_devices)
                    source_send.wait_event(h_ready)
                    for rank, dev in enumerate(reverse_devices):
                        if rank == producer_rank:
                            if detached_h:
                                device_queues[rank].put((pos, segment_h, h_ready, replay_times, plan))
                            continue
                        if stop.is_set():
                            return
                        copy_stream = copy_streams[rank]
                        # .to uses the source current stream; select both ends.
                        with torch.cuda.stream(source_send), torch.cuda.stream(copy_stream):
                            begin_copy = torch.cuda.Event(enable_timing=True)
                            ready_dev = torch.cuda.Event(enable_timing=True)
                            begin_copy.record(copy_stream)
                            segment_dev = tuple(value.to(dev, non_blocking=True)
                                                for value in segment_h)
                            ready_dev.record(copy_stream)
                        for value in segment_h:
                            value.record_stream(source_send)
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
            if eta_exchange is not None:
                eta_exchange.close()
            for copy_stream in (send_h, *h_send_streams, *copy_streams):
                copy_stream.synchronize()

    if progress_callback is not None:
        progress_callback(dict(phase='reverse', completed_segments=0, total_segments=len(segments),
                               elapsed_s=time.perf_counter() - started))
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
        gate_started = time.perf_counter()
        if detached_h and h_schedule.hold_operator(pos, rank, len(segments), segment_slots):
            with h_compute_condition:
                while h_submitted_through['position'] < pos + 1 and not stop.is_set():
                    h_compute_condition.wait(timeout=0.1)
                if stop.is_set():
                    raise RuntimeError('Operator priority wait cancelled')
        with compute_locks[rank]:
            if eta_exchange is None:
                result = _consume_operator_segment_impl(rank, segment, ready_event, replay_times, plan, pos)
            else:
                result = eta_exchange.consume_segment(rank, segment, ready_event, operator_states,
                                                      initial_site_coverage[rank], reverse_started)
                if rank == 0 and not overlap_h:
                    with h_compute_condition:
                        h_compute_progress['submitted'] = pos
                        h_compute_condition.notify_all()
        result[6]['priority_and_lock_wait_s'] = time.perf_counter() - gate_started - (
            result[6]['submitted_s'] - result[6]['started_s'])
        return result

    def _consume_operator_segment_impl(rank, segment, ready_event, replay_times, plan, pos):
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
                # Publish the new endpoint immediately; the segment-start state
                # would otherwise stay alive until the whole segment finishes.
                operator_states[rank] = list(local_operators)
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
                     operator_count=int(local_operators[0].shape[0]),
                     site_ids=list(initial_site_coverage[rank])))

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

    reverse_h_recompute_short = None
    reverse_h_recompute_short_first_segment = None
    pending_segments = {}
    finalized_segments = 0
    producer_finished = False
    previous_r_end_events = [None] * len(reverse_devices)
    # R's local ODE is submitted by _producer; launching a second R operator
    # worker would reintroduce the host handoff this path is designed to avoid.
    h_rank = reverse_devices.index(device_h)
    operator_workers = [threading.Thread(
        target=_operator_worker, args=(rank,), name=f'memory-flow-operator-{rank}', daemon=True)
        for rank in range(len(reverse_devices)) if reverse_eta_broadcast or detached_h or rank != h_rank]
    completion_workers = [threading.Thread(
        target=_completion_worker, args=(rank,), name=f'memory-flow-completion-{rank}', daemon=True)
        for rank in range(len(reverse_devices))]
    transfer_worker = threading.Thread(
        target=_transfer_worker, name='memory-flow-transfer', daemon=True)

    # 函数作用：汇总段完成测量并归还在途额度。
    def _finish_segment(pos, entry):
        """Collect measurements after completion without gating other cards."""
        # 所有消费者完成后才能读本段 CUDA 计时并归还共享名额。
        # 其他卡可在此前独立提交后续段。
        nonlocal reverse_ode_s, h_error, h_scaled_error, eta_d2d_gpu_s
        nonlocal reverse_h_recompute_short, reverse_h_recompute_short_first_segment
        producer_record, results = entry['producer'], entry['results']
        measurements = [result[6] for result in results]
        h_rank = producer_record['producer_rank']
        previous_r_end_event = previous_r_end_events[h_rank]
        prepare_begin = producer_record.pop('_prepare_begin')
        h_done = producer_record.pop('_h_done')
        h_recompute_begin = producer_record.pop('_h_recompute_begin')
        if eta_exchange is not None:
            per_rank_copies = producer_record.pop('_eta_copy_events')
            copy_durations = [sum(a.elapsed_time(b) for a, b in pairs) / 1000.0
                              for pairs in per_rank_copies]
            eta_d2d_gpu_s += sum(copy_durations)
        else:
            copy_durations = [0.0 if pair is None else pair[0].elapsed_time(pair[1]) / 1000.0
                              for pair in producer_record.pop('_d2d_events')]
        checkpoint_on_compute = producer_record.pop('_checkpoint_on_compute')
        stage_time = producer_record.pop('_checkpoint_stage')
        r_between_segments_gpu_s = (0.0 if previous_r_end_event is None else
                                    max(0.0, previous_r_end_event.elapsed_time(prepare_begin) / 1000.0))
        previous_r_end_events[h_rank] = measurements[h_rank]['_compute_end']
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
            d2d_gpu_s=copy_durations,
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
        other_times = [m['compute_s'] for rank, m in enumerate(measurements)
                       if rank != h_rank and m['operator_count'] > 0]
        if other_times:
            reverse_h_recompute_short = bool(
                h_prepare_s <= min(other_times) * (1.0 - adaptive_hysteresis))
            if pos == 0:
                reverse_h_recompute_short_first_segment = reverse_h_recompute_short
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
            'operator_site_ids': [m['site_ids'] for m in measurements],
            'consumer_priority_and_lock_wait_s': [m['priority_and_lock_wait_s'] for m in measurements],
            'operator_batch_sizes': counts,
            'operator_batch_sizes_after': counts,
            'h_batch_migrated': False,
            'queue_wait_s': float(entry['queue_wait_s']),
        }
        if eta_exchange is not None:
            consumer_record['eta_o_nfe_by_interval'] = [m['eta_o_nfe_by_interval'] for m in measurements]
        _telemetry_record('consumer', consumer_record)
        # Completion observers dropped their dense segments after GPU work.
        # A shared segment credit lasts until the last consumer has finished.
        _release_segment_slot()
        if progress_callback is not None:
            progress_callback(dict(phase='reverse', completed_segments=pos + 1,
                total_segments=len(segments), elapsed_s=time.perf_counter() - started,
                active_slots=segment_slots,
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
                _raise_recompute_worker_error(packet)
            if kind == 'consumer_error':
                raise packet
            if kind == 'transfer_error':
                if eta_exchange is not None:
                    raise packet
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
    if eta_exchange is not None:
        metrics = eta_exchange.metrics
        nfe.update(backward_eta_h=metrics['h_rhs_nfe'], backward_eta_o=sum(metrics['o_rhs_nfe_by_rank']))
        solves.update(backward_eta_h=metrics['intervals'],
                      backward_eta_o=metrics['intervals'] * len(reverse_devices))

    # 【阶段 8：观测量与输出】先在各卡将大算符收缩为密度和一个不平衡度贡献标量。
    # CDW 初态占据偶数格点；当前实现 I(t)=2/n * sum_i((-1)^i * Density[i])。
    # 对偶数 n 的初始 CDW，t=0 往返结果应接近 I=1；有限精度和截断会带来误差。
    # Each GPU reduces its own operators to one site-weighted contribution.
    # The H-recompute GPU sums the scalars and assembles the small Density
    # vector by site ID before returning it to CPU.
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
        'h_recompute_policy': h_recompute_policy,
        'h_producer_ranks': list(h_schedule.candidates),
        'h_first_step_history': 'sequential_across_producers',
        'r_dispatch_policy': ('bounded_stage_eta_packets' if reverse_eta_broadcast else
                              'bounded_one_segment_h_priority_per_device_fifo' if detached_h else
                              'same_thread_h_then_local_operator_before_independent_d2d'),
        'd2d_destination_order': 'fixed_reverse_device_order',
        'completion_policy': 'cuda_events_with_separate_observer_threads',
        'per_segment_global_barrier': False,
        'overlap_h_recompute': overlap_h,
        'peak_inflight_segments': int(peak_inflight_count),
        'peak_resident_segments_per_gpu': list(peak_resident_segments),
        'rebalance_rendezvous': [],
        'stream_roles': [dict(
            gpu_id=int(dev.index), compute=int(operator_streams[rank].cuda_stream),
            d2d_receive=int(copy_streams[rank].cuda_stream),
            h_compute=int(h_streams[rank].cuda_stream),
            h_checkpoint_receive=int(h_copy_streams[rank].cuda_stream if detached_h else copy_h.cuda_stream),
            d2d_send=int(h_send_streams[rank].cuda_stream if detached_h else
                         (send_h.cuda_stream if dev == device_h else copy_streams[rank].cuda_stream)))
            for rank, dev in enumerate(reverse_devices)],
        'segment_slots_initial': segment_slots,
        'segment_slots_final': segment_slots,
        'segment_slots_max': segment_slots,
        'segment_slots_adaptive': False,
        'segment_slot_changes': [],
        'segment_slot_policy_history': [],
        'segment_slot_service_model': ('h_replay_stage_eta_static_operators' if reverse_eta_broadcast else
                                       'bounded_h_priority_static_operators' if detached_h else
                                       'r_decode_replay_and_local_operators'),
        'checkpoint_prefetch_slots': checkpoint_slot_count,
        'checkpoint_prefetch_ahead': checkpoint_prefetch_ahead,
        'checkpoint_prefetch_peak_ready': prefetch_progress['peak_ready'],
        'checkpoint_prefetch_changes': [],
        'checkpoint_prefetch_warmup_s': float(prefetch_warmup_s),
        'estimated_slot_bytes': estimated_slot_bytes,
        'eta_payload_budget_bytes': eta_payload_budget,
        'consumer_timing_scope': ('initial_H_ready_wait_then_O_stream_including_packet_waits'
                                  if eta_exchange is not None else 'initial_H_ready_wait_then_joint_O_stream'),
        'eta_production_stream': (int(eta_exchange.producer.cuda_stream)
                                  if eta_exchange is not None else None),
        'slot_memory_budget_bytes': memory_budget,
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
        'reverse_h_recompute_gpu_id': (None if h_recompute_policy == 'rotate_low' else
                                       int(reverse_devices[h_schedule.producer(0)].index)),
        'reverse_h_recompute_gpu_ids': [int(reverse_devices[r].index) for r in h_schedule.candidates],
        'reverse_h_recompute_gpu_rank': (None if h_recompute_policy == 'rotate_low' else
                                         h_schedule.producer(0)),
        'reverse_h_gpu_operator_count': (None if h_recompute_policy == 'rotate_low' else
                                          int(operator_states[h_schedule.producer(0)][0].shape[0])),
        'reverse_h_gpu_handles_operators': bool(
            operator_states[reverse_devices.index(device_h)][0].shape[0] > 0),
        'reverse_h_recompute_short_first_segment': reverse_h_recompute_short_first_segment,
        'reverse_h_recompute_short_latest': reverse_h_recompute_short,
        'reverse_h_batch_migrated': False,
        'reverse_migration_decided': False,
        'reverse_operator_rebalance_history': [],
        'reverse_operator_scheduling_policy': 'static_preflight',
        'reverse_scheme': 'h_recompute_with_static_operator_batch',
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
                                       min_savings=compression_min_savings, seed=compression_seed,
                                       coo_encoding=compression_coo_encoding,
                                       phase_aware=bool(compression_phase_aware))),
        'checkpoint_formats': {
            kind: sum(c.kind == kind for c in checkpoints)
            for kind in ('dense', 'coo', 'rsvd',
                         *(k for k in ('coo_sliced', 'coo_4d')
                           if any(c.kind == k for c in checkpoints)))
        },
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
        'checkpoint_group_size': checkpoint_group_size,
        'recompute_lanes': recompute_lanes,
        'group_metrics': dict(group_runner.stats) if group_runner is not None else {},
        'h_recompute_steps': solves['recompute_h'],
        'h_recompute_steps_saved': sum(replay_counts) - solves['recompute_h'],
        'reverse_compute_policy': ('shared_stage_eta_static_operator_replay' if reverse_eta_broadcast else
                                   'serial_decode_recompute_local_operators'),
        'reverse_dispatch_policy': 'per_gpu_fifo_local_dependencies',
        'per_segment_global_barrier': False,
        'checkpoint_boundary_policy': 'reuse_saved_right_anchors',
        # Per-segment reverse timing is retained separately from the aggregate
        # telemetry summary so scheduling decisions can be inspected after a
        # run without rerunning the simulation.
        'reverse_segment_records': [dict(record) for record in consumer_records],
        'pinned_staging_bytes': staging_peak['host'],
        'gpu_staging_bytes': staging_peak['gpu'],
        'segment_slots': segment_slots,
        'checkpoint_prefetch_slots': checkpoint_slot_count,
        'segment_slots_initial': segment_slots,
        'segment_slots_max': segment_slots,
        'adaptive_scheduling': False,
        'static_schedule': dict(operator_counts=list(operator_counts), ckpt_step=ckpt_step,
            **(dict(checkpoint_group_size=checkpoint_group_size, recompute_lanes=recompute_lanes)
               if grouped else {}),
            segment_slots=segment_slots, checkpoint_prefetch_slots=checkpoint_slot_count,
            checkpoint_prefetch_ahead=checkpoint_prefetch_ahead, h_recompute_policy=h_recompute_policy),
        'adaptive_window': int(adaptive_window),
        'adaptive_memory_fraction': float(adaptive_memory_fraction),
        'adaptive_hysteresis': float(adaptive_hysteresis),
        'gpu_ids': list(ids),
        'forward_gpu_ids': [int(i) for i in forward_ids],
        'forward_batch_ranges': [list(pair) for pair in forward_ranges],
        'forward_batch_sizes': [int(hi - lo) for lo, hi in forward_ranges],
        'forward_sampling_owner': int(forward_owner_device.index),
        'forward_sampling_owner_rank': int(owner_rank),
        'forward_scheme': ('single_h_controller_stage_eta_replay' if forward_executor == 'eta'
                           else 'replicated_dynamic_H_operator_batch_split'),
        'forward_checkpoint_end_step': (None if forward_checkpoint_end_step is None
                                        else int(forward_checkpoint_end_step)),
        'rtol': rtol, 'atol': atol, 'prefetch': bool(prefetch),
        'ode_error_control': ode_error_control,
        'ode_error_control_retry': None,
        'check_operator_finite': check_operator_finite,
        'check_backward_h': check_backward_h,
        'physical_time_scheme': 'per_gpu_vectorized_real_imag',
        'rhs_backend': rhs_backend,
        'ode_backend': ode_backend,
        'optimization_config': optimizations,
        'optimization_effective': optimization_settings.effective(rhs_backend, ode_backend, ode_error_control),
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
        'reverse_h_policy': ('single_h_controller_stage_eta_replay' if reverse_eta_broadcast
                             else 'recomputed_trajectory_anchor_discard_integrated_h'),
        'reverse_eta_broadcast': bool(reverse_eta_broadcast),
        'reverse_eta_metrics': eta_exchange.metrics if eta_exchange is not None else None,
        'forward_eta_metrics': forward_eta_metrics,
        'forward_executor': forward_executor, 'forward_process_workers': forward_worker_metrics,
        'forward_process_startup_s': process_startup_s, 'forward_process_handoff_s': process_handoff_s,
        'nfe': nfe, 'ode_solves': solves, 'joint_trial_graph_ranks': graph_ranks,
        'joint_trial_graph_setup_s': graph_setup_s,
        'derivative_cache_hits': dict(derivative_cache_hits),
        'transfers': transfer_stats,
        'telemetry': telemetry_report,
        'timing': {
            'forward_joint_s': forward_s, 'time_evo_s': time_evo_s,
            'backward_pipeline_s': backward_s, 'backward_joint_s': reverse_ode_s,
            'segment_wait_s': wait_s, 'h_recompute_gpu_s': _event_seconds(recompute_events),
            'h2d_copy_gpu_s': _event_seconds(h2d_events),
            'd2d_copy_gpu_s': _event_seconds(d2d_events) + eta_d2d_gpu_s,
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
    if operator_audit_dir is not None:
        # Stream lossless coefficients to disk by site/component, avoiding full O concatenation.
        # This optional verification I/O is separately timed and identical across A/B cases.
        import hashlib
        from pathlib import Path
        audit_started = time.perf_counter()
        audit_path = Path(operator_audit_dir)
        audit_path.mkdir(parents=True, exist_ok=False)
        audit_rows = []
        for rank, state in enumerate(operator_states):
            sites = operator_site_ids[rank].cpu().tolist()
            for local, site in enumerate(sites):
                for component, tensor in enumerate(state):
                    array = tensor[local].detach().cpu().numpy()
                    name = f'site{site:03d}_component{component}.npy'
                    np.save(audit_path / name, array, allow_pickle=False)
                    audit_rows.append(dict(site=site, component=component, file=name,
                        shape=list(array.shape), dtype=str(array.dtype),
                        sha256=hashlib.sha256(array.tobytes()).hexdigest()))
        import json
        (audit_path / 'manifest.json').write_text(json.dumps(audit_rows, indent=2))
        output['operator_audit'] = dict(directory=str(audit_path), coefficients=audit_rows)
        output['timing']['operator_audit_io_s'] = time.perf_counter() - audit_started
    output['h_recompute_policy'] = h_recompute_policy
    output['operator_site_ids'] = [sites.cpu().tolist() for sites in operator_site_ids]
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
    if forward_worker_metrics:
        # The allocator counters of independent processes cannot be observed
        # at the same instant. Preserve each measurement and expose a safe
        # upper bound when combining them for the existing per-device metric.
        output['forward_process_parent_peak_allocated_bytes'] = dict(peak_allocated)
        output['forward_process_parent_peak_reserved_bytes'] = {
            str(dev.index): int(torch.cuda.max_memory_reserved(dev)) for dev in devices}
        output['peak_allocated_bytes_scope'] = 'sum_of_process_allocator_peaks_upper_bound'
        peak_allocated = {dev: parent_peak + forward_worker_metrics.get(dev, {}).get(
            'peak_allocated_bytes', 0) for dev, parent_peak in peak_allocated.items()}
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
@_pipeline_call()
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
        pass
    # The old exception and its worker futures can retain tensor-bearing frames.
    # Leave the handler, then collect traceback cycles before allocating new states.
    import gc
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass
    retry_kwargs = dict(kwargs, ode_error_control='joint')
    if retry_kwargs.get('forward_executor') == 'eta':
        retry_kwargs['forward_executor'] = 'thread'
    if retry_kwargs.get('reverse_eta_broadcast'):
        retry_kwargs['reverse_eta_broadcast'] = False
        # The generic joint solver rebuilds each interval individually.
        retry_kwargs.pop('checkpoint_group_size', None)
        retry_kwargs.pop('recompute_lanes', None)
    print("[memory joint] nonfinite operator detected; restarting with "
          "ode_error_control='joint'", flush=True)
    result = _flow_imb_memory_pipeline_impl(*args, **retry_kwargs)
    result['ode_error_control_retry'] = 'joint'
    return result


