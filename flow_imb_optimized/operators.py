"""学习副本：从 code/core/diag_routines/spinless_fermion copy.py 提取，原函数体保留。
作者与许可见 SOURCE_NOTICE.txt；输入来源见 SOURCE_MANIFEST.json。"""

# 中文学习导航：本文件连接“模型/算符初始化”和“最终物理观测量”，主调度在 pipeline.py。
# H2/H4 的形状分别为 (n,n)/(n,n,n,n)；O2/O4 最前面再加本卡算符批次轴 batch。
# batch 的每行代表一个原始格点的密度算符，后面的指标代表它在当前基中的展开系数。
# 阅读顺序可用：_init_flow_imb_memory_gpu_state → _make_flow_gpu_batch
# → 正向流（pipeline.py）→ _time_evolve_memory_batch_real → 反向流 → CDW 归约。

import numpy as np
try:
    import torch
except Exception:
    torch = None


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:11445-11493
# 函数作用：对整批格点算符执行物理时间演化，输出分离的实部/虚部，避免完整复数张量。
def _time_evolve_memory_batch_real(o2, o4, h2, h4, t_val):
    """Physical-time evolution of one GPU's whole real operator batch.

    Retains the legacy truncated dyn_exact formula, including its quadratic
    cosine convention. H-dependent coefficients are shared across operators;
    no complex tensors or per-site loops are needed. Consumes o2/o4 in place
    as the real outputs and allocates only the imaginary batch outputs plus
    shared O(n**4) coefficients and O(batch*n**3) correction workspace.
    Returns (O2_real, O4_real, O2_imag, O4_imag).
    """
    # 这里处理物理时间 t_val，不是 ODE 改变表示基的流参数 l；H 已由正向流处理。
    # no_grad 关闭自动微分图；o2/o4 会被原地覆盖，调用者不能再把它们当作初始算符使用。
    with torch.no_grad():
        o2i = torch.zeros_like(o2)
        # t=0 时实部不变、虚部为零，直接返回可省去 O(n^4) 的相位系数计算。
        if float(t_val) == 0.0:
            return o2, o4, o2i, torch.zeros_like(o4)

        n = h2.shape[0]
        # energy[i] 是二次对角能量；广播得到 delta[i,j]=energy[i]-energy[j]。
        # 二次项沿用旧 dyn_exact 的余弦约定：o2i 保持零，不能按完整复相位补出正弦项。
        energy = torch.diagonal(h2)
        delta = energy[:, None] - energy[None, :]
        phase2 = delta * float(t_val)
        cos2 = torch.cos(phase2)
        # 四次项按指标顺序 (i,j,k,l) 使用能差 Ei-Ej+Ek-El；系数不含 batch 轴，
        # 因而整批算符共享同一份 n^4 相位张量，避免为每个格点重复计算。
        phase4 = (energy.view(n, 1, 1, 1) + energy.view(1, 1, n, 1)
                  - energy.view(1, n, 1, 1) - energy.view(1, 1, 1, n))
        phase4.mul_(float(t_val))
        o4i = o4 * torch.sin(phase4).neg_()
        o4.mul_(torch.cos(phase4))
        del phase4

        # -i * interaction_difference * O2_initial * (factor_real+i*factor_imag).
        # Preserve the legacy degenerate-energy limit, even for i != j.
        # 非简并分母为 2*delta；|delta|<1e-12 时单独取极限，先把分母替成非零值，
        # 避免 torch.where 两侧表达式的计算产生除零。i=j 的修正则在后面显式清零。
        degenerate = delta.abs() < 1e-12
        denominator = torch.where(degenerate, torch.ones_like(delta), delta) * 2
        factor_real = torch.where(degenerate, 0.0, (1.0 - cos2) / denominator)
        factor_imag = torch.where(degenerate, float(t_val) / 2,
                                  torch.sin(phase2) / denominator)
        factor_real.fill_diagonal_(0)
        factor_imag.fill_diagonal_(0)
        # interaction[i,k]=H4[i,i,k,k]；difference[i,j,k]=interaction[i,k]-interaction[j,k]。
        # 乘 o2[b,i,j] 后只需 (batch,n,n,n) 临时空间，并且此时 o2 仍是演化前的数值。
        interaction = torch.einsum('iikk->ik', h4)
        difference = interaction[:, None, :] - interaction[None, :, :]
        correction = o2.unsqueeze(-1) * (difference * factor_imag.unsqueeze(-1))
        # Views address O4[b,i,j,k,k] and O4[b,k,k,i,j] without an n**4 scatter.
        # diagonal 将重复指标移到末轴：两个视图都可对应 (b,i,j,k)，直接更新目标切片。
        # -i*(factor_real+i*factor_imag) 的实部是 +factor_imag，虚部是 -factor_real。
        o4.diagonal(dim1=3, dim2=4).add_(correction)
        o4.diagonal(dim1=1, dim2=2).add_(correction)
        del correction
        correction = o2.unsqueeze(-1) * (difference * factor_real.unsqueeze(-1))
        o4i.diagonal(dim1=3, dim2=4).sub_(correction)
        o4i.diagonal(dim1=1, dim2=2).sub_(correction)
        # 等依赖 O2_initial 的四次修正全部完成，再覆盖二次实部，防止读到已演化的数据。
        o2.mul_(cos2)
        return o2, o4, o2i, o4i


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:11496-11515
# 函数作用：从本卡算符计算格点密度，再按原始 site 编号加权得到局部 CDW 不平衡度。
def _memory_batch_cdw_contribution(o2, o4, site_ids):
    """Compute this GPU's densities and its contribution to total imbalance.

    Operator rows may have moved between GPUs, so the alternating CDW weight
    comes from each row's physical site ID, never its local row position.
    The scalar and small density vector are returned to the H-recompute GPU.
    """
    n = o2.shape[-1]
    idx = torch.arange(n, device=o2.device)
    # 初态 CDW 取偶数编号格点占据（从 0 编号），occupation[k] 只含 0/1。
    # pairs[k,l] 表示两个不同格点同时占据；对角清零排除重复占据同一格点的项。
    occupation = (idx % 2 == 0).to(o2.dtype)
    pairs = occupation[:, None] * occupation[None, :]
    pairs.fill_diagonal_(0)
    # 二次贡献：每个算符行 b 的 O2[b,k,k] 与初态占据相乘求和，得到长度 batch 的向量。
    density2 = torch.diagonal(o2, dim1=-2, dim2=-1) @ occupation
    # 高级索引广播出 (batch,n,n)：第一项取 O4[b,k,k,l,l]，第二项取 O4[b,k,l,l,k]。
    # 两者相减对应费米交换符号，随后仅对最后两个格点轴求和，保留算符行轴。
    density4 = (
        o4[:, idx[:, None], idx[:, None], idx[None, :], idx[None, :]]
        - o4[:, idx[:, None], idx[None, :], idx[None, :], idx[:, None]])
    density = density2 + (density4 * pairs).sum(dim=(-2, -1))
    # 行迁移后本地行号不再等于物理格点号，必须用 site_ids 决定偶/奇格点的 +1/-1 权重。
    # 每卡仅返回局部加权和，pipeline.py 再汇总；2/n 是沿用的 CDW 不平衡度归一化。
    contribution = ((1 - 2 * (site_ids % 2)) * density).sum() * (2.0 / n)
    return density, contribution


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:11518-11564
# 函数作用：在 GPU 构造初始 H 或保留传入数组的数值，检查形状、有限值并准备流网格。
def _init_flow_imb_memory_gpu_state(n, hamiltonian, dl_list, qmax, cutoff,
                                    t_val, device):
    """Create the initial H on CUDA, with array input kept for compatibility.

    A parameter mapping builds H directly on the GPU. Existing model objects
    import their exact arrays/tensors without resampling their disorder. The
    initial checkpoint is sent through the regular GPU-to-host writer later.
    The flow grid stays a small CPU control array; no H4 or operator tensor is
    generated on the host in the parameter-based path.
    """
    from collections.abc import Mapping
    from .memory_pipeline_devices import build_gpu_hamiltonian

    # 先检查小型控制参数，再分配大张量；grid 放在 CPU，保存外层流网格而非内部自适应步。
    if int(n) != n or n < 1:
        raise ValueError('n must be a positive integer')
    n = int(n)
    grid = np.asarray(dl_list, dtype=np.float64)[:int(qmax)]
    if (grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)):
        raise ValueError('dl_list must be finite, nonempty and strictly increasing')
    if not np.isfinite(cutoff) or cutoff < 0 or not np.isfinite(t_val):
        raise ValueError('cutoff must be finite and nonnegative; t_val must be finite')
    if device.type != 'cuda':
        raise ValueError('the memory pipeline initializer requires a CUDA device')
    if isinstance(hamiltonian, Mapping):
        # 参数字典走 GPU 直接构造路径，可避免先在 CPU 生成一个 n^4 的稠密 H4。
        H2, H4, metadata = build_gpu_hamiltonian(n, hamiltonian, device)
    else:
        # 已有模型对象导入其现有数值，不重新采样无序势；求解器统一采用实数 float32。
        values = (hamiltonian.H2_spinless, hamiltonian.H4_spinless)
        if any(torch.is_complex(v) if isinstance(v, torch.Tensor)
               else np.iscomplexobj(v) for v in values):
            raise ValueError('initial Hamiltonian must be real')
        tensors = []
        for value in values:
            if isinstance(value, torch.Tensor):
                # detach 断开梯度关系，clone 避免后续原地积分修改调用者持有的张量。
                tensor = value.detach().to(device=device, dtype=torch.float32).clone()
            else:
                tensor = torch.tensor(np.asarray(value), dtype=torch.float32, device=device)
            tensors.append(tensor)
        H2, H4 = tensors
        metadata = {'source': 'supplied_arrays_or_tensors',
                    'random_source': 'preserved_input'}
    # 两种输入路径汇合后做相同校验，确保后续缩并可依赖固定的指标维度且起点没有 NaN/Inf。
    if H2.shape != (n, n) or H4.shape != (n,) * 4:
        raise ValueError('Hamiltonian shapes do not match n')
    if not bool(torch.isfinite(H2).all()) or not bool(torch.isfinite(H4).all()):
        raise ValueError('Hamiltonian contains nonfinite values')
    return dict(n=n, grid=grid, H2=H2, H4=H4, metadata=metadata)


# 原始位置：code/core/diag_routines/spinless_fermion copy.py:11567-11577
# 函数作用：只为指定格点区间创建本 GPU 的算符批次，并复制对应 H。
def _make_flow_gpu_batch(n, h2, h4, lo, hi, device):
    """Create only this GPU's operator rows, plus its exact H replica."""
    # [lo,hi) 是物理格点半开区间；每卡只分配自己的 count 行，避免复制整批 n 个算符。
    # H 则是每卡所需的完整系数；.to 在原设备上可能复用张量，不保证额外克隆。
    local_h2, local_h4 = h2.to(device), h4.to(device)
    count = int(hi - lo)
    op2 = torch.zeros((count, n, n), dtype=torch.float32, device=device)
    row = torch.arange(count, device=device)
    site = torch.arange(lo, hi, device=device)
    # 初始密度算符 n_site=c†_site c_site 只有一个二次系数 1，初始四次系数全为 0。
    # row 是本地批次行，site 是全局物理格点；这两个编号随分片而不同。
    op2[row, site, site] = 1.0
    op4 = torch.zeros((count, n, n, n, n), dtype=torch.float32, device=device)
    return local_h2, local_h4, op2, op4

