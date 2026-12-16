"""Bounded CPU checkpoint storage for the experimental Torch flow pipeline.

H2 stays dense. H4 is stored dense, as flat-index COO, or randomized low-rank
factors. Encoding never changes the live flow state. All lossy candidates are
reconstructed and checked elementwise before they can replace a dense record.
"""

# 中文学习导航：本模块负责“怎样保存 H 检查点”，pipeline.py 负责“何时保存和使用”。
# H2 的形状是 (n, n)，H4 是 (n, n, n, n)；只有 H4 会尝试压缩，算符 O 不在此保存。
# 阅读顺序：CompressionOptions / Checkpoint → encode_checkpoint / decode_checkpoint
# → CheckpointWriter → _BackgroundCheckpointPipeline（默认 GPU 异步路径）。
# 数据路径：正向 H 快照 → 选择编码 → GPU 到 CPU（D2H）→ 普通 CPU 内存；
# 反向重算时，调用方先将编码载荷搬回 GPU（H2D），再调用 decode_checkpoint 还原 H。
# 压缩减少的是检查点存储和传输量，编码工作区、解码结果及活跃 H 仍可能是稠密张量。
from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import math
import threading
import time

import torch


# 按元素数 × 每元素字节数统计载荷，不含 Python 对象、分配器缓存或编码临时工作区。
def tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


# frozen 防止重新赋值配置字段；试验某个编码时用 replace 生成新配置，不改共享配置。
@dataclass(frozen=True)
class CompressionOptions:
    # dense 原样保存；coo 保留部分非零项；rsvd 保存低秩因子；auto 比较验收合格的载荷。
    mode: str = 'auto'
    # coo_eps 决定哪些项进入候选；atol / rtol 决定候选重建后是否真的可以接受。
    # 阈值筛选和误差验收是两步，不能把 coo_eps 当作最终误差保证。
    coo_eps: float = 1e-8
    atol: float = 1e-8
    rtol: float = 1e-6
    # max_rank 限制低秩近似的秩；oversample 扩大随机子空间；niter 控制幂迭代次数。
    max_rank: int = 64
    oversample: int = 8
    niter: int = 1
    # 单编码模式要求至少节省此比例；auto 内部设为 0，以直接选出字节数最小的候选。
    min_savings: float = 0.05
    seed: int = 42
    # coo_encoding: 'sliced'（切片分层 uint4/uint8，极稀疏时自动退回扁平）、'flat'、'coord4d'
    coo_encoding: str = 'sliced'
    # phase_aware: 开启三阶段稀疏度状态机、极稀疏快路径、rSVD 效率门槛与冷却剪枝
    phase_aware: bool = True
    rsvd_extra_savings: float = 0.10
    early_late_sparse_threshold: float = 0.15
    rsvd_cooldown_steps: int = 8
    rsvd_density_jump: float = 0.08

    # 构造时就拒绝无效参数；bool 虽是 int 的子类，也不应充当秩或随机种子。
    def __post_init__(self):
        if self.mode not in ('dense', 'coo', 'rsvd', 'auto'):
            raise ValueError('checkpoint_compression must be dense, coo, rsvd, or auto')
        if self.coo_encoding not in ('flat', 'sliced', 'coord4d'):
            raise ValueError('coo_encoding must be flat, sliced, or coord4d')
        if not isinstance(self.phase_aware, bool):
            raise ValueError('phase_aware must be a boolean')
        for name in ('coo_eps', 'atol', 'rtol'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'compression {name} must be finite and nonnegative')
        for name, minimum in (('max_rank', 1), ('oversample', 0), ('niter', 0),
                              ('seed', 0), ('rsvd_cooldown_steps', 0)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f'compression {name} must be an integer >= {minimum}')
        for name in ('min_savings', 'rsvd_extra_savings'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f'compression {name} must be in [0, 1)')
        for name in ('early_late_sparse_threshold', 'rsvd_density_jump'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'compression {name} must be in [0, 1]')


@dataclass
class PhaseCompressionState:
    """Tracks evolution sparsity phase and rSVD probing cooldown across checkpoints."""

    phase: str = 'early'
    prev_density: float | None = None
    peak_density: float = 0.0
    r_hint: int = 8
    rsvd_cooldown: int = 0
    last_probe_density: float = 0.0
    steps_seen: int = 0

    def update_phase(self, density: float) -> str:
        self.steps_seen += 1
        if density > self.peak_density:
            self.peak_density = density
        if self.phase == 'early':
            if density >= 0.05:
                self.phase = 'mid'
        elif self.phase == 'mid':
            if (
                self.peak_density > 0.05
                and self.prev_density is not None
                and density < 0.75 * self.peak_density
                and density <= self.prev_density
            ):
                self.phase = 'late'
        elif self.phase == 'late':
            if density > 0.90 * self.peak_density and density > 0.15:
                self.phase = 'mid'
        self.prev_density = density
        return self.phase


# 一个记录由流网格步号、编码种类、张量载荷和验收报告组成，不是磁盘文件。
# frozen 只冻结字段绑定，内部 Tensor 仍可变；要独立快照必须由写入器 clone。
@dataclass(frozen=True)
class Checkpoint:
    step: int
    n: int
    kind: str
    # tensors[0] 始终是 H2；其余依次为 H4，或 (索引, 值)，或 (U, S, Vt, direct, exchange)。
    tensors: tuple
    zero_fermion_mask: bool = False
    # 最大绝对误差、最大归一化逐元素误差、相对 Frobenius 误差用于不同角度的诊断。
    max_abs_error: float = 0.0
    max_scaled_error: float = 0.0
    relative_fro_error: float = 0.0
    compression_device: str = 'cpu'
    fallback: str = ''
    selection_policy: str = ''
    candidates: tuple = ()

    # 压缩率比较以整个记录为单位，因此包括未压缩 H2 及结构保护数据。
    @property
    def nbytes(self):
        return tensor_bytes(self.tensors)

    # 搬运设备或更换缓冲区时只换载荷，保留 step、编码类型和验收结果。
    def with_tensors(self, tensors):
        return replace(self, tensors=tuple(tensors))


# 低秩近似会扰动所有元素，因此另存并恢复 H4[i,i,j,j] 与 H4[i,j,j,i] 两类结构项。
# 若原输入满足 i=k 或 j=l 时为零，也重新施加这组费米子禁戒索引掩码。
def _restore_h4_structure(h4, direct, exchange, zero_mask):
    n = h4.shape[0]
    idx = torch.arange(n, device=h4.device)
    h4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] = direct
    h4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]] = exchange
    if zero_mask:
        h4[idx, :, idx, :] = 0
        h4[:, idx, :, idx] = 0
    return h4


def decode_checkpoint(record):
    """Decode on the payload device. The caller transfers encoded tensors first."""
    # 解码不会自动跨设备。dense 分支直接返回已有 Tensor，不分配独立副本。
    h2, *payload = record.tensors
    if record.kind == 'dense':
        return h2, payload[0]
    if record.kind == 'coo':
        indices, values = payload
        # 一个扁平索引定位 H4 的一个元素；未记录的位置按零还原，索引用 long 做散写。
        h4 = torch.zeros((record.n,) * 4, dtype=h2.dtype, device=h2.device)
        if values.numel() > 0:
            h4.view(-1)[indices.long()] = values
        return h2, h4
    if record.kind == 'coo_sliced':
        slice_ptr, coords, values = payload
        d = record.n * record.n
        h4 = torch.zeros((d, d), dtype=h2.dtype, device=h2.device)
        if values.numel() > 0:
            counts = (slice_ptr[1:] - slice_ptr[:-1]).long()
            row_idx = torch.repeat_interleave(
                torch.arange(d, device=h2.device, dtype=torch.long), counts
            )
            c = coords.long()
            if coords.ndim == 1:
                col_idx = ((c >> 4) & 0xF) * record.n + (c & 0xF)
            else:
                col_idx = c[:, 0] * record.n + c[:, 1]
            h4[row_idx, col_idx] = values
        return h2, h4.reshape((record.n,) * 4)
    if record.kind == 'coo_4d':
        coords, values = payload
        h4 = torch.zeros((record.n,) * 4, dtype=h2.dtype, device=h2.device)
        if values.numel() > 0:
            width = coords.shape[1]
            if width == 2:
                b0 = coords[:, 0].long()
                b1 = coords[:, 1].long()
                c0, c1 = (b0 >> 4) & 0xF, b0 & 0xF
                c2, c3 = (b1 >> 4) & 0xF, b1 & 0xF
            elif width == 3:
                c = coords.to(torch.int64)
                code = (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
                c0 = (code >> 18) & 0x3F
                c1 = (code >> 12) & 0x3F
                c2 = (code >> 6) & 0x3F
                c3 = code & 0x3F
            elif width == 4:
                c = coords.long()
                c0, c1, c2, c3 = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
            else:
                raise ValueError(f'unsupported coo_4d coordinate width: {width}')
            h4[c0, c1, c2, c3] = values
        return h2, h4
    if record.kind == 'rsvd':
        u, singular, vt, direct, exchange = payload
        # d=n²，U:(d,r)、S:(r,)、Vt:(r,d)；广播 U*S 相当于 U @ diag(S)。
        h4 = ((u * singular) @ vt).reshape((record.n,) * 4)
        return h2, _restore_h4_structure(h4, direct, exchange, record.zero_fermion_mask)
    raise ValueError(f'unknown checkpoint format: {record.kind}')


# 验收采用逐元素条件 |原值-重建值| <= atol + rtol*|原值|，即 scaled 的最大值 <= 1。
# 相对 Frobenius 误差只作报告；整体误差小并不保证每个小元素都满足容差。
def _error_metrics(original, restored, options):
    difference = (original - restored).abs()
    scale = options.atol + options.rtol * original.abs()
    # 容差恰为零时要求精确相等：相等记 0，不等记无穷大，避免 0/0 破坏判定。
    scaled = torch.where(scale > 0, difference / scale, torch.where(
        difference == 0, torch.zeros_like(difference), torch.full_like(difference, float('inf'))))
    abs_error = float(difference.max())
    scaled_error = float(scaled.max())
    norm = float(torch.linalg.vector_norm(original))
    relative = float(torch.linalg.vector_norm(difference)) / max(norm, 1e-30)
    return abs_error, scaled_error, relative


def _randomized_svd(matrix, rank, options, step):
    """Local RNG, randomized range finder, power iterations, then a small SVD."""
    # 将 H4 的前两维、后两维分别合并为 d=n²；寻找 A≈U diag(S) Vt 的秩 r 近似。
    width = min(matrix.shape[0], rank + options.oversample)
    generator = torch.Generator(device=matrix.device)
    # 局部随机数生成器不推进全局随机状态；同一配置与 step 使用同一随机投影种子。
    generator.manual_seed((options.seed + int(step)) % (2**63 - 1))
    omega = torch.randn(matrix.shape[1], width, device=matrix.device,
                        dtype=matrix.dtype, generator=generator)
    q, _ = torch.linalg.qr(matrix @ omega, mode='reduced')
    # 幂迭代反复应用 Aᵀ 和 A，突出主奇异方向；每一步 QR 防止数值方向塌缩。
    for _ in range(options.niter):
        z, _ = torch.linalg.qr(matrix.T @ q, mode='reduced')
        q, _ = torch.linalg.qr(matrix @ z, mode='reduced')
    # 在较窄的 QᵀA 上做 SVD，再把左奇异向量映射回原空间。
    ub, singular, vt = torch.linalg.svd(q.T @ matrix, full_matrices=False)
    # clone prevents retaining the complete QR/SVD backing storage in a checkpoint.
    return ((q @ ub[:, :rank]).contiguous(), singular[:rank].clone(),
            vt[:rank].clone().contiguous())


def _select_smallest(dense, candidates, *, extra_reports=()):
    """Select by total payload bytes after each codec's own error validation."""
    # 编码失败会返回 dense 并带 fallback；不能把这种回退当作该编码的成功候选。
    valid = [dense]
    reports = [dict(method='dense', evaluated=True, accepted=True, bytes=dense.nbytes,
                    max_scaled_error=0.0, reason='')]
    for method, packet, seconds in candidates:
        accepted = packet.kind == method or (method == 'coo' and packet.kind in ('coo', 'coo_sliced', 'coo_4d'))
        reports.append(dict(method=method, kind=packet.kind if accepted else None,
                            evaluated=True, accepted=accepted,
                            bytes=packet.nbytes if accepted else None,
                            max_scaled_error=packet.max_scaled_error if accepted else None,
                            elapsed_s=float(seconds), reason=packet.fallback))
        if accepted:
            valid.append(packet)
    reports.extend(extra_reports)
    # Dense wins exact ties; ordering otherwise makes the decision deterministic.
    winner = min(valid, key=lambda packet: packet.nbytes)
    return replace(winner, selection_policy='minimum_valid_payload_bytes',
                   candidates=tuple(reports))


def _coo_geometry(n, numel, coo_encoding):
    """Return (resolved_kind, index_bytes_per_nnz, header_bytes)."""
    if coo_encoding == 'sliced' and n <= 256:
        idx_bytes = 1 if n <= 16 else 2
        header_bytes = 4 * (n * n + 1)
        return 'coo_sliced', idx_bytes, header_bytes
    if coo_encoding == 'coord4d' and n <= 256:
        idx_bytes = 2 if n <= 16 else (3 if n <= 64 else 4)
        return 'coo_4d', idx_bytes, 0
    idx_bytes = 4 if numel <= 2**31 else 8
    return 'coo', idx_bytes, 0


def _build_coo_keep_mask(h4, options):
    n = h4.shape[0]
    idx = torch.arange(n, device=h4.device)
    keep = h4.abs() >= options.coo_eps
    keep &= h4 != 0
    keep[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] |= (
        h4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] != 0)
    keep[idx[:, None], idx[None, :], idx[None, :], idx[:, None]] |= (
        h4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]] != 0)
    return keep


def _encode_coo_candidate(h2, h4, dense, keep, count, options, limit, accept):
    n = h2.shape[0]
    kind, index_bytes, header_bytes = _coo_geometry(n, h4.numel(), options.coo_encoding)
    if kind == 'coo_sliced':
        flat_idx_bytes = 4 if h4.numel() <= 2**31 else 8
        if count * (4 + flat_idx_bytes) <= header_bytes + count * (4 + index_bytes):
            kind, index_bytes, header_bytes = 'coo', flat_idx_bytes, 0
    if tensor_bytes((h2,)) + header_bytes + count * (4 + index_bytes) > limit:
        return None
    if kind == 'coo_sliced':
        keep_2d = keep.reshape(n * n, n * n)
        slice_counts = keep_2d.sum(dim=1, dtype=torch.int32)
        slice_ptr = torch.zeros(n * n + 1, dtype=torch.int32, device=h4.device)
        if n * n > 0:
            torch.cumsum(slice_counts, dim=0, out=slice_ptr[1:])
        nz = torch.nonzero(keep, as_tuple=False)
        values = h4[keep]
        if n <= 16:
            coords = (((nz[:, 2].to(torch.uint8)) << 4) | nz[:, 3].to(torch.uint8)).contiguous()
        else:
            coords = nz[:, 2:4].to(torch.uint8).contiguous()
        candidate = replace(dense, kind='coo_sliced', tensors=(h2.detach(), slice_ptr, coords, values))
        return accept(candidate)
    if kind == 'coo_4d':
        nz = torch.nonzero(keep, as_tuple=False)
        values = h4[keep]
        if n <= 16:
            c = nz.to(torch.uint8)
            coords = torch.stack(
                ((c[:, 0] << 4) | c[:, 1], (c[:, 2] << 4) | c[:, 3]), dim=1
            ).contiguous()
        elif n <= 64:
            c = nz.to(torch.int32)
            code = (c[:, 0] << 18) | (c[:, 1] << 12) | (c[:, 2] << 6) | c[:, 3]
            coords = torch.stack((
                ((code >> 16) & 0xFF).to(torch.uint8),
                ((code >> 8) & 0xFF).to(torch.uint8),
                (code & 0xFF).to(torch.uint8),
            ), dim=1).contiguous()
        else:
            coords = nz.to(torch.uint8).contiguous()
        candidate = replace(dense, kind='coo_4d', tensors=(h2.detach(), coords, values))
        return accept(candidate)
    index_dtype = torch.int32 if h4.numel() <= 2**31 else torch.int64
    indices = torch.where(keep.reshape(-1))[0]
    candidate = replace(dense, kind='coo', tensors=(
        h2.detach(), indices.to(index_dtype), h4.reshape(-1)[indices]))
    return accept(candidate)


def _encode_rsvd_candidate(h2, h4, step, dense, options, limit, accept, *, initial_rank=8):
    n = h2.shape[0]
    d = n * n
    idx = torch.arange(n, device=h4.device)
    direct = h4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]].clone()
    exchange = h4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]].clone()
    zero_mask = not bool(torch.any(h4[idx, :, idx, :])) and not bool(torch.any(h4[:, idx, :, idx]))
    rank_limit = min(options.max_rank, d, int((limit - 12 * d) // (4 * (2 * d + 1))))
    if rank_limit < 1:
        return replace(dense, fallback='rsvd_size')
    rank = max(1, min(int(initial_rank), rank_limit))
    tried = set()
    best_accepted = None
    while True:
        tried.add(rank)
        try:
            u, singular, vt = _randomized_svd(h4.reshape(d, d), rank, options, step)
        except torch.linalg.LinAlgError:
            return best_accepted if best_accepted is not None else replace(dense, fallback='rsvd_factorization_failed')
        candidate = replace(dense, kind='rsvd', tensors=(
            h2.detach(), u, singular, vt, direct, exchange), zero_fermion_mask=zero_mask)
        accepted = accept(candidate)
        if accepted is not None:
            best_accepted = accepted
            # If warm-started high, probe half rank once to avoid carrying stale oversized rank.
            half_rank = rank // 2
            if len(tried) == 1 and half_rank >= 1 and half_rank not in tried:
                rank = half_rank
                continue
            return best_accepted
        if best_accepted is not None:
            return best_accepted
        if rank == rank_limit:
            return replace(dense, fallback='rsvd_error_or_rank_limit')
        rank = min(2 * rank, rank_limit)


def encode_checkpoint(h2, h4, step, options, *, state=None):
    """Choose a compact, error-checked representation on the input device.

    COO and low-rank encodings preserve density/exchange entries exactly.
    Low-rank decoding also preserves the forbidden-index zero mask when the
    input has it. Neither structural preservation nor a local error bound is a
    replacement for a complete operator roundtrip check.
    """
    # 下面的内存公式假定 float32（4 字节）；先检查形状、设备与有限性再编码。
    n = h2.shape[0]
    if h2.shape != (n, n) or h4.shape != (n,) * 4:
        raise ValueError('checkpoint H shapes do not match')
    if h2.device != h4.device or h2.dtype != torch.float32 or h4.dtype != torch.float32:
        raise ValueError('checkpoint tensors must share a device and use float32')
    if not bool(torch.isfinite(h2).all()) or not bool(torch.isfinite(h4).all()):
        raise ValueError('cannot compress a nonfinite checkpoint')
    # detach 只断开 autograd 关系，并不复制存储；调用方负责在后台工作期间固定输入。
    dense = Checkpoint(int(step), n, 'dense', (h2.detach(), h4.detach()),
                       compression_device=str(h2.device))
    if options.mode == 'dense':
        return dense

    def _make_accept(limit):
        def accept(candidate):
            if candidate.nbytes > limit:
                return None
            restored = decode_checkpoint(candidate)[1]
            absolute, scaled, relative = _error_metrics(h4, restored, options)
            if not math.isfinite(scaled) or scaled > 1.0:
                return None
            return replace(candidate, max_abs_error=absolute, max_scaled_error=scaled,
                           relative_fro_error=relative)
        return accept

    if options.mode == 'auto':
        with torch.no_grad():
            keep = _build_coo_keep_mask(h4, options)
            nnz = int(keep.sum())
            density = nnz / float(h4.numel())
            phase = state.update_phase(density) if state is not None else None
            if options.phase_aware and phase is None:
                phase = 'early' if density < 0.05 else 'mid'

            started = time.perf_counter()
            coo_accept = _make_accept(dense.nbytes)
            coo = _encode_coo_candidate(h2, h4, dense, keep, nnz, options, dense.nbytes, coo_accept)
            del keep
            if coo is None:
                coo = replace(dense, fallback='coo_size_or_error')
            candidates = [('coo', coo, time.perf_counter() - started)]
            best = _select_smallest(dense, candidates)

            d = n * n
            _, idx_bytes, _ = _coo_geometry(n, h4.numel(), options.coo_encoding)
            rsvd_min_bytes = tensor_bytes((h2,)) + (4 * d + 1) * h4.element_size()

            if options.phase_aware:
                # Require rSVD to beat current candidate by rsvd_extra_savings (when COO/Dense already exists).
                target_bytes = (
                    best.nbytes * (1.0 - options.rsvd_extra_savings)
                    if best.kind != 'dense' else dense.nbytes * (1.0 - options.min_savings)
                )
                r_cap = min(options.max_rank, d, int((target_bytes - 12 * d) // (4 * (2 * d + 1))))
                p_low = options.early_late_sparse_threshold / (1.0 + idx_bytes / 4.0)
                skip_reason = None
                if r_cap < 1:
                    skip_reason = 'cannot_beat_current_size'
                elif best.kind != 'dense' and phase in ('early', 'late') and density < p_low:
                    skip_reason = 'phase_sparse_fast_path'
                elif (
                    best.kind != 'dense'
                    and state is not None
                    and state.rsvd_cooldown > 0
                    and (density - state.last_probe_density) < options.rsvd_density_jump
                ):
                    state.rsvd_cooldown -= 1
                    skip_reason = 'rsvd_cooldown'

                if skip_reason is not None:
                    skipped = dict(
                        method='rsvd', evaluated=False, accepted=False, bytes=None,
                        lower_bound_bytes=rsvd_min_bytes, max_scaled_error=None,
                        elapsed_s=0.0, reason=skip_reason, density=density, phase=phase,
                    )
                    return replace(best, candidates=best.candidates + (skipped,))

                started = time.perf_counter()
                rsvd_accept = _make_accept(target_bytes)
                warm_rank = state.r_hint if state is not None else 8
                lowrank = _encode_rsvd_candidate(
                    h2, h4, step, dense, options, target_bytes, rsvd_accept,
                    initial_rank=min(warm_rank, r_cap),
                )
                if lowrank.kind == 'rsvd':
                    if state is not None:
                        state.r_hint = int(lowrank.tensors[2].numel())
                        state.rsvd_cooldown = 0
                elif state is not None:
                    state.rsvd_cooldown = options.rsvd_cooldown_steps
                    state.last_probe_density = density
                candidates.append(('rsvd', lowrank, time.perf_counter() - started))
                winner = _select_smallest(dense, candidates)
                enriched = tuple(
                    dict(item, density=density, phase=phase) for item in winner.candidates
                )
                return replace(winner, candidates=enriched)

            if rsvd_min_bytes >= best.nbytes:
                skipped = dict(method='rsvd', evaluated=False, accepted=False, bytes=None,
                               lower_bound_bytes=rsvd_min_bytes, max_scaled_error=None,
                               elapsed_s=0.0, reason='cannot_beat_current_size')
                return replace(best, candidates=best.candidates + (skipped,))
            started = time.perf_counter()
            lowrank = encode_checkpoint(h2, h4, step, replace(options, mode='rsvd', min_savings=0.0))
            candidates.append(('rsvd', lowrank, time.perf_counter() - started))
            return _select_smallest(dense, candidates)

    limit = dense.nbytes * (1 - options.min_savings)
    accept = _make_accept(limit)
    with torch.no_grad():
        if options.mode == 'coo':
            keep = _build_coo_keep_mask(h4, options)
            count = int(keep.sum())
            accepted = _encode_coo_candidate(h2, h4, dense, keep, count, options, limit, accept)
            del keep
            if accepted is not None:
                return accepted
            return replace(dense, fallback='coo_size_or_error')
        return _encode_rsvd_candidate(h2, h4, step, dense, options, limit, accept)


# 默认异步路径有两个工作线程：编码并提交 D2H；等待 D2H 后复制到普通 CPU 内存。
# Condition 管线程间队列，CUDA event 管设备工作依赖；二者处理的是不同层面的同步。
class _BackgroundCheckpointPipeline:
    """Two bounded stages: snapshot/encode and D2H/pageable completion.

    Counts include the active task, not only waiting tasks. The caller owns
    snapshot submission; one worker owns encoding and D2H submission, and a
    second worker owns DMA completion and pageable copies. Only CUDA events
    connect these stages to forward compute. Close retains all in-flight
    buffers until the workers stop and their streams have completed.
    """
    # 快照槽和传输槽分别限额；计数包含正在处理的任务，不能只看 deque 的长度。
    def __init__(self, writer):
        self.writer = writer
        self.condition = threading.Condition()
        self.snapshots = deque()
        self.transfers = deque()
        self.snapshot_count = self.transfer_count = 0
        self.snapshot_bytes = self.pinned_bytes = self.payload_bytes = 0
        self.input_closed = self.codec_done = self.stopped = False
        self.error = None
        # 显式持有在途缓冲区，异常清理时也要等设备工作结束后才能释放。
        self.active_snapshot = self.active_submission = self.active_completion = None
        self.started = time.perf_counter()
        self.metrics = dict(
            policy='background_encode_d2h_pageable', queue_capacity=writer.queue_size,
            submitted=0, completed=0, snapshot_slots_peak=0, transfer_slots_peak=0,
            foreground_slot_wait_count=0, foreground_slot_wait_s=0.0,
            foreground_slot_wait_max_s=0.0, foreground_submit_s=0.0,
            transfer_slot_wait_count=0, transfer_slot_wait_s=0.0,
            encoded_gpu_peak_bytes=0, checkpoints=[])
        self.codec_stream = torch.cuda.Stream(device=writer.source)
        self.copy_stream = torch.cuda.Stream(device=writer.source)
        self.codec_thread = threading.Thread(
            target=self._encode_loop, name='checkpoint-codec-submit', daemon=True)
        self.completion_thread = threading.Thread(
            target=self._completion_loop, name='checkpoint-d2h-complete', daemon=True)
        self.completion_thread.start()
        self.codec_thread.start()

    # 在提交前及每次被唤醒后检查，让后台异常传回前台，避免等待者永久阻塞。
    def _check(self):
        if self.error is not None:
            raise self.error
        if self.stopped:
            raise RuntimeError('checkpoint pipeline is closed')

    # 记录第一个失败并唤醒所有线程；后续清理由 close 统一等待 CUDA 工作完成。
    def _fail(self, exc):
        with self.condition:
            if self.error is None:
                # Active buffers have explicit owners; do not retain worker
                # frames and their CUDA tensors through an exception traceback.
                self.error = exc.with_traceback(None)
            self.stopped = True
            self.condition.notify_all()

    # 前台只负责取得槽位、复制独立 H 快照并入队；槽满时才施加背压等待。
    def add(self, step, h2, h4):
        submitted = time.perf_counter()
        size = tensor_bytes((h2, h4))
        with self.condition:
            self._check()
            if self.input_closed:
                raise RuntimeError('cannot add checkpoints after finish')
            wait_started = None
            while self.snapshot_count >= self.writer.queue_size:
                if wait_started is None:
                    wait_started = time.perf_counter()
                # wait 暂时释放锁；醒来仍须用 while 重新检查容量和失败状态。
                self.condition.wait()
                self._check()
            if wait_started is not None:
                waited = time.perf_counter() - wait_started
                self.metrics['foreground_slot_wait_count'] += 1
                self.metrics['foreground_slot_wait_s'] += waited
                self.metrics['foreground_slot_wait_max_s'] = max(
                    self.metrics['foreground_slot_wait_max_s'], waited)
            self.snapshot_count += 1
            self.snapshot_bytes += size
            self.metrics['snapshot_slots_peak'] = max(
                self.metrics['snapshot_slots_peak'], self.snapshot_count)
            self.writer.snapshot_gpu_peak_bytes = max(
                self.writer.snapshot_gpu_peak_bytes, self.snapshot_bytes)
        try:
            with torch.cuda.device(self.writer.source), torch.no_grad():
                # clone 与后续正向计算按当前流顺序执行；ready 表示快照可被编码流读取。
                snapshot = (h2.detach().clone(), h4.detach().clone())
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(self.writer.source))
            with self.condition:
                self._check()
                self.snapshots.append((int(step), snapshot, ready, time.perf_counter(), size))
                self.metrics['submitted'] += 1
                self.metrics['foreground_submit_s'] += time.perf_counter() - submitted
                self.condition.notify_all()
        except BaseException:
            with self.condition:
                self.snapshot_count -= 1
                self.snapshot_bytes -= size
                self.condition.notify_all()
            raise

    # 先预留传输槽再分配 pinned 缓冲，限制慢速 CPU 收尾导致的页锁定内存积压。
    def _reserve_transfer(self, size):
        with self.condition:
            self._check()
            wait_started = None
            while self.transfer_count >= self.writer.queue_size:
                if wait_started is None:
                    wait_started = time.perf_counter()
                self.condition.wait()
                self._check()
            waited = 0.0 if wait_started is None else time.perf_counter() - wait_started
            if wait_started is not None:
                self.metrics['transfer_slot_wait_count'] += 1
                self.metrics['transfer_slot_wait_s'] += waited
            self.transfer_count += 1
            self.pinned_bytes += size
            self.payload_bytes += size
            self.metrics['transfer_slots_peak'] = max(
                self.metrics['transfer_slots_peak'], self.transfer_count)
            self.writer.pinned_peak_bytes = max(self.writer.pinned_peak_bytes, self.pinned_bytes)
            self.metrics['encoded_gpu_peak_bytes'] = max(
                self.metrics['encoded_gpu_peak_bytes'], self.payload_bytes)
            return waited

    # 编码线程执行此方法：等待快照 → 压缩并验收 → 分配 pinned 内存 → 提交 D2H。
    def _encode_and_submit(self, task):
        step, snapshot, ready, accepted, size = task
        queue_wait = time.perf_counter() - accepted
        stream = self.codec_stream
        # wait_event 排定读取顺序；record_stream 告诉分配器此流仍在使用这些 Tensor。
        # 后者管理存储生命周期，并不能替代前者建立数据依赖。
        stream.wait_event(ready)
        for value in snapshot:
            value.record_stream(stream)
        packet, seconds = self.writer._encode(*snapshot, step, self.writer.options)
        self.writer.encode_s += seconds
        encoded = torch.cuda.Event()
        encoded.record(stream)
        transfer_wait = self._reserve_transfer(packet.nbytes)
        allocate_started = time.perf_counter()
        host = packet.with_tensors(torch.empty(
            value.shape, dtype=value.dtype, device='cpu', pin_memory=True)
            for value in packet.tensors)
        # Retain both sides even if a later copy fails after earlier copies
        # have been queued. close() synchronizes before dropping this owner.
        self.active_submission = (packet, host)
        allocate_s = time.perf_counter() - allocate_started
        submit_started = time.perf_counter()
        # copy_stream 只等本次编码事件，使 D2H 可与后续编码/正向求解重叠。
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(encoded)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(self.copy_stream)
            for src, dst in zip(packet.tensors, host.tensors):
                dst.copy_(src, non_blocking=True)
                src.record_stream(self.copy_stream)
            end.record(self.copy_stream)
        row = dict(step=step, snapshot_bytes=size, payload_bytes=packet.nbytes,
                   accepted_s=accepted - self.started, encode_queue_s=queue_wait,
                   encode_s=seconds, transfer_slot_wait_s=transfer_wait,
                   pinned_allocate_s=allocate_s,
                   d2h_submit_host_s=time.perf_counter() - submit_started)
        self.writer.events.append((begin, end))
        self.writer.d2h_bytes += packet.nbytes
        with self.condition:
            self.transfers.append((packet, host, begin, end, row))
            self.active_submission = None
            self.condition.notify_all()

    # 从快照队列取任务，提交成功后归还快照槽；关闭输入后继续处理已排队的任务。
    def _encode_loop(self):
        try:
            with torch.cuda.device(self.writer.source), torch.cuda.stream(self.codec_stream), torch.no_grad():
                while True:
                    with self.condition:
                        while not self.snapshots and not self.input_closed and not self.stopped:
                            self.condition.wait()
                        if self.stopped or not self.snapshots:
                            return
                        self.active_snapshot = self.snapshots.popleft()
                    size = self.active_snapshot[4]
                    self._encode_and_submit(self.active_snapshot)
                    with self.condition:
                        self.active_snapshot = None
                        self.snapshot_count -= 1
                        self.snapshot_bytes -= size
                        self.condition.notify_all()
        except BaseException as exc:
            self._fail(exc)
        finally:
            # 不论正常退出还是异常，都通知完成线程“不会再有新传输任务”。
            with self.condition:
                self.codec_done = True
                self.condition.notify_all()

    def _store_pageable(self, packet):
        """CPU-only final storage; called exclusively by the completion worker."""
        # 长期记录放普通可分页内存，稀缺的 pinned 内存只服务于容量受限的在途队列。
        values = tuple(torch.empty(t.shape, dtype=t.dtype, device='cpu') for t in packet.tensors)
        for dst, src in zip(values, packet.tensors):
            dst.copy_(src)
        return packet.with_tensors(values)

    # 等单个 D2H 完成事件后才能读 host；设备传输耗时与 CPU 复制耗时分别统计。
    def _complete(self, task):
        packet, host, begin, end, row = task
        observed = time.perf_counter()
        end.synchronize()
        row['completion_wait_s'] = time.perf_counter() - observed
        row['d2h_gpu_s'] = begin.elapsed_time(end) / 1000.0
        copy_started = time.perf_counter()
        pageable = self._store_pageable(host)
        row['pageable_copy_s'] = time.perf_counter() - copy_started
        row['completed_s'] = time.perf_counter() - self.started
        row['residence_s'] = row['completed_s'] - row['accepted_s']
        with self.condition:
            self.writer.records.append(pageable)
            self.metrics['checkpoints'].append(row)
            self.metrics['completed'] += 1

    # 独立收尾线程持续排空传输队列，因此无需等前台再次调用 add 才能释放槽位。
    def _completion_loop(self):
        try:
            with torch.cuda.device(self.writer.source), torch.no_grad():
                while True:
                    with self.condition:
                        while not self.transfers and not self.codec_done and not self.stopped:
                            self.condition.wait()
                        if self.stopped or not self.transfers:
                            return
                        self.active_completion = self.transfers.popleft()
                    size = self.active_completion[0].nbytes
                    self._complete(self.active_completion)
                    with self.condition:
                        self.active_completion = None
                        self.transfer_count -= 1
                        self.pinned_bytes -= size
                        self.payload_bytes -= size
                        self.condition.notify_all()
        except BaseException as exc:
            self._fail(exc)

    # 正常收尾：停止接收新快照，排空两级工作并核对数量；保留已存的 records。
    def finish(self):
        with self.condition:
            self.input_closed = True
            self.condition.notify_all()
        self.codec_thread.join()
        self.completion_thread.join()
        with self.condition:
            self._check()
            if self.metrics['submitted'] != self.metrics['completed']:
                raise RuntimeError('checkpoint pipeline finished with missing records')

    # 资源清理：允许放弃未处理队列，但线程与 CUDA 流结束前必须保留所有在途缓冲。
    # finish 保证结果收齐，close 保证资源安全退出，这两个方法的职责不同。
    def close(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()
        self.codec_thread.join()
        self.completion_thread.join()
        try:
            self.codec_stream.synchronize()
        finally:
            self.copy_stream.synchronize()
        with self.condition:
            self.snapshots.clear()
            self.transfers.clear()
            self.active_snapshot = self.active_submission = self.active_completion = None
            self.snapshot_count = self.transfer_count = 0
            self.snapshot_bytes = self.pinned_bytes = self.payload_bytes = 0

    # 在锁内复制统计快照，避免调用方读到后台线程同时改写的 checkpoints 列表。
    def telemetry(self):
        with self.condition:
            result = {**self.metrics, 'checkpoints': [dict(row) for row in self.metrics['checkpoints']]}
            result.update(snapshot_slots_in_use=self.snapshot_count, transfer_slots_in_use=self.transfer_count)
        result['pageable_copy_s'] = sum(row['pageable_copy_s'] for row in result['checkpoints'])
        return result


# pipeline.py 使用的入口：add 提交各个检查点（含 step=0 初态），finish 取齐记录。
# placement 决定在哪里编码，options.mode 决定如何编码；两者不要混为一谈。
class CheckpointWriter:
    """Bounded D2H staging and one bounded CPU compression worker.

    Default auto mode snapshots H on the sampling GPU, sizes COO first and
    evaluates rSVD only when its storage lower bound can beat the current
    candidate. Only the smallest valid representation is transferred to CPU.
    Default asynchronous GPU encoding continuously submits D2H and a separate
    completion worker drains pinned buffers into pageable RAM, without waiting
    for another add() call. Both stages count active tasks against their fixed
    capacity. The bounded background work can overlap subsequent forward solves. Explicit
    CPU/recompute placement and single-codec modes remain comparison options.
    """
    # source 是正向采样卡，recompute 是反向重算卡；只有 CUDA 来源才启用异步 D2H。
    def __init__(self, options, source_device, recompute_device, *, placement='auto',
                 asynchronous=True, queue_size=2):
        if not isinstance(queue_size, int) or isinstance(queue_size, bool) or queue_size < 1:
            raise ValueError('compression_queue_size must be a positive integer')
        self.options = options
        self.source = torch.device(source_device)
        self.recompute = torch.device(recompute_device)
        self.placement = str(placement)
        allowed = ('auto', 'cpu', 'gpu', 'recompute')
        if self.placement not in allowed:
            raise ValueError('compression_device must be auto, cpu, gpu, or recompute')
        self.asynchronous = bool(asynchronous) and self.source.type == 'cuda'
        self.queue_size = queue_size
        # pending：传输待收尾；futures：CPU 压缩待收尾；records：已保存的编码记录。
        # queue_size 限制在途工作，不限制 records 随检查点数量增长的总存储量。
        self.pending = deque()
        self.futures = deque()
        self.records = []
        self.executor = None
        self.streams = {}
        self.events = []
        self.lowrank_device = None
        self.d2h_bytes = 0
        self.compression_d2d_bytes = 0
        self.pinned_peak_bytes = 0
        self.cpu_pending_peak_bytes = 0
        self.encode_s = 0.0
        self.calibrations = []
        self.closed = False
        self.candidate_executor = None
        self.candidate_streams = {}
        self.gpu_pending = deque()
        self.snapshot_gpu_peak_bytes = 0
        self.background_pipeline = None
        self.compression_state = PhaseCompressionState() if options.phase_aware else None
        self._state_lock = threading.Lock()

    # with 上下文负责异常安全清理；完整结果仍须在退出前显式调用 finish。
    def __enter__(self):
        return self

    # 没有返回 True，因此异常会在资源清理后继续向调用方传播。
    def __exit__(self, exc_type, exc, tb):
        self.close()

    # 统一记录编码调用的墙钟耗时；队列等待和 D2H 耗时由其他位置单独统计。
    def _encode(self, h2, h4, step, options=None):
        started = time.perf_counter()
        opts = options or self.options
        if opts.phase_aware and opts.mode == 'auto':
            with self._state_lock:
                state = self.compression_state
                if state is None:
                    state = self.compression_state = PhaseCompressionState()
                packet = encode_checkpoint(h2, h4, step, opts, state=state)
        else:
            packet = encode_checkpoint(h2, h4, step, opts)
        # Scalar error/size checks have completed the relevant encoding kernels.
        return packet, time.perf_counter() - started

    def thin_keep_even(self, *, keep_last=True):
        """Retain even-positioned completed checkpoints (plus tail) to halve CPU footprint."""
        from .trajectory_sampling import thin_checkpoint_indices
        self.records.sort(key=lambda packet: packet.step)
        kept_indices = thin_checkpoint_indices(len(self.records), keep_last=keep_last)
        self.records = [self.records[idx] for idx in kept_indices]
        return len(self.records)

    # auto + 采样 GPU 的入口：异步配置走两级后台流水线，同步配置用 future 等待候选。
    def _submit_gpu_candidates(self, step, h2, h4):
        if self.asynchronous:
            if self.background_pipeline is None:
                self.background_pipeline = _BackgroundCheckpointPipeline(self)
            self.background_pipeline.add(step, h2, h4)
            return
        while len(self.gpu_pending) >= self.queue_size:
            self._finish_gpu_candidates()
        if self.candidate_executor is None:
            self.candidate_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix='checkpoint-codec')
            self.candidate_streams = {'auto': torch.cuda.Stream(device=self.source)}
        with torch.cuda.device(self.source), torch.no_grad():
            # Own one immutable snapshot while forward flow continues.
            snapshot = (h2.detach().clone(), h4.detach().clone())
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.source))

        # CUDA 当前流是线程局部状态，线程池工作者要显式选择设备和编码流。
        def encode():
            stream = self.candidate_streams['auto']
            with torch.cuda.device(self.source), torch.cuda.stream(stream), torch.no_grad():
                stream.wait_event(ready)
                for value in snapshot:
                    value.record_stream(stream)
                packet, seconds = self._encode(*snapshot, step, self.options)
                # Publishing the winner also publishes completion of its data.
                stream.synchronize()
                return packet, seconds

        future = self.candidate_executor.submit(encode)
        self.gpu_pending.append((step, snapshot, future))
        self.snapshot_gpu_peak_bytes = max(self.snapshot_gpu_peak_bytes, sum(
            tensor_bytes(values) for _, values, _ in self.gpu_pending))

    # 取回最早提交的候选；future.result 也会将工作线程异常传回调用线程。
    def _finish_gpu_candidates(self):
        _, _, future = self.gpu_pending.popleft()
        packet, seconds = future.result()
        self.encode_s += seconds
        self._queue_transfer(packet, None)

    # 另一个直接保存 step=0 的入口，当前 pipeline 的主路径统一使用 add。
    # 本方法不走异步队列，clone 保留输入设备；若要保存到 CPU，调用方需传 CPU 初态。
    # 独占存储可避免后来修改输入时连带修改检查点。
    def add_initial(self, h2, h4):
        packet, seconds = self._encode(h2, h4, 0)
        self.encode_s += seconds
        # Own compact CPU storage; never retain a view into caller input arrays.
        self.records.append(packet.with_tensors(t.detach().clone() for t in packet.tensors))

    # 比较 CPU / 采样卡 / 重算卡的端到端成本（含搬运），缓存低秩编码位置。
    # 默认 GPU auto 路径在 add 的前面已分流；这里服务于其余 placement='auto' 路径。
    def _calibrate_lowrank(self, h2, h4, step):
        opts = replace(self.options, mode='rsvd')
        devices = list(dict.fromkeys((torch.device('cpu'), self.source, self.recompute)))
        trials = []
        for device in devices:
            if h2.is_cuda:
                torch.cuda.synchronize(h2.device)
            started = time.perf_counter()
            a, b = h2.to(device), h4.to(device)
            packet = encode_checkpoint(a, b, step, opts)
            # Include actual D2H materialization in each trial, not just SVD time.
            cpu = packet.with_tensors(t.detach().to('cpu', copy=True) for t in packet.tensors)
            elapsed = time.perf_counter() - started
            trials.append(dict(
                device=str(device), elapsed_s=elapsed, format=packet.kind, payload_bytes=cpu.nbytes,
                d2h_bytes=((tensor_bytes((h2, h4)) if device.type == 'cpu' and h2.is_cuda else 0)
                           + (packet.nbytes if device.type == 'cuda' else 0)),
                d2d_bytes=tensor_bytes((h2, h4)) if device.type == 'cuda' and device != h2.device else 0,
            ))
            del a, b, packet, cpu
        self.calibrations.append(dict(step=int(step), trials=trials))
        # 优先比较真正产生低秩结果的设备；全都回退 dense 时才比较全部试验。
        eligible = [trial for trial in trials if trial['format'] == 'rsvd'] or trials
        self.lowrank_device = torch.device(min(eligible, key=lambda trial: trial['elapsed_s'])['device'])

    # 按提交顺序回收一个 CPU 压缩任务，释放其输入占用并保存输出。
    def _finish_future(self):
        future, _ = self.futures.popleft()
        packet, seconds = future.result()
        self.records.append(packet)
        self.encode_s += seconds

    # 单个 CPU 工作者避免并发压缩工作区倍增；容量计入正在运行的 future。
    def _submit_cpu(self, packet, options):
        while len(self.futures) >= self.queue_size:
            self._finish_future()
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint-compress')
        future = self.executor.submit(self._encode, *packet.tensors, packet.step, options)
        self.futures.append((future, packet.nbytes))
        self.cpu_pending_peak_bytes = max(self.cpu_pending_peak_bytes,
                                         sum(size for _, size in self.futures))

    # 显式模式的传输收尾：等 D2H → 复制到普通内存 → 可选 CPU 压缩或直接保存。
    def _finish_transfer(self):
        packet, event, cpu_options = self.pending.popleft()
        if event is not None:
            event.synchronize()
        # The entire checkpoint set stays pageable; only the bounded queue is pinned.
        pageable = tuple(torch.empty(t.shape, dtype=t.dtype, device='cpu') for t in packet.tensors)
        for dst, src in zip(pageable, packet.tensors):
            dst.copy_(src)
        packet = packet.with_tensors(pageable)
        if cpu_options is not None:
            self._submit_cpu(packet, cpu_options)
        else:
            self.records.append(packet)

    # 先处理默认 GPU auto 路径，再处理 dense / 单编码 / 显式 CPU 或重算卡配置。
    def add(self, step, h2, h4):
        if self.closed:
            raise RuntimeError('checkpoint writer is closed')
        if (self.options.mode == 'auto' and self.placement in ('auto', 'gpu')
                and h2.is_cuda):
            if h2.device != self.source or h4.device != self.source:
                raise ValueError('automatic GPU compression expects sampling-owner H')
            self._submit_gpu_candidates(step, h2, h4)
            if not self.asynchronous:
                self._finish_gpu_candidates()
            return
        while len(self.pending) >= self.queue_size:
            self._finish_transfer()
        options = self.options
        placement = self.placement
        packet = None
        if options.mode == 'dense':
            target = h2.device
        elif placement == 'auto':
            if options.mode in ('auto', 'coo'):
                packet, seconds = self._encode(h2, h4, step, replace(options, mode='coo'))
                self.encode_s += seconds
                if packet.kind == 'coo' or options.mode == 'coo':
                    target = h2.device
                else:
                    packet = None
            if packet is None:
                if self.lowrank_device is None:
                    self._calibrate_lowrank(h2, h4, step)
                target = self.lowrank_device
                options = replace(options, mode='rsvd')
        else:
            target = {'cpu': torch.device('cpu'), 'gpu': self.source,
                      'recompute': self.recompute}[placement]

        # CPU 编码先搬稠密 H；GPU 编码先得到压缩载荷再搬 CPU，因此传输字节数可能不同。
        # A packet already encoded above is complete, including on CPU.
        # Only a still-dense, not-yet-encoded input belongs in the CPU encoder.
        cpu_options = options if packet is None and target.type == 'cpu' and options.mode != 'dense' else None
        if packet is None:
            if cpu_options is not None:
                packet = Checkpoint(int(step), h2.shape[0], 'dense', (h2, h4))
            else:
                if target != h2.device:
                    self.compression_d2d_bytes += tensor_bytes((h2, h4))
                with torch.no_grad():
                    a, b = h2.to(target), h4.to(target)
                    packet, seconds = self._encode(a, b, step, options)
                self.encode_s += seconds
        self._queue_transfer(packet, cpu_options)

    # 显式模式用独立拷贝流和 pinned 内存提交非阻塞 D2H；队列满时回收旧任务。
    def _queue_transfer(self, packet, cpu_options):
        while len(self.pending) >= self.queue_size:
            self._finish_transfer()
        if self.asynchronous and packet.tensors[0].is_cuda:
            dev = packet.tensors[0].device
            if dev not in self.streams:
                self.streams[dev] = torch.cuda.Stream(device=dev)
            stream = self.streams[dev]
            stream.wait_stream(torch.cuda.current_stream(dev))
            host = tuple(torch.empty(t.shape, dtype=t.dtype, device='cpu', pin_memory=True)
                         for t in packet.tensors)
            with torch.cuda.stream(stream):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record(stream)
                for src, dst in zip(packet.tensors, host):
                    dst.copy_(src, non_blocking=True)
                    src.record_stream(stream)
                end.record(stream)
            self.events.append((begin, end))
            self.d2h_bytes += packet.nbytes
            self.pending.append((packet.with_tensors(host), end, cpu_options))
            self.pinned_peak_bytes = max(self.pinned_peak_bytes,
                                        sum(p.nbytes for p, _, _ in self.pending))
        else:
            # 同步路径或已在 CPU 的数据也创建独立副本，随后立刻完成普通内存入库。
            if packet.tensors[0].is_cuda:
                self.d2h_bytes += packet.nbytes
            cpu = packet.with_tensors(t.detach().to('cpu', copy=True) for t in packet.tensors)
            self.pending.append((cpu, None, cpu_options))
            self._finish_transfer()

    # 排空各类任务后按 step 排序，屏蔽不同后台路径的完成顺序差异。
    def finish(self):
        if self.background_pipeline is not None:
            self.background_pipeline.finish()
        while self.gpu_pending:
            self._finish_gpu_candidates()
        while self.pending:
            self._finish_transfer()
        while self.futures:
            self._finish_future()
        self.records.sort(key=lambda packet: packet.step)
        return self.records

    # 默认后台路径提供细粒度队列指标；显式模式只报告策略和队列容量。
    def telemetry(self):
        if self.background_pipeline is not None:
            return self.background_pipeline.telemetry()
        return dict(policy='caller_driven_explicit_mode', queue_capacity=self.queue_size)

    # 可重复调用的清理入口；异常时也必须等待 DMA 和线程停止，才能释放缓冲区。
    def close(self):
        if self.closed:
            return
        try:
            if self.background_pipeline is not None:
                self.background_pipeline.close()
            if self.candidate_executor is not None:
                self.candidate_executor.shutdown(wait=True, cancel_futures=True)
            for stream in self.candidate_streams.values():
                stream.synchronize()
            # Also clean up on forward ODE/encoder failures. No DMA may outlive
            # its host buffers and no compression thread may outlive the call.
            for _, event, _ in self.pending:
                if event is not None:
                    event.synchronize()
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            self.pending.clear()
            self.futures.clear()
            self.gpu_pending.clear()
            self.closed = True
