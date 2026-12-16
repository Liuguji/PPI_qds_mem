"""Cost-aware Layer-1 trajectory sampling interval planner and online controller.

Pure Python standard-library module (no torch/numpy imports) so configuration
and packaging checks remain dependency-free.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import ceil, floor, isfinite, isqrt, sqrt


GIB_BYTES = 1024 ** 3


def dense_hamiltonian_bytes(n: int, *, element_bytes: int = 4) -> int:
    """Return dense H=(H2, H4) size in bytes for n sites."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if isinstance(element_bytes, bool) or not isinstance(element_bytes, int) or element_bytes < 1:
        raise ValueError("element_bytes must be a positive integer")
    return (n * n + n ** 4) * element_bytes


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_nonneg_float(value, name: str) -> float:
    val = float(value)
    if not isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0")
    return val


def _validate_pos_float(value, name: str) -> float:
    val = float(value)
    if not isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0")
    return val


def _validate_unit_float(value, name: str) -> float:
    val = float(value)
    if not isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0, 1]")
    return val


@dataclass(frozen=True)
class SamplingHardwareProfile:
    """System, workload, and measured hardware parameters for sampling interval selection."""

    n: int
    total_steps: int
    cpu_memory_budget_bytes: int
    gpu_segment_budget_bytes: int
    avg_retained_ratio: float = 0.25
    segment_slots: int = 1
    replay_max_points: int = 1024
    element_bytes: int = 4
    d2h_bytes_per_s: float = 12e9
    h2d_bytes_per_s: float = 12e9
    t_recompute_step_s: float = 0.025
    t_encode_s: float = 0.008
    t_decode_s: float = 0.001
    t_forward_step_s: float = 0.45
    t_backward_step_s: float = 0.90
    overlap_d2h: float = 1.0
    overlap_h2d: float = 1.0
    overlap_encode: float = 1.0
    segment_overhead_s: float = 0.002
    cold_start_weight: float = 1.0
    marginal_gain_min_s_per_gib: float = 0.5
    mem_weight: float = 0.0
    base_time_s: float = 0.0

    def __post_init__(self):
        _validate_positive_int(self.n, "n")
        _validate_positive_int(self.total_steps, "total_steps")
        _validate_positive_int(self.cpu_memory_budget_bytes, "cpu_memory_budget_bytes")
        _validate_positive_int(self.gpu_segment_budget_bytes, "gpu_segment_budget_bytes")
        _validate_positive_int(self.segment_slots, "segment_slots")
        if isinstance(self.replay_max_points, bool) or not isinstance(self.replay_max_points, int) or self.replay_max_points < 2:
            raise ValueError("replay_max_points must be an integer >= 2")
        _validate_positive_int(self.element_bytes, "element_bytes")
        rho = float(self.avg_retained_ratio)
        if not isfinite(rho) or not (0.0 < rho <= 1.0):
            raise ValueError("avg_retained_ratio must be in (0, 1]")
        _validate_pos_float(self.d2h_bytes_per_s, "d2h_bytes_per_s")
        _validate_pos_float(self.h2d_bytes_per_s, "h2d_bytes_per_s")
        _validate_pos_float(self.t_recompute_step_s, "t_recompute_step_s")
        _validate_nonneg_float(self.t_encode_s, "t_encode_s")
        _validate_nonneg_float(self.t_decode_s, "t_decode_s")
        _validate_pos_float(self.t_forward_step_s, "t_forward_step_s")
        _validate_pos_float(self.t_backward_step_s, "t_backward_step_s")
        _validate_unit_float(self.overlap_d2h, "overlap_d2h")
        _validate_unit_float(self.overlap_h2d, "overlap_h2d")
        _validate_unit_float(self.overlap_encode, "overlap_encode")
        _validate_nonneg_float(self.segment_overhead_s, "segment_overhead_s")
        if not isfinite(self.cold_start_weight) or self.cold_start_weight < 1.0:
            raise ValueError("cold_start_weight must be finite and >= 1.0")
        _validate_nonneg_float(self.marginal_gain_min_s_per_gib, "marginal_gain_min_s_per_gib")
        _validate_nonneg_float(self.mem_weight, "mem_weight")
        _validate_nonneg_float(self.base_time_s, "base_time_s")


@dataclass(frozen=True)
class SamplingPlan:
    """Resolved trajectory sampling stride and analytical cost breakdown."""

    k: int
    k_min: int
    k_max: int
    k_min_cpu: int
    k_min_pipe: int
    k_max_gpu: int
    k_max_replay: int
    k_sqrt_baseline: int
    dense_h_bytes: int
    compressed_ckpt_bytes: float
    exposed_ckpt_cost_s: float
    estimated_checkpoints: int
    estimated_cpu_bytes: int
    estimated_gpu_segment_bytes: int
    estimated_comm_s: float
    estimated_recompute_s: float
    estimated_bubble_s: float
    estimated_overhead_s: float
    reason: str


def _checkpoint_count(total_steps: int, k: int) -> int:
    return (total_steps + k - 1) // k + 1


def plan_ppt_checkpoint_schedule(
    *, n: int, total_steps: int, cpu_memory_budget_bytes: int,
    gpu_buffer_budget_bytes: int, archive_bytes_per_checkpoint: int,
    max_staged_checkpoint_bytes: int, t_recompute_step_s: float,
    t_checkpoint_s: float, t_prefetch_p95_s: float, t_reverse_step_s: float,
    t_prefetch_slack_per_step_s: float = 0.0,
    segment_slots: int = 1, replay_max_points: int = 1024,
) -> dict:
    """Plan the slide's stride and the existing bounded reverse prefetch window.

    The grid has one replay interval per outer interval. CPU budget covers
    encoded anchors and pinned prefetch copies. GPU budget is available to
    reverse buffers after other uses and headroom. The archive input may be a
    forecast or a hard per-anchor bound; staging requires a worst-case bound.
    This plans the prefetch-enabled pipeline with a fixed number of dense slots.
    The per-step slack can be calibrated from the low percentile of the time
    between publishing the next cursor and admitting that next segment.
    """
    m = _validate_positive_int(total_steps, 'total_steps')
    cpu = _validate_positive_int(cpu_memory_budget_bytes, 'cpu_memory_budget_bytes')
    gpu = _validate_positive_int(gpu_buffer_budget_bytes, 'gpu_buffer_budget_bytes')
    archive_size = _validate_positive_int(archive_bytes_per_checkpoint, 'archive_bytes_per_checkpoint')
    staged_size = _validate_positive_int(max_staged_checkpoint_bytes, 'max_staged_checkpoint_bytes')
    slots = _validate_positive_int(segment_slots, 'segment_slots')
    points = _validate_positive_int(replay_max_points, 'replay_max_points')
    t_h = _validate_pos_float(t_recompute_step_s, 't_recompute_step_s')
    t_pt = _validate_nonneg_float(t_checkpoint_s, 't_checkpoint_s')
    t_prefetch = _validate_nonneg_float(t_prefetch_p95_s, 't_prefetch_p95_s')
    t_reverse = _validate_pos_float(t_reverse_step_s, 't_reverse_step_s')
    t_slack = _validate_nonneg_float(t_prefetch_slack_per_step_s, 't_prefetch_slack_per_step_s')
    if archive_size > staged_size:
        raise ValueError('archive estimate cannot exceed the worst-case staging size')
    dense = dense_hamiltonian_bytes(n)

    # The existing worker needs at least two staging slots, even with ahead=0.
    min_prefetch_slots = 2
    max_anchors = (cpu - min_prefetch_slots * staged_size) // archive_size
    if max_anchors < 2:
        raise ValueError('CPU budget cannot hold two anchors and two pinned staging slots')
    k_min = (m + max_anchors - 2) // (max_anchors - 1)
    # Match the production replay preflight's conservative factor of two.
    k_max_gpu = (gpu - (2 * slots + min_prefetch_slots) * staged_size) // (2 * slots * dense) - 1
    k_max = min(m, points - 1, k_max_gpu)
    if k_min > k_max:
        raise ValueError(f'No feasible PPT checkpoint stride: k_min={k_min}, k_max={k_max}')

    k_raw = sqrt(m * (t_pt / t_h - 1.0)) if t_pt > t_h else None
    k_closed = k_min if k_raw is None else min(k_max, max(k_min, k_raw))

    def score(k):
        segments = _checkpoint_count(m, k) - 1
        return (m - segments + k) * t_h + segments * t_pt

    # The closed form uses M/k. Enumerate the integer domain with ceil(M/k).
    k = min(range(k_min, k_max + 1), key=lambda candidate: (score(candidate), candidate))
    anchors = _checkpoint_count(m, k)
    archive_total = anchors * archive_size
    gpu_replay = slots * (2 * staged_size + 2 * (k + 1) * dense)
    slot_limit = min((cpu - archive_total) // staged_size,
                     (gpu - gpu_replay) // staged_size, max(2, anchors - 1))
    period = k * t_reverse
    base_slack = k * min(t_slack, t_reverse)
    wanted_ahead = min(anchors - 2, ceil(max(0.0, t_prefetch - base_slack) / period))
    ahead = min(wanted_ahead, slot_limit - 1)
    prefetch_slots = max(min_prefetch_slots, ahead + 1)
    staging_total = prefetch_slots * staged_size
    return dict(k=k, k_min=k_min, k_max=k_max, ppt_unclipped_k=k_raw, ppt_continuous_k=k_closed,
                modeled_overhead_s=score(k), checkpoint_count=anchors,
                h_recompute_intervals=m - anchors + 1,
                archive_bytes=archive_total, pinned_staging_bytes=staging_total,
                gpu_buffer_bytes=gpu_replay + staging_total,
                nominal_segment_s=period, base_prefetch_slack_s=base_slack,
                requested_prefetch_ahead=wanted_ahead,
                max_checkpoints_in_prefetch_window=ahead + 1,
                pipeline_kwargs=dict(ckpt_step=k, adaptive_checkpoint=False,
                                     segment_slots=slots, max_segment_slots=slots,
                                     replay_max_points=points, prefetch=True,
                                     checkpoint_prefetch_slots=prefetch_slots,
                                     checkpoint_prefetch_ahead=ahead))


def _exposed_checkpoint_cost_s(profile: SamplingHardwareProfile, sc_bytes: float) -> float:
    d2h_exp = (1.0 - profile.overlap_d2h) * (sc_bytes / profile.d2h_bytes_per_s)
    h2d_exp = (1.0 - profile.overlap_h2d) * (sc_bytes / profile.h2d_bytes_per_s)
    enc_exp = (1.0 - profile.overlap_encode) * profile.t_encode_s
    return d2h_exp + h2d_exp + enc_exp + profile.t_decode_s + profile.segment_overhead_s


def _evaluate_discrete_overhead_s(
    profile: SamplingHardwareProfile, k: int, c_ckpt: float
) -> tuple[float, float, float]:
    count = _checkpoint_count(profile.total_steps, k)
    comm_s = count * c_ckpt
    # Initial anchor and (count - 2) interior anchors are reused; only missing steps are recomputed.
    recomputed_steps = max(0, profile.total_steps - max(0, count - 1))
    recomp_s = recomputed_steps * profile.t_recompute_step_s
    bubble_s = profile.cold_start_weight * max(0, k - 1) * profile.t_recompute_step_s
    return comm_s, recomp_s, bubble_s


def plan_trajectory_sampling(profile: SamplingHardwareProfile) -> SamplingPlan:
    """Compute feasible bounds [k_min, k_max] and optimal sampling interval k*."""
    m = profile.total_steps
    s_bytes = dense_hamiltonian_bytes(profile.n, element_bytes=profile.element_bytes)
    sc_bytes = profile.avg_retained_ratio * s_bytes

    # 1. CPU budget constraint: ceil(M / k) + 1 <= floor(C_CPU / sc_bytes)
    max_ckpts_cpu = int(floor(profile.cpu_memory_budget_bytes / sc_bytes))
    if max_ckpts_cpu < 2:
        raise ValueError(
            f"CPU memory budget ({profile.cpu_memory_budget_bytes} B) cannot hold 2 "
            f"checkpoints (~{int(ceil(sc_bytes))} B each)"
        )
    k_min_cpu = max(1, (m + (max_ckpts_cpu - 1) - 1) // (max_ckpts_cpu - 1))

    # 2. Async pipeline hiding constraint (if overlap is requested)
    pipe_fwd = ceil((profile.t_encode_s + sc_bytes / profile.d2h_bytes_per_s) / profile.t_forward_step_s)
    pipe_bwd = ceil((sc_bytes / profile.h2d_bytes_per_s + profile.t_decode_s) / profile.t_backward_step_s)
    k_min_pipe = max(1, int(pipe_fwd), int(pipe_bwd))

    # 3. GPU short-segment memory constraint: s * (k + 1) * S <= C_GPU
    max_seg_points = int(floor(profile.gpu_segment_budget_bytes / (profile.segment_slots * s_bytes)))
    k_max_gpu = max_seg_points - 1
    if k_max_gpu < 1:
        raise ValueError(
            f"GPU segment budget ({profile.gpu_segment_budget_bytes} B) cannot hold a single "
            f"segment of 2 dense H snapshots ({2 * profile.segment_slots * s_bytes} B)"
        )

    # 4. Replay / numerical anchor limit
    k_max_replay = profile.replay_max_points - 1

    k_min = max(1, k_min_cpu, k_min_pipe)
    k_max = min(m, k_max_gpu, k_max_replay)
    if k_min > k_max:
        raise ValueError(
            f"No feasible sampling stride: k_min={k_min} (cpu={k_min_cpu}, pipe={k_min_pipe}) "
            f"> k_max={k_max} (gpu={k_max_gpu}, replay={k_max_replay})"
        )

    c_ckpt = _exposed_checkpoint_cost_s(profile, sc_bytes)
    t_h = profile.t_recompute_step_s
    k_sqrt_baseline = max(1, isqrt(m))

    if profile.mem_weight > 0.0:
        t_base = profile.base_time_s if profile.base_time_s > 0.0 else m * (
            profile.t_forward_step_s + profile.t_backward_step_s
        )
        a_coef = (m * (c_ckpt - t_h)) / t_base + profile.mem_weight * (
            sc_bytes * m / profile.cpu_memory_budget_bytes
        )
        b_coef = (profile.cold_start_weight * t_h) / t_base + profile.mem_weight * (
            profile.segment_slots * s_bytes / profile.gpu_segment_budget_bytes
        )
        if a_coef <= 0.0:
            k_star = k_min
            reason = "joint_cost_lower_bound"
        else:
            k_cont = sqrt(a_coef / b_coef)
            cands = sorted({max(k_min, min(k_max, int(floor(k_cont)))),
                            max(k_min, min(k_max, int(ceil(k_cont))))})
            def _joint_obj(cand: int) -> float:
                cm, rc, bb = _evaluate_discrete_overhead_s(profile, cand, c_ckpt)
                mem_pen = (
                    (_checkpoint_count(m, cand) * sc_bytes) / profile.cpu_memory_budget_bytes
                    + (profile.segment_slots * (cand + 1) * s_bytes) / profile.gpu_segment_budget_bytes
                )
                return (cm + rc + bb) / t_base + profile.mem_weight * mem_pen
            k_star = min(cands, key=_joint_obj)
            reason = "joint_time_memory_balance"
    else:
        if c_ckpt > t_h:
            k_cont = sqrt(m * (c_ckpt - t_h) / (profile.cold_start_weight * t_h))
            cands = sorted({max(k_min, min(k_max, int(floor(k_cont)))),
                            max(k_min, min(k_max, int(ceil(k_cont))))})
            k_star = min(cands, key=lambda c: sum(_evaluate_discrete_overhead_s(profile, c, c_ckpt)))
            reason = "time_optimal_comm_vs_bubble"
        else:
            k_star = k_min
            reason = "time_optimal_lower_bound"
            if profile.marginal_gain_min_s_per_gib > 0.0:
                sc_gib = sc_bytes / GIB_BYTES
                threshold_term = profile.marginal_gain_min_s_per_gib * sc_gib - (t_h - c_ckpt)
                if threshold_term > 0.0:
                    k_knee = int(round(sqrt(m * threshold_term / (profile.cold_start_weight * t_h))))
                    if k_knee > k_min:
                        k_star = min(k_max, k_knee)
                        reason = "time_optimal_marginal_gain_knee"

    ckpts = _checkpoint_count(m, k_star)
    comm_s, recomp_s, bubble_s = _evaluate_discrete_overhead_s(profile, k_star, c_ckpt)
    return SamplingPlan(
        k=int(k_star),
        k_min=int(k_min),
        k_max=int(k_max),
        k_min_cpu=int(k_min_cpu),
        k_min_pipe=int(k_min_pipe),
        k_max_gpu=int(k_max_gpu),
        k_max_replay=int(k_max_replay),
        k_sqrt_baseline=int(k_sqrt_baseline),
        dense_h_bytes=int(s_bytes),
        compressed_ckpt_bytes=float(sc_bytes),
        exposed_ckpt_cost_s=float(c_ckpt),
        estimated_checkpoints=int(ckpts),
        estimated_cpu_bytes=int(ceil(ckpts * sc_bytes)),
        estimated_gpu_segment_bytes=int(profile.segment_slots * (k_star + 1) * s_bytes),
        estimated_comm_s=float(comm_s),
        estimated_recompute_s=float(recomp_s),
        estimated_bubble_s=float(bubble_s),
        estimated_overhead_s=float(comm_s + recomp_s + bubble_s),
        reason=reason,
    )


def thin_checkpoint_indices(total_records: int, *, keep_last: bool = True) -> list[int]:
    """Return retained indices when doubling stride in-place (keeps even positions and optional tail)."""
    if isinstance(total_records, bool) or not isinstance(total_records, int) or total_records < 0:
        raise ValueError("total_records must be a non-negative integer")
    if total_records == 0:
        return []
    kept = list(range(0, total_records, 2))
    if keep_last and kept[-1] != total_records - 1:
        kept.append(total_records - 1)
    return kept


class OnlineSamplingController:
    """Cold-start, probe-calibrated, and memory-guarded adaptive trajectory sampler."""

    def __init__(
        self,
        *,
        n: int,
        grid_max_steps: int,
        cpu_memory_budget_bytes: int,
        gpu_segment_budget_bytes: int,
        segment_slots: int = 1,
        replay_max_points: int = 1024,
        prior_retained_ratio: float = 0.5,
        prior_total_steps_fraction: float = 0.65,
        cpu_high_watermark: float = 0.85,
        marginal_gain_min_s_per_gib: float = 0.5,
        mem_weight: float = 0.0,
    ):
        _validate_positive_int(n, "n")
        _validate_positive_int(grid_max_steps, "grid_max_steps")
        _validate_positive_int(cpu_memory_budget_bytes, "cpu_memory_budget_bytes")
        _validate_positive_int(gpu_segment_budget_bytes, "gpu_segment_budget_bytes")
        self.n = n
        self.grid_max_steps = grid_max_steps
        self.cpu_memory_budget_bytes = cpu_memory_budget_bytes
        self.gpu_segment_budget_bytes = gpu_segment_budget_bytes
        self.segment_slots = _validate_positive_int(segment_slots, "segment_slots")
        self.replay_max_points = replay_max_points
        self.cpu_high_watermark = _validate_unit_float(cpu_high_watermark, "cpu_high_watermark")
        self.marginal_gain_min_s_per_gib = marginal_gain_min_s_per_gib
        self.mem_weight = mem_weight

        est_steps = max(1, int(round(grid_max_steps * prior_total_steps_fraction)))
        self.initial_profile = SamplingHardwareProfile(
            n=n,
            total_steps=est_steps,
            cpu_memory_budget_bytes=cpu_memory_budget_bytes,
            gpu_segment_budget_bytes=gpu_segment_budget_bytes,
            avg_retained_ratio=prior_retained_ratio,
            segment_slots=segment_slots,
            replay_max_points=replay_max_points,
            marginal_gain_min_s_per_gib=marginal_gain_min_s_per_gib,
            mem_weight=mem_weight,
        )
        self.current_plan = plan_trajectory_sampling(self.initial_profile)
        self.stride = self.current_plan.k
        self.calibrated = False
        self.thin_count = 0

    def should_sample(self, step: int, *, is_final: bool = False) -> bool:
        return is_final or (step % self.stride == 0)

    def calibrate(
        self,
        *,
        avg_retained_ratio: float,
        t_recompute_step_s: float,
        t_encode_s: float,
        t_decode_s: float,
        t_forward_step_s: float,
        t_backward_step_s: float,
        d2h_bytes_per_s: float,
        h2d_bytes_per_s: float,
        estimated_total_steps: int | None = None,
        overlap_d2h: float = 1.0,
        overlap_h2d: float = 1.0,
        overlap_encode: float = 1.0,
    ) -> SamplingPlan:
        """Recalculate k* using probed runtime telemetry."""
        total_steps = self.initial_profile.total_steps if estimated_total_steps is None else estimated_total_steps
        profile = SamplingHardwareProfile(
            n=self.n,
            total_steps=total_steps,
            cpu_memory_budget_bytes=self.cpu_memory_budget_bytes,
            gpu_segment_budget_bytes=self.gpu_segment_budget_bytes,
            avg_retained_ratio=max(1e-4, min(1.0, float(avg_retained_ratio))),
            segment_slots=self.segment_slots,
            replay_max_points=self.replay_max_points,
            d2h_bytes_per_s=d2h_bytes_per_s,
            h2d_bytes_per_s=h2d_bytes_per_s,
            t_recompute_step_s=t_recompute_step_s,
            t_encode_s=t_encode_s,
            t_decode_s=t_decode_s,
            t_forward_step_s=t_forward_step_s,
            t_backward_step_s=t_backward_step_s,
            overlap_d2h=overlap_d2h,
            overlap_h2d=overlap_h2d,
            overlap_encode=overlap_encode,
            marginal_gain_min_s_per_gib=self.marginal_gain_min_s_per_gib,
            mem_weight=self.mem_weight,
        )
        self.current_plan = plan_trajectory_sampling(profile)
        self.stride = self.current_plan.k
        self.calibrated = True
        return self.current_plan

    def maybe_double_stride_for_memory(self, used_cpu_bytes: int) -> bool:
        """Double sampling stride if stored CPU payload crosses the watermark and k_max allows."""
        if used_cpu_bytes <= self.cpu_high_watermark * self.cpu_memory_budget_bytes:
            return False
        doubled = self.stride * 2
        if doubled > self.current_plan.k_max:
            return False
        self.stride = doubled
        self.thin_count += 1
        return True
