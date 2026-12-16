#!/usr/bin/env python3
"""Offline rate-distortion and runtime evaluation of COO vs relaxed rSVD on H4."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torchdiffeq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flow_imb_optimized.checkpoint_compression import (
    CompressionOptions,
    _restore_h4_structure,
    decode_checkpoint,
    encode_checkpoint,
)
from flow_imb_optimized.memory_pipeline_devices import build_gpu_hamiltonian
from flow_imb_optimized.ode_lowmem import hamiltonian_norm
from flow_imb_optimized.rhs_kernels import h_optimized_fused
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


SAMPLE_TIMES = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.5, 5.0, 8.0]
REL_FRO_TARGETS = [1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 1e-4]
RSVD_EVAL_TOLS = [5e-2, 1e-2, 5e-3, 1e-3]
SEED = 42


def model_config(model: str, n: int) -> dict:
    if model == 'linear_d1':
        return dict(dim=2, d=1.0, J=1.0, delta=0.1, dis_type='linear', seed=SEED)
    if model == 'random':
        onsite = np.random.RandomState(SEED).uniform(-1.0, 1.0, n).tolist()
        return dict(dim=2, d=1.0, J=1.0, delta=0.1, seed=SEED, onsite=onsite)
    if model == 'linear_unit':
        onsite = (2.0 * np.arange(n, dtype=np.float64) / (n - 1) - 1.0).tolist() if n > 1 else [0.0]
        return dict(dim=2, d=1.0, J=1.0, delta=0.1, seed=SEED, onsite=onsite)
    raise ValueError(f'Unknown model: {model}')


def time_cuda_fn(fn, device: torch.device, warmup: int = 1, repeats: int = 3):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize(device)
    times_ms = []
    out = None
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        times_ms.append(float(start.elapsed_time(end)))
    times_ms.sort()
    return out, times_ms[len(times_ms) // 2]


@torch.no_grad()
def sample_trajectory(model: str, n: int, device: torch.device, max_flow_time: float = 8.0):
    cfg = model_config(model, n)
    h2, h4, _ = build_gpu_hamiltonian(n, cfg, device)
    ex = _ex_helper_torch(n, device)
    no = _no_helper_torch(n, device)

    def rhs(flow_time, values):
        return h_optimized_fused(*values, ex, no)[2:]

    times_list = [t for t in SAMPLE_TIMES if t <= max_flow_time + 1e-12]
    state = (h2, h4)
    trajectory = []
    t_start = time.perf_counter()
    for idx in range(len(times_list) - 1):
        t0, t1 = times_list[idx], times_list[idx + 1]
        span = torch.tensor([t0, t1], dtype=torch.float64, device=device)
        sol = torchdiffeq.odeint(
            rhs, state, span, rtol=1e-7, atol=1e-9, method='dopri5',
            options={'norm': hamiltonian_norm},
        )
        h2_next = sol[0][-1].clone()
        h4_next = sol[1][-1].clone()
        del sol
        state = (h2_next, h4_next)
        abs_h4 = h4_next.abs()
        nnz_1e8 = int((abs_h4 >= 1e-8).sum())
        nnz_exact = int(torch.count_nonzero(h4_next))
        h2_off = float((h2_next - torch.diag(torch.diag(h2_next))).abs().amax())
        h4_max = float(abs_h4.amax())
        if not math.isfinite(h2_off) or not math.isfinite(h4_max):
            raise FloatingPointError(f'Nonfinite state at {model} n={n} l={t1}')
        trajectory.append(dict(
            flow_time=float(t1),
            sparsity_1e8_pct=100.0 * (n**4 - nnz_1e8) / float(n**4),
            nnz_1e8=nnz_1e8,
            nnz_exact=nnz_exact,
            h2_offdiag_max=h2_off,
            h4_abs_max=h4_max,
            h2_cpu=h2_next.cpu(),
            h4_cpu=h4_next.cpu(),
        ))
    torch.cuda.synchronize(device)
    evolve_s = time.perf_counter() - t_start
    return trajectory, evolve_s


def select_representative_indices(trajectory: list[dict]) -> list[tuple[int, str]]:
    """Select 5 distinct representative time points including the densest peak."""
    n_pts = len(trajectory)
    if n_pts <= 5:
        return [(i, f'pt_{i}') for i in range(n_pts)]
    peak_idx = min(range(n_pts), key=lambda i: trajectory[i]['sparsity_1e8_pct'])
    desired_times = [
        (0.01, 'early_0.01'),
        (0.1, 'trans_0.1'),
        (2.5, 'mid_late_2.5'),
        (8.0, 'late_8.0'),
    ]
    selected: dict[int, str] = {peak_idx: 'peak_dense'}
    for target_t, label in desired_times:
        best_i = min(range(n_pts), key=lambda i: abs(trajectory[i]['flow_time'] - target_t))
        if best_i not in selected:
            selected[best_i] = label
    if len(selected) < 5:
        by_density = sorted(range(n_pts), key=lambda i: trajectory[i]['sparsity_1e8_pct'])
        extra_k = 1
        for i in by_density:
            if i not in selected:
                selected[i] = f'extra_dense_{extra_k}'
                extra_k += 1
                if len(selected) == 5:
                    break
    return sorted(selected.items(), key=lambda kv: kv[0])


def rsvd_bytes(n: int, rank: int) -> int:
    d = n * n
    return 4 * (3 * d + rank * (2 * d + 1))


def coo_flat_bytes(n: int, nnz: int) -> int:
    d = n * n
    idx_b = 4 if (n**4) <= 2**31 else 8
    return 4 * d + nnz * (4 + idx_b)


def coo_sliced_bytes(n: int, nnz: int) -> int:
    d = n * n
    idx_b = 1 if n <= 16 else 2
    header_b = 4 * (d + 1)
    return 4 * d + header_b + nnz * (4 + idx_b)


@torch.no_grad()
def analyze_exact_svd(h4: torch.Tensor, h4_res: torch.Tensor, h4_norm: float, n: int):
    d = n * n
    dense_bytes = (d + d * d) * 4
    h4_norm_sq = h4_norm * h4_norm
    variants = {
        'orig_ij_kl': h4.reshape(d, d),
        'res_ij_kl': h4_res.reshape(d, d),
        'orig_ik_jl': h4.permute(0, 2, 1, 3).contiguous().reshape(d, d),
        'res_ik_jl': h4_res.permute(0, 2, 1, 3).contiguous().reshape(d, d),
    }
    results = {}
    for name, mat in variants.items():
        s = torch.linalg.svdvals(mat.to(torch.float64))
        s_sq = s.square()
        # Reverse cumsum so tail_sq[r] = sum_{k=r}^{d-1} s_k^2 for r in 0..d
        tail_sq = torch.zeros(d + 1, dtype=torch.float64, device=s.device)
        tail_sq[:-1] = torch.flip(torch.cumsum(torch.flip(s_sq, dims=[0]), dim=0), dims=[0])
        rel_fro_curve = (tail_sq.clamp_min(0.0).sqrt() / max(h4_norm, 1e-30)).cpu().numpy()

        targets_out = {}
        for tol in REL_FRO_TARGETS:
            # Find smallest r in 0..d such that rel_fro_curve[r] <= tol
            idx = int(np.searchsorted(-rel_fro_curve, -tol, side='left'))
            idx = min(idx, d)
            if idx < d and rel_fro_curve[idx] > tol:
                # Fallback scan in case of non-monotonic numerical noise
                ok = np.where(rel_fro_curve <= tol)[0]
                idx = int(ok[0]) if len(ok) else d
            rb = rsvd_bytes(n, idx)
            targets_out[f'{tol:.0e}'] = dict(
                rank=idx,
                rel_fro=float(rel_fro_curve[idx]),
                bytes=rb,
                ratio_vs_dense=rb / float(dense_bytes),
                beats_dense=bool(rb < dense_bytes),
            )
        results[name] = dict(
            singular_max=float(s[0]),
            singular_16=float(s[15]) if d > 15 else 0.0,
            singular_64=float(s[63]) if d > 63 else 0.0,
            singular_256=float(s[255]) if d > 255 else 0.0,
            singular_512=float(s[511]) if d > 511 else 0.0,
            singular_count_gt_1e8=int((s > 1e-8).sum()),
            frobenius_norm=float(s_sq.sum().sqrt()),
            targets=targets_out,
        )
    return results


@torch.no_grad()
def run_rsvd_once(
    h4: torch.Tensor,
    h4_res: torch.Tensor,
    direct: torch.Tensor,
    exchange: torch.Tensor,
    zero_mask: bool,
    layout: str,
    subtract_struct: bool,
    rank: int,
    niter: int,
    oversample: int,
    seed: int,
):
    n = h4.shape[0]
    d = n * n
    src = h4_res if subtract_struct else h4
    if layout == 'ik_jl':
        mat = src.permute(0, 2, 1, 3).contiguous().reshape(d, d)
    else:
        mat = src.reshape(d, d)
    width = min(d, rank + oversample)
    gen = torch.Generator(device=mat.device)
    gen.manual_seed(seed)
    omega = torch.randn(d, width, device=mat.device, dtype=mat.dtype, generator=gen)
    q, _ = torch.linalg.qr(mat @ omega, mode='reduced')
    for _ in range(niter):
        z, _ = torch.linalg.qr(mat.T @ q, mode='reduced')
        q, _ = torch.linalg.qr(mat @ z, mode='reduced')
    ub, s, vt = torch.linalg.svd(q.T @ mat, full_matrices=False)
    u = (q @ ub[:, :rank]).contiguous()
    s_r = s[:rank].contiguous()
    vt_r = vt[:rank].contiguous()
    return u, s_r, vt_r


@torch.no_grad()
def decode_rsvd(
    u: torch.Tensor,
    s: torch.Tensor,
    vt: torch.Tensor,
    direct: torch.Tensor,
    exchange: torch.Tensor,
    zero_mask: bool,
    n: int,
    layout: str,
):
    rec = (u * s) @ vt
    if layout == 'ik_jl':
        h4_hat = rec.reshape(n, n, n, n).permute(0, 2, 1, 3).contiguous()
    else:
        h4_hat = rec.reshape(n, n, n, n)
    return _restore_h4_structure(h4_hat, direct, exchange, zero_mask)


@torch.no_grad()
def evaluate_rsvd_variants(
    h4: torch.Tensor,
    h4_res: torch.Tensor,
    direct: torch.Tensor,
    exchange: torch.Tensor,
    zero_mask: bool,
    h4_norm: float,
    exact_svd_summary: dict,
    device: torch.device,
):
    n = h4.shape[0]
    d = n * n
    dense_bytes = (d + d * d) * 4
    rank_limit = min(d // 2 - 1, 1024)
    oversample = 8

    # Determine better layout on residual at 1e-2 target
    r_ij = exact_svd_summary['res_ij_kl']['targets']['1e-02']['rank']
    r_ik = exact_svd_summary['res_ik_jl']['targets']['1e-02']['rank']
    res_best_layout = 'ik_jl' if r_ik < r_ij else 'ij_kl'

    configs = [
        ('orig_ij_kl_niter1', 'orig_ij_kl', 'ij_kl', False, 1),
        ('res_best_niter1', f'res_{res_best_layout}', res_best_layout, True, 1),
        ('res_best_niter2', f'res_{res_best_layout}', res_best_layout, True, 2),
    ]

    out = {'res_best_layout': res_best_layout, 'rank_limit': rank_limit, 'variants': {}}
    for cname, exact_key, layout, subtract_struct, niter in configs:
        var_res = {}
        for tol in RSVD_EVAL_TOLS:
            tol_key = f'{tol:.0e}'
            r_exact = exact_svd_summary[exact_key]['targets'][tol_key]['rank']
            if r_exact > rank_limit:
                var_res[tol_key] = dict(
                    accepted=False,
                    reason='exact_bound_exceeds_rank_limit',
                    exact_rank_bound=r_exact,
                )
                continue
            if r_exact == 0 and subtract_struct:
                # Zero/tiny residual means direct+exchange already meets tolerance
                h4_hat_z = torch.zeros_like(h4)
                _restore_h4_structure(h4_hat_z, direct, exchange, zero_mask)
                diff_z = (h4 - h4_hat_z).abs()
                rb = rsvd_bytes(n, 1)
                var_res[tol_key] = dict(
                    accepted=True,
                    rank=1,
                    bytes=rb,
                    ratio_vs_dense=rb / float(dense_bytes),
                    rel_fro=float(torch.linalg.vector_norm(diff_z.to(torch.float64))) / max(h4_norm, 1e-30),
                    max_abs_error=float(diff_z.amax()),
                    search_ms=0.0,
                    single_encode_ms=0.0,
                    decode_ms=0.0,
                    note='residual_below_tol',
                )
                continue

            def eval_rank(r_try: int):
                u, s, vt = run_rsvd_once(
                    h4, h4_res, direct, exchange, zero_mask,
                    layout, subtract_struct, r_try, niter, oversample, SEED,
                )
                h4_hat = decode_rsvd(u, s, vt, direct, exchange, zero_mask, n, layout)
                diff = (h4 - h4_hat).abs()
                rel_fro = float(torch.linalg.vector_norm(diff.to(torch.float64))) / max(h4_norm, 1e-30)
                max_abs = float(diff.amax())
                return rel_fro <= tol, rel_fro, max_abs, (u, s, vt)

            torch.cuda.synchronize(device)
            t_search0 = time.perf_counter()
            r_hi = min(8, rank_limit)
            r_lo = 0
            best = None
            while True:
                ok, rf, ma, _ = eval_rank(r_hi)
                if ok:
                    best = (r_hi, rf, ma)
                    break
                r_lo = r_hi
                if r_hi == rank_limit:
                    break
                r_hi = min(r_hi * 2, rank_limit)

            if best is not None and r_hi > 8:
                # Narrow bracket with up to 3 binary-search steps
                lo, hi = r_lo, r_hi
                for _ in range(3):
                    if hi - lo <= 4:
                        break
                    mid = (lo + hi) // 2
                    if mid == lo or mid == hi:
                        break
                    ok, rf, ma, _ = eval_rank(mid)
                    if ok:
                        best = (mid, rf, ma)
                        hi = mid
                    else:
                        lo = mid
            torch.cuda.synchronize(device)
            search_ms = (time.perf_counter() - t_search0) * 1000.0

            if best is None:
                var_res[tol_key] = dict(
                    accepted=False,
                    reason='rsvd_error_exceeds_tol_at_rank_limit',
                    exact_rank_bound=r_exact,
                    last_rel_fro=float(rf),
                    search_ms=search_ms,
                )
                continue

            r_found, rf_found, ma_found = best
            rb = rsvd_bytes(n, r_found)
            if rb >= dense_bytes:
                var_res[tol_key] = dict(
                    accepted=False,
                    reason='exceeds_dense_bytes',
                    rank=r_found,
                    bytes=rb,
                    ratio_vs_dense=rb / float(dense_bytes),
                    rel_fro=rf_found,
                    max_abs_error=ma_found,
                    search_ms=search_ms,
                )
                continue

            def do_encode():
                return run_rsvd_once(
                    h4, h4_res, direct, exchange, zero_mask,
                    layout, subtract_struct, r_found, niter, oversample, SEED,
                )

            factors, single_encode_ms = time_cuda_fn(do_encode, device, warmup=1, repeats=3)
            u_f, s_f, vt_f = factors

            def do_decode():
                return decode_rsvd(u_f, s_f, vt_f, direct, exchange, zero_mask, n, layout)

            _, decode_ms = time_cuda_fn(do_decode, device, warmup=1, repeats=3)
            var_res[tol_key] = dict(
                accepted=True,
                rank=r_found,
                exact_rank_bound=r_exact,
                bytes=rb,
                ratio_vs_dense=rb / float(dense_bytes),
                rel_fro=rf_found,
                max_abs_error=ma_found,
                search_ms=search_ms,
                single_encode_ms=single_encode_ms,
                decode_ms=decode_ms,
            )
        out['variants'][cname] = var_res
    return out


@torch.no_grad()
def evaluate_coo_fair(
    h2: torch.Tensor,
    h4: torch.Tensor,
    protected_mask: torch.Tensor,
    h4_norm: float,
    device: torch.device,
):
    n = h4.shape[0]
    d = n * n
    dense_bytes = (d + d * d) * 4

    # 1. Default COO (eps=1e-8) using production encode_checkpoint/decode_checkpoint for flat and sliced
    default_results = {}
    for enc in ('flat', 'sliced'):
        opts = CompressionOptions(mode='coo', coo_eps=1e-8, atol=1e-8, rtol=1e-6, min_savings=0.0, coo_encoding=enc)
        pkt, enc_ms = time_cuda_fn(lambda o=opts: encode_checkpoint(h2, h4, 0, o), device, warmup=1, repeats=3)
        _, dec_ms = time_cuda_fn(lambda p=pkt: decode_checkpoint(p), device, warmup=1, repeats=3)
        default_results[enc] = dict(
            kind=pkt.kind,
            accepted=(pkt.kind != 'dense'),
            bytes=int(pkt.nbytes),
            ratio_vs_dense=float(pkt.nbytes) / float(dense_bytes),
            rel_fro=float(pkt.relative_fro_error),
            max_abs_error=float(pkt.max_abs_error),
            encode_ms=enc_ms,
            decode_ms=dec_ms,
        )

    # 2. Fair relaxed COO matched to each rel_fro target
    prot_nz_mask = protected_mask & (h4 != 0)
    nnz_prot = int(prot_nz_mask.sum())
    rem_vals = h4[(~protected_mask) & (h4 != 0)]
    rem_abs = rem_vals.abs()
    sorted_abs, _ = torch.sort(rem_abs)
    cum_drop_sq = torch.cumsum(sorted_abs.to(torch.float64).square(), dim=0)
    total_rem = int(sorted_abs.numel())

    # Helper for timing flat COO at arbitrary eps without failing elementwise 1e-8 check
    def encode_flat_coo_raw(eps_val: float):
        keep = (h4.abs() >= eps_val) & (h4 != 0)
        keep |= prot_nz_mask
        indices = torch.where(keep.reshape(-1))[0].to(torch.int32)
        values = h4.reshape(-1)[indices]
        return indices, values

    def decode_flat_coo_raw(indices: torch.Tensor, values: torch.Tensor):
        out = torch.zeros((n, n, n, n), dtype=h4.dtype, device=h4.device)
        out.view(-1)[indices.long()] = values
        return out

    relaxed_targets = {}
    for tol in REL_FRO_TARGETS:
        budget_sq = (tol * h4_norm) ** 2
        if total_rem == 0:
            k_drop = 0
        else:
            budget_t = torch.tensor(budget_sq, dtype=torch.float64, device=device)
            k_drop = int(torch.searchsorted(cum_drop_sq, budget_t, right=True))
        nnz_rem_keep = total_rem - k_drop
        nnz_total = nnz_prot + nnz_rem_keep
        if k_drop == 0:
            eps_equiv = 0.0
            actual_rel_fro = 0.0
            actual_max_abs = 0.0
        elif k_drop >= total_rem:
            eps_equiv = float(sorted_abs[-1]) * 1.0001
            actual_rel_fro = float(cum_drop_sq[-1].sqrt()) / max(h4_norm, 1e-30)
            actual_max_abs = float(sorted_abs[-1])
        else:
            eps_equiv = float(sorted_abs[k_drop])
            actual_rel_fro = float(cum_drop_sq[k_drop - 1].sqrt()) / max(h4_norm, 1e-30)
            actual_max_abs = float(sorted_abs[k_drop - 1])

        flat_b = coo_flat_bytes(n, nnz_total)
        sliced_b = coo_sliced_bytes(n, nnz_total)

        (idx_t, val_t), enc_ms = time_cuda_fn(lambda e=eps_equiv: encode_flat_coo_raw(e), device, warmup=1, repeats=3)
        _, dec_ms = time_cuda_fn(lambda i=idx_t, v=val_t: decode_flat_coo_raw(i, v), device, warmup=1, repeats=3)

        relaxed_targets[f'{tol:.0e}'] = dict(
            nnz=nnz_total,
            nnz_pct=100.0 * nnz_total / float(n**4),
            eps_equiv=eps_equiv,
            rel_fro=actual_rel_fro,
            max_abs_error=actual_max_abs,
            flat_bytes=flat_b,
            flat_ratio_vs_dense=flat_b / float(dense_bytes),
            sliced_bytes=sliced_b,
            sliced_ratio_vs_dense=sliced_b / float(dense_bytes),
            flat_encode_ms=enc_ms,
            flat_decode_ms=dec_ms,
        )

    return dict(default_1e8=default_results, relaxed_targets=relaxed_targets)


@torch.no_grad()
def evaluate_point(pt: dict, n: int, device: torch.device):
    h2 = pt['h2_cpu'].to(device)
    h4 = pt['h4_cpu'].to(device)
    idx = torch.arange(n, device=device)
    direct = h4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]].clone()
    exchange = h4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]].clone()
    protected_mask = torch.zeros_like(h4, dtype=torch.bool)
    protected_mask[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] = True
    protected_mask[idx[:, None], idx[None, :], idx[None, :], idx[:, None]] = True
    h4_res = h4.clone()
    h4_res[protected_mask] = 0.0
    zero_mask = not bool(torch.any(h4[idx, :, idx, :])) and not bool(torch.any(h4[:, idx, :, idx]))
    h4_norm = float(torch.linalg.vector_norm(h4.to(torch.float64)))
    dense_bytes = (n * n + n**4) * 4

    exact_svd = analyze_exact_svd(h4, h4_res, h4_norm, n)
    rsvd_eval = evaluate_rsvd_variants(
        h4, h4_res, direct, exchange, zero_mask, h4_norm, exact_svd, device,
    )
    coo_eval = evaluate_coo_fair(h2, h4, protected_mask, h4_norm, device)

    del h2, h4, direct, exchange, protected_mask, h4_res
    torch.cuda.empty_cache()

    return dict(
        flow_time=pt['flow_time'],
        role=pt['role'],
        sparsity_1e8_pct=pt['sparsity_1e8_pct'],
        nnz_1e8=pt['nnz_1e8'],
        nnz_exact=pt['nnz_exact'],
        h2_offdiag_max=pt['h2_offdiag_max'],
        h4_abs_max=pt['h4_abs_max'],
        h4_fro_norm=h4_norm,
        dense_bytes=dense_bytes,
        zero_fermion_mask=zero_mask,
        exact_svd=exact_svd,
        rsvd=rsvd_eval,
        coo=coo_eval,
    )


def run_case(model: str, n: int, output_dir: Path, device: torch.device, max_flow_time: float):
    dest = output_dir / f'{model}_n{n:02d}.json'
    if dest.exists():
        print(f'[skip] {dest} exists', flush=True)
        return
    print(f'[start] {model} n={n} on {torch.cuda.get_device_name(device)}', flush=True)
    trajectory, evolve_s = sample_trajectory(model, n, device, max_flow_time=max_flow_time)
    rep_items = select_representative_indices(trajectory)
    rep_points = []
    for idx, role in rep_items:
        pt = dict(trajectory[idx], role=role)
        print(f'  analyzing {model} n={n} l={pt["flow_time"]} ({role}, sp={pt["sparsity_1e8_pct"]:.2f}%)', flush=True)
        rep_points.append(evaluate_point(pt, n, device))

    traj_summary = [
        {k: row[k] for k in ('flow_time', 'sparsity_1e8_pct', 'nnz_1e8', 'nnz_exact', 'h2_offdiag_max', 'h4_abs_max')}
        for row in trajectory
    ]
    payload = dict(
        model=model,
        n=n,
        dim=2,
        device=torch.cuda.get_device_name(device),
        torch=torch.__version__,
        torchdiffeq=torchdiffeq.__version__,
        evolve_s=evolve_s,
        trajectory_sparsity=traj_summary,
        representative_points=rep_points,
    )
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(dest)
    print(f'[done] {dest} (evolve={evolve_s:.2f}s)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', required=True, help='model:n pairs, e.g. linear_d1:49 random:25')
    parser.add_argument('--max-flow-time', type=float, default=8.0)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda:0')

    for spec in args.cases:
        model, n_str = spec.split(':', 1)
        run_case(model, int(n_str), args.output, device, args.max_flow_time)


if __name__ == '__main__':
    main()
