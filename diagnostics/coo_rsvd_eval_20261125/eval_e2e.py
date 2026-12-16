#!/usr/bin/env python3
"""Standard-grid (10000) end-to-end physical accuracy evaluation with snapshot reuse and parallel policies."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flow_imb_optimized.checkpoint_compression import (
    Checkpoint,
    CompressionOptions,
    _restore_h4_structure,
    decode_checkpoint,
    encode_checkpoint,
)
from flow_imb_optimized.forward_snapshot import ForwardSnapshot, save_forward_snapshot
from flow_imb_optimized.pipeline import flow_imb_memory_pipeline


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
    return 4 * d + 4 * (d + 1) + nnz * (4 + idx_b)


@torch.no_grad()
def encode_decode_coo_relfro(h2: torch.Tensor, h4: torch.Tensor, tol: float):
    n = h2.shape[0]
    idx = torch.arange(n, device=h4.device)
    protected_mask = torch.zeros_like(h4, dtype=torch.bool)
    protected_mask[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] = True
    protected_mask[idx[:, None], idx[None, :], idx[None, :], idx[:, None]] = True
    prot_nz = protected_mask & (h4 != 0)
    rem_mask = (~protected_mask) & (h4 != 0)
    rem_abs = h4[rem_mask].abs()
    total_rem = int(rem_abs.numel())
    h4_norm = float(torch.linalg.vector_norm(h4.to(torch.float64)))

    if total_rem == 0 or tol <= 0:
        keep = (h4 != 0)
    else:
        sorted_abs, _ = torch.sort(rem_abs)
        cum_drop_sq = torch.cumsum(sorted_abs.to(torch.float64).square(), dim=0)
        budget_t = torch.tensor((tol * h4_norm) ** 2, dtype=torch.float64, device=h4.device)
        k_drop = int(torch.searchsorted(cum_drop_sq, budget_t, right=True))
        if k_drop <= 0:
            keep = (h4 != 0)
        elif k_drop >= total_rem:
            keep = prot_nz
        else:
            eps = sorted_abs[k_drop]
            keep = ((h4.abs() >= eps) & (h4 != 0)) | prot_nz

    nnz = int(keep.sum())
    flat_b = coo_flat_bytes(n, nnz)
    sliced_b = coo_sliced_bytes(n, nnz)
    dense_b = (n * n + n**4) * 4
    if flat_b >= dense_b:
        return 'dense', dense_b, min(sliced_b, dense_b), h4.clone(), 0.0, 0.0
    h4_hat = torch.where(keep, h4, torch.zeros_like(h4))
    diff = (h4 - h4_hat).abs()
    rel_fro = float(torch.linalg.vector_norm(diff.to(torch.float64))) / max(h4_norm, 1e-30)
    max_abs = float(diff.amax())
    return 'coo', flat_b, sliced_b, h4_hat, rel_fro, max_abs


@torch.no_grad()
def encode_decode_rsvd_relfro(
    h2: torch.Tensor,
    h4: torch.Tensor,
    step: int,
    tol: float,
    *,
    layout: str = 'ij_kl',
    subtract_struct: bool = False,
    niter: int = 1,
    oversample: int = 8,
    seed: int = SEED,
):
    n = h2.shape[0]
    d = n * n
    dense_b = (d + d * d) * 4
    idx = torch.arange(n, device=h4.device)
    direct = h4[idx[:, None], idx[:, None], idx[None, :], idx[None, :]].clone()
    exchange = h4[idx[:, None], idx[None, :], idx[None, :], idx[:, None]].clone()
    zero_mask = not bool(torch.any(h4[idx, :, idx, :])) and not bool(torch.any(h4[:, idx, :, idx]))
    h4_norm = float(torch.linalg.vector_norm(h4.to(torch.float64)))

    if subtract_struct:
        src = h4.clone()
        src[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] = 0.0
        src[idx[:, None], idx[None, :], idx[None, :], idx[:, None]] = 0.0
    else:
        src = h4

    mat = src.permute(0, 2, 1, 3).contiguous().reshape(d, d) if layout == 'ik_jl' else src.reshape(d, d)
    rank_limit = min(d // 2 - 1, 1024)
    if rank_limit < 1:
        return 'dense', dense_b, None, h4.clone(), 0.0, 0.0

    def try_rank(r_try: int):
        width = min(d, r_try + oversample)
        gen = torch.Generator(device=mat.device)
        gen.manual_seed((seed + int(step)) % (2**63 - 1))
        omega = torch.randn(d, width, device=mat.device, dtype=mat.dtype, generator=gen)
        q, _ = torch.linalg.qr(mat @ omega, mode='reduced')
        for _ in range(niter):
            z, _ = torch.linalg.qr(mat.T @ q, mode='reduced')
            q, _ = torch.linalg.qr(mat @ z, mode='reduced')
        ub, s, vt = torch.linalg.svd(q.T @ mat, full_matrices=False)
        rec = ((q @ ub[:, :r_try]) * s[:r_try]) @ vt[:r_try]
        if layout == 'ik_jl':
            h4_hat = rec.reshape(n, n, n, n).permute(0, 2, 1, 3).contiguous()
        else:
            h4_hat = rec.reshape(n, n, n, n)
        _restore_h4_structure(h4_hat, direct, exchange, zero_mask)
        diff = (h4 - h4_hat).abs()
        rf = float(torch.linalg.vector_norm(diff.to(torch.float64))) / max(h4_norm, 1e-30)
        ma = float(diff.amax())
        return rf <= tol, rf, ma, h4_hat

    r_hi = min(8, rank_limit)
    r_lo = 0
    best = None
    while True:
        ok, rf, ma, h4_hat = try_rank(r_hi)
        if ok:
            best = (r_hi, rf, ma, h4_hat)
            break
        r_lo = r_hi
        if r_hi == rank_limit:
            break
        r_hi = min(r_hi * 2, rank_limit)

    if best is None:
        return 'dense', dense_b, None, h4.clone(), 0.0, 0.0

    if r_hi > 8:
        lo, hi = r_lo, r_hi
        for _ in range(3):
            if hi - lo <= 4:
                break
            mid = (lo + hi) // 2
            if mid == lo or mid == hi:
                break
            ok, rf, ma, h4_hat = try_rank(mid)
            if ok:
                best = (mid, rf, ma, h4_hat)
                hi = mid
            else:
                lo = mid

    r_best, rf_best, ma_best, h4_best = best
    rb = rsvd_bytes(n, r_best)
    if rb >= dense_b:
        return 'dense', dense_b, None, h4.clone(), 0.0, 0.0
    return 'rsvd', rb, r_best, h4_best, rf_best, ma_best


def policy_spec(policy_name: str, layout: str, subtract_struct: bool, niter: int) -> dict:
    specs = {
        'coo_default_1e-8': dict(kind='coo_default'),
        'coo_relfro_1e-2': dict(kind='coo_relfro', tol=1e-2),
        'hybrid_rsvd_1e-3': dict(kind='auto_hybrid', tol=1e-3, layout=layout, subtract_struct=subtract_struct, niter=niter),
        'hybrid_rsvd_1e-2': dict(kind='auto_hybrid', tol=1e-2, layout=layout, subtract_struct=subtract_struct, niter=niter),
        'hybrid_rsvd_5e-2': dict(kind='auto_hybrid', tol=5e-2, layout=layout, subtract_struct=subtract_struct, niter=niter),
    }
    if policy_name not in specs:
        raise ValueError(f'Unknown policy: {policy_name}')
    return specs[policy_name]


def build_policy_snapshot(
    base_snap: ForwardSnapshot,
    policy_name: str,
    policy_cfg: dict,
    tmp_dir: Path,
    device: torch.device,
):
    base_ckpts = base_snap.load_checkpoints()
    states = base_snap.load_states([torch.device('cpu')], base_snap.ranges)
    n = base_snap.n
    dense_b = (n * n + n**4) * 4

    new_ckpts = []
    format_counts = {'dense': 0, 'coo': 0, 'rsvd': 0}
    total_bytes = 0
    total_sliced_bytes = 0
    ranks = []
    rel_fros = []
    max_abs_errs = []

    coo_default_opts = CompressionOptions(mode='coo', coo_eps=1e-8, atol=1e-8, rtol=1e-6, min_savings=0.0, coo_encoding='flat')
    coo_sliced_opts = CompressionOptions(mode='coo', coo_eps=1e-8, atol=1e-8, rtol=1e-6, min_savings=0.0, coo_encoding='sliced')

    torch.cuda.synchronize(device)
    t_enc0 = time.perf_counter()

    with torch.no_grad():
        for rec in base_ckpts:
            h2_cpu, h4_cpu = decode_checkpoint(rec)
            h2_g = h2_cpu.to(device)
            h4_g = h4_cpu.to(device)
            kind = policy_cfg['kind']

            if kind == 'coo_default':
                pkt = encode_checkpoint(h2_g, h4_g, rec.step, coo_default_opts)
                pkt_s = encode_checkpoint(h2_g, h4_g, rec.step, coo_sliced_opts)
                fmt = 'coo' if pkt.kind != 'dense' else 'dense'
                b = int(pkt.nbytes)
                b_s = int(pkt_s.nbytes)
                _, h4_hat = decode_checkpoint(pkt)
                rf = float(pkt.relative_fro_error)
                ma = float(pkt.max_abs_error)
                rank = None
            elif kind == 'coo_relfro':
                fmt, b, b_s, h4_hat, rf, ma = encode_decode_coo_relfro(h2_g, h4_g, policy_cfg['tol'])
                rank = None
            elif kind == 'auto_hybrid':
                pkt = encode_checkpoint(h2_g, h4_g, rec.step, coo_default_opts)
                pkt_s = encode_checkpoint(h2_g, h4_g, rec.step, coo_sliced_opts)
                if pkt.kind != 'dense':
                    fmt = 'coo'
                    b = int(pkt.nbytes)
                    b_s = int(pkt_s.nbytes)
                    _, h4_hat = decode_checkpoint(pkt)
                    rf = float(pkt.relative_fro_error)
                    ma = float(pkt.max_abs_error)
                    rank = None
                else:
                    fmt, b, rank, h4_hat, rf, ma = encode_decode_rsvd_relfro(
                        h2_g, h4_g, rec.step, policy_cfg['tol'],
                        layout=policy_cfg['layout'], subtract_struct=policy_cfg['subtract_struct'],
                        niter=policy_cfg['niter'],
                    )
                    b_s = b
            else:
                raise ValueError(kind)

            format_counts[fmt] = format_counts.get(fmt, 0) + 1
            total_bytes += b
            total_sliced_bytes += b_s
            if rank is not None:
                ranks.append(rank)
            rel_fros.append(rf)
            max_abs_errs.append(ma)
            new_ckpts.append(Checkpoint(step=rec.step, n=rec.n, kind='dense', tensors=(h2_cpu, h4_hat.cpu())))
            del h2_g, h4_g, h4_hat

    torch.cuda.synchronize(device)
    encode_s = time.perf_counter() - t_enc0

    save_forward_snapshot(
        tmp_dir, n=base_snap.n, grid=base_snap.grid,
        states=states, ranges=base_snap.ranges,
        checkpoints=new_ckpts, metadata=base_snap.metadata,
    )
    dense_total = len(base_ckpts) * dense_b
    return dict(
        policy=policy_name,
        checkpoint_count=len(base_ckpts),
        dense_total_bytes=dense_total,
        encoded_total_bytes=total_bytes,
        encoded_sliced_total_bytes=total_sliced_bytes,
        ratio_vs_dense=total_bytes / float(dense_total),
        sliced_ratio_vs_dense=total_sliced_bytes / float(dense_total),
        format_counts=format_counts,
        rsvd_ranks=ranks,
        max_ckpt_rel_fro=max(rel_fros, default=0.0),
        mean_ckpt_rel_fro=sum(rel_fros) / max(1, len(rel_fros)),
        max_ckpt_abs_error=max(max_abs_errs, default=0.0),
        encode_s=encode_s,
    )


def mode_prepare(args):
    device = torch.device('cuda:0')
    snap_dir: Path = args.snap_dir
    if snap_dir.exists():
        shutil.rmtree(snap_dir)
    snap_dir.parent.mkdir(parents=True, exist_ok=True)
    cfg = model_config(args.model, args.n)
    print(f'[prepare start] {args.model} n={args.n} -> {snap_dir} on {torch.cuda.get_device_name(device)}', flush=True)
    fwd_out = flow_imb_memory_pipeline(
        args.n, cfg, cutoff=1e-3, t_val=10.0, ckpt_step=40, gpu_ids='0',
        flow_grid_size=10000, flow_lmin=1e-3, flow_lmax=1000.0,
        rtol=1e-6, atol=1e-6, ode_error_control='hamiltonian',
        check_operator_finite=True, prefetch=True, async_checkpoint_d2h=True,
        checkpoint_compression='dense', adaptive_checkpoint=False,
        optimizations=True, forward_only=True, save_forward_to=str(snap_dir),
    )
    snap = ForwardSnapshot(snap_dir)
    meta = dict(
        model=args.model,
        n=args.n,
        steps_evolved=int(fwd_out['steps_evolved']),
        converged=bool(fwd_out['converged']),
        checkpoint_count=len(snap.load_checkpoints()),
        forward_elapsed_s=float(fwd_out['elapsed_s']),
        device=torch.cuda.get_device_name(device),
    )
    meta_path = Path(str(snap_dir) + '.meta.json')
    meta_path.write_text(json.dumps(meta, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    print(f'[prepare done] steps={meta["steps_evolved"]} converged={meta["converged"]} '
          f'ckpts={meta["checkpoint_count"]} elapsed={meta["forward_elapsed_s"]:.2f}s', flush=True)


def mode_run(args):
    device = torch.device('cuda:0')
    base_snap_dir: Path = args.base_snap
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    base_snap = ForwardSnapshot(base_snap_dir)
    n = base_snap.n
    n_ckpts = len(base_snap.load_checkpoints())
    dense_total = n_ckpts * ((n * n + n**4) * 4)

    for policy_name in args.policies:
        dest = out_dir / f'{policy_name}.json'
        if dest.exists():
            print(f'[skip] {dest} exists', flush=True)
            continue
        print(f'[run start] n={n} policy={policy_name} on {torch.cuda.get_device_name(device)}', flush=True)
        tmp_parent = None
        try:
            if policy_name == 'reference':
                codec_stats = dict(
                    policy='reference',
                    checkpoint_count=n_ckpts,
                    dense_total_bytes=dense_total,
                    encoded_total_bytes=dense_total,
                    encoded_sliced_total_bytes=dense_total,
                    ratio_vs_dense=1.0,
                    sliced_ratio_vs_dense=1.0,
                    format_counts={'dense': n_ckpts, 'coo': 0, 'rsvd': 0},
                    rsvd_ranks=[],
                    max_ckpt_rel_fro=0.0,
                    mean_ckpt_rel_fro=0.0,
                    max_ckpt_abs_error=0.0,
                    encode_s=0.0,
                )
                snap_to_run = base_snap_dir
            else:
                tmp_parent = Path(tempfile.mkdtemp(prefix=f'e2e_{policy_name}_'))
                snap_to_run = tmp_parent / 'snap'
                pcfg = policy_spec(policy_name, args.layout, args.subtract_struct, args.niter)
                codec_stats = build_policy_snapshot(base_snap, policy_name, pcfg, snap_to_run, device)

            out = flow_imb_memory_pipeline(
                n, None, gpu_ids='0', t_val=10.0,
                resume_forward_from=str(snap_to_run),
                snapshot_mode='experiment', require_snapshot_reference=False,
            )
            dens = np.asarray(out['Density'], dtype=np.float64)
            imb = float(out['Imbalance'])
            finite = bool(np.isfinite(dens).all() and math.isfinite(imb))
            row = dict(
                **codec_stats,
                n=n,
                layout=args.layout,
                subtract_struct=args.subtract_struct,
                niter=args.niter,
                device=torch.cuda.get_device_name(device),
                finite=finite,
                reverse_elapsed_s=float(out['elapsed_s']),
                imbalance=imb if math.isfinite(imb) else None,
                density=dens.tolist() if finite else None,
                h2_offdiag_max=float(out['H2_offdiag_max']),
                h4_offdiag_max=float(out['H4_offdiag_max']),
            )
        except Exception as exc:
            row = dict(
                **codec_stats,
                n=n,
                layout=args.layout,
                subtract_struct=args.subtract_struct,
                niter=args.niter,
                device=torch.cuda.get_device_name(device),
                finite=False,
                error=repr(exc),
            )
        finally:
            if tmp_parent is not None:
                shutil.rmtree(tmp_parent, ignore_errors=True)

        tmp_dest = dest.with_suffix('.tmp')
        tmp_dest.write_text(json.dumps(row, allow_nan=False, indent=2) + '\n', encoding='utf-8')
        tmp_dest.replace(dest)
        print(f'[run done] {policy_name}: finite={row["finite"]} ratio={row["ratio_vs_dense"]:.4f} '
              f'fmts={row["format_counts"]} imb={row.get("imbalance")} rev_s={row.get("reverse_elapsed_s")}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'run'), required=True)
    parser.add_argument('--model', default='random')
    parser.add_argument('--n', type=int, default=16)
    parser.add_argument('--snap-dir', type=Path)
    parser.add_argument('--base-snap', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--policies', nargs='+')
    parser.add_argument('--layout', choices=('ij_kl', 'ik_jl'), default='ij_kl')
    parser.add_argument('--subtract-struct', action='store_true', default=False)
    parser.add_argument('--niter', type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.mode == 'prepare':
        if args.snap_dir is None:
            raise ValueError('--snap-dir is required for prepare mode')
        mode_prepare(args)
    else:
        if args.base_snap is None or args.output is None or not args.policies:
            raise ValueError('--base-snap, --output, and --policies are required for run mode')
        mode_run(args)


if __name__ == '__main__':
    main()
