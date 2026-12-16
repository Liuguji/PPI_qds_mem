#!/usr/bin/env python3
"""GPU validation of Layer-1 trajectory sampling and Layer-2 phase/bitwidth compression."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flow_imb_optimized import (
    OptimizationOptions,
    SamplingHardwareProfile,
    dense_hamiltonian_bytes,
    flow_imb_memory_pipeline,
    plan_trajectory_sampling,
    solve_endpoint,
)
from flow_imb_optimized.checkpoint_compression import (
    CompressionOptions,
    PhaseCompressionState,
    decode_checkpoint,
    encode_checkpoint,
    tensor_bytes,
)
from flow_imb_optimized.memory_pipeline_devices import build_gpu_hamiltonian
from flow_imb_optimized.ode_lowmem import hamiltonian_norm
from flow_imb_optimized.rhs_kernels import get_kernels
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch
from flow_imb_optimized.trajectory_sampling import GIB_BYTES


def collect_h_trajectory(
    n: int,
    hamiltonian_cfg: dict,
    *,
    ckpt_step: int = 40,
    cutoff: float = 1e-3,
    flow_lmin: float = 1e-3,
    flow_lmax: float = 1000.0,
    flow_grid_size: int = 10000,
    max_steps: int | None = None,
    device: str = 'cuda:0',
):
    """Evolve pure H on GPU and capture real checkpoints every ckpt_step intervals."""
    dev = torch.device(device)
    torch.cuda.set_device(dev)
    h2, h4, _ = build_gpu_hamiltonian(n, hamiltonian_cfg, dev)
    ex = _ex_helper_torch(n, dev)
    no = _no_helper_torch(n, dev)
    _, _, h_kernel = get_kernels('axis_tail_k', direct_out=True)

    positive = np.logspace(np.log10(flow_lmin), np.log10(flow_lmax), flow_grid_size - 1)
    grid = np.concatenate((np.array([0.0], dtype=np.float64), positive))

    def h_rhs(t, state):
        return h_kernel(state[0], state[1], ex, no)[2:]

    def offdiag_h2(mat):
        return float((mat - torch.diag(torch.diag(mat))).abs().max())

    snapshots = [(0, h2.detach().cpu().clone(), h4.detach().cpu().clone())]
    step_limit = len(grid) - 1 if max_steps is None else min(len(grid) - 1, max_steps)

    torch.cuda.synchronize(dev)
    t_start = time.perf_counter()
    f_prev = None
    last_dt = None
    final_step = 0
    with torch.no_grad():
        for idx in range(step_limit):
            if offdiag_h2(h2) <= cutoff:
                break
            delta = float(grid[idx + 1] - grid[idx])
            t_span = torch.tensor([0.0, delta], dtype=torch.float64, device=dev)
            opts = {'max_num_steps': 10000, 'step_t': t_span[1:], 'norm': hamiltonian_norm}
            if last_dt is not None:
                opts['first_step'] = last_dt
            (h2, h4), metadata = solve_endpoint(
                h_rhs,
                (h2, h4),
                t_span,
                rtol=1e-6,
                atol=1e-6,
                options=opts,
                hamiltonian_only=True,
                optimizations=OptimizationOptions(),
                return_metadata=True,
                initial_f0=f_prev,
                return_f1=True,
                autonomous=True,
            )
            f_prev = metadata.pop('accepted_f1')
            if metadata.get('last_dt') is not None:
                last_dt = metadata['last_dt']
            final_step = idx + 1
            if final_step % ckpt_step == 0:
                snapshots.append((final_step, h2.detach().cpu().clone(), h4.detach().cpu().clone()))
        if final_step and final_step % ckpt_step != 0:
            snapshots.append((final_step, h2.detach().cpu().clone(), h4.detach().cpu().clone()))
    torch.cuda.synchronize(dev)
    evolve_s = time.perf_counter() - t_start
    return dict(
        n=n,
        hamiltonian=hamiltonian_cfg,
        steps_evolved=final_step,
        evolve_s=evolve_s,
        t_recompute_step_s=evolve_s / max(1, final_step),
        snapshots=snapshots,
    )


def benchmark_compression_strategies(snapshots, n: int, device: str = 'cuda:0'):
    """Evaluate 4 compression policies on the exact same GPU checkpoint sequence."""
    dev = torch.device(device)
    dense_per_ckpt = dense_hamiltonian_bytes(n)
    policies = {
        'dense_only': CompressionOptions(mode='dense'),
        'baseline_flat_auto': CompressionOptions(mode='auto', coo_encoding='flat', phase_aware=False),
        'coord4d_phase_auto': CompressionOptions(mode='auto', coo_encoding='coord4d', phase_aware=True),
        'sliced_phase_auto': CompressionOptions(mode='auto', coo_encoding='sliced', phase_aware=True),
    }

    # Warm up CUDA kernels with first checkpoint
    if snapshots:
        _, w2, w4 = snapshots[0]
        w2_g, w4_g = w2.to(dev), w4.to(dev)
        for opts in policies.values():
            pkt = encode_checkpoint(w2_g, w4_g, 0, opts)
            _ = decode_checkpoint(pkt)
        torch.cuda.synchronize(dev)

    summary = {}
    phase_details = {}
    for name, opts in policies.items():
        state = PhaseCompressionState() if opts.phase_aware else None
        total_bytes = 0
        encode_s = 0.0
        decode_s = 0.0
        formats = {}
        rsvd_evaluated = 0
        rsvd_skipped = 0
        skip_reasons = {}
        max_abs_err = 0.0
        max_scaled_err = 0.0
        per_phase = {'early': {'count': 0, 'bytes': 0, 'dense_bytes': 0},
                     'mid': {'count': 0, 'bytes': 0, 'dense_bytes': 0},
                     'late': {'count': 0, 'bytes': 0, 'dense_bytes': 0},
                     'none': {'count': 0, 'bytes': 0, 'dense_bytes': 0}}

        with torch.no_grad():
            for step, h2_cpu, h4_cpu in snapshots:
                h2_g = h2_cpu.to(dev)
                h4_g = h4_cpu.to(dev)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                pkt = encode_checkpoint(h2_g, h4_g, step, opts, state=state)
                torch.cuda.synchronize(dev)
                encode_s += time.perf_counter() - t0

                t1 = time.perf_counter()
                dec_h2, dec_h4 = decode_checkpoint(pkt)
                torch.cuda.synchronize(dev)
                decode_s += time.perf_counter() - t1

                total_bytes += pkt.nbytes
                formats[pkt.kind] = formats.get(pkt.kind, 0) + 1
                max_abs_err = max(max_abs_err, float(pkt.max_abs_error))
                max_scaled_err = max(max_scaled_err, float(pkt.max_scaled_error))
                if pkt.max_scaled_error > 1.0:
                    raise RuntimeError(f'Compression scaled error > 1.0 at step {step} ({name}): {pkt.max_scaled_error}')

                ph = 'none'
                for cand in pkt.candidates:
                    if cand.get('phase'):
                        ph = cand['phase']
                    if cand.get('method') == 'rsvd':
                        if cand.get('evaluated'):
                            rsvd_evaluated += 1
                        else:
                            rsvd_skipped += 1
                            rsn = cand.get('reason', 'unknown')
                            skip_reasons[rsn] = skip_reasons.get(rsn, 0) + 1
                per_phase[ph]['count'] += 1
                per_phase[ph]['bytes'] += pkt.nbytes
                per_phase[ph]['dense_bytes'] += dense_per_ckpt
                del dec_h2, dec_h4, pkt, h2_g, h4_g

        dense_total = len(snapshots) * dense_per_ckpt
        summary[name] = dict(
            checkpoints=len(snapshots),
            total_bytes=total_bytes,
            dense_total_bytes=dense_total,
            compression_ratio=dense_total / max(1, total_bytes),
            retained_ratio=total_bytes / max(1, dense_total),
            encode_s=encode_s,
            decode_s=decode_s,
            formats=formats,
            rsvd_evaluated=rsvd_evaluated,
            rsvd_skipped=rsvd_skipped,
            skip_reasons=skip_reasons,
            max_abs_error=max_abs_err,
            max_scaled_error=max_scaled_err,
        )
        phase_details[name] = {k: v for k, v in per_phase.items() if v['count'] > 0}

    flat_bytes = summary['baseline_flat_auto']['total_bytes']
    flat_enc = summary['baseline_flat_auto']['encode_s']
    for name, row in summary.items():
        row['vs_flat_bytes_saving_pct'] = 100.0 * (1.0 - row['total_bytes'] / max(1, flat_bytes))
        row['vs_flat_encode_speedup'] = flat_enc / max(1e-9, row['encode_s'])
    return summary, phase_details


def benchmark_pcie_bandwidth(n: int = 49, device: str = 'cuda:0', iters: int = 20):
    """Measure realistic D2H/H2D pinned bandwidth for H-sized payloads."""
    dev = torch.device(device)
    nbytes = dense_hamiltonian_bytes(n)
    numel = nbytes // 4
    gpu_buf = torch.randn(numel, dtype=torch.float32, device=dev)
    host_pin = torch.empty(numel, dtype=torch.float32, pin_memory=True)

    # Warmup
    for _ in range(3):
        host_pin.copy_(gpu_buf, non_blocking=False)
        gpu_buf.copy_(host_pin, non_blocking=False)
    torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for _ in range(iters):
        host_pin.copy_(gpu_buf, non_blocking=False)
    torch.cuda.synchronize(dev)
    d2h_bps = (nbytes * iters) / (time.perf_counter() - t0)

    t1 = time.perf_counter()
    for _ in range(iters):
        gpu_buf.copy_(host_pin, non_blocking=False)
    torch.cuda.synchronize(dev)
    h2d_bps = (nbytes * iters) / (time.perf_counter() - t1)

    return dict(payload_bytes=nbytes, d2h_gbps=d2h_bps / 1e9, h2d_gbps=h2d_bps / 1e9,
                d2h_bytes_per_s=d2h_bps, h2d_bytes_per_s=h2d_bps)


def main():
    out_dir = Path(__file__).resolve().parent / 'results'
    out_dir.mkdir(parents=True, exist_ok=True)
    device = 'cuda:0'

    print('=== [1] PCIe D2H / H2D Microbenchmark ===', flush=True)
    pcie = benchmark_pcie_bandwidth(49, device=device)
    print(json.dumps(pcie, indent=2), flush=True)

    print('\n=== [2] Real Trajectory Layer-2 Compression Benchmark ===', flush=True)
    workloads = [
        ('linear_n16', 16, dict(dim=2, dis_type='linear', d=1.0, J=1.0, delta=0.1, seed=42), None),
        ('linear_n25', 25, dict(dim=2, dis_type='linear', d=1.0, J=1.0, delta=0.1, seed=42), None),
        ('linear_n36', 36, dict(dim=2, dis_type='linear', d=1.0, J=1.0, delta=0.1, seed=42), None),
        ('linear_n49', 49, dict(dim=2, dis_type='linear', d=1.0, J=1.0, delta=0.1, seed=42), None),
        ('random_n16', 16, dict(dim=2, dis_type='random', d=1.0, J=1.0, delta=0.1, seed=42), 3000),
        ('random_n25', 25, dict(dim=2, dis_type='random', d=1.0, J=1.0, delta=0.1, seed=42), 3000),
    ]

    compression_results = {}
    csv_rows = []
    for label, n, hcfg, max_steps in workloads:
        print(f'Collecting trajectory: {label} ...', flush=True)
        traj = collect_h_trajectory(n, hcfg, max_steps=max_steps, device=device)
        summary, phases = benchmark_compression_strategies(traj['snapshots'], n, device=device)
        compression_results[label] = dict(
            n=n,
            hamiltonian=hcfg,
            steps_evolved=traj['steps_evolved'],
            evolve_s=traj['evolve_s'],
            t_recompute_step_s=traj['t_recompute_step_s'],
            strategies=summary,
            phase_breakdown=phases,
        )
        for sname, srow in summary.items():
            csv_rows.append(dict(
                workload=label, n=n, steps_evolved=traj['steps_evolved'],
                strategy=sname, checkpoints=srow['checkpoints'],
                total_bytes=srow['total_bytes'], dense_total_bytes=srow['dense_total_bytes'],
                compression_ratio=round(srow['compression_ratio'], 3),
                retained_ratio=round(srow['retained_ratio'], 5),
                vs_flat_bytes_saving_pct=round(srow['vs_flat_bytes_saving_pct'], 2),
                encode_s=round(srow['encode_s'], 4), decode_s=round(srow['decode_s'], 4),
                vs_flat_encode_speedup=round(srow['vs_flat_encode_speedup'], 2),
                rsvd_evaluated=srow['rsvd_evaluated'], rsvd_skipped=srow['rsvd_skipped'],
                max_scaled_error=srow['max_scaled_error'],
            ))
        print(
            f"  {label}: steps={traj['steps_evolved']}, "
            f"flat={summary['baseline_flat_auto']['total_bytes']/1e6:.2f}MB ({summary['baseline_flat_auto']['encode_s']:.3f}s) -> "
            f"sliced_phase={summary['sliced_phase_auto']['total_bytes']/1e6:.2f}MB ({summary['sliced_phase_auto']['encode_s']:.3f}s), "
            f"saving={summary['sliced_phase_auto']['vs_flat_bytes_saving_pct']:.1f}%, "
            f"enc_speedup={summary['sliced_phase_auto']['vs_flat_encode_speedup']:.1f}x",
            flush=True,
        )

    print('\n=== [3] End-to-End Pipeline Stride Sweep on n=25 ===', flush=True)
    n25_cfg = dict(dim=2, dis_type='linear', d=1.0, J=1.0, delta=0.1, seed=42)
    stride_sweep = []
    ref_density = None
    ref_imb = None
    for ckpt_step in (10, 20, 40, 80, 160):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        res = flow_imb_memory_pipeline(
            25, n25_cfg, qmax=1200, cutoff=1e-3, t_val=10.0, gpu_ids='0',
            ckpt_step=ckpt_step, adaptive_checkpoint=False,
            checkpoint_compression='auto',
            compression_coo_encoding='sliced',
            compression_phase_aware=True,
            segment_slots=1, max_segment_slots=1, adaptive_scheduling=False,
            rtol=1e-6, atol=1e-6,
        )
        if ref_density is None:
            ref_density = res['Density']
            ref_imb = float(res['Imbalance'])
        density_diff = float(np.max(np.abs(res['Density'] - ref_density)))
        imb_diff = abs(float(res['Imbalance']) - ref_imb)
        row = dict(
            ckpt_step=ckpt_step,
            steps_evolved=res['steps_evolved'],
            checkpoint_count=res['checkpoint_count'],
            checkpoint_cpu_bytes=res['checkpoint_cpu_bytes'],
            checkpoint_formats=res['checkpoint_formats'],
            segment_trajectory_max_bytes=res['segment_trajectory_max_bytes'],
            peak_allocated_bytes=max(res['peak_allocated_bytes'].values()),
            total_s=res['timing']['total_s'],
            forward_joint_s=res['timing']['forward_joint_s'],
            backward_pipeline_s=res['timing']['backward_pipeline_s'],
            h_recompute_gpu_s=res['timing']['h_recompute_gpu_s'],
            checkpoint_encode_s=res['timing']['checkpoint_encode_s'],
            checkpoint_d2h_gpu_s=res['timing']['checkpoint_d2h_gpu_s'],
            h2d_copy_gpu_s=res['timing']['h2d_copy_gpu_s'],
            density_max_diff_vs_k10=density_diff,
            imbalance_diff_vs_k10=imb_diff,
        )
        stride_sweep.append(row)
        print(
            f"  k={ckpt_step:3d}: ckpts={row['checkpoint_count']:3d}, "
            f"cpu={row['checkpoint_cpu_bytes']/1e6:6.2f}MB, "
            f"total={row['total_s']:.2f}s (bwd={row['backward_pipeline_s']:.2f}s, "
            f"recomp={row['h_recompute_gpu_s']:.2f}s, enc={row['checkpoint_encode_s']:.3f}s), "
            f"peak_gpu={row['peak_allocated_bytes']/1e9:.3f}GB, imb_diff={imb_diff:.2e}",
            flush=True,
        )

    print('\n=== [4] Layer-1 Sampling Planner Matrix across Scales & Budgets ===', flush=True)
    planner_matrix = []
    # Use measured values from n=49 sliced_phase_auto and n=25 sweep
    n49_sliced = compression_results['linear_n49']['strategies']['sliced_phase_auto']
    n49_t_h = compression_results['linear_n49']['t_recompute_step_s']
    n49_t_enc = n49_sliced['encode_s'] / n49_sliced['checkpoints']
    n49_t_dec = n49_sliced['decode_s'] / n49_sliced['checkpoints']
    n49_rho = n49_sliced['retained_ratio']

    for n in (16, 25, 36, 49, 64):
        key = f'linear_n{n}'
        if key in compression_results:
            st = compression_results[key]['strategies']['sliced_phase_auto']
            m_steps = compression_results[key]['steps_evolved']
            rho = st['retained_ratio']
            t_h = compression_results[key]['t_recompute_step_s']
            t_enc = st['encode_s'] / st['checkpoints']
            t_dec = st['decode_s'] / st['checkpoints']
        else:
            m_steps = 6500
            rho = n49_rho * 0.65
            t_h = n49_t_h * ((64 / 49) ** 4)
            t_enc = n49_t_enc * ((64 / 49) ** 4)
            t_dec = n49_t_dec * ((64 / 49) ** 4)
        t_fwd = max(0.05, t_h * 18.0)
        t_bwd = max(0.10, t_h * 36.0)
        for cpu_gib in (4, 16, 64, 256):
            gpu_seg_gib = 8.0 if n <= 49 else 4.0
            try:
                prof = SamplingHardwareProfile(
                    n=n,
                    total_steps=m_steps,
                    cpu_memory_budget_bytes=int(cpu_gib * GIB_BYTES),
                    gpu_segment_budget_bytes=int(gpu_seg_gib * GIB_BYTES),
                    avg_retained_ratio=rho,
                    segment_slots=1,
                    d2h_bytes_per_s=pcie['d2h_bytes_per_s'],
                    h2d_bytes_per_s=pcie['h2d_bytes_per_s'],
                    t_recompute_step_s=t_h,
                    t_encode_s=t_enc,
                    t_decode_s=t_dec,
                    t_forward_step_s=t_fwd,
                    t_backward_step_s=t_bwd,
                    marginal_gain_min_s_per_gib=2.0,
                )
                plan = plan_trajectory_sampling(prof)
                planner_matrix.append(dict(
                    n=n, cpu_budget_gib=cpu_gib, gpu_seg_budget_gib=gpu_seg_gib,
                    k=plan.k, k_min=plan.k_min, k_max=plan.k_max,
                    k_min_cpu=plan.k_min_cpu, k_min_pipe=plan.k_min_pipe,
                    k_max_gpu=plan.k_max_gpu, k_sqrt_baseline=plan.k_sqrt_baseline,
                    estimated_checkpoints=plan.estimated_checkpoints,
                    estimated_cpu_mib=round(plan.estimated_cpu_bytes / (1024**2), 2),
                    estimated_gpu_seg_mib=round(plan.estimated_gpu_segment_bytes / (1024**2), 2),
                    estimated_overhead_s=round(plan.estimated_overhead_s, 3),
                    reason=plan.reason,
                ))
            except ValueError as exc:
                planner_matrix.append(dict(n=n, cpu_budget_gib=cpu_gib, error=str(exc)))

    payload = dict(
        device=torch.cuda.get_device_name(0),
        pcie=pcie,
        compression=compression_results,
        stride_sweep_n25=stride_sweep,
        planner_matrix=planner_matrix,
    )
    (out_dir / 'summary.json').write_text(json.dumps(payload, indent=2) + '\n')
    with (out_dir / 'compression_table.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nSaved results to {out_dir}", flush=True)


if __name__ == '__main__':
    main()
