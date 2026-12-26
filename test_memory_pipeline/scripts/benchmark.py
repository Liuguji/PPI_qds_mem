"""Benchmark coupled memory flow; CUDA peaks are measured externally per run."""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(key, '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
import numpy as np
import torch
from models.models import hamiltonian

flow = importlib.import_module('core.diag_routines.spinless_fermion copy')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path)
    ap.add_argument('--gpu-ids', default='0,1')
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--dim', type=int, default=2)
    ap.add_argument('--dis-type', default='linear')
    ap.add_argument('--dis', type=float, default=1.0)
    ap.add_argument('--J', type=float, default=1.0)
    ap.add_argument('--delta', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--initialization', choices=('gpu-model', 'existing-array'), default='gpu-model',
                    help='GPU model construction; existing-array preserves the CPU builder/RNG')
    ap.add_argument('--check-operator-finite', action='store_true')
    ap.add_argument('--check-backward-h', action='store_true',
                    help='enable per-microstep reverse H endpoint comparison (default off)')
    ap.add_argument('--checkpoint-prefetch-slots', type=int, default=4,
                    help='encoded checkpoint prefetch capacity (minimum 2)')
    ap.add_argument('--qmax', type=int, default=8)
    ap.add_argument('--flow-grid-size', type=int,
                    help='take qmax points from the zero-based production grid of this size')
    ap.add_argument('--segment-slots', type=int, help='fix the number of dense reverse slots')
    ap.add_argument('--retry-joint-on-failure', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--lmax', type=float, default=0.15)
    ap.add_argument('--cutoff', type=float, default=1e-6)
    ap.add_argument('--ckpt-step', type=int, default=3)
    ap.add_argument('--t-val', type=float, default=0.0)
    ap.add_argument('--rtol', type=float, default=1e-6)
    ap.add_argument('--atol', type=float, default=1e-6)
    ap.add_argument('--solver', choices=('rk4', 'dopri5'), default='dopri5')
    ap.add_argument('--execution', choices=('auto', 'joint', 'replay'), default='auto')
    ap.add_argument('--compression-coo-encoding', choices=('flat', 'sliced'))
    ap.add_argument('--compression-phase-aware', action=argparse.BooleanOptionalAction)
    ap.add_argument('--substeps', type=int, default=32)
    ap.add_argument('--reverse-max-step', type=float)
    ap.add_argument('--replay-max-points', type=int, default=1024)
    ap.add_argument('--checkpoint-compression', choices=('dense', 'coo', 'rsvd', 'auto'), default='auto')
    ap.add_argument('--compression-device', choices=('auto', 'cpu', 'gpu', 'recompute'), default='auto')
    ap.add_argument('--compression-eps', type=float, default=1e-8)
    ap.add_argument('--compression-atol', type=float, default=1e-8)
    ap.add_argument('--compression-rtol', type=float, default=1e-6)
    ap.add_argument('--compression-max-rank', type=int, default=64)
    ap.add_argument('--compression-oversample', type=int, default=8)
    ap.add_argument('--compression-niter', type=int, default=1)
    ap.add_argument('--compression-min-savings', type=float, default=.05)
    ap.add_argument('--compression-seed', type=int, default=42)
    ap.add_argument('--compression-queue-size', type=int, default=2)
    ap.add_argument('--diagnostics', action='store_true')
    ap.add_argument('--no-prefetch', action='store_true')
    ap.add_argument('--sync-checkpoint-d2h', action='store_true',
                    help='disable asynchronous pinned CPU checkpoint copies')
    ap.add_argument('--warmup', type=int, default=1)
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--compare-original', action='store_true',
                    help='also run flow_imb with its four switches enabled (1111)')
    ap.add_argument('--output', required=True)
    config_path = ap.parse_known_args()[0].config
    if config_path:
        config = json.loads(config_path.read_text())
        known = {action.dest for action in ap._actions}
        if set(config) - known:
            ap.error(f'unknown config keys: {sorted(set(config) - known)}')
        ap.set_defaults(**config)
    a = ap.parse_args()
    ids = tuple(int(x) for x in a.gpu_ids.split(','))
    if not torch.cuda.is_available() or len(ids) < 1:
        ap.error('at least one available CUDA GPU is required')
    if any(i < 0 or i >= torch.cuda.device_count() for i in ids):
        ap.error('unavailable GPU')
    if a.qmax < 2 or a.lmax <= 0.001 or a.repeats < 1 or a.warmup < 0:
        ap.error('require qmax >= 2, lmax > .001, repeats >= 1, warmup >= 0')
    side = int(round(a.n ** (1 / a.dim)))
    if side ** a.dim != a.n:
        ap.error('n must be L**dim for the project model builder')
    os.environ['PYFLOW_SEED'] = str(a.seed)
    np.random.seed(a.seed)
    if a.initialization == 'existing-array' or a.compare_original:
        # A production comparison must use the exact same disorder realization.
        ham = hamiltonian('spinless fermion', a.dis_type, intr=True)
        ham.build(a.n, a.dim, a.dis, a.J, x=0.0, delta=a.delta)
    else:
        ham = dict(dim=a.dim, dis_type=a.dis_type, d=a.dis, J=a.J,
                   delta=a.delta, x=0.0, seed=a.seed)
    if a.flow_grid_size is None:
        dl = np.logspace(-3, np.log10(a.lmax), a.qmax)
    else:
        if a.flow_grid_size < a.qmax:
            ap.error('flow-grid-size must be >= qmax')
        dl = np.r_[0., np.logspace(-3, np.log10(a.lmax), a.flow_grid_size - 1)][:a.qmax]
    fixed_slots = {}
    if a.segment_slots is not None:
        fixed_slots = dict(segment_slots=a.segment_slots, max_segment_slots=a.segment_slots,
                           adaptive_scheduling=False, adaptive_checkpoint=False)
    common = dict(t_val=a.t_val, ckpt_step=a.ckpt_step)

    def call(original=False):
        if not original:
            return flow.flow_imb_memory_pipeline(a.n, ham, dl, a.qmax, a.cutoff, gpu_ids=ids,
                                                rtol=a.rtol, atol=a.atol, prefetch=not a.no_prefetch,
                                                async_checkpoint_d2h=not a.sync_checkpoint_d2h,
                                                solver=a.solver, substeps=a.substeps, execution=a.execution,
                                                compression_coo_encoding=a.compression_coo_encoding,
                                                compression_phase_aware=a.compression_phase_aware,
                                                reverse_max_step=a.reverse_max_step,
                                                replay_max_points=a.replay_max_points,
                                                diagnostics=a.diagnostics,
                                                check_operator_finite=a.check_operator_finite,
                                                retry_joint_on_failure=a.retry_joint_on_failure,
                                                check_backward_h=a.check_backward_h,
                                                checkpoint_prefetch_slots=a.checkpoint_prefetch_slots,
                                                checkpoint_compression=a.checkpoint_compression,
                                                compression_device=a.compression_device,
                                                compression_eps=a.compression_eps,
                                                compression_atol=a.compression_atol,
                                                compression_rtol=a.compression_rtol,
                                                compression_max_rank=a.compression_max_rank,
                                                compression_oversample=a.compression_oversample,
                                                compression_niter=a.compression_niter,
                                                compression_min_savings=a.compression_min_savings,
                                                compression_seed=a.compression_seed,
                                                compression_queue_size=a.compression_queue_size,
                                                **fixed_slots, **common)
        changes = dict(pipeline_switch='1', parallel_switch='1', compress_switch='1',
                       checkpoint_switch='1', compress_mode='0', PYFLOW_GPU_IDS=a.gpu_ids,
                       PYFLOW_NUM_GPUS=str(len(ids)), PYFLOW_GPU_ID=str(ids[0]),
                       PYFLOW_ODE_RTOL=str(a.rtol), PYFLOW_ODE_ATOL=str(a.atol))
        old = {k: os.environ.get(k) for k in changes}
        old_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        old_device = torch.cuda.current_device()
        try:
            os.environ.update(changes)
            return flow.flow_imb(a.n, ham, dl, a.qmax, a.cutoff, **common)
        finally:
            for k, value in old.items():
                if value is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = value
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old_tf32
            torch.cuda.set_device(old_device)

    rows = []
    for original in ([False, True] if a.compare_original else [False]):
        for _ in range(a.warmup):
            call(original)
        for rep in range(a.repeats):
            gc.collect()
            initial_memory = {}
            for i in ids:
                torch.cuda.synchronize(i)
                torch.cuda.reset_peak_memory_stats(i)
                initial_memory[str(i)] = torch.cuda.memory_allocated(i)
            t0 = time.perf_counter()
            out = call(original)
            for i in ids:
                torch.cuda.synchronize(i)
            fields = ('elapsed_s', 'steps_evolved', 'converged', 'H2_offdiag_max', 'H4_offdiag_max',
                      'initialization', 'initialization_metadata', 'live_state_devices',
                      'hamiltonian_initialization_device', 'gpu_topology',
                      'check_operator_finite', 'check_backward_h', 'physical_time_scheme',
                      'checkpoint_prefetch_slots',
                      'checkpoint_count', 'checkpoint_cpu_bytes', 'checkpoint_gpu_bytes',
                      'checkpoint_dense_bytes', 'checkpoint_compression_ratio', 'checkpoint_formats',
                      'checkpoint_compression', 'compression_device', 'compression_parameters',
                      'compression_queue_size', 'compression_cpu_pending_peak_bytes',
                      'compression_snapshot_gpu_peak_bytes', 'checkpoint_writer_metrics',
                      'compression_d2d_bytes', 'compression_calibration', 'checkpoint_compression_records',
                      'checkpoint_plan', 'ckpt_step_requested', 'ckpt_step', 'adaptive_checkpoint', 'prefetch',
                      'async_checkpoint_d2h', 'checkpoint_d2h', 'checkpoint_d2h_bytes',
                      'checkpoint_pinned_staging_bytes',
                      'pinned_staging_bytes', 'gpu_staging_bytes', 'timing', 'nfe', 'ode_solves', 'transfers',
                      'solver', 'substeps', 'execution', 'stage_replay', 'ode_error_control_retry',
                      'reverse_max_step', 'reverse_grid_mode',
                      'replay_steps', 'h_recompute_steps', 'h_recompute_steps_saved',
                      'checkpoint_boundary_policy', 'reverse_compute_policy', 'segment_trajectory_max_bytes',
                      'segment_slots', 'segment_slots_initial', 'segment_slots_max',
                      'adaptive_scheduling', 'telemetry',
                      'forward_gpu_ids', 'forward_batch_ranges', 'forward_batch_sizes',
                      'forward_sampling_owner', 'reverse_operator_gpu_ids',
                      'reverse_initial_batch_ranges', 'reverse_batch_ranges',
                      'reverse_batch_sizes', 'reverse_batch_site_ids',
                      'reverse_h_recompute_gpu_id', 'reverse_h_recompute_gpu_rank',
                      'reverse_h_gpu_operator_count', 'reverse_h_gpu_handles_operators',
                      'reverse_h_recompute_short_first_segment', 'reverse_h_recompute_short_latest',
                      'reverse_h_batch_migrated', 'reverse_migration_decided',
                      'reverse_operator_rebalance_history', 'reverse_segment_records', 'reverse_scheme',
                      'backward_h_check_passed', 'h_step_roundtrip_max_abs', 'h_step_roundtrip_max_scaled', 'diagnostics')
            row = dict(implementation='original_1111' if original else 'coupled_memory', repeat=rep,
                       wall_s=time.perf_counter() - t0, imbalance=float(out['Imbalance']),
                       **{k: out.get(k) for k in fields}, initial_allocated_bytes=initial_memory,
                       peak_allocated_bytes={str(i): torch.cuda.max_memory_allocated(i) for i in ids})
            row['peak_increment_bytes'] = {str(i): row['peak_allocated_bytes'][str(i)] - initial_memory[str(i)] for i in ids}
            producer_mean = row['telemetry']['producer']['recompute']['mean_s'] if row.get('telemetry') else 0.0
            consumer_records = row['telemetry'].get('consumer_gpu_wall_s', []) if row.get('telemetry') else []
            row['reverse_timing_ratio'] = {
                'h_recompute_mean_s': float(producer_mean),
                'consumer_mean_s': float(row['telemetry']['consumer']['mean_s']) if row.get('telemetry') else 0.0,
                'h_over_consumer_mean': (float(producer_mean) /
                                         max(float(row['telemetry']['consumer']['mean_s']), 1e-30))
                                         if row.get('telemetry') else None,
                'consumer_gpu_mean_s': [float(item['mean_s']) for item in
                                        row['telemetry'].get('consumer_gpu', [])]
                                        if row.get('telemetry') else [],
            }
            rows.append(row)
            del out
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    import hashlib
    source = ROOT / 'code/core/diag_routines/spinless_fermion copy.py'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    report = dict(config=config, environment=dict(torch=torch.__version__, cuda=torch.version.cuda,
                  gpu_names={str(i): torch.cuda.get_device_name(i) for i in ids}, git_commit=commit,
                  source_sha256=source_hash,
                  replay_source_sha256=hashlib.sha256(
                      (ROOT / 'code/core/flow_replay.py').read_bytes()).hexdigest(),
                  contractions_source_sha256=hashlib.sha256(
                      (ROOT / 'code/core/flow_contractions.py').read_bytes()).hexdigest(),
                  compression_source_sha256=hashlib.sha256(
                      (ROOT / 'code/core/checkpoint_compression.py').read_bytes()).hexdigest()), results=rows)
    if a.compare_original:
        by_mode = {mode: [r['imbalance'] for r in rows if r['implementation'] == mode]
                   for mode in ('coupled_memory', 'original_1111')}
        report['original_imbalance_abs_difference'] = float(abs(np.mean(by_mode['coupled_memory']) - np.mean(by_mode['original_1111'])))
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
