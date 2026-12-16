"""Run four single-GPU pairs against an existing project checkout (Linux/A100)."""
import argparse
import csv
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def source_manifest(root):
    files = sorted((root / 'flow_imb_optimized').rglob('*.py'))
    files.append(root / 'diagnostics/ppt_eval_20261202/common.py')
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def fingerprint(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def worker(args):
    sys.path.insert(0, str(args.project / 'diagnostics/ppt_eval_20261202'))
    from common import BASE_HAMILTONIAN, BASE_PIPELINE_KWARGS, setup_runtime
    import numpy as np
    import torch
    import triton
    from flow_imb_optimized import OptimizationOptions, flow_imb_memory_pipeline, ode_lowmem
    from flow_imb_optimized.kernels import stage_reduce

    dev = setup_runtime()
    enabled = args.variant == 'on'
    options = OptimizationOptions(stage_sum_fused=enabled)
    kwargs = dict(qmax=args.intervals + 1, ckpt_step=40, adaptive_checkpoint=False, **BASE_PIPELINE_KWARGS)
    calls = dict(attempted=0, performed=0)
    if args.warmup:
        original = ode_lowmem.stage_sum

        def count_calls(*values):
            output = original(*values)
            calls['attempted'] += 1
            calls['performed'] += int(output is not None)
            return output

        ode_lowmem.stage_sum = count_calls
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize(dev)
    start_utc = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    result = flow_imb_memory_pipeline(49, BASE_HAMILTONIAN, optimizations=options, **kwargs)
    torch.cuda.synchronize(dev)
    wall = time.monotonic() - start
    end_utc = datetime.now(timezone.utc).isoformat()
    peak_allocated = torch.cuda.max_memory_allocated(dev)
    peak_reserved = torch.cuda.max_memory_reserved(dev)
    assert result['optimization_effective']['stage_sum_fused'] == enabled
    assert not stage_reduce._FAILED, 'Triton launch failure with fallback'
    assert result['steps_evolved'] == args.intervals
    if args.warmup:
        assert (calls['performed'] > 0) == enabled
    else:
        arrays = {name: np.asarray(result[name]) for name in
                  ('Density', 'Imbalance', 'H0_diag', 'Hint', 'LIOM Interactions', 'dl_list', 'operator_site_ids')}
        assert len(arrays['Density']) == 49
        assert all(np.isfinite(a).all() for a in arrays.values())
        np.savez_compressed(args.output / 'arrays.npz', **arrays)
    meta = {k: result[k] for k in ('timing', 'nfe', 'ode_solves', 'optimization_config',
            'optimization_effective', 'converged', 'steps_evolved', 'flow_termination_reason',
            'checkpoint_count', 'checkpoint_cpu_bytes', 'rhs_backend', 'ode_backend')}
    meta.update(host=socket.gethostname(), python=sys.version, torch=torch.__version__, triton=triton.__version__,
                device=torch.cuda.get_device_name(dev), cuda=torch.version.cuda,
                gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'], start_utc=start_utc, end_utc=end_utc,
                tf32=torch.backends.cuda.matmul.allow_tf32, warmup=args.warmup, variant=args.variant,
                requested=kwargs, hamiltonian=BASE_HAMILTONIAN, verified_fused_calls=calls if args.warmup else None,
                wall_s=wall, peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved)
    write(args.output / 'metrics.json', meta)
    print(f'{args.variant}, {args.intervals} intervals, {wall:.3f} s', flush=True)


def launch(args):
    manifest = source_manifest(args.project)
    if fingerprint(manifest) != args.expect_hash:
        raise ValueError('Experiment source differs from local reference')
    query = 'index,uuid,name,driver_version,memory.used,utilization.gpu'
    cmd = ['nvidia-smi', '--query-gpu=' + query, '--format=csv,noheader,nounits']
    rows = list(csv.reader(io.StringIO(subprocess.check_output(cmd, text=True)), skipinitialspace=True))
    if len(rows) != 4 or any(int(r[4]) > 32 or int(r[5]) != 0 for r in rows):
        raise ValueError(f'Four idle GPUs required for this design: {rows}')
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'manifest.json', dict(files=manifest, fingerprint=fingerprint(manifest),
          runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), gpu_inventory=rows,
          host=socket.gethostname(), clock_sampling_s=2))
    fields = 'timestamp,index,uuid,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used,utilization.gpu'
    with (args.output / 'gpu_telemetry.csv').open('w') as out:
        monitor = subprocess.Popen(['nvidia-smi', '--query-gpu=' + fields, '--format=csv,nounits', '-l', '2'], stdout=out)
        try:
            for warmup in (True, False):
                for phase in (0, 1):
                    def run(row):
                        idx, uuid = int(row[0]), row[1]
                        variant = ('on', 'off')[(idx + phase) % 2]
                        case = args.output / f'gpu{idx}' / ('warmup' if warmup else 'paired') / variant
                        case.mkdir(parents=True)
                        env = os.environ.copy()
                        env.update(CUDA_VISIBLE_DEVICES=uuid, PYTHONDONTWRITEBYTECODE='1',
                                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='1',
                                   TRITON_CACHE_DIR=str(args.output.parent / 'triton_cache' / f'gpu{idx}'),
                                   QDS_STAGE_SUM='1', PYTHONUNBUFFERED='1')
                        cmd = [sys.executable, str(Path(__file__).resolve()), '--project', str(args.project),
                               '--output', str(case), '--variant', variant, '--intervals', str(4 if warmup else 80)]
                        if warmup:
                            cmd.append('--warmup')
                        with (case / 'run.log').open('w') as log:
                            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        list(pool.map(run, rows))
                    print(f'Completed {warmup=} {phase=}', flush=True)
        finally:
            monitor.terminate()
            monitor.wait()
    write(args.output / 'completed.json', dict(completed=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--expect-hash')
    p.add_argument('--variant', choices=['on', 'off'])
    p.add_argument('--intervals', type=int)
    p.add_argument('--warmup', action='store_true')
    args = p.parse_args()
    args.project, args.output = args.project.resolve(), args.output.resolve()
    if args.variant:
        worker(args)
    else:
        launch(args)
