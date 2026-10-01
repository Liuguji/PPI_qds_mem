"""Queue frozen-code random-H tests; vary only the configured flow-time cap.

Keep the saved positive logarithmic grid algorithm and point count. No CPU
flow is run. A nonconverged forward flow is recorded and stops at its public
progress callback; only converged cases continue into physical/reverse flow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(os.environ.get('PPI_BENCHMARK_REPO', Path(__file__).resolve().parents[2]))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def helpers(root):
    sys.path.insert(0, str(root / 'sources/helpers'))
    import reverse_long_run as longrun
    longrun.ROOT = ROOT
    return longrun


def prepare(args):
    root = args.output.resolve()
    if root.exists():
        raise ValueError(f'refusing to overwrite {root}')
    root.mkdir(parents=True)
    sources = root / 'sources'
    for path in (ROOT / 'code').rglob('*.py'):
        target = sources / 'project_code' / path.relative_to(ROOT / 'code')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    (sources / 'helpers').mkdir()
    shutil.copy2(ROOT / 'test_memory_pipeline/scripts/reverse_long_run.py', sources / 'helpers')
    shutil.copy2(Path(__file__), sources / 'experiment.py')
    longrun = helpers(root)
    cases = []
    for n in dict.fromkeys([4, *args.sizes]):
        config, t_val, provenance = longrun.load_parameters(n, 'random')
        cases.append(dict(n=n, model=config, t_val=t_val, **provenance))
    manifest = dict(created_at=time.time(), sizes=args.sizes, lmax_values=args.lmax_values,
        gpu_ids=[0, 1, 2, 3], ckpt_step=80, compression_queue_size=2,
        segment_slots=2, adaptive_window=4, solver='dopri5', rtol=1e-6, atol=1e-6,
        grid_algorithm='np.logspace(-3, log10(lmax), saved_qmax)',
        grid_changed_during_run=False, model_type='random', cases=cases,
        full_flow_only_if_converged=True, cpu_flow_executed=False,
        after_suite=str(args.after_suite.resolve()) if args.after_suite else None,
        linear_references=[
            str(ROOT / 'test_memory_pipeline/results/reverse_allgpu_20260927_full/n25_4gpu_slots2/result.json'),
            str(ROOT / 'test_memory_pipeline/results/reverse_allgpu_20260927_full/n36_4gpu_slots2/result.json'),
            str(ROOT / 'test_memory_pipeline/results/checkpoint_background_ab_20260929_full/n49_full_after/result.json')],
        resident_service_policy='record tritonserver; allow <=1024 MiB/device only when device utilization <=10%',
        sources={str(p.relative_to(sources)): digest(p) for p in sources.rglob('*.py')})
    write_json(root / 'manifest.json', manifest)
    return manifest


class ForwardNotConverged(Exception):
    """Test-only stop after checkpoint drain, before a non-diagonal physical flow."""


def worker(root, name, n, lmax, validation=False):
    if Path(sys.prefix).name != 'qds_venv_torch':
        raise RuntimeError('activate qds_venv_torch before running experiments')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import importlib
    import numpy as np
    import torch

    manifest = json.loads((root / 'manifest.json').read_text())
    sources = root / 'sources'
    for relative, expected in manifest['sources'].items():
        if digest(sources / relative) != expected:
            raise ValueError(f'frozen source changed: {relative}')
    sys.path.insert(0, str(sources / 'project_code'))
    flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
    longrun = helpers(root)
    torch.set_num_threads(1)
    if torch.cuda.device_count() < 4:
        raise RuntimeError('this experiment requires four available GPUs')
    source = next(row for row in manifest['cases'] if row['n'] == n)
    model = dict(source['model'], lmax=lmax)
    grid = np.logspace(-3, np.log10(float(lmax)), int(model['qmax']))
    if validation:
        grid = grid[:9]
    # Preserve the original CPU case's disorder sample using only n scalar
    # inputs. H2/H4 and operators are still constructed on the GPU by the
    # existing initializer; CUDA and NumPy seeds alone do not match samples.
    onsite = np.random.RandomState(int(model['seed'])).uniform(
        -float(model['dis']), float(model['dis']), size=n)
    ham = dict(dim=model['dim'], dis_type='random', d=model['dis'], J=model['J'],
               delta=model['delta'], seed=model['seed'], x=0.0, onsite=onsite.tolist())
    target = root / name
    target.mkdir(exist_ok=True)
    if (target / 'progress.jsonl').exists() or (target / 'result.json').exists():
        raise ValueError(f'refusing to overwrite case {target}')
    config = dict(**{k: v for k, v in source.items() if k != 'model'}, model=model,
        gpu_ids=manifest['gpu_ids'], ckpt_step=80, initial_slots=2,
        compression_queue_size=2, solver='dopri5', rtol=1e-6, atol=1e-6,
        grid_mode=manifest['grid_algorithm'], grid_points=len(grid),
        grid_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),
        onsite=onsite.tolist(), onsite_sha256=hashlib.sha256(onsite.tobytes()).hexdigest(),
        initialization='GPU with explicit NumPy-seeded onsite inputs',
        validation_only=validation, cpu_flow_executed=False,
        limit_overridden_from_saved_case=lmax != source['model']['lmax'],
        flow_source_sha256=digest(Path(flow.__file__)),
        python=sys.executable, torch_version=torch.__version__, started_at=time.time())
    write_json(target / 'config.json', config)
    write_json(target / 'status.json', dict(state='starting', pid=os.getpid()))
    started = time.perf_counter()
    final_forward = {}
    try:
        for device in manifest['gpu_ids']:
            # Initialize CUDA and this device's allocator before resetting
            # statistics; device_count() alone does not initialize them.
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        with longrun.ProgressWriter(target, name) as progress:
            def callback(event):
                progress(event)
                if event['phase'] == 'forward_complete':
                    final_forward.update(event)
                    if not event['converged'] and not validation:
                        raise ForwardNotConverged()
            result = None
            try:
                result = flow.flow_imb_memory_pipeline(n, ham, grid, len(grid), model['cutoff'],
                    gpu_ids=manifest['gpu_ids'], t_val=source['t_val'], ckpt_step=80,
                    compression_queue_size=2, segment_slots=2, max_segment_slots=8,
                    adaptive_window=4, rtol=1e-6, atol=1e-6, solver='dopri5',
                    checkpoint_compression='auto', progress_callback=callback)
            except ForwardNotConverged:
                pass
        for device in manifest['gpu_ids']:
            torch.cuda.synchronize(device)
        state = 'complete' if result is not None else 'not_converged'
        report = dict(config=config, state=state, forward=final_forward,
            wall_s=time.perf_counter() - started, full_flow_completed=result is not None,
            peak_allocated_bytes={str(d): torch.cuda.max_memory_allocated(d)
                                  for d in manifest['gpu_ids']})
        if result is not None:
            fields = ('elapsed_s', 'steps_evolved', 'converged', 'flow_time_reached',
                'flow_termination_reason', 'H2_offdiag_max', 'H4_offdiag_max',
                'timing', 'transfers', 'telemetry', 'nfe', 'ode_solves', 'checkpoint_count',
                'checkpoint_cpu_bytes', 'checkpoint_formats', 'checkpoint_writer_metrics',
                'segment_slots_initial', 'segment_slots', 'reverse_batch_sizes',
                'reverse_batch_site_ids', 'reverse_operator_gpu_ids', 'reverse_h_recompute_gpu_rank',
                'reverse_operator_rebalance_history', 'reverse_segment_records',
                'peak_allocated_bytes', 'initialization_metadata', 'gpu_topology')
            report['result'] = {key: result[key] for key in fields}
            finite = all(np.isfinite(np.asarray(result[k])).all().item()
                         for k in ('Density', 'Imbalance', 'H0_diag', 'Hint'))
            report['outputs'] = dict(outputs_finite=finite,
                imbalance=float(result['Imbalance']) if np.isfinite(result['Imbalance']) else None,
                density=[float(v) if np.isfinite(v) else None for v in result['Density']])
            report['summary'] = longrun.summarize(result)
            if not finite:
                state = report['state'] = 'nonfinite_output'
        write_json(target / 'result.json', report)
        write_json(target / 'status.json', dict(state=state, pid=os.getpid(),
            converged=bool(final_forward.get('converged')), wall_s=report['wall_s'],
            completed_at=time.time()))
        return 0 if state in ('complete', 'not_converged') else 1
    except BaseException:
        write_json(target / 'status.json', dict(state='failed', pid=os.getpid(),
            forward=final_forward, elapsed_s=time.perf_counter()-started,
            error=traceback.format_exc(), failed_at=time.time()))
        raise


def report(root, status):
    lines = ['# Hamiltonian 类型与流时间上限测试', '',
        f"状态：{status['state']}。模拟实现已冻结；不重新执行 CPU baseline。", '',
        'random：n=25/36/49，seed=42，初始模型参数取自 test_imb；四张 GPU。',
        '先用上限 1000；未收敛才另起一次上限 3000 的运行，不在运行中延长。',
        '沿用 10000 点正对数网格算法，采样间隔 80；改变上限会改变网格点位置。',
        '未收敛案例在正向完成回调处结束，不执行对角基物理演化和反向阶段。',
        '初始化 H 和算符在 GPU；仅随机 onsite 标量由原 NumPy 种子生成，以匹配既有输入。',
        'linear 使用已有长测作参考；不同日期/预热条件的耗时不作为严格类型加速比。', '',
        '| 案例 | 状态 | H2 收敛 | 终点流时间 | 区间数 | H2 最大非对角元 | 总时间 s |',
        '|---|---|---|---:|---:|---:|---:|']
    for item in status['completed']:
        p = root / item['name'] / 'result.json'
        if not p.exists():
            lines.append(f"| {item['name']} | failed | — | — | — | — | — |")
            continue
        d = json.loads(p.read_text())
        if d['config']['validation_only']:
            continue
        f = d['forward']
        lines.append(f"| {item['name']} | {d['state']} | {f.get('converged')} | "
            f"{f.get('flow_time', 0):.6g} | {f.get('step')} | "
            f"{f.get('h2_offdiag_max', 0):.6g} | {d['wall_s']:.2f} |")
    lines += ['', '详细 NFE、分段时间、压缩/传输、显存数据保存于成功全流程的 result.json。',
              '短小的 harness_validation 仅验证脚本，不用于性能或充分收敛结论。', '']
    (root / 'REPORT.md').write_text('\n'.join(lines))


def waiting_reason(manifest):
    dependency = manifest['after_suite']
    if dependency:
        p = Path(dependency) / 'suite_status.json'
        if not p.exists():
            return 'waiting_for_dependency_status'
        previous = json.loads(p.read_text())
        if previous['state'] not in ('complete', 'failed', 'cancelled'):
            return 'waiting_for_existing_linear_suite'
    probe = subprocess.run(['nvidia-smi', '--id=0,1,2,3',
        '--query-compute-apps=pid,process_name,used_gpu_memory', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=8)
    if probe.returncode:
        return 'waiting_for_gpu_status'
    for line in probe.stdout.splitlines():
        parts = [v.strip() for v in line.split(',')]
        if not parts or not parts[0].isdigit():
            continue
        # This machine has a long-lived, small resident inference service.
        # Do not terminate it or wait forever for its CUDA context to vanish.
        if (len(parts) != 3 or Path(parts[1]).name != 'tritonserver'
                or not parts[2].isdigit() or int(parts[2]) > 1024):
            return 'waiting_for_gpu_processes_to_finish'
    busy = subprocess.run(['nvidia-smi', '--id=0,1,2,3',
        '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=8)
    loads = [v.strip() for v in busy.stdout.splitlines()]
    if busy.returncode or len(loads) != 4 or any(not v.isdigit() for v in loads):
        return 'waiting_for_gpu_utilization_status'
    if any(int(v) > 10 for v in loads):
        return 'waiting_for_gpu_load_to_drop'
    return None


def supervise(args):
    if Path(sys.prefix).name != 'qds_venv_torch':
        raise RuntimeError('activate qds_venv_torch before launching the suite')
    manifest = prepare(args)
    root = args.output.resolve()
    status = dict(state='queued', supervisor_pid=os.getpid(), started_at=time.time(),
        completed=[], active=None, sizes=manifest['sizes'], lmax_values=manifest['lmax_values'])
    def publish():
        status['heartbeat_at'] = time.time()
        write_json(root / 'suite_status.json', status)
        report(root, status)
    publish()
    if args.prepare_only:
        return 0
    def wait_idle():
        idle_observations = 0
        while True:
            reason = waiting_reason(manifest)
            if reason is None:
                idle_observations += 1
                if idle_observations >= 2:
                    break
                reason = 'confirming_gpu_idle'
            else:
                idle_observations = 0
            status.update(state='queued', waiting_reason=reason)
            publish()
            time.sleep(15)
        status.pop('waiting_reason', None)
    def run_case(n, lmax, validation=False):
        wait_idle()
        name = 'harness_validation' if validation else f'n{n}_random_lmax{lmax:g}'
        target = root / name
        target.mkdir()
        command = [sys.executable, '-u', str(root / 'sources/experiment.py'), '--worker',
            '--output', str(root), '--case', name, '--n', str(n), '--lmax', str(lmax)]
        if validation:
            command.append('--validation')
        env = dict(os.environ, PPI_BENCHMARK_REPO=str(ROOT))
        with (target / 'run.log').open('w') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT)
            status.update(state='running', active=dict(name=name, pid=process.pid))
            publish()
            print(f'START {name} pid={process.pid}', flush=True)
            longrun = helpers(root)
            while process.poll() is None:
                publish()
                with (target / 'gpu_metrics.jsonl').open('a') as metrics:
                    metrics.write(json.dumps(longrun.gpu_snapshot('0,1,2,3'))+'\n')
                time.sleep(15)
        status['completed'].append(dict(name=name, returncode=process.returncode,
            completed_at=time.time()))
        status['active'] = None
        if process.returncode:
            status['state'] = 'failed'
        publish()
        print(f'FINISH {name} returncode={process.returncode}', flush=True)
        if process.returncode:
            return None
        return json.loads((target / 'result.json').read_text())
    if run_case(4, manifest['lmax_values'][0], validation=True) is None:
        return 1
    for n in manifest['sizes']:
        for lmax in manifest['lmax_values']:
            measured = run_case(n, lmax)
            if measured is None:
                return 1
            if measured['forward']['converged']:
                break
    status.update(state='complete', completed_at=time.time())
    publish()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--after-suite', type=Path)
    parser.add_argument('--sizes', default='25,36,49')
    parser.add_argument('--lmax-values', default='1000,3000')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--case', help=argparse.SUPPRESS)
    parser.add_argument('--n', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--lmax', type=float, help=argparse.SUPPRESS)
    parser.add_argument('--validation', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.output.resolve(), args.case, args.n, args.lmax, args.validation)
    args.sizes = [int(v) for v in args.sizes.split(',')]
    args.lmax_values = [float(v) for v in args.lmax_values.split(',')]
    if (not args.sizes or any(n < 4 or math.isqrt(n)**2 != n for n in args.sizes)
            or not args.lmax_values or any(not math.isfinite(v) or v <= 1e-3 for v in args.lmax_values)
            or any(b <= a for a, b in zip(args.lmax_values, args.lmax_values[1:]))):
        parser.error('require 2D square sizes and finite increasing flow-time caps')
    return supervise(args)


if __name__ == '__main__':
    raise SystemExit(main())
