"""Run the experimental GPU pipeline with exactly the parameters in test_imb CPU JSON.

This script never runs the CPU baseline. Without --run it only prints a plan.
"""
from __future__ import annotations
import argparse, hashlib, importlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
import numpy as np
import torch
from models.models import hamiltonian
flow = importlib.import_module('core.diag_routines.spinless_fermion copy')


def find_cpu_results(root: Path, selector: str | None):
    files = sorted(root.glob('dim_2/**/cutoff_0.001/*.json'))
    if selector:
        files = [p for p in files if selector in str(p)]
    return files


def read_case(path: Path):
    data = json.loads(path.read_text())
    if 'branch_0' not in data:
        raise ValueError(f'{path} is not a branch_0 CPU result')
    c = data['config']; b = data['branch_0']
    required = ('L', 'dim', 'dis_type', 'dis', 'J', 'delta', 'seed', 'lmax', 'qmax', 'cutoff')
    if any(k not in c for k in required):
        raise ValueError(f'{path} lacks one of {required}')
    c = {k: c[k] for k in required}
    c['t_val'] = float(b.get('t_val', 0.0))
    return c, b


def build_case(c):
    n = int(c['L']) ** int(c['dim'])
    os.environ['PYFLOW_SEED'] = str(c['seed'])
    ham = hamiltonian('spinless fermion', c['dis_type'], intr=True)
    ham.build(n, int(c['dim']), float(c['dis']), float(c['J']), x=0.0, delta=float(c['delta']))
    dl = np.logspace(np.log10(0.001), np.log10(float(c['lmax'])), int(c['qmax']), endpoint=True, base=10)
    return n, ham, dl


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cpu-root', type=Path, default=ROOT / 'test_imb/datas/cpu_0')
    ap.add_argument('--select', help='substring filter, e.g. L_2/dis_type_linear')
    ap.add_argument('--gpu-ids', default='0,1')
    ap.add_argument('--ckpt-step', type=int, default=80)
    ap.add_argument('--batch-size', type=int)
    ap.add_argument('--solver', choices=('dopri5', 'rk4'), default='dopri5')
    ap.add_argument('--reverse-max-step', type=float)
    ap.add_argument('--replay-max-points', type=int, default=1024)
    ap.add_argument('--diagnostics', action='store_true')
    ap.add_argument('--run', action='store_true', help='actually run GPU cases; omitted means plan only')
    ap.add_argument('--limit', type=int, help='maximum number of selected cases')
    ap.add_argument('--output', type=Path, default=ROOT / 'test_memory_pipeline/results/existing_cpu_comparison.json')
    a = ap.parse_args()
    files = find_cpu_results(a.cpu_root, a.select)
    if a.limit is not None: files = files[:max(0, a.limit)]
    if not files:
        ap.error('no CPU branch_0 JSON files matched')
    cases = []
    for path in files:
        c, cpu = read_case(path)
        cases.append(dict(source=str(path.relative_to(ROOT)), config=c,
                          cpu_elapsed_s=cpu['elapsed_s'], cpu_steps=cpu['steps_evolved'],
                          cpu_imbalance=cpu['imbalance'], cpu_peak_memory_bytes=cpu['peak_memory_bytes']))
    print(f'发现 {len(cases)} 个 CPU branch_0 结果；本脚本默认只生成计划。')
    for i, case in enumerate(cases):
        c = case['config']; print(f"[{i}] {case['source']} | n={int(c['L'])**int(c['dim'])} {c['dis_type']} | CPU={case['cpu_elapsed_s']:.3f}s")
    if not a.run:
        print('未执行 GPU。添加 --run 才会启动当前 flow_imb_memory_pipeline。')
        return
    ids = tuple(int(x.strip()) for x in a.gpu_ids.split(','))
    if len(ids) not in (1, 2) or not torch.cuda.is_available(): ap.error('one or two CUDA GPUs are required')
    rows = []
    for i, case in enumerate(cases):
        c = case['config']; n, ham, dl = build_case(c)
        kwargs = dict(t_val=c['t_val'], ckpt_step=a.ckpt_step, batch_size=a.batch_size or n,
                      gpu_ids=ids, solver=a.solver, reverse_max_step=a.reverse_max_step,
                      replay_max_points=a.replay_max_points, diagnostics=a.diagnostics)
        print(f'[{i + 1}/{len(cases)}] GPU start: {case["source"]}', flush=True)
        t0 = time.perf_counter(); out = flow.flow_imb_memory_pipeline(n, ham, dl, c['qmax'], c['cutoff'], **kwargs)
        row = dict(case)
        row['gpu'] = {k: out.get(k) for k in ('elapsed_s','steps_evolved','Imbalance','checkpoint_count',
                       'checkpoint_cpu_bytes','checkpoint_gpu_bytes','peak_allocated_bytes','current_allocated_bytes',
                       'peak_memory_bytes','timing','solver','substeps','reverse_max_step','replay_steps',
                       'H2_offdiag_max','H4_offdiag_max','converged','diagnostics')}
        row['gpu_wall_s'] = time.perf_counter() - t0
        row['speedup_cpu_over_gpu'] = case['cpu_elapsed_s'] / row['gpu']['elapsed_s']
        row['imbalance_abs_difference'] = abs(case['cpu_imbalance'] - row['gpu']['Imbalance'])
        rows.append(row)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(dict(mode='gpu_run_against_existing_cpu', cases=rows), indent=2) + '\n')
        print(f"    GPU={row['gpu']['elapsed_s']:.3f}s speedup={row['speedup_cpu_over_gpu']:.2f}x I diff={row['imbalance_abs_difference']:.3g}")
    print(f'结果已写入 {a.output}')

if __name__ == '__main__': main()
