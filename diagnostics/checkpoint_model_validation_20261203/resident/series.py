"""Collect resident-prefix calibration, seal a forecast, then evaluate it once."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
GPU = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
FIELDS = ('wall_s', 'forward_joint_s', 'backward_pipeline_s')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def guard():
    cmd = ['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits']
    lines = subprocess.check_output(cmd, text=True).splitlines()
    if any(row.split(',')[0].strip() == GPU for row in lines):
        raise RuntimeError('Selected GPU is occupied')


def run(root, host_driver, out, name, mode, intervals):
    guard()
    folder = out/name
    cmd = [sys.executable, '-u', str(HERE/'resident.py'), '--root', str(root), '--host-driver', str(host_driver),
           '--mode', mode, '--intervals', str(intervals), '--out', str(folder)]
    query = ['nvidia-smi', '-i', GPU, '--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw',
             '--format=csv,noheader,nounits']
    samples = []
    with (out/(name+'.log')).open('x') as log, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as child:
        while child.poll() is None:
            if (folder/'measuring').exists():
                row = subprocess.check_output(query, text=True).strip()
                samples.append([float(v.strip()) for v in row.split(',')])
            try:
                child.wait(2)
            except subprocess.TimeoutExpired:
                pass
        if child.returncode:
            raise RuntimeError(str(out/(name+'.log')) + ' failed')
    save(folder/'gpu_samples.json', dict(columns=['gpu_util_pct', 'memory_util_pct','device_mib','watts'], rows=samples))
    raw = json.loads((folder/'result.json').read_text())
    print(name, raw['wall_s'], raw['peak_allocated_bytes'], flush=True)
    return raw


def difference(lhs, rhs):
    with np.load(lhs/'arrays.npz') as a, np.load(rhs/'arrays.npz') as b:
        assert set(a.files) == set(b.files)
        assert np.array_equal(a['dl_list'], b['dl_list'])
        return {k:float(np.max(np.abs(a[k].astype('float64')-b[k]))) for k in a.files}


def phase(run, field):
    return run['wall_s'] if field == 'wall_s' else run['timing'][field]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', required=True, type=Path)
    cli.add_argument('--host-driver', required=True, type=Path)
    cli.add_argument('--full-reference', required=True, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    out = args.out
    out.mkdir()
    protocol = dict(target=6177, cap_bytes=12*2**30, gpu=GPU, created=stamp(),
                    prefixes=[81,241],
                    schedule=['r81a','h81','h241','r241a','r241b','r81b'],
                    estimation='For each mode and field, fit the secant through median prefix times',
                    full_forecast_validation='resident on the same physical GPU',
                    measurement_fields=FIELDS, error_budget_density_imbalance=1e-5)
    save(out/'protocol.json', protocol)
    runs = {}
    for name in protocol['schedule']:
        mode = 'resident' if name[0] == 'r' else 'host'
        intervals = 81 if '81' in name else 241
        runs[name] = run(args.root, args.host_driver, out, name, mode, intervals)
    prefix_deltas = {name:difference(out/('h81' if '81' in name else 'h241'),out/name)
                     for name in runs if name.startswith('r')}
    assert max(v for d in prefix_deltas.values() for v in d.values()) <= 1e-5
    protocol_digest = hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest()
    forecast = dict(created=stamp(), target=6177, protocol_sha256=protocol_digest, prefix_max_abs=prefix_deltas, modes={})
    for mode in ('host','resident'):
        medians = {}
        phases = {}
        for field in FIELDS:
            for m in (81,241):
                vals = [phase(r,field) for r in runs.values() if r['mode'] == mode and r['steps_evolved'] == m]
                medians[m] = statistics.median(vals)
            a = (medians[241] - medians[81]) / 160
            b = medians[81] - 81*a
            phases[field] = dict(prefix_median=dict(medians), seconds_per_interval=a,
                                 intercept_s=b, predicted=b + 6177*a)
        forecast['modes'][mode] = phases
    save(out/'forecast.json', forecast)
    fdigest = hashlib.sha256((out/'forecast.json').read_bytes()).hexdigest()
    print('PREDICTION', fdigest, {m:s['wall_s']['predicted'] for m,s in forecast['modes'].items()},flush=True)
    full = run(args.root, args.host_driver, out, 'full', 'resident', 6177)
    ref = json.loads((args.full_reference/'result.json').read_text())
    assert full['converged'] and full['flow_time_reached'] == ref['flow_time_reached']
    assert all(full['nfe'][s] == ref['nfe'][s] for s in ('forward_joint','backward_joint'))
    delta = difference(args.full_reference,out/'full')
    assert all(delta[k] <= 1e-5 for k in delta)
    verification = dict(completed=stamp(), forecast_sha256=fdigest, max_abs_vs_production_k2=delta, phases={})
    for f in FIELDS:
        observed = phase(full, f)
        predicted = forecast['modes']['resident'][f]['predicted']
        verification['phases'][f] = dict(observed_s=observed,predicted_s=predicted,
                                         signed_error_percent=100*(predicted/observed-1))
    save(out/'verification.json', verification)
    print('VERIFIED', json.dumps(verification),flush=True)


if __name__ == '__main__':
    main()
