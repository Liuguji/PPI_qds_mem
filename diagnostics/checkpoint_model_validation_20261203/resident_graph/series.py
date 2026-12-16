"""Seal prefix predictions and compare a full resident Graph holdout to recorded outputs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics

import numpy as np


HERE = Path(__file__).resolve().parent
SCHEDULE = [('r81a',81), ('r241a',241), ('r241b',241), ('r81b',81)]
ARRAY_KEYS = ('dl_list', 'Density', 'Imbalance', 'Hint', 'H0_diag')
TARGET = 6177


def read(path):
    return json.loads(path.read_text())


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def differences(actual, reference):
    with np.load(actual/'arrays.npz') as lhs, np.load(reference/'arrays.npz') as rhs:
        assert set(lhs.files) == set(ARRAY_KEYS) and set(ARRAY_KEYS) <= set(rhs.files)
        assert np.array_equal(lhs['dl_list'], rhs['dl_list'])
        deltas = {}
        for k in ARRAY_KEYS:
            assert lhs[k].shape == rhs[k].shape
            delta = float(np.max(np.abs(lhs[k].astype(np.float64) - rhs[k])))
            assert delta <= 1.e-5, (k, delta)
            deltas[k] = delta
        return deltas


def verify_actual(raw, reference):
    eager = read(reference/'result.json')
    for key in ('ode_solves', 'nfe', 'flow_time_reached', 'converged'):
        assert raw[key] == eager[key], (key, raw[key], eager[key])
    assert raw['joint_trial_graph_ranks'] == dict(forward_joint=[0], backward_joint=[0])
    assert min(raw['completed_trial_replays'].values()) >= raw['steps_evolved']


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--resident-tools', type=Path, required=True)
    cli.add_argument('--eager-runs', type=Path, required=True)
    cli.add_argument('--original-graph', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    spec = importlib.util.spec_from_file_location('baseline_sampling', args.resident_tools/'series.py')
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.HERE = HERE
    assert os.environ['CUDA_VISIBLE_DEVICES'] == baseline.GPU
    out = args.out
    out.mkdir()
    opts = dict(root=args.root, host_driver=args.resident_tools/'resident.py', out=out, mode='resident')
    protocol = dict(created=baseline.stamp(), target=TARGET, gpu=baseline.GPU, group_width=40,
                    k=1, schedule=SCHEDULE, archive_frame_bytes=4*(25**2+25**4),
                    capture_state_cap_mib=80, process_allocator_cap_gib=16,
                    estimated_reserved_gib_before_any_measurement=9.005+3.330,
                    min_free_gib=18, comparison_atol=1e-5,
                    estimator='Secant of the median measured at each prefix; memory separates archive and workspace.',
                    prefix_and_holdout_reference=str(args.eager_runs),
                    second_holdout_reference=str(args.original_graph))
    baseline.save(out/'protocol.json', protocol)
    runs = {}
    deltas = {}
    for name, intervals in SCHEDULE:
        raw = baseline.run(**opts, name=name, intervals=intervals)
        verify_actual(raw, args.eager_runs/name)
        deltas[name] = differences(out/name, args.eager_runs/name)
        runs[name] = raw
    forecast = dict(created=baseline.stamp(), target=TARGET, protocol_sha256=checksum(out/'protocol.json'),
                    prefix_max_abs_vs_eager=deltas, phases={})
    for field in baseline.FIELDS:
        medians = {m:statistics.median(baseline.phase(runs[name], field) for name, steps in SCHEDULE if m == steps)
                   for m in (81,241)}
        slope = (medians[241]-medians[81])/160
        intercept = medians[81]-slope*81
        forecast['phases'][field] = dict(median_prefix_s=medians, intercept_s=intercept,
                                         seconds_per_interval=slope, predicted_s=intercept+slope*TARGET)
    extras = [r['peak_allocated_bytes'] - r['checkpoint_gpu_bytes'] for r in runs.values()]
    forecast['allocated_bytes_estimate'] = (TARGET+1)*protocol['archive_frame_bytes'] + max(extras)
    baseline.save(out/'forecast.json', forecast)
    print('SEALED', checksum(out/'forecast.json'), forecast['phases']['wall_s']['predicted_s'], flush=True)
    full = baseline.run(**opts, name='full', intervals=TARGET)
    verify_actual(full, args.eager_runs/'full')
    assert full['converged']
    high = read(args.original_graph/'result.json')
    assert high['converged'] == full['converged'] and high['steps_evolved'] == full['steps_evolved']
    assert all(high['nfe'][k] == full['nfe'][k] for k in ('forward_joint','backward_joint'))
    outcome = dict(completed=baseline.stamp(), forecast_sha256=checksum(out/'forecast.json'), phases={},
                   max_abs_vs_resident_eager=differences(out/'full',args.eager_runs/'full'),
                   max_abs_vs_original_graph=differences(out/'full',args.original_graph),
                   peak_allocated_prediction=forecast['allocated_bytes_estimate'],
                   peak_allocated_actual=full['peak_allocated_bytes'])
    for field in baseline.FIELDS:
        observed = baseline.phase(full,field)
        predicted = forecast['phases'][field]['predicted_s']
        outcome['phases'][field] = dict(observed_s=observed, predicted_s=predicted,
                                        signed_error_percent=100*(predicted/observed-1))
    baseline.save(out/'verification.json',outcome)
    print('VERIFIED', json.dumps(outcome), flush=True)


if __name__ == '__main__':
    main()
