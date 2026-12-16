"""Audit measured pairs and write a descriptive summary using only the standard library."""
import argparse
import ast
import csv
import hashlib
import json
import math
import statistics
import struct
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from run_pairs import fingerprint, source_manifest


def compare_arrays(left, right):
    errors = {}
    with zipfile.ZipFile(left) as a, zipfile.ZipFile(right) as b:
        assert set(a.namelist()) == set(b.namelist()) and len(a.namelist()) == 7
        for key in a.namelist():
            one, two = a.read(key), b.read(key)
            if one == two:
                errors[key.removesuffix('.npy')] = dict(bitwise_equal=True, max_abs_diff=0.0)
                continue
            arrays = []
            for value in (one, two):
                assert value.startswith(b'\x93NUMPY\x01')
                length = struct.unpack('<H', value[8:10])[0]
                header = ast.literal_eval(value[10:10 + length].decode('latin-1'))
                data = memoryview(value)[10 + length:]
                arrays.append((header, data))
            (head1, d1), (head2, d2) = arrays
            assert head1 == head2 and len(d1) == len(d2)
            fmt = {'<f4': '<f', '<f8': '<d', '<i4': '<i', '<i8': '<q'}[head1['descr']]
            diff = max(abs(x[0] - y[0]) for x, y in zip(struct.iter_unpack(fmt, d1), struct.iter_unpack(fmt, d2)))
            assert math.isfinite(diff)
            errors[key.removesuffix('.npy')] = dict(bitwise_equal=False, max_abs_diff=diff)
    return errors


def clock_samples(samples, gpu, measured):
    # The lab nvidia-smi CSV uses the host's UTC timezone.
    start, end = (datetime.fromisoformat(measured[k]) for k in ('start_utc', 'end_utc'))
    window = [s for s in samples if int(s['index']) == gpu and start <= s['utc'] <= end]
    assert window, 'No overlapping GPU telemetry; check the nvidia-smi timestamp timezone.'
    mhz = [int(s['clocks.current.sm [MHz]']) for s in window]
    mem = [int(s['clocks.current.memory [MHz]']) for s in window]
    watts = [float(s['power.draw [W]']) for s in window]
    return dict(sample_count=len(window), sm_clock_mhz_min_median_max=[min(mhz), statistics.median(mhz), max(mhz)],
                mem_clock_mhz_range=[min(mem), max(mem)], power_w_median=statistics.median(watts))


def main(root):
    output = root / 'raw'
    assert json.loads((output / 'completed.json').read_text())['completed']
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['fingerprint'] == fingerprint(source_manifest(root.parents[1]))
    assert manifest['runner_sha256'] == hashlib.sha256((root / 'run_pairs.py').read_bytes()).hexdigest()
    with (output / 'gpu_telemetry.csv').open() as f:
        samples = list(csv.DictReader(f, skipinitialspace=True))
    for row in samples:
        row['utc'] = datetime.strptime(row['timestamp'], '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc)
    pairs = []
    for i in range(4):
        folder = output / f'gpu{i}'
        perf = {}
        recorded = []
        for variant in ['off', 'on']:
            record = json.loads((folder / 'paired' / variant / 'metrics.json').read_text())
            warmup = json.loads((folder / 'warmup' / variant / 'metrics.json').read_text())
            enabled = variant == 'on'
            assert warmup['warmup'] and record['steps_evolved'] == 80 and record['checkpoint_count'] == 3
            assert record['gpu_uuid'] == manifest['gpu_inventory'][i][1]
            assert set([record['optimization_config']['stage_sum_fused'], record['optimization_effective']['stage_sum_fused']]) == {enabled}
            assert (warmup['verified_fused_calls']['performed'] > 0) == enabled
            perf[variant] = dict(pipeline_s=record['timing']['total_s'], call_wall_s=record['wall_s'],
                forward_s=record['timing']['forward_joint_s'], backward_s=record['timing']['backward_pipeline_s'],
                peak_allocated_gib=record['peak_allocated_bytes'] / 2**30, peak_reserved_gib=record['peak_reserved_bytes'] / 2**30,
                warmup_fused_calls=warmup['verified_fused_calls'], **clock_samples(samples, i, record))
            recorded.append(record)
        off, on = recorded
        for k in ('hamiltonian', 'requested', 'nfe', 'ode_solves', 'steps_evolved', 'ode_backend', 'rhs_backend', 'checkpoint_cpu_bytes', 'gpu_uuid'):
            assert off[k] == on[k], f'GPU {i}: {k} differs'
        for cfg in ('optimization_config', 'optimization_effective'):
            assert {k for k in off[cfg] if off[cfg][k] != on[cfg][k]} == {'stage_sum_fused'}
        first = 'on' if i % 2 == 0 else 'off'
        assert (on['start_utc'] < off['start_utc']) == (first == 'on')
        errors = compare_arrays(folder/'paired'/'on'/'arrays.npz', folder/'paired'/'off'/'arrays.npz')
        off_s, on_s = (perf[v]['pipeline_s'] for v in ('off', 'on'))
        pairs.append(dict(gpu=i, first=first, **perf, nfe=on['nfe'], ode_solves=on['ode_solves'],
                          array_agreement=errors, speedup=off_s / on_s, time_saved_pct=100 * (1 - on_s / off_s)))
    ratios = [p['speedup'] for p in pairs]
    saving = [p['time_saved_pct'] for p in pairs]
    summary = dict(pairs=pairs, median_within_gpu_speedup=statistics.median(ratios),
                   minmax_within_gpu_speedup=[min(ratios), max(ratios)],
                   median_within_gpu_time_saved_pct=statistics.median(saving),
                   all_seven_outputs_bitwise_equal=all(m['bitwise_equal'] for p in pairs for m in p['array_agreement'].values()))
    (root/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    for p in pairs:
        print(f"GPU {p['gpu']} ({p['first']} first) off={p['off']['pipeline_s']:.3f} on={p['on']['pipeline_s']:.3f} s {p['speedup']:.4f}x")
    print('Median paired speedup', summary['median_within_gpu_speedup'])
    print('All bitwise identical:', summary['all_seven_outputs_bitwise_equal'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', type=Path, default=Path(__file__).resolve().parent)
    main(parser.parse_args().experiment_dir.resolve())
