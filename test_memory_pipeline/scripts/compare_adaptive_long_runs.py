"""Compare saved long runs; no simulation, CUDA work or CPU baseline.

Timing deltas are observations from different runs, not causal speedups.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median, mean

from analyze_reverse_long_run import ROOT, audit_case


def monitor_middle(path, trim):
    progress = [json.loads(line) for line in path.with_name('progress.jsonl').read_text().splitlines()]
    reverse = [row for row in progress if row['phase'] == 'reverse']
    # Use recorded completion timestamps to select a central monitoring window.
    # This excludes startup/drain without equating host time to CUDA event time.
    start, end = reverse[trim-1]['recorded_at'], reverse[-trim-1]['recorded_at']
    status = json.loads(path.with_name('status.json').read_text())
    samples = [json.loads(line) for line in path.with_name('gpu_metrics.jsonl').read_text().splitlines()]
    samples = [s for s in samples if start <= s['timestamp'] <= end]
    by_gpu, other_processes, errors = {}, set(), []
    for sample in samples:
        errors += [sample[key] for key in sample if key.endswith('_error')]
        for row in csv.reader(sample.get('devices', [])[1:], skipinitialspace=True):
            gpu = int(row[0])
            by_gpu.setdefault(gpu, []).append([float(row[i].split()[0]) for i in (2, 3, 5, 6, 7, 8)])
        for row in csv.reader(sample.get('processes', [])[1:], skipinitialspace=True):
            if int(row[1]) != status['pid']:
                other_processes.add((int(row[1]), row[2]))
    keys = ('utilization_pct', 'memory_utilization_pct', 'sm_clock_mhz',
            'memory_clock_mhz', 'power_w', 'temperature_c')
    return dict(samples=len(samples), errors=errors,
        other_processes=[dict(pid=pid, name=name) for pid,name in sorted(other_processes)],
        devices={gpu: {key: dict(min=min(row[i] for row in rows),
            median=median(row[i] for row in rows), max=max(row[i] for row in rows))
            for i,key in enumerate(keys)} for gpu,rows in by_gpu.items()},
        caveat='15-second device snapshots, not per-process activity or SM occupancy')


def compare_case(old_path, new_path):
    old, old_audit = audit_case(old_path)
    new, new_audit = audit_case(new_path)
    ignored = {'started_at', 'flow_source_sha256', 'scheduling_source_sha256'}
    config_keys = (set(old['config']) | set(new['config'])) - ignored
    assert all(old['config'].get(k) == new['config'].get(k) for k in config_keys)
    a, b = old['result'], new['result']
    for key in ('steps_evolved', 'flow_time_reached', 'nfe', 'ode_solves',
                'checkpoint_formats', 'checkpoint_cpu_bytes'):
        assert a[key] == b[key], key
    ar, br = a['reverse_segment_records'], b['reverse_segment_records']
    assert len(ar) == len(br)
    for left,right in zip(ar,br):
        for key in ('start_step','end_step','reverse_start_l','reverse_end_l','reverse_intervals'):
            assert left[key] == right[key], (right['index'],key)
    trim = new['summary']['definitions']['trim_segments_each_end']
    middle = br[trim:-trim]
    changes = {}
    for label, before, after in [
            ('total',old['wall_s'],new['wall_s']),
            *[(key,a['timing'][key],b['timing'][key])
              for key in ('forward_joint_s','backward_pipeline_s')]]:
        changes[label] = dict(old_s=before, new_s=after,
            observed_change_pct=100*(after/before-1))
    counts = Counter(row['reason'] for row in b['reverse_operator_rebalance_history'])
    return dict(n=new['config']['n'], comparable_inputs=True, changes=changes,
        old=old_audit, new=new_audit,
        current_middle_mean_s=dict(
            r_full_cycle=mean(r['h_gpu_cycle_s'] for r in middle),
            h_recompute=mean(r['h_recompute_gpu_s'] for r in middle),
            operator_by_gpu=[mean(r['consumer_gpu_compute_s'][i] for r in middle) for i in range(4)]),
        current_after_segment32_credit_host_s=sum(r['producer_credit_wait_s'] for r in br[32:-trim]),
        decision_reasons=dict(counts),
        new_rendezvous=b['telemetry']['rebalance_rendezvous'],
        middle_gpu_monitor=monitor_middle(new_path,trim),
        observable_changes=dict(imbalance_abs=abs(new['outputs']['imbalance']-old['outputs']['imbalance']),
            density_max_abs=max(abs(x-y) for x,y in zip(new['outputs']['density'],old['outputs']['density']))),
        per_segment_rhs_per_reverse_interval=sorted({count/r['reverse_intervals']
            for r in br if r['reverse_intervals'] for count in r['consumer_gpu_nfe']}),
        caveat='One run per version and size; GPU1 slowdown did not recur in new n36 run.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old',type=Path,default=ROOT/'test_memory_pipeline/results/reverse_long_20260926_full')
    parser.add_argument('--new',type=Path,default=ROOT/'test_memory_pipeline/results/reverse_allgpu_20260927_full')
    args=parser.parse_args()
    for root in (args.old,args.new):
        suite=json.loads((root/'suite_status.json').read_text())
        assert suite['state']=='complete' and all(case['returncode']==0 for case in suite['completed'])
    report = dict(cases=[compare_case(args.old/f'n{n}_4gpu_slots2/result.json',
        args.new/f'n{n}_4gpu_slots2/result.json') for n in (25,36)])
    out=args.new/'analysis/comparison.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for case in report['cases']:
        print(json.dumps(dict(n=case['n'],changes=case['changes'],
            middle_s=case['current_middle_mean_s'],monitor=case['middle_gpu_monitor']),indent=2))
    print(f'Wrote {out}')


if __name__=='__main__':
    main()
