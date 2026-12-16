"""Summarize holdout errors, resource usage, and constrained choices from saved JSON."""
import json
from pathlib import Path


def main():
    root = Path(__file__).parent / 'raw'
    load = lambda name: json.loads((root / name).read_text())
    plan = load('forecast.json')
    hold = load('holdout_summary.json')
    rows = {}
    for case in hold['results']:
        r = load(f'hold_{case}.json')
        pred = plan['plans']['400'][case]
        rows[case] = {
            'predicted_s': pred['wall_s'], 'measured_s': r['wall_s'],
            'signed_pct': 100 * (pred['wall_s']/r['wall_s']-1),
            'forward_measured_s': r['timing']['forward_joint_s'],
            'backward_measured_s': r['timing']['backward_pipeline_s'],
            'archive_mib': r['checkpoint_cpu_bytes']/2**20,
            'archive_and_pinned_mib': r['host_archive_and_pinned']/2**20,
            'extra_cpu_codec_queue_mib': r['compression_cpu_pending_peak_bytes']/2**20,
            'gpu_allocated_peak_mib': [v/2**20 for v in r['peak_allocated']],
            'cpu_cores_avg': r['cpu_cores_avg'],
            'gpu_busy_pct': [v[0] for v in r['gpu_sample_means']],
            'd2h_mib': r['transfers']['d2h_bytes']/2**20,
            'h2d_mib': r['transfers']['h2d_bytes']/2**20,
            'd2d_mib': r['transfers']['d2d_bytes']/2**20,
            'd2d_event_s': r['timing']['d2d_copy_gpu_s'],
            'exposed_h2d_ms': 1000*r['exposed_h2d_s'],
            'h_replay_event_s': r['timing']['h_recompute_gpu_s'],
            'consumer_compute_gpu_s': r['consumer_compute_s'],
        }
    outcomes = {}
    for cap in plan['budgets']['400']:
        candidates = [k for k in rows if rows[k]['archive_and_pinned_mib']*2**20<=cap and
                      max(rows[k]['gpu_allocated_peak_mib'])*2**20 <= plan['gpu_allocated_cap_per_card']]
        winner = min(candidates, key=lambda k: rows[k]['measured_s'])
        chosen = plan['picks']['400'][str(cap)]
        outcomes[cap] = dict(planner=chosen, measured=winner,
            feasible=chosen in candidates,
            regret_pct=100*(rows[chosen]['measured_s']/rows[winner]['measured_s']-1))
    summary = dict(rows=rows, budget_outcomes=outcomes,
        mean_absolute_pct=sum(abs(v['signed_pct']) for v in rows.values())/len(rows),
        max_output_differences=hold['accuracy'])
    single_files = list(root.glob('single_*.json'))
    single_files = [p for p in single_files if p.name != 'single_delta.json']
    if single_files:
        solo=load(single_files[0].name)
        two=rows[solo['case']]
        summary['matched_single_gpu'] = {
            'case':solo['case'],'single_s':solo['wall_s'],'two_s':two['measured_s'],
            'two_vs_single_elapsed_ratio':two['measured_s']/solo['wall_s'],
            'single_gpu_busy_pct':solo['gpu_sample_means'][0][0],
            'single_cpu_cores_avg':solo['cpu_cores_avg'],'max_abs':load('single_delta.json')}
    (root.parent/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
