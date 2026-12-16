"""Audit completed long-run records and plot measured segment intervals.

Reads saved JSON only. No GPU work, simulation, or CPU baseline is executed.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]


def audit_case(path):
    data = json.loads(path.read_text())
    result, summary = data['result'], data['summary']
    rows = result['reverse_segment_records']
    status = json.loads(path.with_name('status.json').read_text())
    progress = [json.loads(line) for line in path.with_name('progress.jsonl').read_text().splitlines()]
    completed = [item for item in progress if item['phase'] == 'reverse']
    assert status['state'] == 'complete'
    assert [row['index'] for row in rows] == list(range(len(rows)))
    assert len(rows) == result['telemetry']['producer_completed'] == result['telemetry']['consumer_completed']
    assert [item['record']['index'] for item in completed] == list(range(len(rows)))
    for item, row in zip(completed, rows):
        assert item['record'] == row, f'progress/result disagreement at {row["index"]}'
    n = data['config']['n']
    assert all(sum(row['operator_batch_sizes']) == n for row in rows)
    assert sorted(sum(result['reverse_batch_site_ids'], [])) == list(range(n))
    if rows and 'consumer_gpu_nfe' in rows[0]:
        assert sum(sum(row['consumer_gpu_nfe']) for row in rows) == result['nfe']['backward_joint']
        assert sum(row['recompute_nfe'] for row in rows) == result['nfe']['recompute_h']
    events = result['telemetry']['rebalance_rendezvous']
    r_gap = sum(row['r_between_segments_gpu_s'] for row in rows)
    r_gate = sum(row['producer_scheduling_wait_s'] for row in rows)
    expected_imbalance = 2 * ((n + 1) // 2) / n
    observed = data['outputs']['imbalance']
    density_error = max(abs(v - float(i % 2 == 0)) for i, v in enumerate(data['outputs']['density']))
    detail = dict(n=n, completed_at=datetime.fromtimestamp(status['completed_at'], ZoneInfo('Asia/Shanghai')).isoformat(),
        wall_s=data['wall_s'], timing=result['timing'], steps=result['steps_evolved'],
        segment_count=len(rows), converged=result['converged'], H2_offdiag_max=result['H2_offdiag_max'],
        H4_offdiag_max=result['H4_offdiag_max'], flow_time_reached=result['flow_time_reached'],
        all_r_gap_s=r_gap, all_r_migration_gate_host_s=r_gate,
        r_gate_over_reverse_wall=r_gate / result['timing']['backward_pipeline_s'],
        all_r_credit_host_s=sum(row['producer_credit_wait_s'] for row in rows),
        migration_requests=len(events), migrations_applied=sum(event['moved'] for event in events),
        canceled_migration_following_r_gap_s=sum(rows[event['boundary'] + 1]['r_between_segments_gpu_s']
            for event in events if not event['moved'] and event['boundary'] + 1 < len(rows)),
        slots=[result['telemetry']['segment_slots_initial']] + [e['new'] for e in result['telemetry']['segment_slot_changes']],
        nfe_per_solve={key: result['nfe'][key] / result['ode_solves'][key] for key in result['nfe']},
        middle=summary['middle'], middle_without_migration=summary['middle_without_migration'],
        window_summaries=summary['windows'], outputs_finite=data['outputs']['outputs_finite'],
        t_zero_observable_sanity=dict(expected_imbalance=expected_imbalance, observed=observed,
            imbalance_abs_error=abs(observed-expected_imbalance), density_max_abs_error=density_error)
            if data['config']['t_val'] == 0 else None,
        provenance=dict(source=str(path.relative_to(ROOT)), source_sha256=data['config']['flow_source_sha256'],
                        config=data['config'], checks='segment completeness, progress equality, site conservation'))
    # These windows label the particular GPU1 slowdown in the September 26
    # run. Do not mislabel the same indices of a later, stable run as recovery.
    if n == 36 and 'reverse_operator_scheduling_policy' not in result:
        def period(lo, hi):
            sample = rows[lo:hi+1]
            work = sum(r['consumer_gpu_compute_s'][1] for r in sample)
            gap = sum(r['consumer_gpu_between_segments_gpu_s'][1] + r['consumer_gpu_data_wait_s'][1] for r in sample)
            return dict(first_segment=lo+1, last_segment=hi+1,
                gpu1_compute_mean_s=work / len(sample), gpu1_gap_fraction=gap/(work+gap),
                layouts=sorted({tuple(r['operator_batch_sizes']) for r in sample}))
        detail['gpu1_periods'] = dict(before_slowdown=period(34,38), slowed_same_batch=period(39,42),
            one_operator_slow=period(54,60), one_operator_recovered=period(62,71))
        detail['migration_boundary_r_gaps'] = [dict(next_segment=e['boundary']+2,
            r_gap_s=rows[e['boundary']+1]['r_between_segments_gpu_s'], moved=e['moved'])
            for e in events if e['boundary'] + 1 < len(rows)]
    return data, detail


def plot_case(data, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    # The framework's bundled font is subsetted to its figure labels.
    # Prefer the full cached font for this report's additional Chinese text.
    font = Path.home() / '.cache/ppi-framework-fonts/NotoSansSC-variable.ttf'
    if not font.exists():
        font = ROOT / 'test_memory_pipeline/scripts/fonts/PPIFrameworkSC-Regular.ttf'
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
        'axes.unicode_minus': False, 'font.size': 10, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    r = data['result']; rows = r['reverse_segment_records']; n=data['config']['n']
    x = [row['index']+1 for row in rows]
    colors = ['#c46a26', '#3478ad', '#518a62', '#916dad']
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout='constrained')
    axes[0].plot(x, [row['h_gpu_cycle_s'] for row in rows], color=colors[0], label='R：解压 + H重算 + 本卡算符', lw=1.6)
    for rank in range(1,4):
        axes[0].plot(x, [row['consumer_gpu_compute_s'][rank] for row in rows],
                     color=colors[rank], label=f'GPU{rank}：算符计算区间', lw=1.4)
    axes[0].set_ylabel('每段设备区间（秒）')
    axes[0].legend(loc='upper left', ncol=2, fontsize=9)
    axes[1].bar(x, [row['r_between_segments_gpu_s'] for row in rows],
                color='#d6dce4', label='R段间设备空隙')
    axes[1].plot(x, [row['producer_scheduling_wait_s'] for row in rows],
                color='#b45858', label='主机等待迁移边界', lw=1.2)
    axes[1].plot(x, [row['producer_credit_wait_s'] for row in rows],
                color='#3478ad', label='主机等待段额度', lw=1.2)
    axes[1].set_ylabel('等待时间（秒）')
    axes[1].legend(loc='upper left', ncol=3, fontsize=9)
    for rank in range(4):
        axes[2].step(x, [row['operator_batch_sizes'][rank] for row in rows], where='post',
                     color=colors[rank], label='R' if rank==0 else f'GPU{rank}', lw=1.5)
    axes[2].set_ylabel('本卡算符数')
    axes[2].set_xlabel('反向段序号（从1开始，流时间递减）')
    axes[2].legend(loc='upper left', ncol=4, fontsize=9)
    trim = data['summary']['definitions']['trim_segments_each_end']
    for ax in axes:
        ax.axvspan(.5, trim+.5, color='#e6eaf0', alpha=.35, zorder=-2)
        ax.axvspan(len(rows)-trim+.5, len(rows)+.5, color='#e6eaf0', alpha=.35, zorder=-2)
        ax.grid(axis='y', alpha=.17)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlim(.5,len(rows)+.5)
    fig.suptitle(f'n={n} · 4张A100 · 完整流时间网格\n事件区间含主机提交；灰色区域为启动与收尾；曲线不是SM利用率', fontsize=12)
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ('png','pdf','svg'):
        fig.savefig(output/f'n{n}_measured_segments.{suffix}', dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'test_memory_pipeline/results/reverse_long_20260926_full')
    args=parser.parse_args()
    suite=json.loads((args.root/'suite_status.json').read_text())
    assert suite['state']=='complete' and all(case['returncode']==0 for case in suite['completed'])
    reports=[]
    csv_fields=['n','segment','start_l','end_l','h_prepare_s','r_cycle_s','r_gap_s','r_credit_host_s',
                'r_gate_host_s','h2d_exposed_s']
    csv_fields += [f'gpu{i}_{metric}' for i in range(4) for metric in ('operators','compute_s','between_s','dependency_s')]
    out=args.root/'analysis'
    out.mkdir(exist_ok=True)
    with (out/'segments.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=csv_fields);writer.writeheader()
        for case in suite['completed']:
            data, detail=audit_case(args.root/case['name']/'result.json')
            reports.append(detail)
            for row in data['result']['reverse_segment_records']:
                record=dict(n=detail['n'],segment=row['index']+1,start_l=row['reverse_start_l'],end_l=row['reverse_end_l'],
                    h_prepare_s=row['h_prepare_gpu_s'],r_cycle_s=row['h_gpu_cycle_s'],r_gap_s=row['r_between_segments_gpu_s'],
                    r_credit_host_s=row['producer_credit_wait_s'],r_gate_host_s=row['producer_scheduling_wait_s'],
                    h2d_exposed_s=row['checkpoint_exposed_wait_gpu_s'])
                for i in range(4):
                    for metric,key in [('operators','operator_batch_sizes'),('compute_s','consumer_gpu_compute_s'),
                                       ('between_s','consumer_gpu_between_segments_gpu_s'),('dependency_s','consumer_gpu_data_wait_s')]:
                        record[f'gpu{i}_{metric}']=row[key][i]
                writer.writerow(record)
            plot_case(data,out)
    (out/'summary.json').write_text(json.dumps(dict(cases=reports),indent=2,allow_nan=False)+'\n')
    print(json.dumps([dict(n=r['n'],wall_s=r['wall_s'],reverse_s=r['timing']['backward_pipeline_s'],
                          segments=r['segment_count'],migration_requests=r['migration_requests'],
                          applied=r['migrations_applied'],slots=r['slots']) for r in reports],indent=2))
    print(f'Wrote analysis to {out}')


if __name__=='__main__':
    main()
