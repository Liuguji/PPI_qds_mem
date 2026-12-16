"""Plot audited single-GPU forward timings; never launches a solver.

Extraction needs only Python's standard library. Rendering needs Matplotlib.
n=16 uses the completed repeat with no sampled concurrent CUDA process.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / 'test_memory_pipeline/results/forward_efficiency_single_gpu_20261028'


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def extract(output):
    base = ROOT / 'test_memory_pipeline/results/separate_h_compressed_lab_20261027'
    repeat = ROOT / 'test_memory_pipeline/results/n16_separate_h_retest_queued_lab_20261027'
    historical = {row['n']: row for row in read(base / 'historical_joint.json')}
    repeat_state = read(repeat / 'queue_finished.json')
    require(repeat_state.get('status') == 'completed' and repeat_state.get('clean_retest') is True,
            'n16 repeat has not passed its completion and concurrency checks')
    require(repeat_state.get('contaminated') is False and repeat_state.get('gpu_monitor_error_count') == 0,
            'n16 repeat has a concurrency or monitoring failure')
    rows, sources = [], []
    for n in (9, 16, 25, 36, 49):
        baseline_path = (repeat if n == 16 else base) / f'results/n{n}_run1/result.json'
        joint_path = ROOT / historical[n]['source']
        bd, jd = read(baseline_path), read(joint_path)
        b, j = bd['result'], jd['result']
        require(bd.get('completed') is True and bd.get('checks') and all(bd['checks'].values()),
                f'n={n}: baseline completion failed')
        require(jd.get('completed') is True and j.get('h2_converged') is True,
                f'n={n}: joint measurement incomplete')
        require(b['steps_evolved'] == j['steps_evolved'], f'n={n}: interval count differs')
        require(b['checkpoint_steps'] == j['checkpoint_steps'], f'n={n}: checkpoint locations differ')
        require(b['checkpoint_cpu_bytes'] == j['checkpoint_cpu_bytes'], f'n={n}: checkpoint bytes differ')
        require(j['gpu_ids'] == [0] and j['forward_batch_sizes'] == [n],
                f'n={n}: joint forward did not use one GPU and all sites')
        require(b['operator_count'] == n and b['site_steps'] == [b['steps_evolved']] * n,
                f'n={n}: incomplete baseline operator coverage')
        if n == 16:
            old = read(base / 'results/n16_run1/result.json')
            require(bd['source_sha256'] == old['source_sha256'], 'repeat source hashes differ')
            for key in ('H0_diag', 'Hint_diag'):
                require(b[key]['sha256'] == old['result'][key]['sha256'], 'repeat final H differs')
        seconds_b, seconds_j = b['timing']['forward_separate_s'], j['timing']['forward_joint_s']
        rows.append(dict(n=n, baseline_seconds=seconds_b, joint_seconds=seconds_j,
                         baseline_minutes=seconds_b / 60, joint_minutes=seconds_j / 60,
                         time_ratio=seconds_b / seconds_j,
                         time_saved_percent=100 * (1 - seconds_j / seconds_b),
                         intervals=b['steps_evolved'], checkpoint_count=b['checkpoint_count'],
                         baseline_is_repeat=n == 16,
                         baseline_source=str(baseline_path.relative_to(ROOT)),
                         joint_source=str(joint_path.relative_to(ROOT))))
        for role, path in [('baseline', baseline_path), ('historical_joint', joint_path)]:
            sources.append(dict(n=n, role=role, path=str(path.relative_to(ROOT)),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    data = dict(rows=rows, sources=sources, hardware='NVIDIA A100-SXM4-40GB',
                measurement='complete forward flow for all n operators; both use two-layer H checkpoint storage',
                selection='n16 uses the clean monitored repeat; original n16=2963.199665903 seconds excluded',
                precision='FP32, dopri5, rtol=atol=1e-6; H2 cutoff=1e-3',
                limitations=[
                    'One measurement per point, with no confidence intervals or error bars.',
                    'Joint timings are historical; this is not a contemporaneous paired benchmark.',
                    'Baseline freezes interval-left H and controls O error independently; joint evolves H and O with H-only control.',
                    'Time ratios describe overall implementations, not isolated scheduling or coupling benefits.',
                    'n49 joint forward covers all49 at once; subsequent reverse-only batching is outside the plotted timing.',
                    'A clean n16 repeat means no interference was detected by 10-second process sampling.'])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'efficiency_data.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    with (output / 'efficiency_data.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return data


def render(data, output, fonts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, ticker
    regular_path = fonts / 'PPIModulesSC-Regular.ttf'
    title_path = fonts / 'PPIFrameworkSC-Bold.ttf'
    require(regular_path.exists() and title_path.exists(), 'Missing repository CJK fonts')
    font_manager.fontManager.addfont(str(regular_path))
    regular = font_manager.FontProperties(fname=str(regular_path))
    title = font_manager.FontProperties(fname=str(title_path), size=21)
    plt.rcParams.update({'font.family': regular.get_name(), 'font.size': 12,
                         'axes.unicode_minus': False, 'pdf.fonttype': 42,
                         'svg.fonttype': 'path', 'axes.labelcolor': '#344256',
                         'text.color': '#17263C', 'xtick.color': '#4A586B',
                         'ytick.color': '#4A586B', 'axes.edgecolor': '#AFB8C4'})
    rows = data['rows']
    ns = [r['n'] for r in rows]
    b = [r['baseline_minutes'] for r in rows]
    j = [r['joint_minutes'] for r in rows]
    ratio = [r['time_ratio'] for r in rows]
    orange, blue = '#D87828', '#2866B4'
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.6, 6.6),
                                     gridspec_kw={'width_ratios': [1.13, 1]})
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=.07, right=.975, top=.76, bottom=.27, wspace=.24)
    fig.text(.07, .94, '单 GPU 正向演化效率对照', fontproperties=title)
    fig.text(.07, .878, 'A100 40GB  |  FP32  |  两组均采用两层压缩，计算全部 n 个算符',
             fontsize=12, color='#526176')
    for ax in (left, right):
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xticks(ns)
        ax.set_xlim(6, 52)
        ax.tick_params(length=4, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E1E6ED', linewidth=.8)
        ax.set_xlabel('格点数 n', labelpad=12)
    left.set_title('(a) 正向总耗时', loc='left', fontsize=14, pad=16)
    left.set_yscale('log')
    left.set_ylim(1.5, 350)
    left.set_yticks([2, 5, 10, 20, 50, 100, 200])
    left.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:g}'))
    left.yaxis.set_minor_locator(ticker.NullLocator())
    left.set_ylabel('耗时 / min (对数刻度)', labelpad=12)
    left.plot(ns, b, color=orange, marker='s', markersize=7, linewidth=2.3,
              label='H/O 独立积分 baseline')
    left.plot(ns, j, color=blue, marker='o', markersize=7, linewidth=2.3,
              label='联合演化')
    left.legend(loc='upper left', frameon=False, fontsize=11, handlelength=2)
    for x, y in zip(ns, b):
        left.annotate(f'{y:.1f}', (x, y), xytext=(0, 9), textcoords='offset points',
                      ha='center', color=orange, fontsize=11)
    for x, y in zip(ns, j):
        left.annotate(f'{y:.1f}', (x, y), xytext=(0, -19), textcoords='offset points',
                      ha='center', color=blue, fontsize=11)
    right.set_title('(b) 耗时比 (baseline / 联合演化)', loc='left', fontsize=14, pad=16)
    right.set_ylim(0, 12.5)
    right.set_yticks([0, 2, 4, 6, 8, 10, 12])
    right.set_ylabel('耗时比', labelpad=12)
    right.axhline(1, color='#8A96A6', linestyle='--', linewidth=1)
    right.plot(ns, ratio, color=blue, marker='o', markersize=7, linewidth=2.3)
    for x, y in zip(ns, ratio):
        right.annotate(f'{y:.2f}x', (x, y), xytext=(0, 10), textcoords='offset points',
                       ha='center', color=blue, fontsize=12,
                       bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.2})
    right.text(51, .48, '1x', ha='right', fontsize=10, color='#7C8798')
    fig.text(.07, .15, 'n=16 使用复测值；每点为一次完整正向实测，不含物理时间演化、反向演化及轨迹重算。',
             fontsize=10.2, color='#526176')
    fig.text(.07, .095, 'baseline 中算符使用区间起点 H；联合演化动态更新 H，两组算符误差控制不同。',
             fontsize=10.2, color='#526176')
    fig.text(.07, .04, '联合组为历史实测；耗时比反映两种实现的总差异。',
             fontsize=10.2, color='#526176')
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'svg', 'pdf'):
        fig.savefig(output / ('forward_efficiency_single_gpu.' + suffix),
                    dpi=240, facecolor='white', bbox_inches=None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--data', type=Path, help='render a previously audited data JSON without extracting')
    parser.add_argument('--font-dir', type=Path, default=Path(__file__).resolve().parent / 'fonts')
    args = parser.parse_args()
    output = args.output.resolve()
    data = read(args.data) if args.data else extract(output)
    if not args.prepare_only:
        render(data, output, args.font_dir.resolve())
    print(json.dumps(dict(output=str(output), points=len(data['rows']), rendered=not args.prepare_only)))


if __name__ == '__main__':
    main()
