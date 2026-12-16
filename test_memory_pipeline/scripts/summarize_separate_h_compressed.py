"""Summarize observed separate-H forward runs and historical joint timings."""
import argparse
import csv
import json
from pathlib import Path


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    root = args.experiment.resolve()
    historical = {item['n']: item for item in read(root / 'historical_joint.json', [])}
    suite = read(root / 'results/suite_status.json', {})
    controller = read(root / 'experiment_status.json', {})
    rows = []
    for case in suite.get('cases', []):
        directory = root / 'results' / Path(case['directory']).name
        document = read(directory / 'result.json', {})
        progress = read(directory / 'progress.json', {})
        result = document.get('result', {})
        n = case['n']
        old = historical.get(n, {})
        seconds = result.get('timing', {}).get('forward_separate_s')
        valid = document.get('completed') is True and all(document.get('checks', {}).values())
        joint_seconds = old.get('joint_forward_s')
        matched_grid = valid and result.get('steps_evolved') == old.get('steps')
        matched_checkpoints = valid and result.get('checkpoint_steps') == old.get('checkpoint_steps')
        rows.append(dict(n=n, repeat=case['repeat'],
            status=document.get('status', 'running' if suite.get('active_n') == n else 'pending'),
            last_step=progress.get('step'), completed=valid,
            baseline_forward_s=seconds, historical_joint_forward_s=joint_seconds,
            same_step_count=matched_grid, same_checkpoints=matched_checkpoints,
            historical_time_ratio=(seconds / joint_seconds
                if valid and matched_grid and matched_checkpoints and joint_seconds else None),
            steps=result.get('steps_evolved'), checkpoint_count=result.get('checkpoint_count'),
            checkpoint_bytes=result.get('checkpoint_cpu_bytes'),
            peak_allocated_bytes=document.get('gpu_memory', {}).get('peak_allocated_bytes'),
            error=document.get('error'), result_file=str(directory / 'result.json')))
    validation = {kind: read(root / ('validation_' + kind + '.json'), {}) for kind in ('cpu', 'cuda')}
    summary = dict(status=controller.get('status', 'unknown'), stage=controller.get('stage'),
                   remote_launch=read(root / 'launch.json', {}),
                   concurrent_gpu_observation=read(root / 'concurrent_gpu_observation.json'),
                   validation={k: dict(passed=v.get('passed'), cases=len(v.get('cases', [])),
                                       error=v.get('error')) for k, v in validation.items()},
                   cases=rows,
                   comparison_scope='Historical single measurements, not a matched simultaneous A/B benchmark. '
                       'Fixed-left-H/O-independent control differs from dynamic joint H-only control. '
                       'Ratios require completed baseline and matching interval/checkpoint counts; '
                       'they do not certify equal operator precision.')
    (root / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    if rows:
        with (root / 'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ['# 单 GPU：独立 H/O 正向与两层压缩 baseline', '',
             '本实验只运行正向。每个区间独立推进一次 H，再使用区间左端 H 依次推进全部 n 个算符。',
             '全部算符常驻 GPU，不使用小批回退；只保存稀疏且编码后的 H 检查点，正向不恢复轨迹。', '',
             '运行状态：`%s`；阶段：`%s`。' % (summary['status'], summary['stage']), '',
             '| 验证 | 通过 | 用例数 |', '|---|---|---:|']
    for kind, record in summary['validation'].items():
        lines.append('| %s | %s | %s |' % (kind, record['passed'], record['cases']))
    lines += ['', '| n | 状态 | 最新区间 | baseline 正向秒 | 历史联合正向秒 | 历史耗时比 |',
              '|---:|---|---:|---:|---:|---:|']
    for row in rows:
        def fmt(value):
            return '—' if value is None else ('%.6f' % value if isinstance(value, float) else str(value))
        lines.append('| %s | %s | %s | %s | %s | %s |' % tuple(fmt(row[k]) for k in (
            'n', 'status', 'last_step', 'baseline_forward_s', 'historical_joint_forward_s', 'historical_time_ratio')))
    lines += ['', '计时从初始检查点提交后开始，覆盖全部正向 H/O 计算、压缩检查点收尾和最终设备同步。',
              '输入初始化与结果导出另计。只填写实际完成后的正向耗时，不从部分进度外推全量时间。', '',
              '历史联合数据与本轮不是同期配对测量；固定 H、算符自身误差控制与联合动态 H、H-only 控制存在差异。',
              '相同容差不证明相同算符误差，因此历史耗时比不解释为纯调度加速。', '',
              '原始配置、逐区间进度、采样显存、求解次数、压缩统计和失败原因保存在 results/n*_run*/。',
              '每个规模单次测量，首次失败后停止后续规模，不自动缩批、不重试。', '']
    if summary['concurrent_gpu_observation']:
        lines += ['n=16 运行期间曾观测到同卡两个 CUDA 进程，额外进程占用约 4518 MiB。',
                  '并发开始时间及影响程度未知；该次耗时不能作为独占 GPU 的基准。', '']
    (root / 'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status=summary['status'], stage=summary['stage'], cases=len(rows),
                          completed=sum(row['completed'] for row in rows)), ensure_ascii=False))


if __name__ == '__main__':
    main()
