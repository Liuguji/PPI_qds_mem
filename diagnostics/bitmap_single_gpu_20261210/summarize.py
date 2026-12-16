"""Check measured payloads, compare to archived trajectories and write a benchmark report."""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / 'results'
N = 64**4
H2_BYTES = 64**2*4
NAMES = dict(baseline='原线性势收敛轨迹', linear='归一化线性势窗口', random='随机势窗口', quasiperiodic='准周期势窗口')


def read_case(key):
    rows = list(csv.DictReader((RESULTS / (key + '.csv')).open()))
    meta = json.loads((RESULTS / (key + '.json')).read_text())
    assert len(rows) == meta['checkpoints'] == (161 if key == 'baseline' else 168)
    for i, row in enumerate(rows):
        assert int(row['checkpoint']) == i
        for name in ['nnz', 'threshold_nnz', 'coo_bytes', 'bitmap_bytes', 'dense_bytes']:
            row[name] = int(row[name])
        nnz = row['nnz']
        assert 0 <= row['threshold_nnz'] <= nnz <= N
        assert row['bitmap_bytes'] == H2_BYTES + N//8 + nnz*4
        assert row['dense_bytes'] == H2_BYTES + N*4
        assert row['coo_bytes'] == H2_BYTES + min(N*4, nnz*8, 4*(64**2+1) + nnz*6)
        assert max(float(row[m+'_max_scaled']) for m in ('bitmap','coo','dense')) <= 1
        for method in ('bitmap','coo','dense'):
            assert float(row[method+'_decode_ms']) > 0 and float(row[method+'_encode_ms']) > 0
    return rows, meta


def summary(rows):
    coo = sum(r['coo_bytes'] for r in rows)
    bits = sum(r['bitmap_bytes'] for r in rows)
    best = sum(min(r['bitmap_bytes'], r['coo_bytes']) for r in rows)
    winners = Counter('bitmap' if r['bitmap_bytes'] < r['coo_bytes'] else r['coo_kind'] for r in rows)
    return dict(coo=coo, bitmap=bits, best=best, winners=winners,
                dense=sum(r['dense_bytes'] for r in rows), pct=(1-best/coo)*100)


def main():
    cases = {key: read_case(key) for key in NAMES}
    archived = json.loads((ROOT/'diagnostics/ppt_eval_20261202/results/n64_compression/n64_compression.json').read_text())
    base = summary(cases['baseline'][0])
    archive_bytes = archived['strategies']['sliced_phase_auto']['total_bytes']
    reference = ROOT/'PPT修改/11.17/交付/H4稀疏度实测预览_v3/checkpoint_sparsity.csv.gz'
    with gzip.open(reference, 'rt') as f:
        archive_rows = [r for r in csv.DictReader(f) if r['n'] == '64']
    diffs = []
    for model in ('linear','random','quasiperiodic'):
        old = [r for r in archive_rows if r['model'] == model]
        new = cases[model][0]
        assert len(old) == len(new) and all(a['grid_step'] == b['step'] for a,b in zip(old,new))
        diffs.extend(abs(int(a['threshold_nnz']) - b['threshold_nnz']) for a,b in zip(old,new))

    lines = ['# 单卡实测：真实 H₄ 检查点的位图 + FP32 原值', '',
             '2026-12-10。实验使用 lab 的物理 GPU 1（NVIDIA A100-SXM4-40GB），仅该卡对进程可见。'
             '每种格式使用同一批 FP32 的 H₂ 和 H₄。每个 H₄ 有 64⁴ 个元素（64 MiB）。', '',
             '## 实际编码载荷', '',
             '各列包含稠密 H₂。COO 策略使用项目的 sliced 编码，允许在更小时选用 flat COO 或回退到 Dense。'
             '“逐点最小”按两种实测载荷取小，单位 GiB；该列只汇总空间。', '',
             '| n=64 数据集 | 点数 | 稠密 | COO 策略 | 全用位图 | 逐点最小 | 位图严格胜出 | 比 COO 策略少占 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k, (rows, _) in cases.items():
        s = summary(rows)
        vals = ' | '.join(f"{s[m]/2**30:.4f}" for m in ('dense','coo','bitmap','best'))
        lines.append(f"| {NAMES[k]} | {len(rows)} | {vals} | {s['winners']['bitmap']} | {s['pct']:.2f}% |")
    lines += ['', '## 编解码时间与保真度', '',
              '每个检查点在 GPU 上各编码、解码 3 次，轮换方法顺序，首点额外预热一次。'
              '下表为各点同步墙钟时间中位数的均值，单位 ms/检查点。位图和 COO 遵循同一保留规则并在压缩时解码验收；'
              'COO 回退稠密时直接返回稠密记录。稠密解码返回已有张量。计时区间之外独立核对 H₂、所有保留项的原值及其余位置的零填充。'
              '计时排除 H 演化、主机传输与反向重算。', '',
              '| 数据集 | 位图编码 | 位图解码 | COO 策略编码 | COO 策略解码 | Dense 编码 | Dense 解码 | 位图最大绝对误差 | 位图最大归一化误差 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k, (rows, _) in cases.items():
        vals = [sum(float(r[m+'_'+op+'_ms']) for r in rows)/len(rows) for m in ('bitmap','coo','dense') for op in ('encode','decode')]
        errors = [max(float(r['bitmap_max_'+x]) for r in rows) for x in ('abs','scaled')]
        lines.append('| '+NAMES[k]+' | '+' | '.join(f'{v:.4f}' for v in vals)
                     +f' | {errors[0]:.9g} | {errors[1]:.9g} |')
    samples = ((key, r) for key in ('linear','random','quasiperiodic') for r in cases[key][0])
    model, example = min(samples, key=lambda pair: abs(pair[1]['nnz']/N - .35))
    lines += ['', '## 一个接近 PPT 中 65% 稀疏度的真实采样点', '',
        f"{NAMES[model]}第 {example['step']} 步保留 {example['nnz']:,} 项，占 H₄ 的 {100*example['nnz']/N:.2f}%。"
        f"只计 H₄ 张量，位图 {(example['bitmap_bytes']-H2_BYTES)/2**20:.2f} MiB、"
        f"COO {(example['coo_bytes']-H2_BYTES)/2**20:.2f} MiB、稠密 64.00 MiB。",
        '', '## 数据和验收口径', '',
        f"- 原收敛基准采用项目线性势（d=1，seed=42），每 40 步取点，含终点。重跑 {cases['baseline'][1]['steps']} 步。"
        f'本次 COO 载荷 {base["coo"]:,} B，12 月 2 日归档值 {archive_bytes:,} B。'
        f"本次该进程的 PyTorch 已分配显存峰值为 {cases['baseline'][1]['peak_gpu_allocated_bytes']/2**30:.2f} GiB。",
        '- 另外三组沿用 11 月 19 日实验的势场、求解器、误差容差和采样时刻，各到流时间 ℓ=10。'
        f'对比旧 CSV 的 504 个阈值计数，一致 {sum(d == 0 for d in diffs)} 个，最大计数差 {max(diffs)} 个元素。',
        '- 位图每 8 个位置打包为 1 字节，保留 |H₄| ≥ 10⁻⁸ 的非零元素，并保留所有非零 direct/exchange 结构项。'
        '保留值按原始 FP32 存储；丢弃的小项在解码时补零。误差验收逐元素采用 |Δ| / (10⁻⁸ + 10⁻⁶|H₄|) ≤ 1。',
        '- 实际张量字节按 numel × element_size 统计。在 n=64，z 个保留项对应 H₄ 位图 2,097,152+4z B、'
        'flat COO 8z B、sliced COO 16,388+6z B、稠密 67,108,864 B。'
        '位图严格小于其余三者的保留率区间约为 6.201% 到 96.875%（两端不含）。',
        '- 位图为独立 PyTorch GPU 原型。本实验测 H 检查点载荷与编解码，未将位图接入完整算符演化流水线或重测 rSVD。',
        '', '逐点原始数据和 GPU 软件环境位于 [results](results/)。'
        '复现时在项目根目录配置 PYTHONPATH=.，指定一张 GPU，执行 '
        '`python diagnostics/bitmap_single_gpu_20261210/benchmark.py baseline linear random quasiperiodic`。'
        '脚本向当前目录的 results/ 写结果。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__ == '__main__':
    main()
