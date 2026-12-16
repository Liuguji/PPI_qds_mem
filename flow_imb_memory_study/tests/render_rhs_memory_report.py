"""Render the isolated-process measurements using only the Python standard library."""
import argparse
import json
from pathlib import Path
from statistics import median


def render(directory):
    results = directory / 'results'
    measured = []
    for path in sorted(results.glob('*_n*_b*_t*_*.json')):
        data = json.loads(path.read_text())
        if data['status'] != 'ok':
            raise RuntimeError((str(path), data))
        rows = data['rows']
        item = {k: data[k] for k in ('kind', 'variant', 'n', 'batch', 't')}
        for name in ('peak_allocated_bytes', 'peak_reserved_bytes', 'start_bytes',
                     'live_end_bytes', 'incremental_peak_bytes', 'temporary_above_live_end_bytes'):
            if name in rows[0]:
                item[name + '_median'] = median(row[name] for row in rows)
        item['ms_median'] = median(row.get('cuda_ms', row['wall_s'] * 1000) for row in rows)
        item['peak_bytes_min'] = min(row['peak_allocated_bytes'] for row in rows)
        item['peak_bytes_max'] = max(row['peak_allocated_bytes'] for row in rows)
        item['repeats'] = len(rows)
        item['raw_file'] = str(path.relative_to(directory))
        if 'nfe' in data:
            item['nfe_per_call'] = data['nfe'] / len(rows)
        measured.append(item)
    by_case = {(r['kind'], r['n'], r['batch'], r['t'], r['variant']): r for r in measured}
    pipeline_checks = []
    for row in measured:
        key = (row['kind'], row['n'], row['batch'], row['t'], 'original')
        base = by_case[key]
        row['peak_reduction_pct'] = 100 * (1-row['peak_allocated_bytes_median']/base['peak_allocated_bytes_median'])
        row['speedup'] = base['ms_median']/row['ms_median']
        if row['kind'] == 'pipeline' and row['variant'] != 'original':
            ref = json.loads((directory/base['raw_file']).read_text())['rows'][0]
            new = json.loads((directory/row['raw_file']).read_text())['rows'][0]
            err = max(abs(a-b) for a, b in zip(ref['density'], new['density']))
            assert err < 3e-5, (row['raw_file'], err)
            pipeline_checks.append(dict(file=row['raw_file'], density_max_abs=err,
                imbalance_abs=abs(ref['imbalance']-new['imbalance']),
                reference_nfe=ref['nfe'], actual_nfe=new['nfe']))
    (directory/'summary.json').write_text(json.dumps(dict(measurements=measured,
        large_pipeline_comparisons=pipeline_checks), indent=2))
    text = ['# RHS 与峰值显存对照实验（2026-11-04）', '',
        '设备：lab 单张 A100-SXM4-40GB；PyTorch 2.5.1+cu124，torchdiffeq 0.2.5。',
        '每个变体/规模/物理时间使用独立进程，微基准先预热一次，正式测量三次；表中为中位数。',
        '所有时间比较保持 float32 精度设置，不开启 TF32。', '',
        '## 结论', '',
        '- 原地掩码减少分配，但通用八项 RHS 的最大临时量仍出现在缩并过程中，因此单独 operator 峰值不下降。',
        '- 融合内核将四次导数累加器保存在寄存器中，单独 operator 的额外临时峰值接近零；速度取决于规模。',
        '- t=0 删除整套零虚部状态，使 dopri5 与完整短流水线峰值接近减半。',
        '- 非零物理时间仍需保留 O4 实部和虚部；dopri5 工作区决定峰值，单靠 RHS 融合几乎不能降低整段积分峰值。',
        '- torch.compile 在本机配置下会增加单独 RHS 的临时显存，因此默认使用 optimized；fused/compiled 保留为显式选项。', '',
        '## 总峰值、耗时', '',
        'allocated 是进程内 PyTorch 活跃张量分配峰值；GiB=2^30 字节。耗时为微基准 CUDA Event 时间，pipeline 为同步后的完整墙钟时间。', '',
        '|范围|n / b|t|后端|allocated 峰值 GiB|较原版减少|耗时 ms|较原版加速|',
        '|---|---|---:|---|---:|---:|---:|---:|']
    for row in sorted(measured, key=lambda r:(r['kind'],r['n'],r['t'],r['variant'])):
        text.append(f"|{row['kind']}|{row['n']} / {row['batch']}|{row['t']}|{row['variant']}|"
                    f"{row['peak_allocated_bytes_median']/2**30:.4f}|{row['peak_reduction_pct']:.2f}%|"
                    f"{row['ms_median']:.2f}|{row['speedup']:.2f}×|")
    text += ['', '## 峰值高于最终存活量的部分', '',
        '此值为本次调用的 max_memory_allocated - 调用结束、仍持有输出时的 memory_allocated。',
        'operator/rhs/ode 的输入在调用期间保持存活，输出拥有独立存储；这个量描述调用内部临时分配峰值，',
        '不包含 CUDA 上下文、寄存器、未计入 PyTorch 分配器的库工作区，也不是累计分配流量。',
        'pipeline 返回 CPU 数组、内部 GPU 对象生命周期不同，因此不以此方法给它标注“纯临时量”。', '',
        '|范围|n / b|t|后端|输入及常驻 MiB|最终存活 MiB|高于最终存活量 MiB|',
        '|---|---|---:|---|---:|---:|---:|']
    for row in sorted(measured, key=lambda r:(r['kind'],r['n'],r['t'],r['variant'])):
        if 'temporary_above_live_end_bytes_median' not in row:
            continue
        text.append(f"|{row['kind']}|{row['n']} / {row['batch']}|{row['t']}|{row['variant']}|"
                    f"{row['start_bytes_median']/2**20:.2f}|{row['live_end_bytes_median']/2**20:.2f}|"
                    f"{row['temporary_above_live_end_bytes_median']/2**20:.2f}|")
    text += ['', '## 正确性与范围', '',
        '最终验证见 `final_validation/correctness.json`；独立 SciPy 参考与十个 GPU 场景、工作线程异常传播见 `results/gpu_smoke.json`。',
        '随机 RHS 测试覆盖 float32/float64、非连续输入、存储所有权；float32 扩展至 n=49。',
        '完整原版对照覆盖 dopri5/H-only、dopri5/joint、RK4/joint、t=0 和 t=0.3。',
        '另对表内 n=30 完整流水线的 Density/Imbalance 作对照，误差及 nfe 保存在 summary.json。', '',
        '这里的 ode 是随机稠密状态上 [0,0.002] 的一次 dopri5 调用，first_step=0.001，H-only 误差范数，含端点 clone；',
        'pipeline 是真实线性势模型的短网格 [0,0.001,0.002]，J=0.2、delta=0.1、dense 检查点、ckpt_step=1，关闭自适应迁移。',
        '两者都用于控制规模与生命周期，并不代表长时间收敛实验或所有参数下的最大显存。',
        'n=49 测的是每卡 b=8 的 RHS/ODE，不是单卡 49 个算符的完整长积分；多 GPU 迁移未在单卡设备验证。', '',
        '## 复现与溯源', '',
        '本目录 original/flow_imb_memory_study 是改动前工作区快照；tested_sources 是本轮测试源码；final_source_sha256.json 记录源码哈希。',
        '测试驱动通过 AST 提取快照中的原始嵌套 RHS，完整流水线直接调用快照包，不以新实现自称原版。',
        '可在 CUDA 环境从仓库根目录运行（需要 NumPy、SciPy、Torch、torchdiffeq；fused 还需 Triton）：', '',
        '```bash',
        'python flow_imb_memory_study/tests/rhs_memory_experiment.py \\',
        '  --output /tmp/rhs_memory_reproduce --include-compiled --include-fused',
        'python flow_imb_memory_study/tests/gpu_smoke.py --gpu-ids 0 --output /tmp/rhs_smoke.json',
        '```', '',
        '输出为独立进程的原始测量；若使用 tested_sources 副本运行，需用 --original 显式传入本目录的原版包路径。',
        '每个变体均报告 allocated、reserved、起止存活量；比较活跃张量优先看 allocated，不能把 empty_cache 后的变化当作算法节省。', '']
    (directory/'REPORT.md').write_text('\n'.join(text))
    if measured and all(row['t'] != 0 for row in measured):
        report = (directory/'REPORT.md').read_text()
        report = report.replace('# RHS 与峰值显存对照实验', '# 非零时间、保留完整 O2 虚部的峰值显存实验')
        report = report.replace('- t=0 删除整套零虚部状态，使 dopri5 与完整短流水线峰值接近减半。',
            '- 所有变体均保留并积分 H2/H4、O2/O4 实部、O2/O4 虚部六分量；不删除或跳过 O2 虚部。')
        report = report.replace('- 非零物理时间仍需保留 O4 实部和虚部；dopri5 工作区决定峰值，单靠 RHS 融合几乎不能降低整段积分峰值。',
            '- 单独 RHS 融合仍难以降低整段积分峰值；lowmem 进一步优化 dopri5 工作区，实际收益见下表。')
        report = report.replace('## 正确性与范围', '''## lowmem 后端的具体改动

保留 Dormand-Prince 系数、原自适应步长/拒步、误差范数、锚点和输出插值。
仅将 k*weights 后再求和改为 GEMV/addmv，避免完整 N×阶段数乘积临时量；
并将下步 FSAL 导数 f1 复制为独立 N 元素，避免它的 view 让整个旧 N×7 数组继续存活。
仅在两个输出时刻、显式最终 step_t 边界的最后一步，直接保留精确端点，省去不会使用的四组插值系数。
通用密集输出和事件路径继续使用原插值，端点特化不删除任何 O2/O4 状态。
该适配仅为 torchdiffeq 0.2.5 的 no_grad 实验后端，通过独立子类注册，未替换原求解器或模块全局函数。
默认 ode_backend='standard'；显式 ode_backend='lowmem' 才启用。表中 lowmem 使用 optimized RHS。

## 正确性与范围''')
        report = report.replace('完整原版对照覆盖 dopri5/H-only、dopri5/joint、RK4/joint、t=0 和 t=0.3。',
            '完整原版对照覆盖 dopri5/H-only、dopri5/joint、RK4/joint；lowmem 另检查解析指数解、拒步、任意输出时刻、反向时间及 float32/float64。')
        report = report.replace('--output /tmp/rhs_memory_reproduce --include-compiled --include-fused',
            '--output /tmp/rhs_memory_reproduce --include-compiled --include-fused --include-lowmem --times 0.3')
        (directory/'REPORT.md').write_text(report)
    return measured


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    rows = render(args.directory)
    print(f'Rendered {len(rows)} measurement cases')
