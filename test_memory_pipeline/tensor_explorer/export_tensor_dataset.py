#!/usr/bin/env python3
"""Describe saved float32 tensors and embed previews in an offline HTML viewer.

This program never runs a flow or imports PyTorch. It reads diagnostic snapshots
or reconstructs the deterministic initial input, which is labelled as such.
"""
import argparse
import base64
import copy
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def summaries(array):
    a = np.asarray(array)
    flat = a.reshape(-1)
    good = np.isfinite(flat)
    v = flat[good].astype(np.float64)
    absolute = np.abs(v)
    count = len(flat)
    stats = dict(count=count, nonfinite_count=int(count - len(v)),
                 zero_count=int(np.count_nonzero(flat == 0)),
                 near_zero_threshold=1e-6,
                 near_zero_count=int(np.count_nonzero(np.abs(flat) <= 1e-6)))
    if not len(v):
        return stats
    stats.update(min=float(v.min()), max=float(v.max()), max_abs=float(absolute.max()),
                 mean=float(v.mean()), mean_abs=float(absolute.mean()),
                 rms=float(np.sqrt(np.mean(v * v))),
                 norm_f=float(np.linalg.norm(v)))
    squared = v * v
    fourth_sum = float(np.sum(squared * squared))
    stats['effective_elements_l2'] = float(np.sum(squared) ** 2 / fourth_sum) if fourth_sum else 0
    stats['abs_quantiles'] = dict(zip(['p0', 'p25', 'p50', 'p90', 'p99', 'p100'],
                                    np.quantile(absolute, [0, .25, .5, .9, .99, 1]).tolist()))
    stats['threshold_counts'] = {str(t): int(np.count_nonzero(absolute <= t))
                                 for t in [0, 1e-12, 1e-9, 1e-6, 1e-3]}
    nz = absolute[absolute > 0]
    if len(nz):
        low = math.floor(math.log10(float(nz.min())))
        high = max(low + 1, math.ceil(math.log10(float(nz.max()))))
        bins = np.linspace(low, high, 33)
        hist, _ = np.histogram(np.log10(nz), bins=bins)
        stats['histogram'] = dict(counts=hist.tolist(), log10_min=low, log10_max=high,
                                  excludes_exact_zero=True)
    else:
        stats['histogram'] = dict(counts=[0] * 32, log10_min=-12, log10_max=0,
                                  excludes_exact_zero=True)
    weights = np.where(good, np.abs(flat), -np.inf)
    k = min(20, count)
    top = np.argpartition(weights, count - k)[count - k:]
    top = sorted(top, key=lambda i: (-float(weights[i]), int(i)))
    stats['top_abs'] = [dict(indices=[int(i) for i in np.unravel_index(int(j), a.shape)],
                             value=float(flat[j])) for j in top if np.isfinite(flat[j])]
    notes = []
    if a.ndim == 2 and a.shape[0] == a.shape[1]:
        off = a.copy()
        np.fill_diagonal(off, 0)
        stats['max_offdiag'] = float(np.abs(off).max())
        stats['symmetry_error'] = float(np.abs(a - a.T).max())
        stats['antisymmetry_error'] = float(np.abs(a + a.T).max())
        stats['trace'] = float(np.trace(a.astype(np.float64)))
        total_sq = float(np.sum(np.square(a, dtype=np.float64)))
        stats['diagonal_energy_fraction'] = (
            float(np.sum(np.square(np.diag(a), dtype=np.float64))) / total_sq if total_sq else 0)
        notes.append('转置残差按当前实数分量计算；虚部分量不能单独据此判断整个复算符是否厄米。')
    if a.ndim == 4 and len(set(a.shape)) == 1:
        n = a.shape[0]
        ii, jj = np.indices((n, n))
        density = a[ii, ii, jj, jj]
        exchange = a[ii, jj, jj, ii]
        mask = np.zeros(a.shape, bool)
        mask[ii, ii, jj, jj] = True
        mask[ii, jj, jj, ii] = True
        sq = float(np.sum(np.square(a, dtype=np.float64)))
        stats['density_exchange_energy_fraction'] = (
            float(np.sum(np.square(a[mask], dtype=np.float64))) / sq if sq else 0)
        stats['outside_density_exchange_max_abs'] = float(np.abs(a[~mask]).max())
        idx = np.arange(n)
        stats['creation_equal_max_abs'] = float(np.abs(a[idx, :, idx, :]).max())
        stats['annihilation_equal_max_abs'] = float(np.abs(a[:, idx, :, idx]).max())
        stats['pair_swap_max_abs_residual'] = float(np.abs(a - a.transpose(2, 3, 0, 1)).max())
        stats['paired_transpose_max_abs_residual'] = float(np.abs(a - a.transpose(1, 0, 3, 2)).max())
        stats['density_exchange_projection'] = dict(shape=[n, n],
            definition='T[i,i,j,j] - T[i,j,j,i]', data=(density - exchange).ravel().tolist())
        notes.append('四维置换残差仅描述系数数组，不将任意残差自动判作物理对称性错误。')
    if stats['zero_count'] == count:
        notes.append('该张量全部精确为零。')
    elif stats['near_zero_count'] / count > .9:
        notes.append('超过90%的元素绝对值不大于1e-6；这不等于超过90%精确为零。')
    stats['notes'] = notes
    return stats


def annotate_features(viewer):
    """Add concrete observations, keeping partial input data explicitly partial."""
    for sample in viewer['samples']:
        notes = sample.setdefault('notes', [])
        h2 = next((t for t in sample['tensors'] if t['id'] == 'H2'), None)
        h4 = next((t for t in sample['tensors'] if t['id'] == 'H4'), None)
        if h2 and 'max_offdiag' in h2.get('stats', {}):
            s = h2['stats']
            notes.append(f"该状态 H₂ 最大非对角幅值 {s['max_offdiag']:.9g}；"
                         f"转置最大残差 {s['symmetry_error']:.3g}；"
                         f"对角项占平方范数 {s['diagonal_energy_fraction']:.3%}。")
        if h4 and 'density_exchange_energy_fraction' in h4.get('stats', {}):
            s = h4['stats']
            notes.append(f"该状态 H₄ 的密度/交换索引位置占平方范数 "
                         f"{s['density_exchange_energy_fraction']:.3%}；"
                         f"这些位置以外最大幅值 {s['outside_density_exchange_max_abs']:.9g}。")
        for tensor in sample['tensors']:
            s = tensor.get('stats', {})
            count = s.get('count', 0)
            if count:
                tensor.setdefault('notes', []).append(
                    f"完整张量 {count:,} 个系数；精确非零 {count-s['zero_count']:,} 个，"
                    f"|x|>1e-6 的系数 {count-s['near_zero_count']:,} 个。"
                    f"按平方范数参与率计算的有效元素数约 {s['effective_elements_l2']:.6g}。")
            tensor['reconstructed'] = tensor.get('source') == 'deterministic_initial_input_reconstruction'
    if viewer['run'].get('source') == 'independent_diagnostic_replay':
        forward = sorted((s for s in viewer['samples'] if s['direction'] == 'forward'), key=lambda s:s['l'])
        if len(forward) >= 2:
            first = next((t for t in forward[0]['tensors'] if t['id']=='H2'), None)
            last = next((t for t in forward[-1]['tensors'] if t['id']=='H2'), None)
            if first and last:
                viewer['run'].setdefault('notes', []).append(
                    f"正向 H₂ 最大非对角幅值由 {first['stats']['max_offdiag']:.9g} "
                    f"降至 {last['stats']['max_offdiag']:.9g}；这只描述 H₂ 停止标准，"
                    "不单独证明所有 O 的精度。")


def preview(array, stats):
    if array.ndim == 2:
        return dict(shape=list(array.shape), freeAxes=[0, 1], fixedIndices=[0, 0],
                    data=array.ravel().tolist(), coverage='full_tensor')
    largest = stats.get('top_abs', [{'indices': [0] * array.ndim}])[0]['indices']
    fixed = list(largest)
    fixed[-2:] = [0, 0]
    a = array[tuple(fixed[:-2])]
    return dict(shape=list(a.shape), freeAxes=[array.ndim - 2, array.ndim - 1],
                fixedIndices=fixed, data=a.ravel().tolist(), coverage='one_slice_only')


def add_stage_trends(viewer):
    """Describe measured snapshots, without inferring unobserved time extrema."""
    if viewer.get('run', {}).get('source') != 'independent_diagnostic_replay':
        return
    forward = sorted((s for s in viewer['samples'] if s['direction'] == 'forward'), key=lambda s: s['l'])
    if not forward:
        return
    def stats(sample, tensor_id):
        return next((t['stats'] for t in sample['tensors'] if t['id'] == tensor_id), None)
    first, last = forward[0], forward[-1]
    notes = viewer['run'].setdefault('notes', [])
    peak_sample = max(forward, key=lambda s: stats(s, 'H4')['max_abs'])
    peak, final_h4 = stats(peak_sample, 'H4'), stats(last, 'H4')
    notes.append(f"H₄ 幅值并非随 H₂ 非对角衰减而单调减小：在已采正向状态中，"
                 f"最大系数幅值峰值为 {peak['max_abs']:.9g}（l={peak_sample['l']:.9g}），"
                 f"收敛终点为 {final_h4['max_abs']:.9g}。这里只比较采样点，不代表连续轨迹的全局极值。")
    notes.append(f"终点 H₄ 共 {final_h4['count']:,} 个系数，精确非零 "
                 f"{final_h4['count']-final_h4['zero_count']:,} 个；其中 |x|>1e-6 为 "
                 f"{final_h4['count']-final_h4['near_zero_count']:,} 个。"
                 "小幅元素很多，但近零不等于精确为零，也不据此保证可以截断。")
    for site in viewer['run'].get('sites', []):
        initial_o = stats(first, f'O2_site{site}_real')
        final_o = stats(last, f'O2_site{site}_real')
        if initial_o and final_o:
            notes.append(f"格点 {site} 的 O₂ 正向从单个对角元素 1 出发，终点最大非对角幅值 "
                         f"{final_o['max_offdiag']:.9g}，平方范数参与率的有效元素数 "
                         f"{initial_o['effective_elements_l2']:.6g} → {final_o['effective_elements_l2']:.6g}，"
                         "显示算符系数在多个索引上展开。")
    eta0, eta1 = stats(first, 'eta2'), stats(last, 'eta2')
    notes.append(f"η₂ 最大幅值从 {eta0['max_abs']:.9g} 降至 {eta1['max_abs']:.9g}。"
                 "η 和导数来自同一已存状态的另一次 RHS 计算；反向导数按 s=l右端−l 定义，"
                 "与 d/dl 相反号，不能直接把正反向导数符号当作不一致。")
    reverse = [s for s in viewer['samples'] if s['direction'] == 'reverse']
    imag = [stats(s, f'O2_site{site}_imag') for s in reverse for site in viewer['run'].get('sites', [])]
    imag = [s for s in imag if s is not None]
    if imag and all(s['max_abs'] == 0 for s in imag):
        notes.append("已采反向状态的 O₂ 虚部均精确为零；O₄ 虚部有非零系数。"
                     "这是当前实现保存的分量特征，不推广为一般复算符的性质。")


def load_tensor(root, tensor):
    if tensor.get('encoding') == 'base64-f32-le':
        raw = base64.b64decode(tensor['dataBase64'])
    else:
        path = (root / tensor['rawPath']).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('rawPath must stay inside dataset directory')
        raw = path.read_bytes()
        if tensor.get('fileBytes') is not None and len(raw) != tensor['fileBytes']:
            raise ValueError(f'{tensor["id"]}: compressed file size mismatch')
        if tensor.get('fileSha256') and hashlib.sha256(raw).hexdigest() != tensor['fileSha256']:
            raise ValueError(f'{tensor["id"]}: compressed file SHA256 mismatch')
        if path.suffix == '.gz':
            raw = gzip.decompress(raw)
    expected = math.prod(tensor['shape']) * 4
    if len(raw) != expected:
        raise ValueError(f'{tensor["id"]}: got {len(raw)} bytes, expected {expected}')
    expected_hash = tensor.get('rawSha256') or tensor.get('sha256')
    if expected_hash and hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f'{tensor["id"]}: raw float32 SHA256 mismatch')
    return np.frombuffer(raw, dtype='<f4').reshape(tensor['shape']), raw


def put_tensor(root, array, tensor_id, label, source, **extra):
    a = np.asarray(array, dtype='<f4', order='C')
    raw = a.tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    path = root / 'raw' / (digest[:24] + '.bin.gz')
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0))
    return dict(id=tensor_id, label=label, shape=list(a.shape), dtype='float32',
                component='real', available=True, rawPath=str(path.relative_to(root)),
                sha256=digest, source=source, **extra)


def make_initial(root):
    """Exact deterministic input recipe; not a dump of the running process."""
    n, side = 49, 7
    h2 = np.diag(np.arange(n, dtype=np.float32))
    h4 = np.zeros((n,) * 4, dtype=np.float32)
    for axis in range(2):
        stride = side ** axis
        src = np.arange(n - stride)
        if axis == 0:
            src = src[src % side != side - 1]
        dst = src + stride
        h2[src, dst] += np.float32(1)
        h2[dst, src] += np.float32(1)
        h4[src, src, dst, dst] += np.float32(.1 * .5)
        h4[dst, dst, src, src] += np.float32(.1 * .5)
    source = 'deterministic_initial_input_reconstruction'
    tensors = [put_tensor(root, h2, 'H2', 'H₂ · 初始输入', source),
               put_tensor(root, h4, 'H4', 'H₄ · 初始输入', source)]
    for site in [0, 3, 24]:
        o2 = np.zeros((n, n), np.float32)
        o2[site, site] = 1
        tensors.extend([put_tensor(root, o2, f'O2_site{site}_real', f'O₂ · 格点 {site}',
                                  source, operatorSite=site),
                        put_tensor(root, np.zeros_like(h4), f'O4_site{site}_real',
                                   f'O₄ · 格点 {site}', source, operatorSite=site)])
    doc = dict(schema='ppi.tensor-explorer.v1', title='n=49 张量数值浏览',
        run=dict(n=n, L=side, t=10, status='awaiting_formal_completion_and_diagnostic_replay',
                 source='n49_t10_batched_lab_20261019',
                 notes=['当前只含按确定性公式重建的初始输入；不是运行中GPU内存转储。',
                        '正式任务未保存中间H/O；正反向多阶段快照将在正式任务结束后独立补采。',
                        'H采样比O更密集；三个O对应角点0、边点3、中心24。']),
        samples=[dict(id='initial_recipe', label='初始输入 · 按同一确定性模型重建',
                      direction='initial', phase='initial', l=0, dlIndex=0,
                      source=source, notes=['d=J=1，delta=0.1，二维7×7；线性势按展平格点编号0…48增长。'],
                      tensors=tensors)])
    write_json(root / 'manifest.json', doc)
    return doc


def export(root, template, html_path, embed_small=True):
    doc = json.loads((root / 'manifest.json').read_text())
    viewer = copy.deepcopy(doc)
    if viewer.get('run', {}).get('source') == 'independent_diagnostic_replay':
        for sample in viewer['samples']:
            direction = '正向' if sample['direction'] == 'forward' else '反向'
            endpoint = {'forward_initial': ' · 初始', 'forward_final': ' · 收敛终点',
                        'reverse_initial': ' · 反向起点', 'reverse_final': ' · 返回 l=0'}.get(sample['id'], '')
            sample['originalLabel'] = sample.get('label')
            sample['label'] = f"{direction} · l={sample['l']:.9g}{endpoint}"
        formal_verification = root.parent / 'verification.json'
        if formal_verification.exists():
            formal = json.loads(formal_verification.read_text())
            viewer['formalVerification'] = dict(passed=formal.get('passed') is True,
                checkCount=len(formal.get('checks', [])), source='../verification.json')
    cache = {}
    verified = []
    for sample in viewer['samples']:
        for tensor in sample['tensors']:
            if tensor.get('available', True) is False:
                continue
            key = tensor.get('rawPath') or (sample['id'], tensor['id'])
            if key not in cache:
                array, raw = load_tensor(root, tensor)
                if not np.isfinite(array).all():
                    raise ValueError(f'{sample["id"]}/{tensor["id"]}: nonfinite coefficient')
                stats = summaries(array)
                record = dict(stats=stats, preview=preview(array, stats),
                              sha256=hashlib.sha256(raw).hexdigest(), integrityVerified=True)
                # Small complete tensors can be queried immediately offline.
                if len(raw) <= 65536:
                    record.update(encoding='base64-f32-le',
                                  dataBase64=base64.b64encode(raw).decode('ascii'))
                elif embed_small:
                    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
                    if len(compressed) <= 65536:
                        record.update(encoding='base64-gzip-f32-le',
                                      dataBase64=base64.b64encode(compressed).decode('ascii'))
                cache[key] = record
                verified.append(dict(rawPath=tensor.get('rawPath'), rawBytes=len(raw),
                                     rawSha256=record['sha256'],
                                     matchesManifest=True))
            tensor.update(copy.deepcopy(cache[key]))
            tensor.setdefault('axisLabels', ['i', 'j', 'k', 'l'][:len(tensor['shape'])])
    annotate_features(viewer)
    add_stage_trends(viewer)
    write_json(root / 'tensor_integrity.json', dict(passed=True, tensors=len(verified),
        rawBytes=sum(t['rawBytes'] for t in verified),
        checks=['compressed length and SHA256', 'gzip decompression/CRC',
                'float32 shape and byte length', 'raw SHA256', 'all coefficients finite'],
        records=verified))
    write_json(root / 'viewer_dataset.json', viewer)
    if template and html_path:
        text = template.read_text()
        tag = re.search(r'<script\b[^>]*\bid=["\x27]dataset["\x27][^>]*>', text)
        if tag is None:
            raise ValueError('viewer template is missing script#dataset')
        start = tag.end()
        end = text.index('</script>', start)
        encoded = json.dumps(viewer, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        encoded = encoded.replace('</', '<\\/')
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(text[:start] + encoded + text[end:])
    return viewer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset_root', type=Path)
    p.add_argument('--make-initial', action='store_true')
    p.add_argument('--template', type=Path)
    p.add_argument('--html', type=Path)
    a = p.parse_args()
    a.dataset_root.mkdir(parents=True, exist_ok=True)
    if a.make_initial:
        make_initial(a.dataset_root)
    doc = export(a.dataset_root, a.template, a.html)
    print(json.dumps(dict(samples=len(doc['samples']),
                         tensors=sum(len(s['tensors']) for s in doc['samples']),
                         viewer_dataset=str(a.dataset_root / 'viewer_dataset.json'),
                         html=str(a.html) if a.html else None), ensure_ascii=False))


if __name__ == '__main__':
    main()
