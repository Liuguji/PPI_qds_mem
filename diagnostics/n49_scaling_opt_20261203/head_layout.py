"""Screen alternative BLAS output layouts for the two middle O contractions."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from diagnostics.single_gpu_library_ab_20261118 import benchmark as bench
from flow_imb_optimized import rhs_kernels as rhs


@triton.jit
def _accumulate_middle(out, t1, t2, count: tl.constexpr, n: tl.constexpr,
                       s1: tl.constexpr, a1: tl.constexpr, b1: tl.constexpr,
                       c1: tl.constexpr, d1: tl.constexpr,
                       s2: tl.constexpr, a2: tl.constexpr, b2: tl.constexpr,
                       c2: tl.constexpr, d2: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    d, c = i % n, i // n % n
    b, a, s = i // (n*n) % n, i // (n**3) % n, i // (n**4)
    j1 = s*s1 + a*a1 + b*b1 + c*c1 + d*d1
    j2 = s*s2 + a*a2 + b*b2 + c*c2 + d*d2
    value = (tl.load(out+i, valid, 0.) - tl.load(t1+j1, valid, 0.)) + tl.load(t2+j2, valid, 0.)
    tl.store(out+i, value, valid)


def head(eta4, o2, batch, n, *, out=None, swap_t1=True, swap_t2=True, fuse=False):
    d4 = o2.new_empty((batch, n, n, n, n)) if out is None else out
    first = d4.view(batch, n**3, n)
    torch.baddbmm(first, eta4.reshape(n**3, n).expand(batch, -1, -1), o2,
                  beta=0, out=first)
    if fuse:
        t1 = torch.einsum('sec,abcd->sabed', o2, eta4)
        t2 = torch.einsum('sbf,abcd->safcd', o2, eta4)
        _accumulate_middle[(triton.cdiv(d4.numel(), 512),)](
            d4, t1, t2, d4.numel(), n, *t1.stride(), *t2.stride(), 512)
    elif swap_t1:
        d4.sub_(torch.einsum('sec,abcd->sabed', o2, eta4))
    else:
        d4.sub_(torch.einsum('abcd,sec->sabed', eta4, o2))
    if not fuse:
        if swap_t2:
            d4.add_(torch.einsum('sbf,abcd->safcd', o2, eta4))
        else:
            tmp = torch.einsum('abcd,sbf->safcd', eta4, o2)
            if not rhs.perm_add(d4, tmp):
                d4.add_(tmp)
    last = d4.view(batch * n, n**3)
    torch.addmm(last, o2.reshape(batch * n, n), eta4.reshape(n, n**3),
                beta=1, alpha=-1, out=last)
    return d4


@torch.no_grad()
def run(batch, rounds):
    from functools import partial
    state = bench.inputs(49, batch)
    mask = bench._no_helper_torch(49, 'cuda')
    ex = bench._ex_helper_torch(49, 'cuda')
    interval = bench.Interval(rhs.backward_axis_tail_k, state, ex, mask, True)
    variants = {'production': rhs.head_terms, 't1': partial(head, swap_t2=False),
                't2': partial(head, swap_t1=False), 'both': head,
                'both_fused': partial(head, fuse=True)}
    reference = interval.run()
    data = {}
    for name, fn in variants.items():
        with patch.object(rhs, 'head_terms', fn):
            actual = interval.run()
            errors = bench.compare(reference, actual)
            data[name] = dict(errors=errors, counts=interval.step_counts(), ms=[])
            assert all(r['max_abs'] <= 1e-6 for r in errors)
            assert interval.step_counts() == {'nfe': 7, 'accepted': 1, 'rejected': 0}
            del actual
    del reference
    torch.cuda.synchronize()
    order = list(variants)
    for i in range(rounds):
        names = order[i % len(order):] + order[:i % len(order)]
        for name in names:
            with patch.object(rhs, 'head_terms', variants[name]):
                start = time.perf_counter()
                actual = interval.run()
                torch.cuda.synchronize()
                data[name]['ms'].append(1000 * (time.perf_counter() - start))
                del actual
    for record in data.values():
        record['median_ms'] = statistics.median(record['ms'])
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = {}
    for width in (11, 12, 13):
        result[width] = run(width, args.rounds)
        torch.cuda.empty_cache()
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(width, {k: r['median_ms'] for k, r in result[width].items()}, flush=True)
