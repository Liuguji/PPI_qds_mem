"""Break GPU kernel time down *per NVTX range* from an nsys SQLite export.

``nsys stats --report cuda_gpu_kern_sum`` aggregates the whole capture, so the
four backends in one report get mixed together.  This joins the NVTX ranges
with the kernel events they contain and prints one table per range.

Usage::

    nsys stats --force-export=true --report cuda_gpu_kern_sum \
        --format csv -o /tmp/x report.nsys-rep      # or just let nsys make the db
    python nsys_by_range.py report.sqlite [--top 6]

The ``.sqlite`` is produced automatically the first time you run any
``nsys stats`` report on a ``.nsys-rep``.
"""
from __future__ import annotations

import argparse
import collections
import sqlite3


def _ranges(db):
    rows = db.execute(
        "SELECT start, end, text FROM NVTX_EVENTS "
        "WHERE end IS NOT NULL AND text IS NOT NULL AND end > start "
        "ORDER BY start")
    return [r for r in rows if r[2] and '/' in r[2]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sqlite')
    parser.add_argument('--top', type=int, default=6,
                        help='how many kernels to show per range')
    parser.add_argument('--pattern', default=None,
                        help='only ranges whose text contains this substring')
    args = parser.parse_args()

    db = sqlite3.connect(args.sqlite)
    strings = dict(db.execute('SELECT id, value FROM StringIds'))
    kernels = [
        (start, end, strings.get(name, f'<id {name}>'))
        for start, end, name in db.execute(
            'SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL')
    ]
    kernels.sort()

    ranges = _ranges(db)
    if args.pattern:
        ranges = [r for r in ranges if args.pattern in r[2]]

    for start, end, text in ranges:
        buckets = collections.Counter()
        counts = collections.Counter()
        for k_start, k_end, name in kernels:
            if k_start >= start and k_end <= end:
                buckets[name] += k_end - k_start
                counts[name] += 1
        total = sum(buckets.values())
        n_calls = sum(counts.values())
        print(f'\n=== {text} | kernels={n_calls} | gpu_busy={total/1e6:.3f} ms '
              f'| range={((end-start)/1e6):.3f} ms '
              f'| busy={(100*total/(end-start) if end > start else 0):.1f}% ===')
        print(f'{"kernel":<62} {"inst":>5} {"total_ms":>9} {"avg_us":>9} {"share":>6}')
        for name, ns in buckets.most_common(args.top):
            short = name[:60]
            print(f'{short:<62} {counts[name]:>5} {ns/1e6:>9.3f} '
                  f'{ns/counts[name]/1e3:>9.1f} {100*ns/total:>5.1f}%')
        rest = sum(v for _, v in buckets.most_common()[args.top:])
        if rest:
            print(f'{"(other kernels)":<62} {"":>5} {rest/1e6:>9.3f}')


if __name__ == '__main__':
    main()
