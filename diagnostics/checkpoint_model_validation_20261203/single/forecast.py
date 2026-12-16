"""Fit on two calibration prefixes; freeze before the held-out process starts."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phases(row):
    fwd=row['timing']['forward_joint_s']
    rev=row['timing']['backward_pipeline_s']
    return dict(forward=fwd, reverse=rev, overhead=row['wall_s']-fwd-rev)


def rank_budget(rows,profile):
    return sorted((tag for tag,row in rows.items() if
                  row['host_working_set'] <= profile['checkpoint_working_set_MiB']*2**20
                  and row['gpu_peak_allocated'] <= profile['gpu_allocated_MiB']*2**20),
                  key=lambda tag: rows[tag]['wall'])


def main(root):
    proto=Path(__file__).with_name('protocol.json')
    plan=json.loads(proto.read_text())
    s1,s2=plan['training_intervals']
    out=dict(protocol_sha256=digest(proto), time_utc=datetime.now(timezone.utc).isoformat(),
             input_hashes={},calibration={},predictions={},budget_rankings={})
    for tag in plan['candidates']:
        paths=[root/'training'/str(m)/tag/'result.json' for m in (s1,s2)]
        rows=[json.loads(p.read_text()) for p in paths]
        for p in paths:
            out['input_hashes'][str(p.relative_to(root))]=digest(p)
        p1,p2=map(phases,rows)
        slopes={name:(p2[name]-p1[name])/(s2-s1) for name in ('forward','reverse')}
        overhead=(p2['overhead']+p1['overhead'])/2
        k=rows[1]['k']
        bytes_per=rows[1]['checkpoint_cpu_bytes']/rows[1]['archive_frames'] if tag=='k40_auto' else 4*(25**2+25**4)
        pin=max(r['pinned_staging_bytes'] for r in rows)
        peak=max(r['gpu_peak_allocated'] for r in rows)
        out['calibration'][tag]=dict(phases_s1=p1,phases_s2=p2,slopes=slopes,overhead=overhead,
                                      average_frame_bytes=bytes_per)
        for m in plan['validation_intervals']:
            row={phase:p2[phase]+(m-s2)*slopes[phase] for phase in slopes}
            count=(m+k-1)//k + 1
            row.update(overhead=overhead,wall=row['forward']+row['reverse']+overhead,
                       archive_frames=count,archive_bytes=bytes_per*count,
                       host_working_set=bytes_per*count+pin,gpu_peak_allocated=peak)
            out['predictions'].setdefault(m,{})[tag]=row
    for m, rows in out['predictions'].items():
        out['budget_rankings'][m]={p['name']:rank_budget(rows,p) for p in plan['budget_profiles']}
    with (root/'prediction.json').open('x') as f:
        json.dump(out,f,indent=2)
        f.write('\n')
    print(digest(root/'prediction.json'),out['budget_rankings'],flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
