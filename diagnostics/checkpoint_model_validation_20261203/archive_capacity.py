"""Check compressed archive capacity estimates on a different checkpoint stride."""
import json
from pathlib import Path
from statistics import mean


def main():
    here = Path(__file__).resolve().parent
    reference = here.parent / 'ppt_checkpoint_schedule_20261203/lab/n25'
    load = lambda d: json.loads((reference/d/'result.json').read_text())
    training = load('full_ppt')
    actual = load('full_recalibrated')
    source = training['checkpoint_compression_records']
    m = training['ode_solves']['forward_joint']
    target_k = actual['settings']['ckpt_step']
    target = sorted(set(range(0, m+1, target_k)) | {m})
    assert target == actual['checkpoint_steps']
    bins = 8
    early = mean(row['bytes'] for row in source[:bins]) * len(target)
    samples = []
    spread = 0
    for i in range(bins):
        middle = (i+0.5) * m/bins
        sample = min(source, key=lambda row:abs(row['step']-middle))
        target_count = sum(min(bins-1, j*bins//m) == i for j in target)
        spread += target_count * sample['bytes']
        samples.append(dict(step=sample['step'], bytes=sample['bytes'], count=target_count))
    observed = actual['checkpoint_cpu_bytes']
    result = dict(calibration_k=training['settings']['ckpt_step'], target_k=target_k,
                  calibrated_first_steps=[r['step'] for r in source[:bins]], stratified=samples,
                  actual_bytes=observed, first_eight_bytes=early, stratified_eight_bytes=spread,
                  first_error_pct=100*(early/observed-1), stratified_error_pct=100*(spread/observed-1))
    (here/'archive_capacity.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__=='__main__':
    main()
