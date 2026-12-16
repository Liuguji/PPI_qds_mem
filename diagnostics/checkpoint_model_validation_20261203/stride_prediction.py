"""Predict a prospectively unseen dense stride from two fixed-work, same-card runs."""
import argparse
import hashlib
import json
from pathlib import Path


def counts(intervals, stride):
    anchors = (intervals + stride - 1) // stride + 1
    return anchors, intervals + 1 - anchors


def forecast(source, stride, target_intervals=None):
    data = json.loads(source.read_text())
    first, second = data['baseline'], data['candidate']
    m = first['ode_solves']['forward_joint']
    assert second['ode_solves']['forward_joint'] == m
    target = m if target_intervals is None else target_intervals
    points, missing = counts(target, stride)
    assert first['settings']['ckpt_step'] == 1 and second['settings']['ckpt_step'] == 2
    assert first['settings']['checkpoint_compression'] == second['settings']['checkpoint_compression'] == 'dense'
    r1 = first['ode_solves']['recompute_h']
    r2 = second['ode_solves']['recompute_h']
    # At fixed M and format, storing one less anchor introduces one missing H.
    # Forward is parameterized by M, N. Reverse uses M, R. Its marginal R cost
    # includes changes in checkpoint loading and segment scheduling.
    a, b = first['timing'], second['timing']
    n1, n2 = first['checkpoint_count'], second['checkpoint_count']
    write_per_anchor = (a['forward_joint_s']-b['forward_joint_s'])/(n1-n2)
    replay_net = (b['backward_pipeline_s']-a['backward_pipeline_s'])/(r2-r1)
    forward_other = (a['forward_joint_s']-n1*write_per_anchor)/m
    reverse_per_interval = (a['backward_pipeline_s']-r1*replay_net)/m
    phases = dict(forward_joint_s=target*forward_other+points*write_per_anchor,
                  backward_pipeline_s=target*reverse_per_interval+missing*replay_net)
    other = [row['total_s']-row['forward_joint_s']-row['backward_pipeline_s'] for row in (a,b)]
    if target == m:
        # The existing fixed-horizon forecast interpolates its small residual too.
        overhead = other[0]+(missing-r1)/(r2-r1)*(other[1]-other[0])
    else:
        overhead = sum(other)/2
    phases['total_s'] = sum(phases.values()) + overhead
    return dict(training_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                training_k=[1, 2], training_intervals=m, target_k=stride, intervals=target, anchor_count=points,
                h_replay_solves=missing, archive_bytes=points*data['dense_frame_bytes'],
                predicted_s=phases)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('training', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--stride', type=int, default=4)
    cli.add_argument('--target-intervals', type=int)
    args = cli.parse_args()
    if args.stride < 1:
        cli.error('stride must be positive')
    with args.output.open('x') as f:
        json.dump(forecast(args.training, args.stride, args.target_intervals), f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
