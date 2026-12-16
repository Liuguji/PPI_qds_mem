"""Recompute the PPT checkpoint prediction and audit its archived A100 controls."""
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
DIAGNOSTICS = HERE.parents[1]
LAB = DIAGNOSTICS / 'ppt_checkpoint_schedule_20261203' / 'lab'


def read(path):
    return json.loads(path.read_text())


def parameters(run):
    seg = run['reverse_segment_records']
    replay = sum(s['recompute_intervals'] for s in seg)
    assert replay == run['ode_solves']['recompute_h']
    t = run['timing']
    h = sum(s['h_recompute_gpu_s'] for s in seg) / replay
    write = (t['checkpoint_encode_s'] + t['checkpoint_d2h_gpu_s']) / run['checkpoint_count']
    load = mean(s['checkpoint_decode_gpu_s'] + s['checkpoint_prepare_h2d_s'] for s in seg)
    return h, write + load


def score(m, k, h, p):
    segments = (m + k - 1) // k
    return (m - segments + k) * h + segments * p


def compare(runs, params, reference_k, limits):
    reference = runs[reference_k]
    intervals = reference['ode_solves']['forward_joint']
    common = ('checkpoint_prefetch_slots', 'checkpoint_prefetch_ahead', 'segment_slots')
    fixed = {key: reference['settings'][key] for key in common}
    h, p = params
    base_score = score(intervals, reference_k, h, p)
    low, high = limits
    choice = min(range(low, high + 1), key=lambda k: score(intervals, k, h, p))
    rows = {}
    for k, run in sorted(runs.items()):
        assert all(run['settings'][key] == value for key, value in fixed.items())
        assert k == run['settings']['ckpt_step']
        assert run['flow_time_reached'] == reference['flow_time_reached']
        assert run['ode_solves']['forward_joint'] == run['ode_solves']['backward_joint'] == intervals
        assert run['nfe']['forward_joint'] == reference['nfe']['forward_joint']
        assert run['nfe']['backward_joint'] == reference['nfe']['backward_joint']
        segments = math.ceil(intervals / k)
        assert run['checkpoint_count'] == segments + 1
        assert run['ode_solves']['recompute_h'] == intervals - segments
        predicted = score(intervals, k, h, p) - base_score
        wall = run['timing']['total_s']
        observed = wall - reference['timing']['total_s']
        rows[k] = dict(feasible=low <= k <= high, measured_s=wall,
                       predicted_delta_s=predicted, measured_delta_s=observed,
                       delta_error_s=predicted - observed)
    eligible = [k for k in rows if rows[k]['feasible']]
    winner = min(eligible, key=lambda k: rows[k]['measured_s'])
    best_prediction = min(eligible, key=lambda k: rows[k]['predicted_delta_s'])
    assert best_prediction == choice
    pairs = list(combinations(eligible, 2))
    agree = sum((rows[a]['predicted_delta_s'] < rows[b]['predicted_delta_s']) ==
                (rows[a]['measured_s'] < rows[b]['measured_s']) for a, b in pairs)
    other = [k for k in eligible if k != reference_k]
    return dict(intervals=intervals, h_s=h, pt_s=p, reference_k=reference_k,
                continuous_before_clip=math.sqrt(intervals * (p/h - 1)) if p > h else None,
                k_limits=list(limits), selected_k=choice, observed_fastest_eligible_k=winner,
                regret_s=rows[choice]['measured_s'] - rows[winner]['measured_s'],
                delta_mae_over_eligible_other_k_s=mean(abs(rows[k]['delta_error_s']) for k in other),
                zero_delta_mae_over_eligible_other_k_s=mean(abs(rows[k]['measured_delta_s']) for k in other),
                concordant_feasible_pairs=agree, feasible_pairs=len(pairs), rows=rows)


def main():
    out = dict(short={})
    short_costs = {}
    for n in (25, 36):
        root = LAB / f'n{n}'
        plan = read(root/'plan.json')
        runs = {k: read(root/f'k{k}'/'result.json') for k in (20, 40, 80)}
        runs[plan['k']] = read(root/'ppt'/'result.json')
        costs = parameters(runs[40])
        short_costs[n] = costs
        saved = read(root/'calibration.json')
        assert math.isclose(costs[0], saved['t_recompute_step_s'])
        assert math.isclose(costs[1], saved['t_checkpoint_s'])
        result = compare(runs, costs, 40, (plan['k_min'], plan['k_max']))
        assert result['selected_k'] == plan['k']
        out['short'][n] = result

    root = LAB/'n25'
    full = {19: read(root/'full_recalibrated'/'result.json'), 41: read(root/'full_ppt'/'result.json')}
    plan = read(root/'full_plan.json')
    limits = (plan['k_min'], plan['k_max'])
    out['short_calibration_on_full'] = compare(full, short_costs[25], 41, limits)
    recal = parameters(full[41])
    published = read(root/'full_recalibrated_plan.json')
    assert math.isclose(recal[0], published['calibrated_t_H_s'])
    assert math.isclose(recal[1], published['calibrated_T_pt_s'])
    out['full_recalibration_at_41'] = compare(full, recal, 41, limits)
    repeat = read(DIAGNOSTICS/'host_h_archive_20261203'/'lab'/'reference'/'result.json')
    assert repeat['settings'] == full[41]['settings'] and repeat['nfe'] == full[41]['nfe']
    out['full_k41_repeat_s'] = [full[41]['timing']['total_s'], repeat['timing']['total_s']]

    trials = read(LAB/'rounding'/'comparison.json')
    out['rounding_run_measured_delta_9_minus_10_s'] = [
        r['walls']['9'] - r['walls']['10'] for r in trials]
    out['rounding_predicted_delta_9_minus_10_s'] = (
        score(320, 9, *short_costs[25]) - score(320, 10, *short_costs[25]))

    root = LAB/'n36'
    plan = read(root/'mean_ratio_plan.json')['plan']
    nruns = {5: read(root/'mean_ratio'/'result.json'), 15: read(root/'ppt_no_ahead'/'result.json')}
    out['compressed_size_estimate'] = dict(
        predicted_bytes=plan['archive_bytes'], actual_bytes=nruns[5]['checkpoint_cpu_bytes'],
        comparison=compare(nruns, short_costs[36], 15, (plan['k_min'], plan['k_max'])))

    pairs = DIAGNOSTICS / 'taco_multigpu_optimization_20261203' / 'run_graph1'
    out['archived_card_scaling'] = {}
    for case in ('formal_n16', 'window_n49'):
        groups = read(pairs / case / 'version_comparison.json')['groups']
        assert all(g['all_accepted'] and g['all_outputs_bitwise_equal'] for g in groups)
        out['archived_card_scaling'][case] = {g['gpus']:g['median_after_s'] for g in groups}
    (HERE/'results.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
