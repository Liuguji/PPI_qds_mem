"""Score the sealed k=4 predictions after the holdout is available."""
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    root = Path(__file__).parent
    observed = read(root/'extras/k4_6177/comparison.json')
    row = observed['candidate']
    scores = {}
    for key, f in [('fixed_length',root/'k4_prediction.json'),
                   ('short_to_full',root/'extras/k4_short_forecast.json')]:
        prediction = read(f)
        assert row['checkpoint_count'] == prediction['anchor_count']
        assert row['checkpoint_cpu_bytes'] == prediction['archive_bytes']
        assert row['ode_solves']['recompute_h'] == prediction['h_replay_solves']
        phases = {}
        for field, predicted in prediction['predicted_s'].items():
            measured = row['timing'][field]
            phases[field] = dict(predicted_s=predicted, measured_s=measured,
                                 signed_error_pct=100*(predicted/measured-1))
        scores[key] = phases
    assert row['converged'] and max(observed['max_abs'].values()) < 1e-5
    (root/'extras/k4_scores.json').write_text(json.dumps(scores, indent=2)+'\n')


if __name__ == '__main__':
    main()
