"""Regression for unstable inverse flow on the project's n=16 Hamiltonian."""
import argparse
import json
from pathlib import Path
import threading

from smoke_test import flow, np, torch
from models.models import hamiltonian


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-ids', default='0,1')
    parser.add_argument('--output', default='test_memory_pipeline/results/stability.json')
    args = parser.parse_args()
    ids = tuple(int(x) for x in args.gpu_ids.split(','))
    ham = hamiltonian('spinless fermion', 'linear', intr=True)
    ham.build(16, 2, 1.0, 1.0, x=0.0, delta=0.1)
    grid = np.logspace(-3, np.log10(0.15), 8)
    common = dict(n=16, hamiltonian=ham, dl_list=grid, qmax=8, cutoff=1e-6,
                  t_val=0.0, ckpt_step=3, gpu_ids=ids,
                  diagnostics=True, return_operators=True, checkpoint_compression='dense',
                  check_backward_h=True)
    # Historical stability comparison explicitly opts into the former spectral
    # heuristic. Production defaults now preserve the user's external grid.
    spectrum = np.linalg.eigvalsh(ham.H2_spinless)
    comparison_step = 1.0 / (4.0 * (spectrum[-1] - spectrum[0])**2)
    result = flow.flow_imb_memory_pipeline(**common, reverse_max_step=comparison_step)
    assert result['diagnostics']['operator_roundtrip_max_abs'] < 3e-4
    # Saved checkpoints originate in the original forward mesh, while this
    # explicit comparison refines only replay. Their mismatch is now included
    # in boundary defects (formerly separately reported as recompute_endpoint).
    # Keep the original interior bound and unchanged scaled rejection limit;
    # final operator accuracy is still checked independently below.
    assert result['diagnostics']['h_replay_interior_max_abs'] < 3e-4
    assert result['h_step_roundtrip_max_scaled'] <= 100.0
    assert result['backward_h_check_passed']
    assert result['replay_steps'] > result['steps_evolved']
    np.testing.assert_allclose(result['Imbalance'], 1.0, atol=3e-5)
    fine = flow.flow_imb_memory_pipeline(**common, reverse_max_step=result['reverse_max_step'] / 2)
    assert fine['diagnostics']['operator_roundtrip_max_abs'] < 3e-4
    for key in ('backward2', 'backward4'):
        np.testing.assert_allclose(result['operators'][key], fine['operators'][key], atol=3e-4, rtol=3e-4)

    # Default input-grid behavior must not silently refine a deliberately coarse
    # replay. With the opt-in diagnostic it still reports the unstable endpoint.
    try:
        flow.flow_imb_memory_pipeline(**common)
    except RuntimeError as exc:
        assert 'Unstable backward Hamiltonian' in str(exc)
    else:
        raise AssertionError('unstable inverse Hamiltonian was silently accepted')
    assert not any(t.name == 'memory-flow-recompute' for t in threading.enumerate())

    # A genuinely converged noninteracting case checked against eigendecomposition.
    from types import SimpleNamespace
    h2 = np.array([[-1.0, 0.3], [0.3, 1.0]])
    exact_ham = SimpleNamespace(H2_spinless=h2, H4_spinless=np.zeros((2,) * 4))
    exact = flow.flow_imb_memory_pipeline(2, exact_ham, np.linspace(0, 6, 61), 61, 1e-5,
                                         t_val=0.7, ckpt_step=5, gpu_ids=ids, diagnostics=True)
    assert exact['converged']
    values, vectors = np.linalg.eigh(h2)
    propagator = (vectors * np.exp(-1j * values * 0.7)) @ vectors.T
    expected_density = np.abs(propagator[:, 0])**2
    np.testing.assert_allclose(exact['Density'], expected_density, atol=3e-5, rtol=3e-5)

    fields = ('Imbalance', 'reverse_max_step', 'replay_steps', 'elapsed_s', 'diagnostics',
              'checkpoint_cpu_bytes', 'checkpoint_gpu_bytes', 'solver', 'rtol', 'atol')
    report = dict(passed=True, gpu_ids=ids,
                  n16={k: result[k] for k in fields},
                  n16_finer_anchors={k: fine[k] for k in fields},
                  coarse_reverse_rejected=True,
                  converged_n2=dict(steps=exact['steps_evolved'],
                                    density_error=float(np.max(np.abs(exact['Density'] - expected_density)))))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
