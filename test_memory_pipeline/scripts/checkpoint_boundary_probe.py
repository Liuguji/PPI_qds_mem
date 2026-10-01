"""Inspect saved-checkpoint versus replay endpoint defects on a short n=16 flow."""
import argparse
import importlib.util
import json
from pathlib import Path

from smoke_test import flow, np
from models.models import hamiltonian


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    ham = hamiltonian('spinless fermion', 'linear', intr=True)
    ham.build(16, 2, 1.0, 1.0, x=0.0, delta=0.1)
    grid = np.logspace(-3, np.log10(.15), 8)
    eigenvalues = np.linalg.eigvalsh(ham.H2_spinless)
    step = 1. / (4 * (eigenvalues[-1] - eigenvalues[0])**2)
    common = dict(n=16, hamiltonian=ham, dl_list=grid, cutoff=1e-6, t_val=0.,
                  ckpt_step=3, gpu_ids=[0, 1], diagnostics=True, return_operators=True,
                  checkpoint_compression='dense', check_backward_h=True)
    old = None
    if args.previous_source:
        spec = importlib.util.spec_from_file_location(
            'core.diag_routines.boundary_previous', args.previous_source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        old = module.flow_imb_memory_pipeline(**common, reverse_max_step=step)
    cases = []
    for factor in (1., .5):
        result = flow.flow_imb_memory_pipeline(**common, reverse_max_step=step * factor)
        item = dict(factor=factor, diagnostics=result['diagnostics'],
                    replay_steps=result['replay_steps'], h_recompute_steps=result['h_recompute_steps'],
                    ode_solves=result['ode_solves'], imbalance=float(result['Imbalance']))
        if old is not None:
            item['previous_diagnostics'] = old['diagnostics']
            item['max_operator_difference'] = {
                key: float(np.max(np.abs(result['operators'][key] - old['operators'][key])))
                for key in ('backward2', 'backward4')}
            for key in ('backward2', 'backward4'):
                np.testing.assert_allclose(result['operators'][key], old['operators'][key],
                                           atol=3e-4, rtol=3e-4)
        assert result['diagnostics']['operator_roundtrip_max_abs'] < 3e-4
        assert result['h_step_roundtrip_max_scaled'] <= 100
        cases.append(item)
        print(json.dumps(item), flush=True)
    args.output.write_text(json.dumps(dict(passed=True, cases=cases), indent=2) + '\n')


if __name__ == '__main__':
    main()
