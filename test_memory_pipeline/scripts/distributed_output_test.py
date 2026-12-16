"""Check distributed CDW reduction and final outputs without an output GPU."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from smoke_test import flow, np, torch


def check_partition(ids):
    # Random full operators exercise both quadratic and interacting terms.
    # Non-contiguous row order and an empty batch model reverse redistribution.
    n = 5
    rng = np.random.default_rng(73)
    o2 = rng.normal(size=(n, n, n)).astype(np.float32)
    o4 = rng.normal(size=(n,) * 5).astype(np.float32)
    occupied = range(0, n, 2)
    expected = np.array([
        sum(float(o2[site, i, i]) for i in occupied)
        + sum(float(o4[site, i, i, j, j] - o4[site, i, j, j, i])
              for i in occupied for j in occupied if i != j)
        for site in range(n)], dtype=np.float64)
    density = np.empty(n)
    contributions = []
    partitions = [[4, 1], [], [3, 0, 2]]
    for rank, sites in enumerate(partitions):
        dev = torch.device(f'cuda:{ids[rank % len(ids)]}')
        local_density, contribution = flow._memory_batch_cdw_contribution(
            torch.tensor(o2[sites], device=dev), torch.tensor(o4[sites], device=dev),
            torch.tensor(sites, dtype=torch.long, device=dev))
        assert contribution.ndim == 0 and contribution.device == dev
        density[sites] = local_density.cpu().numpy()
        contributions.append(contribution.to(f'cuda:{ids[0]}'))
    imbalance = float(torch.stack(contributions).sum())
    reference = 2.0 / n * np.dot(1 - 2 * (np.arange(n) % 2), expected)
    np.testing.assert_allclose(density, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(imbalance, reference, rtol=2e-6, atol=2e-6)
    return dict(partitions=partitions, max_density_error=float(np.max(abs(density - expected))),
                imbalance_error=float(abs(imbalance - reference)))


def check_pipeline(n, ids):
    observed = {'reducing': False, 'd2d': [], 'h_cpu_sources': [], 'density_cpu_sources': []}
    real_reduce = flow._memory_batch_cdw_contribution
    real_cpu, real_to = torch.Tensor.cpu, torch.Tensor.to

    def record_reduce(*args):
        observed['reducing'] = True
        return real_reduce(*args)

    def record_cpu(tensor, *args, **kwargs):
        if (observed['reducing'] and tensor.is_cuda and tensor.dtype == torch.float32
                and tuple(tensor.shape) == (n,)):
            observed['density_cpu_sources'].append(tensor.device.index)
        if (observed['reducing'] and tensor.is_cuda and
                tuple(tensor.shape) in ((n, n), (n,) * 4)):
            observed['h_cpu_sources'].append(tensor.device.index)
        return real_cpu(tensor, *args, **kwargs)

    def record_to(tensor, *args, **kwargs):
        result = real_to(tensor, *args, **kwargs)
        if (observed['reducing'] and tensor.is_cuda and result.is_cuda
                and tensor.device != result.device):
            observed['d2d'].append(dict(shape=list(tensor.shape),
                                       source=tensor.device.index, target=result.device.index))
        return result

    with patch.object(flow, '_memory_batch_cdw_contribution', side_effect=record_reduce), \
            patch.object(torch.Tensor, 'cpu', record_cpu), \
            patch.object(torch.Tensor, 'to', record_to):
        result = flow.flow_imb_memory_pipeline(
            n=n, hamiltonian=dict(dim=1, dis_type='linear', d=.5, J=.15, delta=.1),
            dl_list=np.linspace(0, .025, 13), cutoff=1e-12, t_val=.3,
            gpu_ids=ids, ckpt_step=2, checkpoint_compression='dense',
            return_operators=True, adaptive_window=2)

    assert 'output_gpu_id' not in result
    assert result['telemetry']['segment_count'] == 6
    assert observed['h_cpu_sources'] and all(
        dev == result['forward_sampling_owner'] for dev in observed['h_cpu_sources'])
    scalar_transfers = [copy for copy in observed['d2d'] if copy['shape'] == []]
    vector_transfers = [copy for copy in observed['d2d'] if len(copy['shape']) == 1]
    assert len(scalar_transfers) == min(n, len(ids)) - 1
    assert len(vector_transfers) == 2 * len(scalar_transfers)  # site IDs and density
    assert all(copy['target'] == ids[0] for copy in observed['d2d'])
    assert observed['density_cpu_sources'] == [ids[0]]  # one complete array, no CPU assembly
    assert result['transfers']['imbalance_d2d_bytes'] == 4 * len(scalar_transfers)
    assert set(result['peak_allocated_bytes']) == {
        str(dev) for dev in result['forward_gpu_ids']}
    reference = 2.0 / n * np.dot(1 - 2 * (np.arange(n) % 2), result['Density'])
    np.testing.assert_allclose(result['Imbalance'], reference, rtol=2e-6, atol=2e-6)

    # Returned full operators allow an independent CPU contraction check;
    # no CPU ODE simulation is needed.
    o2, o4 = (result['operators'][key].real for key in ('backward2', 'backward4'))
    occupied = range(0, n, 2)
    expected = np.array([
        sum(float(o2[site, i, i]) for i in occupied)
        + sum(float(o4[site, i, i, j, j] - o4[site, i, j, j, i])
              for i in occupied for j in occupied if i != j)
        for site in range(n)])
    np.testing.assert_allclose(result['Density'], expected, rtol=2e-6, atol=2e-6)
    return dict(n=n, gpu_ids=ids, forward_sampling_owner=result['forward_sampling_owner'],
                h_recompute_gpu=result['reverse_h_recompute_gpu_id'],
                reverse_batch_site_ids=result['reverse_batch_site_ids'],
                h_cpu_sources=observed['h_cpu_sources'], scalar_transfers=scalar_transfers,
                density_vector_transfers=vector_transfers,
                density_cpu_sources=observed['density_cpu_sources'],
                imbalance_d2d_bytes=result['transfers']['imbalance_d2d_bytes'],
                imbalance=float(result['Imbalance']),
                density_reference_error=float(np.max(abs(result['Density'] - expected))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-ids', default='3,1,0,2')
    parser.add_argument('--output', default='test_memory_pipeline/results/distributed_output.json')
    args = parser.parse_args()
    ids = [int(value) for value in args.gpu_ids.split(',')]
    partition = check_partition(ids)
    cases = []
    for n, selected in ((5, ids), (5, ids[:2]), (2, ids), (4, ids[:1])):
        cases.append(check_pipeline(n, selected))
        print('PASS distributed outputs', n, selected, flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(passed=True, partition=partition, cases=cases), indent=2) + '\n')
    print('PASS', output, flush=True)


if __name__ == '__main__':
    main()
