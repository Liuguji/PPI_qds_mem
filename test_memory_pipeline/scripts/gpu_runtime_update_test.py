"""Short multi-GPU regression for GPU initialization and transfer scheduling."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import threading
from types import SimpleNamespace
from unittest.mock import patch

from smoke_test import flow, np, torch
from core.memory_pipeline_devices import build_gpu_hamiltonian, detect_gpu_link_topology
from core.init import Hinit, Hint_init


def link_counters(gpu):
    result = subprocess.run(['nvidia-smi', 'nvlink', '-i', str(gpu), '-gt', 'd'],
                            capture_output=True, text=True, timeout=5)
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-ids', default='0,1,2,3')
    parser.add_argument('--output', default='test_memory_pipeline/results/gpu_runtime_update.json')
    args = parser.parse_args()
    ids = [int(i) for i in args.gpu_ids.split(',')]
    topology = detect_gpu_link_topology(ids)
    cases = []
    # CPU work here builds only tiny arrays; no CPU flow simulation is run.
    for n, dim in ((4, 1), (9, 2), (8, 3)):
        for dis_type in ('linear', 'curved'):
            config = dict(dim=dim, dis_type=dis_type, d=1.3, J=.2, delta=.1, x=.05)
            h2, h4, _ = build_gpu_hamiltonian(n, config, f'cuda:{ids[0]}')
            expected2 = Hinit(n, 1.3, .2, dis_type, x=.05, dim=dim).astype(np.float32)
            expected4 = Hint_init(n, .1, dim=dim).astype(np.float32)
            np.testing.assert_array_equal(h2.cpu().numpy(), expected2)
            np.testing.assert_array_equal(h4.cpu().numpy(), expected4)
            cases.append(f'gpu_builder_{dis_type}_dim{dim}')
    config = dict(dim=2, dis_type='random', seed=73)
    h2, h4, _ = build_gpu_hamiltonian(4, config, f'cuda:{ids[0]}')
    other2, other4, _ = build_gpu_hamiltonian(4, config, f'cuda:{ids[-1]}')
    assert torch.equal(h2, other2.to(h2.device))
    assert torch.equal(h4, other4.to(h4.device))
    cases.append('cuda_random_replicas')

    records = []
    configs = [(4, 2, ids), (5, 1, ids[:2]), (4, 2, [ids[-1]])]
    for n, dim, selected in configs:
        params = dict(dim=dim, dis_type='linear', d=.5, J=.15, delta=.1)
        common = dict(n=n, dl_list=np.linspace(0, .025, 13), cutoff=1e-12,
                      t_val=.15, gpu_ids=selected, ckpt_step=2,
                      checkpoint_compression='dense', diagnostics=True,
                      return_operators=True, adaptive_window=2)
        calls = []
        real_finite = torch.isfinite

        def record_finite(value, *a, **kw):
            calls.append(tuple(value.shape))
            return real_finite(value, *a, **kw)

        with patch.object(torch, 'isfinite', side_effect=record_finite):
            result = flow.flow_imb_memory_pipeline(hamiltonian=params, **common)
        assert not any(len(shape) in (3, 5) for shape in calls), calls
        assert result['check_operator_finite'] is False
        assert result['ode_error_control_retry'] is None
        assert result['initialization_metadata']['source'] == 'gpu_model_parameters'
        assert result['check_backward_h'] is False
        assert result['backward_h_check_passed'] is None
        assert result['h_step_roundtrip_max_abs'] is None
        assert result['h_step_roundtrip_max_scaled'] is None
        assert result['diagnostics']['backward_h_check_passed'] is None
        assert result['physical_time_scheme'] == 'per_gpu_vectorized_real_imag'
        assert sum(result['forward_batch_sizes']) == n
        assert sorted(sum(result['reverse_batch_site_ids'], [])) == list(range(n))
        assert result['telemetry']['segment_count'] == 6
        assert result['checkpoint_gpu_bytes'] == 0
        assert len(result['live_state_devices']) == len(selected)
        # Exact supplied values exercise the compatibility path with all checks
        # enabled and a different payload-ring size; output must be unchanged.
        h2, h4, _ = build_gpu_hamiltonian(n, params, f'cuda:{selected[0]}')
        ham = SimpleNamespace(H2_spinless=h2.cpu().numpy(), H4_spinless=h4.cpu().numpy())
        reference = flow.flow_imb_memory_pipeline(
            hamiltonian=ham, check_operator_finite=True, check_backward_h=True,
            checkpoint_prefetch_slots=2,
            **common)
        assert reference['backward_h_check_passed'] is True
        assert reference['diagnostics']['backward_h_check_passed'] is True
        for key in ('forward2', 'forward4', 'backward2', 'backward4'):
            np.testing.assert_allclose(result['operators'][key], reference['operators'][key],
                                       rtol=4e-5, atol=3e-6)
        records.append(dict(n=n, gpu_ids=selected, elapsed_s=result['elapsed_s'],
                            default_operator_scans=0, imbalance=float(result['Imbalance']),
                            checkpoint_slots=result['checkpoint_prefetch_slots'],
                            segment_count=result['telemetry']['segment_count'],
                            h_step_max_scaled=result['h_step_roundtrip_max_scaled'],
                            h2d_bytes=result['transfers']['h2d_bytes'],
                            d2d_bytes=result['transfers']['d2d_bytes']))
        print('PASS pipeline', n, selected, flush=True)
    assert not any(t.name == 'memory-flow-recompute' for t in threading.enumerate())

    # Exercise the same source/destination-stream copy contract on NVLink.
    transfer = {}
    if len(ids) > 1:
        src, dst = ids[:2]
        source = torch.ones(16 * 1024 * 1024, dtype=torch.float32, device=f'cuda:{src}')
        destination = torch.empty_like(source, device=f'cuda:{dst}')
        send, receive = torch.cuda.Stream(device=src), torch.cuda.Stream(device=dst)
        for dev in (src, dst):
            torch.cuda.synchronize(dev)
        physical_src = topology['logical_to_physical'].get(str(src))
        before = link_counters(physical_src) if physical_src is not None else ''
        begin, done = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(send), torch.cuda.stream(receive):
            destination.copy_(source, non_blocking=True)
        receive.synchronize()
        with torch.cuda.stream(send), torch.cuda.stream(receive):
            begin.record(send)
            for _ in range(32):
                destination.copy_(source, non_blocking=True)
            done.record(send)
        done.synchronize()
        receive.synchronize()
        after = link_counters(physical_src) if physical_src is not None else ''
        assert bool((destination == 1).all())
        seconds = begin.elapsed_time(done) / 1000
        transfer = dict(source=src, destination=dst, size_bytes=source.numel() * 4,
                        repetitions=32, seconds=seconds,
                        effective_GB_s=32 * source.numel() * 4 / seconds / 1e9,
                        nvlink_counters_before=before, nvlink_counters_after=after)
        before_tx = dict((int(link), int(value)) for link, value in re.findall(
            r'Link\s+(\d+):\s+Data Tx:\s+(\d+)\s+KiB', before))
        after_tx = dict((int(link), int(value)) for link, value in re.findall(
            r'Link\s+(\d+):\s+Data Tx:\s+(\d+)\s+KiB', after))
        deltas = {str(link): after_tx[link] - value for link, value in before_tx.items()
                  if link in after_tx and after_tx[link] > value}
        transfer['nvlink_tx_delta_KiB'] = deltas
        transfer['nvlink_traffic_observed'] = bool(deltas)
    report = dict(passed=True, builder_cases=cases, pipeline_cases=records,
                  topology=topology, transfer=transfer)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print('PASS', output, flush=True)


if __name__ == '__main__':
    main()
