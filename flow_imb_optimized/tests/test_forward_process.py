"""Forward-worker transport, cleanup and equality at the production entry."""
import multiprocessing
import subprocess
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from flow_imb_optimized.forward_process import ForwardProcesses, _chunks, _worker
from flow_imb_optimized.pipeline import flow_imb_memory_pipeline


class ForwardProcessTests(unittest.TestCase):
    def test_unknown_executor_fails_before_cuda_initialization(self):
        with self.assertRaisesRegex(ValueError, 'forward_executor'):
            flow_imb_memory_pipeline(4, {}, forward_executor='unknown')

    def test_owner_solve_uses_fresh_thread_precision_and_grad_state(self):
        def modes(_):
            return (torch.is_inference_mode_enabled(), torch.is_grad_enabled(),
                    torch.is_autocast_enabled('cpu'), torch.is_autocast_enabled('cuda'))

        ranks = ForwardProcesses([torch.device('cpu')], [(0, 2)], 0, torch.eye(2),
                                 torch.zeros((2,)*4), 'reference', {})
        with ranks, torch.inference_mode(), torch.autocast('cpu'):
            previous_cuda = torch.is_autocast_enabled('cuda')
            try:
                # The TLS flag can be tested without launching CUDA kernels.
                torch.set_autocast_enabled('cuda', True)
                self.assertEqual(modes(None), (True, False, True, True))
                self.assertEqual(ranks.solve_owner(modes, None), (False, True, False, False))
                self.assertEqual(modes(None), (True, False, True, True))
            finally:
                torch.set_autocast_enabled('cuda', previous_cuda)

    def test_worker_cuda_oom_reaches_parent_as_cuda_oom(self):
        ranks = ForwardProcesses([torch.device('cpu')], [(0, 2)], 0, torch.eye(2),
                                 torch.zeros((2,)*4), 'reference', {})
        parent, child = multiprocessing.Pipe()
        with parent, patch('flow_imb_optimized.forward_process._run_rank',
                           side_effect=torch.cuda.OutOfMemoryError('allocation failed')):
            _worker(child)
            ranks.workers[1] = parent, None
            with self.assertRaisesRegex(torch.cuda.OutOfMemoryError, 'allocation failed'):
                ranks._receive(1, 'solved')

    def test_large_endpoint_finishes_with_its_original_tensor_strides(self):
        parent, child = multiprocessing.Pipe()
        state = torch.arange(2200000, dtype=torch.float32).reshape(1000, 2200).t()
        devices = [torch.device('cpu')] * 2
        ranks = ForwardProcesses(devices, [(0, 1), (1, 2)], 0,
                                 torch.eye(2), torch.zeros((2,)*4), 'reference', {})
        with subprocess.Popen(['true']) as proc:
            ranks.workers[1] = (parent, proc)
            def send():
                with child:
                    self.assertIsNone(child.recv())
                    child.send(('final', ([(state.shape, state.stride())], {'nfe': 7})))
                    for chunk in _chunks(state.contiguous()):
                        child.send_bytes(chunk)

            sender = threading.Thread(target=send)
            sender.start()
            try:
                (rank, (actual,), metrics), = list(ranks.final_states())
                self.assertEqual(rank, 1)
                self.assertEqual(metrics['nfe'], 7)
                self.assertEqual(actual.stride(), state.stride())
                self.assertTrue(torch.equal(state, actual))
            finally:
                ranks._close()
                sender.join()

    def test_spawn_failure_closes_all_workers(self):
        # Exercise the real child bootstrap and error propagation on CPU hosts.
        missing = torch.device('cuda', torch.cuda.device_count() + 1)
        ranks = ForwardProcesses([torch.device('cpu'), missing], [(0, 1), (1, 2)], 0,
                                 torch.eye(2), torch.zeros((2,)*4), 'reference', {})
        with self.assertRaisesRegex(RuntimeError, 'Forward rank 1 failed'):
            with ranks:
                self.fail('A nonexistent device must fail initialization')
        self.assertFalse(ranks.workers)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, 'requires two CUDA GPUs')
    def test_process_and_thread_solve_same_sites_and_checkpoints(self):
        grid = np.linspace(0., .002, 6)
        config = dict(dl_list=grid, ckpt_step=2, gpu_ids=[1, 0], operator_counts=[3, 1],
                      segment_slots=2, cutoff=0., t_val=10., check_operator_finite=True,
                      checkpoint_compression='dense', return_operators=True)
        results = [flow_imb_memory_pipeline(4, dict(dim=2, dis_type='linear'),
                                            forward_executor=mode, **config)
                   for mode in ('thread', 'process')]
        old, new = results
        for key in ('steps_evolved', 'nfe', 'ode_solves', 'derivative_cache_hits',
                    'checkpoint_steps', 'flow_termination_reason', 'operator_site_ids'):
            self.assertEqual(old[key], new[key], key)
        self.assertEqual(new['checkpoint_steps'], [0, 2, 4, 5])
        self.assertEqual(new['forward_sampling_owner'], 0)
        self.assertEqual(set(new['forward_process_workers']), {'1'})
        for key in ('Density', 'Imbalance', 'H0_diag', 'Hint', 'LIOM Interactions'):
            np.testing.assert_array_equal(old[key], new[key], err_msg=key)
        for key in old['operators']:
            np.testing.assert_array_equal(old['operators'][key], new['operators'][key], err_msg=key)
        self.assertGreater(new['forward_process_workers']['1']['derivative_cache_hits'], 0)
        self.assertGreater(new['forward_process_workers']['1']['peak_allocated_bytes'], 0)
