"""CPU checks for lossless snapshots, real restore branches and reverse replay."""
import ast
from dataclasses import replace
import importlib
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torchdiffeq import odeint

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_memory_study.forward_snapshot import (ForwardSnapshot, save_forward_snapshot,
                                                   restored_writer_metrics, capture_run_config)
from flow_imb_memory_study.checkpoint_compression import (CompressionOptions, encode_checkpoint,
                                                         decode_checkpoint)


def metadata(final_step=2):
    return dict(run_config=dict(rtol=1e-6,atol=1e-6,solver='dopri5',substeps=32,
                               ode_error_control='hamiltonian',adaptive_scheduling=False),
        t_val=.3,gpu_ids=[0],final_step=final_step, owner_rank=0, ckpt_step=1, ckpt_step_requested=1,
        checkpoint_plan={}, off2=.01, off4=.001, cutoff=0., h4_cutoff=None,
        converged=False, h2_converged=False, h4_converged=None,
        flow_termination_reason='flow_lmax_insufficient', initialization_metadata={},
        original_forward_s=10., forward_nfe=16, forward_solves=2,
        checkpoint_compression='dense', compression_parameters={},
        rtol=1e-6, atol=1e-6, ode_error_control='hamiltonian', solver='dopri5', substeps=32)


def fixture():
    h2 = torch.diag(torch.tensor([-1., 1.]))
    h2[0,1] = h2[1,0] = .1
    h4 = torch.zeros((2,)*4)
    h4[0,0,1,1] = h4[1,1,0,0] = .1
    o2, o4 = torch.zeros((2,)*3), torch.zeros((2,)*5)
    o2[torch.arange(2), torch.arange(2), torch.arange(2)] = 1
    return [h2, h4, o2, o4]


class ForwardSnapshotTests(unittest.TestCase):
    def save(self, directory, states=None, checkpoints=None):
        state = fixture() if states is None else states
        if checkpoints is None:
            checkpoints = [encode_checkpoint(*state[:2], step, CompressionOptions(mode='dense'))
                           for step in range(3)]
        save_forward_snapshot(directory, n=2, grid=[0., .01, .02], states=[state],
                              ranges=[(0,2)], checkpoints=checkpoints, metadata=metadata())
        return state

    def test_lossless_repeatable_restore_and_frozen_disk_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'saved'
            expected = self.save(path)
            snapshot = ForwardSnapshot(path)
            actual = snapshot.load_states(['cpu'], [(0,2)])[0]
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                a.add_(100)
            reloaded = snapshot.load_states(['cpu'], [(0,2)])[0]
            for a, b in zip(reloaded, expected):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            for record in snapshot.load_checkpoints():
                for a, b in zip(decode_checkpoint(record), expected[:2]):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                snapshot.load_states(['cpu','cpu'], [(0,1),(1,2)])
            with self.assertRaises(FileExistsError):
                self.save(path)

    def test_encoded_checkpoint_payload_and_metadata_preserved(self):
        h2, h4, *operators = fixture()
        records = []
        for index, mode in enumerate(('dense','coo','rsvd')):
            record = encode_checkpoint(h2, h4, index,
                CompressionOptions(mode=mode, atol=1e-6, rtol=1e-5, max_rank=1, min_savings=0.))
            records.append(record)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'saved'
            self.save(path, checkpoints=records)
            loaded=ForwardSnapshot(path).load_checkpoints()
            for a,b in zip(records, loaded):
                self.assertEqual((a.step,a.kind,a.nbytes,a.max_abs_error),
                                 (b.step,b.kind,b.nbytes,b.max_abs_error))
                for aa,bb in zip(a.tensors,b.tensors):
                    torch.testing.assert_close(aa,bb,rtol=0,atol=0)

    def test_corruption_incomplete_commit_and_failed_save(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'saved'
            self.save(path)
            array=path/'batch_0_O4.npy'
            with array.open('r+b') as stream:
                stream.seek(-1,2)
                stream.write(b'\xff')
            with self.assertRaisesRegex(ValueError,'checksum'):
                ForwardSnapshot(path).load_states(['cpu'], [(0,2)])
            incomplete=Path(temporary)/'incomplete'
            incomplete.mkdir()
            (incomplete/'manifest.json').write_text('{"schema_version":1,"complete":false}')
            with self.assertRaisesRegex(ValueError,'incomplete'):
                ForwardSnapshot(incomplete)
            failed=Path(temporary)/'failed'
            state=fixture();state[-1][0,0,0,0,0]=float('nan')
            with self.assertRaises(ValueError):
                self.save(failed,states=state)
            self.assertFalse(failed.exists())
            self.assertEqual(list(Path(temporary).glob('*.partial-*')),[])

    def test_both_actual_pipeline_restore_branches_skip_forward_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'saved'
            expected=self.save(path)
            for filename in ('flow_imb_memory_study/pipeline.py',
                             'code/core/diag_routines/spinless_fermion copy.py'):
                tree=ast.parse((ROOT/filename).read_text())
                impl=next(node for node in tree.body if isinstance(node,ast.FunctionDef)
                          and node.name=='flow_imb_memory_pipeline')
                branches=[node for node in impl.body if isinstance(node,ast.If)
                          and ast.unparse(node.test)=='forward_snapshot is None']
                self.assertEqual(len(branches),2)
                reject=Mock(side_effect=AssertionError('forward work must not run'))
                env=dict(forward_snapshot=ForwardSnapshot(path), forward_devices=['cpu'],
                    forward_ranges=[(0,2)], async_checkpoint_d2h=True, progress_callback=None,
                    restored_writer_metrics=restored_writer_metrics, nfe={'forward_joint':0},
                    _init_flow_imb_memory_gpu_state=reject, _make_flow_gpu_batch=reject,
                    CheckpointWriter=reject)
                exec(compile(ast.fix_missing_locations(ast.Module(branches,[])),filename,'exec'),env)
                reject.assert_not_called()
                self.assertEqual(env['nfe']['forward_joint'],0)
                self.assertEqual(env['forward_s'],0.)
                self.assertEqual(env['checkpoint_d2h_bytes'],0)
                for a,b in zip(env['forward_states'][0],expected):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)

    @torch.no_grad()
    def test_saved_endpoint_reproduces_nonzero_time_reverse_coefficients(self):
        from flow_imb_memory_study.rhs_kernels import forward_optimized,backward_optimized
        from flow_imb_memory_study.operators import _time_evolve_memory_batch_real
        from flow_imb_memory_study.torch_flow import _ex_helper_torch,_no_helper_torch
        ex,no=_ex_helper_torch(2,'cpu'),_no_helper_torch(2,'cpu')
        state=fixture()
        anchors=[state[:2]]
        def solve(kernel,values):
            times=torch.tensor([0.,.01],dtype=torch.float64)
            solution=odeint(lambda t,y:kernel(y,ex,no),tuple(values),times,
                rtol=1e-7,atol=1e-9,options={'step_t':times[1:]})
            return [value[-1].clone() for value in solution]
        for _ in range(2):
            state=solve(forward_optimized,state)
            anchors.append(state[:2])
        records=[encode_checkpoint(*pair,i,CompressionOptions(mode='dense'))
                 for i,pair in enumerate(anchors)]
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'saved'
            self.save(path,states=state,checkpoints=records)
            snapshot=ForwardSnapshot(path)
            for physical_time in (0.,.3,10.):
                outputs=[]
                for restored in (False,True):
                    values=(snapshot.load_states(['cpu'],[(0,2)])[0] if restored
                            else [value.clone() for value in state])
                    hs=([decode_checkpoint(record) for record in snapshot.load_checkpoints()]
                        if restored else anchors)
                    operators=_time_evolve_memory_batch_real(*values[2:],*values[:2],physical_time)
                    for i in (1,0):
                        operators=solve(backward_optimized,(*hs[i+1],*operators))[2:]
                    outputs.append(operators)
                for a,b in zip(*outputs):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_standalone_study_helper_matches_original_core_copy(self):
        self.assertEqual((ROOT/'flow_imb_memory_study/forward_snapshot.py').read_bytes(),
                         (ROOT/'code/core/forward_snapshot.py').read_bytes())

    def test_actual_forward_only_boundary_returns_after_committing_snapshot(self):
        for filename in ('flow_imb_memory_study/pipeline.py',
                         'code/core/diag_routines/spinless_fermion copy.py'):
            tree=ast.parse((ROOT/filename).read_text())
            impl=next(node for node in tree.body if isinstance(node,ast.FunctionDef)
                      and node.name=='flow_imb_memory_pipeline')
            boundary=next(node for node in impl.body if isinstance(node,ast.If)
                and ast.unparse(node.test)=='save_forward_to is not None'
                and any(isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
                        and call.func.id=='save_forward_snapshot' for call in ast.walk(node)))
            function=ast.parse('def save_boundary():\n    pass\n').body[0]
            function.body=[boundary,ast.Expr(ast.Call(ast.Name('physical_work',ast.Load()),[],[]))]
            with tempfile.TemporaryDirectory() as temporary:
                path=Path(temporary)/'saved'
                state=fixture()
                records=[encode_checkpoint(*state[:2],i,CompressionOptions(mode='dense'))
                         for i in range(3)]
                env=dict(metadata(), save_forward_to=path, n=2, grid=np.array([0.,.01,.02]),
                    forward_states=[state], forward_ranges=[(0,2)], checkpoints=records,
                    forward_s=1., nfe={'forward_joint':16}, solves={'forward_joint':2},
                    compression_eps=1e-8, compression_atol=1e-8, compression_rtol=1e-6,
                    compression_max_rank=64, compression_oversample=8, compression_niter=1,
                    compression_min_savings=.05, compression_seed=42,
                    progress_callback=None, forward_only=True, time=time, started=time.perf_counter(),
                    save_forward_snapshot=save_forward_snapshot, capture_run_config=capture_run_config,
                    t_val=.3,ids=[0],physical_work=Mock())
                exec(compile(ast.fix_missing_locations(ast.Module([function],[])),filename,'exec'),env)
                result=env['save_boundary']()
                self.assertTrue(result['forward_only'])
                self.assertFalse(result['full_pipeline_completed'])
                env['physical_work'].assert_not_called()
                self.assertEqual(ForwardSnapshot(path).metadata['forward_nfe'],16)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for full pipeline replay')
    def test_cuda_pipeline_replay_matches_and_never_initializes_forward(self):
        flow=importlib.import_module('flow_imb_memory_study.pipeline')
        model=dict(dim=1,dis_type='linear',d=2.,J=.2,delta=.1)
        common=dict(n=4,gpu_ids='0',t_val=.3,return_operators=True,diagnostics=True,
                    adaptive_scheduling=False,checkpoint_compression='dense',ckpt_step=2,
                    cutoff=0.,retry_joint_on_failure=False)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'saved'
            baseline=flow.flow_imb_memory_pipeline(hamiltonian=model,
                dl_list=np.linspace(0,.1,5),**common)
            saved=flow.flow_imb_memory_pipeline(hamiltonian=model,
                dl_list=np.linspace(0,.1,5),save_forward_to=path,forward_only=True,**common)
            self.assertTrue(saved['forward_only'])
            with patch.object(flow,'_init_flow_imb_memory_gpu_state',side_effect=AssertionError('forward init')), \
                 patch.object(flow,'_make_flow_gpu_batch',side_effect=AssertionError('forward allocation')):
                actual=flow.flow_imb_memory_pipeline(hamiltonian=None,resume_forward_from=path,**common)
            self.assertTrue(actual['forward_skipped'])
            self.assertEqual(actual['ode_solves']['forward_joint'],0)
            self.assertEqual(actual['nfe']['forward_joint'],0)
            for name in baseline['operators']:
                np.testing.assert_allclose(actual['operators'][name],baseline['operators'][name],
                                           atol=3e-5,rtol=5e-5)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
