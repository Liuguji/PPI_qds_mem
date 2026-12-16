"""Full CPU pipeline differential matrix; optional real CUDA differential matrix.

CPU transport adaptation is explicitly test-only. CUDA tests exercise the
unmodified public pipeline and remain skipped when no CUDA device is present.
"""
import argparse
from contextlib import redirect_stdout
import importlib
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).parent))
from cpu_pipeline_harness import make_pipeline
from gpu_smoke import make_hamiltonian,scipy_reference
from flow_imb_memory_study import forward_snapshot as snapshots
from test_forward_snapshot import fixture,metadata

ROWS=[]


class SnapshotContractTests(unittest.TestCase):
    def save(self,path,*,config=None,state=None):
        meta=metadata()
        if config is not None:meta['run_config']=config
        values=fixture() if state is None else state
        from flow_imb_memory_study.checkpoint_compression import CompressionOptions,encode_checkpoint
        records=[encode_checkpoint(*values[:2],i,CompressionOptions(mode='dense')) for i in range(3)]
        snapshots.save_forward_snapshot(path,n=2,grid=[0,.01,.02],states=[values],ranges=[(0,2)],
                                         checkpoints=records,metadata=meta)

    def test_restore_preserves_noncontiguous_tensor_strides_and_bits(self):
        values=[torch.arange(v.numel(),dtype=v.dtype).reshape(v.shape) for v in fixture()]
        values=[values[0].T,values[1].permute(3,2,1,0),
                values[2].transpose(1,2),values[3].permute(0,4,3,2,1)]
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'cache';self.save(path,state=values)
            loaded=snapshots.ForwardSnapshot(path).load_states(['cpu'],[(0,2)])[0]
            for a,b in zip(loaded,values):
                self.assertEqual(a.stride(),b.stride())
                self.assertEqual(a.numpy().tobytes(),b.numpy().tobytes())

    def test_manifest_settings_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'cache';self.save(path)
            manifest=path/'manifest.json'
            data=json.loads(manifest.read_text());data['metadata']['rtol']=.1
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'manifest checksum'):
                snapshots.ForwardSnapshot(path)

    def test_actual_coo_and_lowrank_payloads_survive_without_reencoding(self):
        from dataclasses import replace
        from flow_imb_memory_study.checkpoint_compression import CompressionOptions,encode_checkpoint,decode_checkpoint
        n=6
        h2=torch.diag(torch.arange(n,dtype=torch.float32))
        h4=torch.zeros((n,)*4)
        for i in range(n-1):
            h4[i,i,i+1,i+1]=h4[i+1,i+1,i,i]=.1
        state=[h2,h4,torch.zeros((n,)*3),torch.zeros((n,)*5)]
        for kind in ('coo','rsvd'):
            packet=encode_checkpoint(h2,h4,0,CompressionOptions(mode=kind,max_rank=1,
                min_savings=0.,atol=1e-6,rtol=1e-6))
            self.assertEqual(packet.kind,kind)
            with tempfile.TemporaryDirectory() as temporary:
                path=Path(temporary)/'cache'
                snapshots.save_forward_snapshot(path,n=n,grid=[0,.01,.02],states=[state],ranges=[(0,n)],
                    checkpoints=[replace(packet,step=i) for i in range(3)],metadata=metadata())
                loaded=snapshots.ForwardSnapshot(path).load_checkpoints()[0]
                self.assertEqual(loaded.kind,kind)
                for a,b in zip(packet.tensors,loaded.tensors):
                    self.assertEqual(a.stride(),b.stride())
                    self.assertEqual(a.numpy().tobytes(),b.numpy().tobytes())
                for a,b in zip(decode_checkpoint(packet),decode_checkpoint(loaded)):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_multirank_h_replicas_and_saved_sampling_owner_are_retained(self):
        from flow_imb_memory_study.checkpoint_compression import CompressionOptions,encode_checkpoint
        import ast
        values=fixture()
        states=[[values[0].clone()+rank,values[1].clone()+rank,
                 values[2][rank:rank+1].clone(),values[3][rank:rank+1].clone()] for rank in (0,1)]
        meta=metadata();meta.update(owner_rank=1,gpu_ids=[0,1])
        records=[encode_checkpoint(*states[1][:2],i,CompressionOptions(mode='dense')) for i in range(3)]
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'cache'
            snapshots.save_forward_snapshot(path,n=2,grid=[0,.01,.02],states=states,ranges=[(0,1),(1,2)],
                checkpoints=records,metadata=meta)
            for filename in ('flow_imb_memory_study/pipeline.py','code/core/diag_routines/spinless_fermion copy.py'):
                tree=__import__('ast').parse((ROOT/filename).read_text())
                impl=next(node for node in tree.body if isinstance(node,ast.FunctionDef)
                          and node.name=='flow_imb_memory_pipeline')
                branch=next(node for node in impl.body if isinstance(node,ast.If)
                    and ast.unparse(node.test)=='forward_snapshot is None'
                    and isinstance(node.body[0],ast.Assign)
                    and ast.unparse(node.body[0].targets[0])=='forward_states')
                env=dict(forward_snapshot=snapshots.ForwardSnapshot(path),
                    forward_devices=[torch.device('cpu:0'),torch.device('cpu:1')],forward_ranges=[(0,1),(1,2)],
                    async_checkpoint_d2h=True,progress_callback=None,
                    restored_writer_metrics=snapshots.restored_writer_metrics)
                exec(compile(ast.fix_missing_locations(ast.Module([branch],[])),filename,'exec'),env)
                self.assertEqual(env['owner_rank'],1)
                self.assertEqual(env['forward_owner_device'],torch.device('cpu:1'))
                for actual,expected in zip(env['forward_states'],states):
                    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_omitted_defaults_are_restored_explicit_changes_require_experiment(self):
        def implementation(n,hamiltonian,*,gpu_ids='0',t_val=0.,rtol=None,atol=None,
                           ode_error_control='hamiltonian',solver='dopri5',substeps=32,
                           adaptive_scheduling=False,snapshot_mode='equivalent',
                           resume_forward_from=None,_snapshot_resume_report=None):pass
        config=dict(rtol=2e-7,atol=3e-9,ode_error_control='joint',solver='rk4',substeps=7,
                    adaptive_scheduling=False)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'cache';self.save(path,config=config)
            args,kwargs=snapshots.prepare_snapshot_resume(implementation,(2,None),dict(resume_forward_from=path))
            bound=inspect.signature(implementation).bind(*args,**kwargs).arguments
            for key,value in config.items():self.assertEqual(bound[key],value)
            self.assertEqual(bound['t_val'],.3)
            with self.assertRaisesRegex(ValueError,'Equivalent resume rejected'):
                snapshots.prepare_snapshot_resume(implementation,(2,None),dict(resume_forward_from=path,rtol=1e-6))
            _,kwargs=snapshots.prepare_snapshot_resume(implementation,(2,None),
                dict(resume_forward_from=path,rtol=1e-6,snapshot_mode='experiment'))
            self.assertEqual(kwargs['_snapshot_resume_report']['option_changes']['rtol']['current'],1e-6)
            current=snapshots.numerical_environment();current['allow_tf32']=not current['allow_tf32']
            with patch.object(snapshots,'numerical_environment',return_value=current):
                with self.assertRaisesRegex(ValueError,'runtime'):
                    snapshots.prepare_snapshot_resume(implementation,(2,None),dict(resume_forward_from=path))
            with patch.object(snapshots,'_sources',return_value={'different.py':'changed'}):
                with self.assertRaisesRegex(ValueError,'source'):
                    snapshots.prepare_snapshot_resume(implementation,(2,None),dict(resume_forward_from=path))


class CpuFullPipelineEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipelines={kind:make_pipeline(kind) for kind in ('study','core')}

    def test_continuous_vs_restored_matrix(self):
        cases=[
            ('ham_dense',dict(ode_error_control='hamiltonian',checkpoint_compression='dense',ckpt_step=1)),
            ('joint_coo',dict(ode_error_control='joint',checkpoint_compression='coo',ckpt_step=3)),
            ('joint_rsvd',dict(ode_error_control='joint',checkpoint_compression='rsvd',ckpt_step=3)),
            ('rk4_auto',dict(solver='rk4',substeps=3,checkpoint_compression='auto',ckpt_step=2)),
            ('auto_checkpoint',dict(ckpt_step=None,checkpoint_compression='dense')),
            ('early_stop',dict(cutoff=.3,ckpt_step=3,checkpoint_compression='dense')),
        ]
        for kind,(flow,scope) in self.pipelines.items():
            extra=([('lowmem',dict(ode_backend='lowmem',ode_error_control='joint',ckpt_step=3)),
                    ('zero_interval',dict())] if kind=='study' else
                   [('reverse_batch1',dict(reverse_operator_batch_size=1,ode_error_control='joint',ckpt_step=3)),
                    ('reverse_batch3',dict(reverse_operator_batch_size=3,ckpt_step=2))])
            for case,options in cases+extra:
                for t_val in (0.,.3,10.):
                    with self.subTest(kind=kind,case=case,t=t_val),tempfile.TemporaryDirectory() as temporary:
                        cache=Path(temporary)/'cache'
                        settings=dict(n=4,gpu_ids='0',adaptive_scheduling=False,prefetch=False,
                            cutoff=0.,t_val=t_val,rtol=2e-7,atol=2e-8,reverse_max_step=.019,
                            diagnostics=True,return_operators=True)
                        settings.update(options)
                        grid=np.array([0.]) if case=='zero_interval' else np.linspace(0,.12,7)
                        with redirect_stdout(io.StringIO()):
                            baseline=flow(hamiltonian=make_hamiltonian(),dl_list=grid,
                                          save_forward_to=cache,**settings)
                            with patch.dict(scope,{'_init_flow_imb_memory_gpu_state':lambda *a: self.fail('forward initialized'),
                                                  '_make_flow_gpu_batch':lambda *a: self.fail('forward allocated')}):
                                actual=flow(n=4,hamiltonian=None,resume_forward_from=cache,
                                    diagnostics=True,return_operators=True,require_snapshot_reference=True,
                                    snapshot_compare_atol=0.,snapshot_compare_rtol=0.)
                        report=actual['snapshot_equivalence']
                        if case=='early_stop':
                            self.assertLess(baseline['steps_evolved'],len(grid)-1)
                        self.assertTrue(report['equivalence_certified'])
                        self.assertTrue(report['bitwise'])
                        self.assertEqual(actual['ode_solves']['forward_joint'],0)
                        self.assertEqual(actual['nfe']['recompute_h'],baseline['nfe']['recompute_h'])
                        self.assertEqual(actual['nfe']['backward_joint'],baseline['nfe']['backward_joint'])
                        for name in baseline['operators']:
                            np.testing.assert_array_equal(actual['operators'][name],baseline['operators'][name])
                        for name in ('Density','Imbalance','H0_diag','Hint'):
                            np.testing.assert_array_equal(actual[name],baseline[name])
                        oracle_max_abs=0.
                        if baseline['steps_evolved']>0:
                            oracle=scipy_reference(make_hamiltonian(),grid[:baseline['steps_evolved']+1],t_val)
                            for name,value in baseline['operators'].items():
                                np.testing.assert_allclose(value,oracle[name],atol=3e-5,rtol=5e-5)
                                oracle_max_abs=max(oracle_max_abs,float(np.max(np.abs(value-oracle[name]))))
                        ROWS.append(dict(kind=kind,case=case,t_val=t_val,bitwise=True,
                            max_abs=report['max_abs'],backward_nfe=actual['nfe']['backward_joint'],
                            checkpoint_formats=baseline['checkpoint_formats'],oracle_max_abs=oracle_max_abs,
                            reverse_entry_bitwise=report['configuration']['reverse_entry']['bitwise_match']))

    def test_full_h_convergence_then_complete_reverse(self):
        for kind,(flow,scope) in self.pipelines.items():
            for n in (4,5):
                with self.subTest(kind=kind,n=n),tempfile.TemporaryDirectory() as temporary:
                    cache=Path(temporary)/'cache'
                    options=dict(n=n,hamiltonian=make_hamiltonian(n),dl_list=np.linspace(0,30.,601),
                        gpu_ids='0',cutoff=1e-3,t_val=10.,rtol=2e-7,atol=2e-8,
                        ode_error_control='joint',check_backward_h=True,check_operator_finite=True,
                        ckpt_step=7,checkpoint_compression='coo',adaptive_scheduling=False,prefetch=False,
                        return_operators=True,save_forward_to=cache)
                    if kind=='study':options['ode_backend']='lowmem'
                    else:options['reverse_operator_batch_size']=2
                    with redirect_stdout(io.StringIO()):
                        baseline=flow(**options)
                        actual=flow(n=n,hamiltonian=None,resume_forward_from=cache,
                            return_operators=True,require_snapshot_reference=True,
                            snapshot_compare_atol=0.,snapshot_compare_rtol=0.)
                    self.assertTrue(baseline['converged'])
                    self.assertTrue(actual['snapshot_equivalence']['bitwise'])
                    self.assertTrue(actual['snapshot_equivalence']['equivalence_certified'])
                    self.assertTrue(actual['backward_h_check_passed'])
                    for name in baseline['operators']:
                        np.testing.assert_array_equal(actual['operators'][name],baseline['operators'][name])
                    ROWS.append(dict(kind=kind,case='fully_converged',n=n,t_val=10.,bitwise=True,
                        max_abs=actual['snapshot_equivalence']['max_abs'],steps=baseline['steps_evolved'],
                        flow_time=baseline['flow_time_reached'],backward_nfe=actual['nfe']['backward_joint'],
                        reverse_entry_bitwise=actual['snapshot_equivalence']['configuration']['reverse_entry']['bitwise_match']))

    def test_zero_interaction_and_empty_coo_payloads(self):
        for kind,(flow,scope) in self.pipelines.items():
            for n in (1,2):
                with self.subTest(kind=kind,n=n),tempfile.TemporaryDirectory() as temporary:
                    cache=Path(temporary)/'cache';ham=make_hamiltonian(n);ham.H4_spinless.fill(0)
                    with redirect_stdout(io.StringIO()):
                        baseline=flow(n=n,hamiltonian=ham,dl_list=np.linspace(0,.1,5),gpu_ids='0',
                            cutoff=0.,t_val=10.,ckpt_step=2,checkpoint_compression='coo',
                            adaptive_scheduling=False,prefetch=False,save_forward_to=cache,
                            return_operators=True)
                        actual=flow(n=n,hamiltonian=None,resume_forward_from=cache,
                            require_snapshot_reference=True,return_operators=True,
                            snapshot_compare_atol=0.,snapshot_compare_rtol=0.)
                    self.assertGreater(baseline['checkpoint_formats']['coo'],0)
                    self.assertTrue(actual['snapshot_equivalence']['bitwise'])
                    for name in baseline['operators']:
                        np.testing.assert_array_equal(actual['operators'][name],baseline['operators'][name])
                    ROWS.append(dict(kind=kind,case='zero_interaction',n=n,bitwise=True,max_abs=0.))

    def test_complete_pipeline_with_accepted_lossy_rsvd_checkpoints(self):
        for kind,(flow,scope) in self.pipelines.items():
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as temporary:
                cache=Path(temporary)/'cache'
                # The looser codec threshold deliberately exercises accepted
                # low-rank payloads. ODE and comparison tolerances stay strict.
                with redirect_stdout(io.StringIO()):
                    baseline=flow(n=6,hamiltonian=make_hamiltonian(6),dl_list=np.linspace(0,.001,7),
                        gpu_ids='0',cutoff=0.,t_val=10.,rtol=2e-7,atol=2e-8,
                        ckpt_step=2,checkpoint_compression='rsvd',compression_max_rank=1,
                        compression_atol=1e-3,compression_rtol=1e-3,compression_min_savings=0.,
                        adaptive_scheduling=False,prefetch=False,save_forward_to=cache,
                        return_operators=True)
                    actual=flow(n=6,hamiltonian=None,resume_forward_from=cache,
                        require_snapshot_reference=True,return_operators=True,
                        snapshot_compare_atol=0.,snapshot_compare_rtol=0.)
                self.assertGreater(baseline['checkpoint_formats']['rsvd'],1)
                self.assertTrue(actual['snapshot_equivalence']['bitwise'])
                for name in baseline['operators']:
                    np.testing.assert_array_equal(actual['operators'][name],baseline['operators'][name])
                ROWS.append(dict(kind=kind,case='accepted_rsvd_pipeline',n=6,bitwise=True,max_abs=0.,
                                 checkpoint_formats=baseline['checkpoint_formats']))

    def test_coefficient_corruption_is_rejected_even_when_density_matches(self):
        flow,scope=self.pipelines['study']
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary)/'cache'
            with redirect_stdout(io.StringIO()):
                flow(n=4,hamiltonian=make_hamiltonian(),gpu_ids='0',dl_list=np.linspace(0,.1,5),
                    cutoff=0.,t_val=.3,adaptive_scheduling=False,prefetch=False,
                    checkpoint_compression='dense',save_forward_to=cache)
            original=scope['get_kernels']
            def corrupt(backend):
                forward,backward,h=original(backend)
                def bad(state,*args):
                    result=list(backward(state,*args));result[5]=result[5].clone()
                    result[5][0,0,1,2,3]+=.1
                    return tuple(result)
                return forward,bad,h
            with patch.dict(scope,{'get_kernels':corrupt}):
                with self.assertRaises(snapshots.SnapshotEquivalenceError) as failure:
                    flow(n=4,hamiltonian=None,resume_forward_from=cache,require_snapshot_reference=True)
            report=failure.exception.report
            self.assertFalse(report['verified'])
            self.assertTrue(report['checks']['density']['passed'])
            self.assertFalse(report['checks']['site_0_component_3']['passed'])

    def test_reference_required_and_changed_time_are_not_silently_certified(self):
        flow,_=self.pipelines['study']
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary)/'cache'
            with redirect_stdout(io.StringIO()):
                flow(n=4,hamiltonian=make_hamiltonian(),gpu_ids='0',dl_list=np.linspace(0,.05,4),
                    cutoff=0.,t_val=.3,adaptive_scheduling=False,prefetch=False,
                    save_forward_to=cache,forward_only=True)
                report=flow(n=4,hamiltonian=None,resume_forward_from=cache)['snapshot_equivalence']
            self.assertEqual(report['status'],'no_continuous_reference')
            self.assertFalse(report['equivalence_certified'])
            with self.assertRaisesRegex(ValueError,'No completed continuous reverse reference'):
                flow(n=4,hamiltonian=None,resume_forward_from=cache,require_snapshot_reference=True)

    def test_changed_reverse_entry_stops_before_any_backward_rhs(self):
        flow,scope=self.pipelines['study']
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary)/'cache'
            with redirect_stdout(io.StringIO()):
                flow(n=4,hamiltonian=make_hamiltonian(),gpu_ids='0',dl_list=np.linspace(0,.05,4),
                    cutoff=0.,t_val=.3,adaptive_scheduling=False,prefetch=False,save_forward_to=cache)
            original=scope['_time_evolve_memory_batch_real']
            calls=[]
            original_kernels=scope['get_kernels']
            def changed(*args):
                state=list(original(*args));state[3][0,0,1,2,3]+=.1
                return state
            def tracked(backend):
                f,b,h=original_kernels(backend)
                def backward(*args):calls.append(1);return b(*args)
                return f,backward,h
            with patch.dict(scope,{'_time_evolve_memory_batch_real':changed,'get_kernels':tracked}):
                with self.assertRaisesRegex(ValueError,'No reverse ODE was executed'):
                    flow(n=4,hamiltonian=None,resume_forward_from=cache)
            self.assertEqual(calls,[])

    def test_failed_continuous_reverse_still_keeps_identical_entry_for_retry(self):
        flow,scope=self.pipelines['study']
        original=scope['get_kernels']
        def failing(backend):
            f,b,h=original(backend)
            def backward(*args):raise RuntimeError('injected reverse failure')
            return f,backward,h
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary)/'cache'
            with patch.dict(scope,{'get_kernels':failing}),redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError) as failure:
                    flow(n=4,hamiltonian=make_hamiltonian(),gpu_ids='0',dl_list=np.linspace(0,.05,4),
                        cutoff=0.,t_val=.3,adaptive_scheduling=False,prefetch=False,save_forward_to=cache)
                self.assertIn('injected reverse failure',str(failure.exception.__cause__))
                self.assertTrue((cache/'reverse_entry/manifest.json').exists())
                self.assertFalse((cache/'reverse_reference').exists())
                events=[]
                with self.assertRaises(RuntimeError) as failure:
                    flow(n=4,hamiltonian=None,resume_forward_from=cache,progress_callback=events.append)
                self.assertIn('injected reverse failure',str(failure.exception.__cause__))
            entry=next(row for row in events if row['phase']=='reverse_entry_verified')
            self.assertTrue(entry['bitwise_match'])

    def test_complete_output_reference_cannot_hide_a_missing_entry_reference(self):
        import shutil
        flow,scope=self.pipelines['study']
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary)/'cache'
            with redirect_stdout(io.StringIO()):
                flow(n=4,hamiltonian=make_hamiltonian(),gpu_ids='0',dl_list=np.linspace(0,.05,4),
                    cutoff=0.,t_val=.3,adaptive_scheduling=False,prefetch=False,save_forward_to=cache)
            shutil.rmtree(cache/'reverse_entry')
            result=flow(n=4,hamiltonian=None,resume_forward_from=cache)
            self.assertTrue(result['snapshot_equivalence']['verified'])
            self.assertFalse(result['snapshot_equivalence']['equivalence_certified'])
            with self.assertRaisesRegex(ValueError,'matching continuous reverse-entry reference'):
                flow(n=4,hamiltonian=None,resume_forward_from=cache,require_snapshot_reference=True)


@unittest.skipUnless(torch.cuda.is_available(),'Actual CUDA full-pipeline matrix requires CUDA')
class CudaFullPipelineEquivalenceTests(unittest.TestCase):
    def test_actual_cuda_matrix(self):
        flow=importlib.import_module('flow_imb_memory_study.pipeline').flow_imb_memory_pipeline
        for backend in ('standard','lowmem'):
            for compression in ('dense','coo','rsvd'):
                for t_val in (0.,.3,10.):
                    with self.subTest(backend=backend,compression=compression,t=t_val), \
                         tempfile.TemporaryDirectory() as temporary:
                        cache=Path(temporary)/'cache'
                        baseline=flow(n=4,hamiltonian=make_hamiltonian(),dl_list=np.linspace(0,.1,7),
                            cutoff=0.,gpu_ids='0',t_val=t_val,ode_backend=backend,ckpt_step=3,
                            checkpoint_compression=compression,adaptive_scheduling=False,
                            ode_error_control='joint',rtol=2e-7,atol=2e-8,
                            save_forward_to=cache,return_operators=True)
                        actual=flow(n=4,hamiltonian=None,resume_forward_from=cache,
                            require_snapshot_reference=True,return_operators=True)
                        self.assertTrue(actual['snapshot_equivalence']['equivalence_certified'])
                        self.assertEqual(actual['nfe']['forward_joint'],0)
                        for name in baseline['operators']:
                            np.testing.assert_allclose(actual['operators'][name],baseline['operators'][name],
                                                       atol=1e-6,rtol=1e-6)
                        ROWS.append(dict(kind='cuda',backend=backend,compression=compression,t_val=t_val,
                                         comparison=actual['snapshot_equivalence']))

    @unittest.skipUnless(torch.cuda.device_count()>=2,'Requires two actual CUDA GPUs')
    def test_actual_cuda_multirank_sampling_owner(self):
        flow=importlib.import_module('flow_imb_memory_study.pipeline').flow_imb_memory_pipeline
        for n,ids in ((4,'1,0'),(5,'0,1')):
            with self.subTest(n=n,ids=ids),tempfile.TemporaryDirectory() as temporary:
                cache=Path(temporary)/'cache'
                baseline=flow(n=n,hamiltonian=make_hamiltonian(n),dl_list=np.linspace(0,.1,7),
                    cutoff=0.,gpu_ids=ids,t_val=10.,ckpt_step=3,checkpoint_compression='coo',
                    adaptive_scheduling=False,ode_error_control='joint',rtol=2e-7,atol=2e-8,
                    save_forward_to=cache,return_operators=True)
                self.assertEqual(baseline['forward_sampling_owner_rank'],1)
                actual=flow(n=n,hamiltonian=None,resume_forward_from=cache,
                    require_snapshot_reference=True,return_operators=True)
                self.assertTrue(actual['snapshot_equivalence']['equivalence_certified'])
                self.assertEqual(actual['forward_sampling_owner_rank'],1)
                ROWS.append(dict(kind='cuda_multi',n=n,gpu_ids=ids,comparison=actual['snapshot_equivalence']))

    def test_actual_cuda_original_core(self):
        sys.path.insert(0,str(ROOT/'code'))
        try:
            flow=importlib.import_module('core.diag_routines.spinless_fermion copy').flow_imb_memory_pipeline
        except ImportError as exc:
            self.skipTest('Original core dependencies unavailable: '+str(exc))
        for width in (None,1,3):
            with self.subTest(reverse_width=width),tempfile.TemporaryDirectory() as temporary:
                cache=Path(temporary)/'cache'
                baseline=flow(n=4,hamiltonian=make_hamiltonian(),dl_list=np.linspace(0,.1,7),
                    cutoff=0.,gpu_ids='0',t_val=10.,ckpt_step=3,checkpoint_compression='coo',
                    adaptive_scheduling=False,ode_error_control='joint',rtol=2e-7,atol=2e-8,
                    reverse_operator_batch_size=width,save_forward_to=cache,return_operators=True)
                actual=flow(n=4,hamiltonian=None,resume_forward_from=cache,
                    require_snapshot_reference=True,return_operators=True)
                self.assertTrue(actual['snapshot_equivalence']['equivalence_certified'])
                self.assertEqual(actual['nfe']['forward_joint'],0)
                ROWS.append(dict(kind='cuda_core',reverse_width=width,comparison=actual['snapshot_equivalence']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output',type=Path)
    args,remaining=parser.parse_known_args()
    torch.set_num_threads(1)
    result=unittest.main(argv=[sys.argv[0],*remaining],verbosity=2,exit=False).result
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(dict(environment=snapshots.numerical_environment(),
            tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
            skipped=len(result.skipped),cases=ROWS),indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
