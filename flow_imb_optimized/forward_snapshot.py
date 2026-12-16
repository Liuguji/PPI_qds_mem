"""Lossless, disk-backed forward boundary for repeatable reverse experiments.

The copy in core is kept identical so the study package remains standalone.
Arrays are streamed one tensor at a time; no pickle or all-operator GPU copy.
"""
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from .checkpoint_compression import Checkpoint


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_snapshot_destination(directory):
    if Path(directory).exists():
        raise FileExistsError(f'Forward snapshot already exists: {directory}; choose a new directory')


def _finite(array):
    flat = array.reshape(-1)
    return all(np.isfinite(flat[start:start + 1024 * 1024]).all()
               for start in range(0, flat.size, 1024 * 1024))


def save_forward_snapshot(directory, *, n, grid, states, ranges, checkpoints, metadata):
    """Commit a complete snapshot before physical evolution mutates O2/O4."""
    target = Path(directory).resolve()
    check_snapshot_destination(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=target.name + '.partial-', dir=target.parent))
    arrays = {}
    def write(name, value):
        _write_array(temporary, name, value, arrays)
    try:
        write('grid', np.asarray(grid, dtype=np.float64))
        batches = []
        for rank, (state, bounds) in enumerate(zip(states, ranges, strict=True)):
            names = []
            for component, tensor in zip(('H2', 'H4', 'O2', 'O4'), state, strict=True):
                name = f'batch_{rank}_{component}'
                write(name, tensor)
                names.append(name)
            batches.append(dict(range=list(bounds), arrays=names))
        records = []
        for index, record in enumerate(checkpoints):
            row = {field.name: getattr(record, field.name)
                   for field in fields(record) if field.name != 'tensors'}
            row['arrays'] = []
            for part, tensor in enumerate(record.tensors):
                name = f'checkpoint_{index}_{part}'
                write(name, tensor)
                row['arrays'].append(name)
            records.append(row)
        manifest = dict(schema_version=2, complete=True, boundary='before_physical_time',
                        n=n, batches=batches, checkpoints=records, arrays=arrays,
                        metadata=metadata, source_sha256=_sources(),
                        environment=numerical_environment(),
                        devices=device_environment([state[0].device for state in states]))
        _commit_manifest(temporary, manifest)
        # No partial checkpoint is ever presented as a usable snapshot.
        check_snapshot_destination(target)
        temporary.rename(target)
    except BaseException:
        shutil.rmtree(temporary,ignore_errors=True)
        raise
    return str(target)


class ForwardSnapshot:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.manifest = _read_manifest(self.directory)
        manifest = self.manifest
        if manifest.get('boundary') != 'before_physical_time':
            raise ValueError('Snapshot is not a forward boundary')
        self.n = manifest['n']
        self.metadata = manifest['metadata']
        self.grid = self.array('grid').copy()
        if (self.grid.ndim != 1 or not len(self.grid) or not np.isfinite(self.grid).all()
                or np.any(np.diff(self.grid) <= 0)):
            raise ValueError('Invalid snapshot flow grid')
        self.ranges = [row['range'] for row in manifest['batches']]
        owner = self.metadata['owner_rank']
        if not isinstance(owner, int) or not 0 <= owner < len(self.ranges):
            raise ValueError('Invalid snapshot Hamiltonian sampling owner')
        final_step = self.metadata['final_step']
        steps = [row['step'] for row in manifest['checkpoints']]
        if (not isinstance(final_step, int) or not 0 <= final_step < len(self.grid)
                or not steps or steps[0] != 0 or steps[-1] != final_step
                or any(b <= a for a, b in zip(steps, steps[1:]))):
            raise ValueError('Invalid snapshot checkpoint coverage')

    def array(self, name):
        row = self.manifest['arrays'][name]
        path = (self.directory / row['file']).resolve()
        if path.parent != self.directory or _sha256(path) != row['sha256']:
            raise ValueError(f'Snapshot checksum/path mismatch: {name}')
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        if list(array.shape) != row['shape'] or str(array.dtype) != row['dtype']:
            raise ValueError(f'Snapshot array shape/dtype mismatch: {name}')
        if not _finite(array):
            raise ValueError(f'Nonfinite snapshot array: {name}')
        return array

    def tensor(self, name, device):
        # torch.tensor copies to fresh storage on CPU as well as CUDA, so
        # in-place time evolution can never modify the disk fixture.
        array = self.array(name)
        host = torch.tensor(array, device='cpu')
        strides = self.manifest['arrays'][name].get('strides')
        if strides is None:
            return host.to(device=device, copy=True)
        if any(not isinstance(stride, int) or stride < 0 for stride in strides):
            raise ValueError('Invalid snapshot tensor strides')
        result = torch.empty_strided(host.shape, tuple(strides), dtype=host.dtype, device=device)
        result.copy_(host)
        return result

    def load_states(self, devices, ranges):
        if [list(bounds) for bounds in ranges] != self.ranges or len(devices) != len(self.ranges):
            raise ValueError('Resume requires the saved operator partition and active GPU count')
        states = []
        for row, device in zip(self.manifest['batches'], devices, strict=True):
            lo, hi = row['range']
            expected = ((self.n,)*2, (self.n,)*4,
                        (hi-lo, self.n, self.n), (hi-lo,) + (self.n,)*4)
            state = []
            for name, shape in zip(row['arrays'], expected, strict=True):
                value = self.tensor(name, device)
                if tuple(value.shape) != shape or value.dtype != torch.float32:
                    raise ValueError(f'Invalid forward state shape/dtype: {name}')
                state.append(value)
            states.append(state)
        return states

    def load_checkpoints(self):
        records = []
        for row in self.manifest['checkpoints']:
            data = {key: value for key, value in row.items() if key != 'arrays'}
            if data['n'] != self.n or data['kind'] not in ('dense', 'coo', 'coo_sliced', 'coo_4d', 'rsvd'):
                raise ValueError('Invalid snapshot checkpoint type/dimension')
            data['tensors'] = tuple(self.tensor(name, 'cpu') for name in row['arrays'])
            records.append(Checkpoint(**data))
        return records


def restored_writer_metrics():
    """Current run does no forward encoding or checkpoint D2H transfers."""
    return SimpleNamespace(d2h_bytes=0, events=[], pinned_peak_bytes=0,
        cpu_pending_peak_bytes=0, compression_d2d_bytes=0, calibrations=[],
        snapshot_gpu_peak_bytes=0, encode_s=0.,
        telemetry=lambda: dict(policy='restored_forward_snapshot', queue_capacity=0))

# Settings which select the numerical path, layout, or reverse schedule.
SNAPSHOT_OPTIONS = (
    'cutoff', 'h4_cutoff', 'flow_lmax', 'flow_grid_size', 'flow_lmin',
    'method', 'rtol', 'atol', 'ode_error_control', 'solver', 'substeps', 'forward_checkpoint_end_step',
    'check_operator_finite', 'check_backward_h', 'check_rhs_finite',
    'reverse_max_step', 'rhs_backend', 'ode_backend', 'optimizations', 'reverse_operator_batch_size',
    'multigpu_trial_graph', 'forward_executor', 'reverse_eta_broadcast',
    'prefetch', 'async_checkpoint_d2h', 'replay_max_points',
    'operator_counts', 'checkpoint_prefetch_slots', 'checkpoint_prefetch_ahead',
    'segment_slots', 'max_segment_slots',
    'h_recompute_policy', 'adaptive_scheduling', 'adaptive_window', 'adaptive_memory_fraction',
    'adaptive_hysteresis', 'adaptive_checkpoint', 'checkpoint_memory_fraction',
    'checkpoint_memory_budget_bytes', 'ckpt_step', 'checkpoint_compression',
    'compression_device', 'compression_eps', 'compression_atol', 'compression_rtol',
    'compression_max_rank', 'compression_oversample', 'compression_niter',
    'compression_min_savings', 'compression_seed', 'compression_queue_size',
    'compression_coo_encoding', 'compression_phase_aware',
)


class SnapshotEquivalenceError(RuntimeError):
    def __init__(self, report):
        self.report = report
        failed=sum(not row['passed'] for row in report.get('checks',{}).values())
        super().__init__(f"Snapshot reverse coefficients differ from the continuous reference: "
                         f"max_abs={report.get('max_abs')}, failed_components={failed}. "
                         "Full comparison is available in exception.report")


def capture_run_config(values):
    from .optimization import OptimizationOptions
    def plain(value):
        if isinstance(value, OptimizationOptions):return value.to_dict()
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,(tuple,list)):return [plain(part) for part in value]
        if isinstance(value,dict):return {key:plain(part) for key,part in value.items()}
        return value
    config={key:plain(values[key]) for key in SNAPSHOT_OPTIONS if key in values}
    json.dumps(config,allow_nan=False)
    return config


def _sources():
    names = ('pipeline.py', 'forward_process.py', 'forward_eta.py', 'stage_eta.py', 'eta_pipeline.py',
             'rhs_kernels.py', 'torch_flow.py', 'operators.py',
             'h_recompute_schedule.py', 'ode_lowmem.py', 'trial_graph.py', 'optimization.py', 'forward_snapshot.py', 'checkpoint_compression.py',
             'memory_pipeline_devices.py', 'memory_pipeline_scheduling.py', 'flow_numerics.py',
             'kernels/__init__.py', 'kernels/triton_eta.py', 'kernels/head_middle.py',
             'diag_routines/spinless_fermion copy.py')
    root = Path(__file__).parent
    return {name: _sha256(root / name) for name in names if (root / name).is_file()}


def numerical_environment():
    import os
    import platform
    import importlib.metadata
    return dict(python=platform.python_version(),numpy=np.__version__,
        torch=torch.__version__, torchdiffeq=importlib.metadata.version('torchdiffeq'),
        cuda=torch.version.cuda, machine=platform.machine(),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        autocast_cuda=torch.is_autocast_enabled('cuda'),
        autocast_cpu=torch.is_autocast_enabled('cpu'),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        default_dtype=str(torch.get_default_dtype()), cpu_threads=torch.get_num_threads(),
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        n49_fused_head=os.environ.get('QDS_N49_FUSED_HEAD') == '1')


def device_environment(devices):
    result=[]
    for device in devices:
        device=torch.device(device)
        if device.type == 'cuda':
            p=torch.cuda.get_device_properties(device)
            result.append(dict(type='cuda', name=p.name, major=p.major, minor=p.minor,
                total_memory=p.total_memory, uuid=str(getattr(p, 'uuid', device))))
        else:
            result.append(dict(type=device.type))
    return result


def prepare_snapshot_resume(implementation, args, kwargs):
    """Restore omitted options; reject explicit changes in equivalent mode."""
    import inspect
    snapshot=ForwardSnapshot(kwargs['resume_forward_from'])
    mode=kwargs.get('snapshot_mode', 'equivalent')
    if mode not in ('equivalent', 'experiment'):
        raise ValueError("snapshot_mode must be 'equivalent' or 'experiment'")
    bound=inspect.signature(implementation).bind_partial(*args, **kwargs)
    saved=snapshot.metadata.get('run_config')
    if not saved:
        raise ValueError('Snapshot has no frozen reverse configuration; save a new snapshot')
    # Older manifests predate the optional executors and used their defaults.
    parameters = inspect.signature(implementation).parameters
    defaults = {key: parameters[key].default for key in
                ('forward_checkpoint_end_step', 'forward_executor', 'reverse_eta_broadcast')
                if key in parameters}
    saved = {**defaults, **saved}
    changes={}
    for key, expected in saved.items():
        if key == 'operator_counts' and bound.arguments.get(key) is not None:
            bound.arguments[key] = list(bound.arguments[key])
        if key == 'optimizations':
            from .optimization import OptimizationOptions
            expected = OptimizationOptions.from_value(expected).to_dict()
            if key in bound.arguments:
                bound.arguments[key] = OptimizationOptions.from_value(bound.arguments[key]).to_dict()
        if key not in inspect.signature(implementation).parameters:
            changes[key]=dict(saved=expected, current='unsupported option in this implementation')
            continue
        if key not in bound.arguments or (bound.arguments[key] is None and key in (
                'rtol', 'atol', 'ckpt_step', 'operator_counts')):
            bound.arguments[key]=expected
        elif bound.arguments[key] != expected:
            changes[key]=dict(saved=expected, current=bound.arguments[key])
    # Time is independent of the forward flow, but a different time needs a
    # different continuous reference before it can be numerically certified.
    if 'gpu_ids' not in bound.arguments:
        bound.arguments['gpu_ids']=snapshot.metadata['gpu_ids']
    if 't_val' not in bound.arguments:
        bound.arguments['t_val']=snapshot.metadata['t_val']
    environment=numerical_environment()
    runtime_changes={key:dict(saved=value,current=environment.get(key))
                     for key,value in snapshot.manifest['environment'].items()
                     if environment.get(key) != value}
    current_sources=_sources()
    source_changes=[name for name in set(current_sources)|set(snapshot.manifest['source_sha256'])
                    if current_sources.get(name) != snapshot.manifest['source_sha256'].get(name)]
    immutable={'cutoff','h4_cutoff','flow_lmax','flow_grid_size','flow_lmin','forward_checkpoint_end_step'} & changes.keys()
    if immutable:
        raise ValueError('Cannot change frozen forward settings without rebuilding the snapshot: '
                         + ', '.join(sorted(immutable)))
    if mode == 'equivalent' and (changes or runtime_changes or source_changes):
        raise ValueError('Equivalent resume rejected changed settings/runtime/source. '
            'Use snapshot_mode="experiment" for a deliberate A/B experiment. '
            + json.dumps(dict(options=changes,runtime=runtime_changes,source=source_changes),default=str))
    if (mode == 'equivalent' and len(snapshot.ranges)>1
            and saved.get('adaptive_scheduling',False)):
        raise ValueError('Equivalent multi-GPU validation requires adaptive_scheduling=False '
                         'in both the continuous baseline and snapshot; timed migration can change the partition')
    report=dict(mode=mode, option_changes=changes, runtime_changes=runtime_changes,
                source_changes=sorted(source_changes), numerical_result_verified=False,
                effective_options=capture_run_config(bound.arguments),
                physical_time=bound.arguments['t_val'],gpu_ids=bound.arguments['gpu_ids'])
    bound.arguments['_snapshot_resume_report']=report
    return bound.args, bound.kwargs


def _read_manifest(directory):
    directory=Path(directory)
    path=directory/'manifest.json'
    manifest=json.loads(path.read_text())
    if manifest.get('schema_version') != 2 or manifest.get('complete') is not True:
        raise ValueError('Unsupported or incomplete snapshot; schema 2 is required')
    if (directory/'manifest.sha256').read_text().strip() != _sha256(path):
        raise ValueError('Snapshot manifest checksum mismatch')
    return manifest


def _commit_manifest(directory, manifest):
    path=Path(directory)/'manifest.json'
    path.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    (Path(directory)/'manifest.sha256').write_text(_sha256(path)+'\n')


def _write_array(directory, name, value, arrays):
    tensor=value if isinstance(value,torch.Tensor) else None
    array=tensor.detach().cpu().numpy() if tensor is not None else np.asarray(value)
    if array.dtype.hasobject or not _finite(array):
        raise ValueError(f'Nonfinite or object array in snapshot: {name}')
    path=Path(directory)/(name+'.npy')
    np.save(path,array,allow_pickle=False)
    arrays[name]=dict(file=path.name,shape=list(array.shape),dtype=str(array.dtype),
                      sha256=_sha256(path),strides=list(tensor.stride()) if tensor is not None else None)


def save_reverse_reference(snapshot_directory, *, states, site_ids, density, imbalance, t_val, hamiltonian=None):
    """Attach the continuous run's complete final coefficients, losslessly."""
    snapshot=ForwardSnapshot(snapshot_directory)
    target=snapshot.directory/'reverse_reference'
    check_snapshot_destination(target)
    temporary=Path(tempfile.mkdtemp(prefix='reverse-reference.partial-',dir=snapshot.directory))
    arrays={}
    try:
        batches=[]
        for rank,(state,ids) in enumerate(zip(states,site_ids,strict=True)):
            names=[]
            for part,value in enumerate(state):
                name=f'batch_{rank}_{part}'
                _write_array(temporary,name,value,arrays);names.append(name)
            batches.append(dict(site_ids=ids.detach().cpu().tolist(),arrays=names))
        _write_array(temporary,'density',density,arrays)
        _write_array(temporary,'imbalance',imbalance,arrays)
        if hamiltonian is not None:
            for name,value in zip(('H2','H4'),hamiltonian,strict=True):
                _write_array(temporary,name,value,arrays)
        manifest=dict(schema_version=2,complete=True,boundary='after_reverse',
            forward_manifest_sha256=_sha256(snapshot.directory/'manifest.json'),
            t_val=float(t_val),arrays=arrays,batches=batches)
        _commit_manifest(temporary,manifest)
        temporary.rename(target)
    except BaseException:
        shutil.rmtree(temporary,ignore_errors=True);raise


def _coefficient_error(actual,expected,atol,rtol):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(passed=False,bitwise=False,max_abs=None,max_scaled=None,reason='shape/dtype mismatch')
    a,b=actual.reshape(-1),expected.reshape(-1)
    peak=scaled=0.;bitwise=True
    for start in range(0,a.size,1024*1024):
        aa=np.ascontiguousarray(a[start:start+1024*1024]);bb=np.ascontiguousarray(b[start:start+1024*1024])
        bitwise=bitwise and np.array_equal(aa.view(np.uint8),bb.view(np.uint8))
        if not np.isfinite(aa).all() or not np.isfinite(bb).all():
            return dict(passed=False,bitwise=False,max_abs=None,max_scaled=None,reason='nonfinite result')
        difference=np.abs(aa.astype(np.float64)-bb.astype(np.float64))
        scale=atol+rtol*np.abs(bb.astype(np.float64))
        ratio=np.zeros_like(difference)
        np.divide(difference,scale,out=ratio,where=scale>0)
        ratio[(scale==0)&(difference!=0)]=np.inf
        peak=max(peak,float(difference.max(initial=0)))
        scaled=max(scaled,float(ratio.max(initial=0)))
    return dict(passed=bool(scaled<=1),bitwise=bool(bitwise),max_abs=peak,
                max_scaled=scaled if np.isfinite(scaled) else None)


def compare_reverse_reference(snapshot, *, states, site_ids, density, imbalance, t_val,
                              atol=1e-6,rtol=1e-6,require_reference=False,hamiltonian=None):
    target=snapshot.directory/'reverse_reference'
    if not target.exists():
        if require_reference:
            raise ValueError('No completed continuous reverse reference; save without forward_only first')
        return dict(status='no_continuous_reference',verified=False)
    reference=_read_manifest(target)
    if (reference.get('boundary') != 'after_reverse' or
            reference['forward_manifest_sha256'] != _sha256(snapshot.directory/'manifest.json')):
        raise ValueError('Reverse reference belongs to a different forward snapshot')
    if float(t_val) != reference['t_val']:
        if require_reference:
            raise ValueError('Reference physical time differs; numerical equivalence cannot be certified')
        return dict(status='different_physical_time',verified=False)
    bundle=object.__new__(ForwardSnapshot)
    bundle.directory=target;bundle.manifest=reference
    lookup={site:(rank,row) for rank,ids in enumerate(site_ids) for row,site in enumerate(ids.detach().cpu().tolist())}
    expected_ids=[site for batch in reference['batches'] for site in batch['site_ids']]
    if len(lookup)!=len(expected_ids) or sorted(lookup)!=sorted(expected_ids):
        raise ValueError('Reverse operator site coverage differs from continuous reference')
    checks={}
    for ref_rank,batch in enumerate(reference['batches']):
        for component,name in enumerate(batch['arrays']):
            expected=bundle.array(name)
            for row,site in enumerate(batch['site_ids']):
                rank,index=lookup[site]
                actual=states[rank][component][index].detach().cpu().numpy()
                checks[f'site_{site}_component_{component}']=_coefficient_error(actual,expected[row],atol,rtol)
    for name,value in (('density',density),('imbalance',imbalance)):
        actual=value.detach().cpu().numpy() if isinstance(value,torch.Tensor) else np.asarray(value)
        checks[name]=_coefficient_error(actual,bundle.array(name),atol,rtol)
    if hamiltonian is not None:
        for name,value in zip(('H2','H4'),hamiltonian,strict=True):
            checks[name]=_coefficient_error(value.detach().cpu().numpy(),bundle.array(name),atol,rtol)
    passed=all(row['passed'] for row in checks.values())
    return dict(status='passed' if passed else 'failed',verified=passed,
        bitwise=all(row['bitwise'] for row in checks.values()),atol=atol,rtol=rtol,
        max_abs=max((row['max_abs'] or 0 for row in checks.values()),default=0),checks=checks)


def verify_reverse_entry(snapshot_directory, *, h_states, operator_states, t_val, saving=False, mode='equivalent'):
    """Prove the six reverse-entry tensors match, even if reverse later fails."""
    snapshot=ForwardSnapshot(snapshot_directory)
    fingerprints=[]
    for hs,operators in zip(h_states,operator_states,strict=True):
        row=[]
        for tensor in (*hs,*operators):
            array=tensor.detach().cpu().numpy()
            if not _finite(array):
                raise ValueError('Nonfinite reverse-entry tensor cannot be verified')
            digest=hashlib.sha256()
            flat=array.reshape(-1)
            for start in range(0,flat.size,1024*1024):
                digest.update(np.ascontiguousarray(flat[start:start+1024*1024]).view(np.uint8))
            row.append(dict(shape=list(tensor.shape),strides=list(tensor.stride()),
                            dtype=str(tensor.dtype),sha256=digest.hexdigest()))
            del array,flat
        fingerprints.append(row)
    target=snapshot.directory/'reverse_entry'
    if saving:
        check_snapshot_destination(target)
        temporary=Path(tempfile.mkdtemp(prefix='reverse-entry.partial-',dir=snapshot.directory))
        try:
            _commit_manifest(temporary,dict(schema_version=2,complete=True,boundary='reverse_entry',
                forward_manifest_sha256=_sha256(snapshot.directory/'manifest.json'),t_val=float(t_val),tensors=fingerprints))
            temporary.rename(target)
        except BaseException:
            shutil.rmtree(temporary,ignore_errors=True);raise
        return dict(status='continuous_entry_saved',bitwise_match=None)
    if not target.exists():
        return dict(status='no_continuous_entry',bitwise_match=None)
    reference=_read_manifest(target)
    if (reference.get('boundary')!='reverse_entry' or
            reference['forward_manifest_sha256']!=_sha256(snapshot.directory/'manifest.json')):
        raise ValueError('Reverse-entry reference belongs to a different forward snapshot')
    if reference['t_val']!=float(t_val):
        return dict(status='different_physical_time',bitwise_match=None)
    matched=reference['tensors']==fingerprints
    report=dict(status='matched' if matched else 'different',bitwise_match=matched)
    if mode=='equivalent' and not matched:
        error=ValueError('Reverse entry does not bitwise match the continuous run. '
                         'No reverse ODE was executed; use experiment mode for deliberate changes')
        error.snapshot_entry_report=report
        raise error
    return report
