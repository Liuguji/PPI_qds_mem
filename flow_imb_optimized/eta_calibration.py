"""Short, synchronized production solves for the static eta planner.

Importing this module needs neither PyTorch nor an initialized CUDA context.
Run the returned probe serially on otherwise idle GPUs. Allocator peak counters
and the CUDA cache belong to the process, so do not share them with another job.
"""
from copy import deepcopy
import gc
import hashlib
import importlib.metadata
import json
from operator import index
import os
from pathlib import Path
import platform
import time

from .memory_pipeline_scheduling import _integer, static_operator_counts


def _positive(value, key):
    try:
        if not isinstance(value, bool) and index(value) > 0:
            return index(value)
    except TypeError:
        pass
    raise ValueError(f'{key} must be a positive integer')


def _gpu_ids(settings):
    raw = settings.get('gpu_ids', '0,1')
    if isinstance(raw, str):
        raw = tuple(int(x) for x in raw.split(','))
    elif not isinstance(raw, (tuple, list)):
        raw = (raw,)
    if not raw or any(isinstance(i, bool) for i in raw):
        raise ValueError('gpu_ids requires at least one integer device index')
    ids = tuple(index(i) for i in raw)
    if len(set(ids)) != len(ids) or min(ids) < 0:
        raise ValueError('gpu_ids must be distinct nonnegative device indices')
    return ids


def _source_hash():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        relative = path.relative_to(root)
        if {'tests', 'validation', 'examples', 'docs'}.intersection(relative.parts):
            continue
        digest.update(relative.as_posix().encode('utf-8') + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def eta_runtime_key(settings):
    """Return ordered hardware identities, JSON runtime metadata and a source digest."""
    import torch
    from .memory_pipeline_devices import detect_gpu_link_topology

    ids = _gpu_ids(settings)
    properties = [torch.cuda.get_device_properties(i) for i in ids]
    uuids = [str(getattr(p, 'uuid', None) or '').strip() for p in properties]
    if not all(uuids) or len(set(uuids)) != len(ids):
        raise RuntimeError('Plan caching requires a distinct CUDA UUID for each selected GPU')
    variables = {'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'CUDA_LAUNCH_BLOCKING',
                 'CUDA_MODULE_LOADING', 'CUDA_HOME', 'CUBLAS_WORKSPACE_CONFIG',
                 'NVIDIA_TF32_OVERRIDE', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
                 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF', 'PYTORCH_NO_CUDA_MEMORY_CACHING',
                 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'}
    env = {k: v for k, v in os.environ.items()
           if k.startswith(('QDS_', 'PYFLOW_', 'TRITON_')) or k in variables}
    driver = Path('/proc/driver/nvidia/version')
    runtime = dict(
        python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
        driver=driver.read_text().splitlines()[0] if driver.is_file() else None,
        torchdiffeq=_version('torchdiffeq'), triton=_version('triton'), numpy=_version('numpy'),
        devices=[dict(name=p.name, major=p.major, minor=p.minor, total_memory=p.total_memory)
                 for p in properties],
        topology=detect_gpu_link_topology(ids), environment=env,
        allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        autocast=bool(torch.is_autocast_enabled()), default_dtype=str(torch.get_default_dtype()),
        deterministic=torch.are_deterministic_algorithms_enabled(), threads=torch.get_num_threads())
    return uuids, runtime, _source_hash()


def _work_key(result, counts, *, include_recompute=True):
    """Keep the actual grid and work per site, excluding rank and layout metadata."""
    import numpy as np

    if (result.get('ode_error_control_retry') or result['forward_executor'] != 'eta'
            or not result['reverse_eta_broadcast'] or tuple(result['forward_batch_sizes']) != counts
            or tuple(result['reverse_batch_sizes']) != counts):
        raise RuntimeError('Calibration did not execute the requested static eta layout')
    grid = np.asarray(result['dl_list'], dtype='<f8')
    if result['steps_evolved'] < 1 or grid.shape != (result['steps_evolved'] + 1,):
        raise RuntimeError('Calibration requires a nonempty integrated grid')
    for field in ('dl_list', 'H0_diag', 'Hint', 'LIOM Interactions', 'Density', 'Imbalance'):
        if not np.isfinite(result[field]).all():
            raise ValueError(f'Nonfinite {field} in eta calibration')
    work = dict(grid=hashlib.sha256(grid.tobytes()).hexdigest(), steps=int(result['steps_evolved']),
                converged=bool(result['converged']), reason=result['flow_termination_reason'])
    if include_recompute:
        work['recompute'] = int(result['nfe']['recompute_h'])
    for stage in ('forward', 'reverse'):
        metrics = result[stage + '_eta_metrics']
        per_rank = metrics['o_rhs_nfe_by_rank']
        if len(per_rank) != len(counts) or len(set(per_rank)) != 1 or per_rank[0] <= 0:
            raise RuntimeError(f'Inconsistent {stage} operator evaluations across eta shards')
        work[stage] = {k: int(metrics[k]) for k in
                       ('intervals', 'h_rhs_nfe', 'accepted_trials', 'rejected_trials')}
        work[stage]['o_nfe_per_site'] = int(per_rank[0])
    return hashlib.sha256(json.dumps(work, sort_keys=True, allow_nan=False).encode()).hexdigest()


def make_eta_probe(n, model, settings, *, intervals=None, warmup_intervals=4, segment_observer=None):
    """Build a callable measuring the original grid prefix for each partition.

    Warm each layout once outside wall_s, or set warmup_intervals=0 to skip.
    A caller accounting for planning cost should time the whole search.

    Per-GPU tuples follow gpu_ids. peak_bytes and allocated_bytes are PyTorch
    reserved and allocated peaks including allocations live at reset. free_bytes
    is driver-reported free memory after cache cleanup, before the measured
    solve. initial_reserved_bytes is the allocator footprint already excluded
    from that free memory and included in peak_bytes. retry_counts and the total
    forward/reverse H graph_fallbacks count only the measured solve.
    """
    n = _positive(n, 'n')
    warmup_intervals = _integer(warmup_intervals, 0, 'warmup_intervals')
    ids = _gpu_ids(settings)
    if len(ids) > n:
        raise ValueError('Each selected GPU must have at least one site')
    if (settings.get('forward_executor') != 'eta' or settings.get('reverse_eta_broadcast') is not True
            or settings.get('h_recompute_policy', 'current') != 'current'
            or settings.get('ode_error_control', 'hamiltonian') != 'hamiltonian'):
        raise ValueError('Calibration requires bidirectional eta, current H owner and H-only control')
    for key in ('save_forward_to', 'resume_forward_from', 'operator_audit_dir', 'progress_callback',
                '_snapshot_resume_report', 'forward_checkpoint_end_step'):
        if settings.get(key) is not None:
            raise ValueError(f'{key} is not supported in an eta calibration solve')
    if settings.get('forward_only') or settings.get('adaptive_scheduling'):
        raise ValueError('Calibration requires a complete static forward and reverse solve')
    stride = _positive(settings.get('ckpt_step'), 'ckpt_step')
    batch = _positive(settings.get('checkpoint_group_size', 1), 'checkpoint_group_size')
    length = 2 * stride * batch + 1 if intervals is None else _positive(intervals, 'intervals')
    points = (len(settings['dl_list']) if settings.get('dl_list') is not None
              else _positive(settings.get('flow_grid_size', 10000), 'flow_grid_size'))
    if settings.get('qmax') is not None:
        points = min(points, _positive(settings['qmax'], 'qmax'))
    if points < 2:
        raise ValueError('Calibration needs at least two grid points')
    options = deepcopy(dict(settings))
    options.update(gpu_ids=ids, qmax=min(points, length + 1), retry_joint_on_failure=False)
    warmed = set()

    def clear_allocations():
        import torch
        gc.collect()
        for device in ids:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()

    def measure(counts):
        import torch
        from . import h_stage_graph
        from .pipeline import flow_imb_memory_pipeline

        params = dict(options, operator_counts=counts)
        if warmup_intervals and counts not in warmed:
            # The solver sizes its reverse buffers from mem_get_info at entry.
            # A prior candidate's cached blocks otherwise bias this preflight.
            clear_allocations()
            warm = dict(params, qmax=min(warmup_intervals + 1, params['qmax']), ckpt_step=min(2, stride))
            flow_imb_memory_pipeline(n, model, **warm)
        gc.collect()
        for device in ids:
            torch.cuda.synchronize(device)
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
        warmed.add(counts)

        # Cumulative process counters can include earlier probes and warmups.
        # Snapshot them instead of resetting other callers' diagnostics.
        def retries(device):
            return int(torch.cuda.memory_stats(device)['num_alloc_retries'])

        def fallbacks():
            return sum(int(stats['fallbacks']) for stats in h_stage_graph.stats().values())

        free = tuple(int(torch.cuda.mem_get_info(device)[0]) for device in ids)
        initial = tuple(int(torch.cuda.memory_reserved(device)) for device in ids)
        retries_before = tuple(retries(device) for device in ids)
        fallbacks_before = fallbacks()
        start = time.perf_counter()
        result = flow_imb_memory_pipeline(n, model, **params)
        for device in ids:
            torch.cuda.synchronize(device)
        wall = time.perf_counter() - start
        peaks = tuple(int(torch.cuda.max_memory_reserved(device)) for device in ids)
        allocated = tuple(int(torch.cuda.max_memory_allocated(device)) for device in ids)
        retry_counts = tuple(retries(dev) - before for dev, before in zip(ids, retries_before))
        graph_fallbacks = fallbacks() - fallbacks_before
        if min(retry_counts) < 0 or graph_fallbacks < 0:
            raise RuntimeError('Calibration counters were reset during the measured solve')
        extra = {}
        if segment_observer is not None:
            # K changes H reconstruction work, never the original ODE grid.
            extra = segment_observer(result, counts)
        return dict(wall_s=wall, forward_s=result['timing']['forward_joint_s'],
                    reverse_s=result['timing']['backward_pipeline_s'], peak_bytes=peaks,
                    allocated_bytes=allocated, free_bytes=free, initial_reserved_bytes=initial,
                    retry_counts=retry_counts,
                    graph_fallbacks=graph_fallbacks,
                    work_key=_work_key(result, counts), **extra)

    def probe(counts):
        """Return None for a CUDA OOM or the solver's reverse GPU capacity check."""
        import torch

        counts = static_operator_counts(n, len(ids), counts)
        try:
            sample = measure(counts)
        except (RuntimeError, ValueError) as error:
            # A reverse worker may wrap the original CUDA exception.
            if not any(isinstance(e, torch.cuda.OutOfMemoryError) or
                       (isinstance(e, ValueError) and str(e) ==
                        'Static reverse buffers exceed the GPU budget measured at startup; '
                        'select smaller checkpoint spans or fewer slots before running')
                       for e in (error, error.__cause__)):
                raise
            sample = None
        # Drop traceback and solve-owned tensors before freeing cached blocks.
        # This also leaves a clean mem_get_info reading for the real solve.
        clear_allocations()
        return sample

    return probe
