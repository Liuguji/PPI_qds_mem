#!/usr/bin/env python3
"""Capture representative tensor states in a separate, guarded diagnostic replay.

The default invocation only prints a plan.  --execute refuses to import CUDA
or run an integration until the original formal result is complete/converged.
No frozen calculation file is edited. Three independent single-operator runs
use the original GPU pipeline and its original checkpoint/replay equations.

Raw tensors are C-order little-endian float32, individually gzip compressed.
Snapshots synchronize/copy data, so their wall times are not performance data.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import traceback
from types import SimpleNamespace


PROJECT = Path(__file__).resolve().parents[2]
EXPERIMENT = PROJECT / 'test_memory_pipeline/results/n49_t10_batched_lab_20261019'
SCHEMA = 'ppi.tensor-explorer.v1'
OPERATOR_STAGES = {
    'forward_initial': ('正向初始', 'forward', 'initial'),
    'forward_early': ('正向前期', 'forward', 'early'),
    'forward_middle': ('正向中期', 'forward', 'middle'),
    'forward_final': ('正向收敛终点', 'forward', 'final'),
    'reverse_initial': ('反向起点（t=10 后）', 'reverse', 'initial'),
    'reverse_middle': ('反向中期', 'reverse', 'middle'),
    'reverse_late': ('反向后期', 'reverse', 'late'),
    'reverse_final': ('反向终点', 'reverse', 'final'),
}
H_TARGETS = (.001, .003, .01, .03, .1, .3, 1., 2., 4., 6.)


def h_stage_id(direction, target):
    if target == .1:
        return 'forward_early' if direction == 'forward' else 'reverse_late'
    if target == 1.:
        return 'forward_middle' if direction == 'forward' else 'reverse_middle'
    return direction + '_h_l' + format(target, '.6g').replace('.', 'p')


STAGES = dict(OPERATOR_STAGES)
for _direction in ('forward', 'reverse'):
    for _target in H_TARGETS:
        _stage = h_stage_id(_direction, _target)
        if _stage not in STAGES:
            STAGES[_stage] = (('正向' if _direction == 'forward' else '反向')
                              + ' H：l≈' + format(_target, '.6g'), _direction, 'h_snapshot')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def compare_arrays(np, actual, expected, *, rtol, atol):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        return dict(shape=list(actual.shape), formalShape=list(expected.shape),
                    rtol=rtol, atol=atol, allclose=False, reason='shape_mismatch')
    flat_actual, flat_expected = actual.reshape(-1), expected.reshape(-1)
    maximum, passed = 0., True
    for begin in range(0, flat_actual.size, 262144):
        left = flat_actual[begin:begin + 262144]
        right = flat_expected[begin:begin + 262144]
        maximum = max(maximum, float(np.max(np.abs(left - right))))
        passed = passed and bool(np.allclose(left, right, rtol=rtol, atol=atol))
    return dict(shape=list(actual.shape), formalShape=list(expected.shape),
                max_abs_error=maximum, rtol=rtol, atol=atol, allclose=passed)


def verify_sources(source_root, manifest_path):
    manifest = load_json(manifest_path)
    expected = manifest.get('source_sha256', {})
    if not expected:
        raise RuntimeError('Frozen manifest has no source_sha256 entries')
    mismatches = []
    for relative, digest in expected.items():
        target = source_root / relative
        if not target.is_file() or sha256(target) != digest:
            mismatches.append(relative)
    if mismatches:
        raise RuntimeError('Frozen sources failed SHA256 verification: ' + ', '.join(mismatches))
    return dict(manifest_sha256=sha256(manifest_path), checked_files=len(expected),
                source_sha256=dict(expected), passed=True)


def verify_formal_result(path, expected_n=49, expected_t=10.0):
    if not path.is_file():
        raise RuntimeError('Formal result is not present; diagnostic GPU execution is forbidden')
    formal = load_json(path)
    result = formal.get('result', {})
    config = formal.get('config', {})
    if not (formal.get('completed') is True
            and formal.get('formal_measurement') is True
            and not formal.get('capacity_probe', False)
            and formal.get('status') == 'formal_converged_completed'
            and result.get('converged') is True):
        raise RuntimeError('Formal run is not successfully complete/converged; refusing GPU work')
    maximum = result.get('H2_offdiag_max')
    if maximum is None or not math.isfinite(float(maximum)) or float(maximum) > 1e-3:
        raise RuntimeError('Formal result does not satisfy H2 off-diagonal cutoff 1e-3')
    if int(config.get('n', -1)) != expected_n or float(config.get('t_val', -1)) != expected_t:
        raise RuntimeError('Formal result is not the expected n=49, t=10 experiment')
    verify_formal_parameters(formal)
    return formal


def verify_formal_parameters(formal):
    """Prevent a future/edited input from silently changing this replay."""
    expected_config = dict(n=49, t_val=10., lmax=1000., grid_points=10000,
                           cutoff=.001, h4_cutoff=None, dim=2, d=1., J=1., delta=.1,
                           seed=42, rtol=1e-6, atol=1e-6, compression='auto',
                           operator_batch_size=17, segment_slots=1,
                           max_segment_slots=1, probe=False)
    expected_model = dict(dim=2, dis_type='linear', d=1., J=1., delta=.1, seed=42)
    expected_solver = dict(method='dopri5', rtol=1e-6, atol=1e-6,
                           ode_error_control='hamiltonian', check_operator_finite=True,
                           check_backward_h=False, automatic_joint_retry=False)
    expected_grid = dict(mode='original_generated_log_grid', points=10000,
                         lmin=.001, lmax=1000.)
    expected_result = dict(ckpt_step=40, solver='dopri5', rtol=1e-6, atol=1e-6,
                           h2_cutoff=.001, h4_cutoff=None, ode_error_control='hamiltonian',
                           check_operator_finite=True, check_backward_h=False,
                           flow_grid_size_requested=10000, flow_grid_size_used=10000,
                           flow_lmax_requested=1000., flow_grid_generated=True,
                           checkpoint_compression='auto', segment_slots=1,
                           segment_slots_initial=1, segment_slots_max=1)
    violations = []
    for section, expected in (('config', expected_config), ('effective_model', expected_model),
                              ('solver', expected_solver), ('effective_grid', expected_grid),
                              ('result', expected_result)):
        actual = formal.get(section, {})
        for key, value in expected.items():
            got = actual.get(key)
            # JSON booleans compare equal to 0/1 in Python; reject that ambiguity.
            same_kind = isinstance(got, bool) == isinstance(value, bool)
            if key not in actual or got != value or not same_kind:
                violations.append(section + '.' + key)
    if set(formal.get('effective_model', {})) != set(expected_model):
        violations.append('effective_model.keys')
    if formal.get('config', {}).get('ckpt_step') not in (None, 40):
        violations.append('config.ckpt_step')
    if violations:
        raise RuntimeError('Formal configuration differs from the authorized replay: '
                           + ', '.join(violations))


def verify_formal_process(pid):
    """Read-only, same-container PID check; no signal other than signal 0."""
    if pid < 0:
        raise ValueError('Formal PID must be nonnegative')
    if pid == 0:
        return dict(pid=0, state='disabled_for_self_test', passed=True, checkedAt=utc_now())
    permission_denied = False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return dict(pid=pid, state='not_running', passed=True, checkedAt=utc_now())
    except PermissionError:
        permission_denied = True
    try:
        cmdline = Path('/proc') / str(pid) / 'cmdline'
        command = cmdline.read_bytes()
    except FileNotFoundError:
        # The process may have exited between the signal-0 and procfs reads.
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return dict(pid=pid, state='exited_during_check', passed=True, checkedAt=utc_now())
        raise RuntimeError('Formal PID still exists but its procfs command cannot be verified')
    except OSError as exc:
        raise RuntimeError('Cannot verify formal PID via /proc before CUDA import: ' + repr(exc)) from exc
    if not command.strip(b'\0'):
        raise RuntimeError('Formal PID exists with an empty command; refusing ambiguous GPU startup')
    if b'profile_converged_run.py' in command:
        raise RuntimeError('Formal profile_converged_run.py PID ' + str(pid)
                           + ' is still running; diagnostic GPU execution is forbidden')
    return dict(pid=pid, state='pid_reused_by_other_program', passed=True,
                cmdlineSha256=hashlib.sha256(command).hexdigest(),
                signalZeroPermissionDenied=permission_denied, checkedAt=utc_now(),
                note='PID is live but its procfs command is not the formal runner.')


def import_frozen(source_root):
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ.setdefault(name, '1')
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    sys.path.insert(0, str(source_root / 'code'))
    flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
    expected = source_root / 'code/core/diag_routines/spinless_fermion copy.py'
    if Path(flow.__file__).resolve() != expected.resolve():
        raise RuntimeError('Imported flow module is not the requested frozen file')
    return flow


class ReplayCapture:
    """Observe original outer solves without changing their state or equations."""

    def __init__(self, flow, torch, np, output, manifest, grid, site, *,
                 early_l=.1, middle_l=1., h_targets=H_TARGETS, allow_mock=False):
        self.flow, self.torch, self.np = flow, torch, np
        self.output, self.manifest = Path(output), manifest
        self.grid, self.site = grid, int(site)
        self.n = int(manifest['run']['n'])
        self.forward_index = 0
        self.reverse_solves = 0
        self.captured = set()
        self.targets = dict(forward_early=float(early_l), forward_middle=float(middle_l),
                            reverse_middle=float(middle_l), reverse_late=float(early_l))
        for direction in ('forward', 'reverse'):
            for target in h_targets:
                self.targets.setdefault(h_stage_id(direction, target), float(target))
        self.requested_targets = dict(self.targets)
        # Both directions use the same first grid endpoint >= the requested l.
        # Otherwise forward/right and reverse/left crossing tests would select
        # neighboring points and their difference could resemble inverse error.
        for stage, target in self.targets.items():
            index = bisect_left(grid, target)
            if index < len(grid):
                self.targets[stage] = float(grid[index])
        self.expected_file = None if allow_mock else Path(flow.__file__).resolve()
        self.operator_rhs = None
        self.masks = None
        self.lock = threading.RLock()
        self.shared_checks = []
        self.original_odeint = flow.torch_odeint
        self.original_physical = flow._time_evolve_memory_batch_real

    def _learn_operator_rhs(self, rhs):
        closure = inspect.getclosurevars(rhs).nonlocals
        operation = closure.get('_operator_rhs')
        if operation is not None:
            self.operator_rhs = operation

    def _stage(self, stage_id, l_value, dl_index, *, h_semantics):
        label, direction, phase = STAGES[stage_id]
        stages = self.manifest['samples']
        found = next((stage for stage in stages if stage['id'] == stage_id
                      or stage_id in stage.get('aliases', [])), None)
        if found is None:
            found = next((stage for stage in stages
                          if stage['direction'] == direction and stage['dlIndex'] == int(dl_index)
                          and math.isclose(stage['l'], float(l_value), rel_tol=1e-12, abs_tol=1e-14)), None)
            if found is not None:
                found.setdefault('aliases', []).append(stage_id)
                if stage_id in OPERATOR_STAGES:
                    found.update(label=label, phase=phase)
        if found is None:
            found = dict(id=stage_id, label=label, direction=direction, phase=phase,
                         l=float(l_value), dlIndex=int(dl_index),
                         requestedL=self.requested_targets.get(stage_id),
                         source='independent_diagnostic_replay',
                         notes=[h_semantics,
                                'η 和导数由同一捕获状态另算，不计入原积分器 NFE。'],
                         derivativeVariable='s=l_right-l' if direction == 'reverse' else 'l',
                         derivativeSignVsL=-1 if direction == 'reverse' else 1,
                         tensors=[], capturedSites=[], siteCoordinates={})
            stages.append(found)
        if not math.isclose(found['l'], float(l_value), rel_tol=1e-12, abs_tol=1e-14):
            raise RuntimeError('Independent operator replays reached different stage coordinates')
        if found['dlIndex'] != int(dl_index):
            raise RuntimeError('Independent operator replays reached different grid indices')
        return found

    def _save_tensor(self, sample, name, tensor, *, derived=False, component='real',
                     operator_tensor=False):
        np = self.np
        # A single operator row is serialized as n²/n⁴, not an extra batch axis.
        if operator_tensor:
            if tensor.shape[0] != 1:
                raise RuntimeError('Diagnostic writer expects exactly one operator row')
            tensor = tensor[0]
        array = tensor.detach().to(device='cpu').contiguous().numpy()
        array = np.asarray(array, dtype=np.dtype('<f4'), order='C')
        flat = array.reshape(-1)
        digest = hashlib.sha256()
        finite = True
        for begin in range(0, flat.size, 262144):
            piece = flat[begin:begin + 262144]
            finite = finite and bool(np.isfinite(piece).all())
            digest.update(memoryview(piece).cast('B'))
        if not finite:
            raise RuntimeError('Nonfinite captured tensor: ' + name)
        raw_hash = digest.hexdigest()
        shared = not operator_tensor
        existing = next((row for row in sample['tensors'] if row['id'] == name), None)
        if shared and existing is not None:
            check = dict(sample=sample['id'], tensor=name, site=self.site,
                         bitwise_equal=(raw_hash == existing['rawSha256']))
            if not check['bitwise_equal']:
                previous = np.frombuffer(gzip.decompress(
                    (self.output / existing['rawPath']).read_bytes()), dtype='<f4')
                check['max_abs_error'] = float(np.max(np.abs(flat - previous)))
                check['allclose'] = bool(np.allclose(flat, previous, rtol=1e-6, atol=1e-6))
                # Preserve a distinct variant instead of overwriting the first H.
                name = name + '_site' + str(self.site)
            else:
                check['allclose'] = True
                self.shared_checks.append(check)
                del array, flat
                return False
            self.shared_checks.append(check)
        tensor_id = name + '_site' + str(self.site) + '_' + component if operator_tensor else name
        relative = Path('raw') / ('site_' + str(self.site)) / sample['id'] / (tensor_id + '.bin.gz')
        path = self.output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as target:
            with gzip.GzipFile(fileobj=target, mode='wb', compresslevel=3, mtime=0,
                               filename='') as compressed:
                for begin in range(0, flat.size, 262144):
                    compressed.write(memoryview(flat[begin:begin + 262144]).cast('B'))
        row = dict(id=tensor_id, label=tensor_id, shape=list(array.shape), dtype='float32',
                   byteOrder='little', order='C', component=component,
                   rawPath=relative.as_posix(), compression='gzip', available=True,
                   source='derived_same_snapshot' if derived else 'diagnostic_replay_state',
                   rawSha256=raw_hash, fileSha256=sha256(path), rawBytes=int(array.nbytes),
                   fileBytes=path.stat().st_size, finite=True,
                   operatorSite=self.site if operator_tensor else None)
        sample['tensors'].append(row)
        del array, flat
        return True

    def capture(self, stage_id, state, l_value, dl_index, *, h_semantics):
        if stage_id in self.captured:
            return
        with self.lock, self.torch.no_grad():
            sample = self._stage(stage_id, l_value, dl_index, h_semantics=h_semantics)
            h2, h4, o2, o4 = state[:4]
            imaginary = state[4:] if len(state) == 6 else ()
            if self.masks is None:
                self.masks = (self.flow._ex_helper_torch(self.n, h2.device),
                              self.flow._no_helper_torch(self.n, h2.device))
            ex, no = self.masks
            h_written = False
            for name, value in (('H2', h2), ('H4', h4)):
                h_written = self._save_tensor(sample, name, value) or h_written
            include_operators = (stage_id in OPERATOR_STAGES
                                 and self.site not in sample.get('operatorSites', []))
            if include_operators:
                self._save_tensor(sample, 'O2', o2, operator_tensor=True)
                self._save_tensor(sample, 'O4', o4, operator_tensor=True)
            if include_operators and imaginary:
                self._save_tensor(sample, 'O2', imaginary[0], component='imag', operator_tensor=True)
                self._save_tensor(sample, 'O4', imaginary[1], component='imag', operator_tensor=True)
            eta2, eta4 = (self.flow._build_eta_torch(h2, h4, ex, no)
                          if h_written or include_operators else (None, None))
            sign = -1 if sample['direction'] == 'reverse' else 1
            if h_written:
                self._save_tensor(sample, 'eta2', eta2, derived=True)
                self._save_tensor(sample, 'eta4', eta4, derived=True)
                dh2 = self.flow._con22_torch(eta2, h2)
                self._save_tensor(sample, 'dH2', dh2 * sign, derived=True)
                del dh2
                dh4 = (self.flow._con42_torch(eta4, h2, no)
                       + self.flow._con24_torch(eta2, h4, no))
                self._save_tensor(sample, 'dH4', dh4 * sign, derived=True)
                del dh4
            if include_operators and self.operator_rhs is None:
                raise RuntimeError('Original _operator_rhs closure was not located')
            for component, values in [('real', (o2, o4))] + (
                    [('imag', imaginary)] if imaginary else []):
                if not include_operators:
                    break
                do2, do4 = self.operator_rhs(eta2, eta4, *values, no)
                self._save_tensor(sample, 'dO2', do2 * sign, component=component,
                                  derived=True, operator_tensor=True)
                self._save_tensor(sample, 'dO4', do4 * sign, component=component,
                                  derived=True, operator_tensor=True)
                del do2, do4
            del eta2, eta4
            if self.site not in sample['capturedSites']:
                sample['capturedSites'].append(self.site)
            sample.setdefault('operatorSites', [])
            if include_operators:
                sample['operatorSites'].append(self.site)
            sample['siteCoordinates'][str(self.site)] = dict(l=float(l_value), dlIndex=int(dl_index))
            self.captured.add(stage_id)
            self.manifest['run']['updatedAt'] = utc_now()
            write_json(self.output / 'manifest.json', self.manifest)
            print(json.dumps(dict(event='tensor_snapshot', site=self.site, sample=stage_id,
                                  l=float(l_value), dlIndex=int(dl_index)), ensure_ascii=False), flush=True)

    def _odeint_wrapper(self, rhs, state, times, *args, **kwargs):
        frame = inspect.currentframe().f_back
        try:
            is_solve = frame.f_code.co_name == '_solve'
            if self.expected_file is not None:
                is_solve = is_solve and Path(frame.f_code.co_filename).resolve() == self.expected_file
            counter = frame.f_locals.get('counter') if is_solve else None
            if counter not in ('forward_joint', 'backward_joint'):
                return self.original_odeint(rhs, state, times, *args, **kwargs)
            self._learn_operator_rhs(rhs)
            if counter == 'forward_joint':
                index = self.forward_index
                if index == 0:
                    self.capture('forward_initial', state, self.grid[0], 0,
                                 h_semantics='正向初始联合状态。')
                solution = self.original_odeint(rhs, state, times, *args, **kwargs)
                self.forward_index += 1
                endpoint = tuple(value[-1] for value in solution)
                left, right = float(self.grid[index]), float(self.grid[index + 1])
                for stage in sorted((key for key in self.targets if key.startswith('forward')),
                                    key=self.targets.__getitem__):
                    if left < self.targets[stage] <= right and stage not in self.captured:
                        self.capture(stage, endpoint, right, index + 1,
                                     h_semantics='原正向联合 ODE 的外层 dl 终点。')
                return solution
            parent = frame.f_back
            if parent is None or parent.f_code.co_name != '_consume_operator_segment':
                raise RuntimeError('Backward capture cannot identify original segment consumer')
            local = parent.f_locals['local']
            replay_times = parent.f_locals['replay_times']
            left, right = float(replay_times[local]), float(replay_times[local + 1])
            index = int(self.np.argmin(self.np.abs(self.grid - left)))
            if not math.isclose(float(self.grid[index]), left, rel_tol=1e-10, abs_tol=1e-14):
                raise RuntimeError('Reverse point is not an original log-grid endpoint')
            solution = self.original_odeint(rhs, state, times, *args, **kwargs)
            endpoint = tuple(value[-1] for value in solution)
            self.reverse_solves += 1
            for stage in sorted((key for key in self.targets if key.startswith('reverse')),
                                key=self.targets.__getitem__, reverse=True):
                if left <= self.targets[stage] < right and stage not in self.captured:
                    self.capture(stage, endpoint, left, index,
                                 h_semantics='原反向联合 ODE 终点 H；下一 dl 会重新使用保存/重算的右锚点 H。')
            if left == float(self.grid[0]):
                self.capture('reverse_final', endpoint, left, index,
                             h_semantics='最后一次反向联合 ODE 的终点 H；实际程序随后仅保留 O。')
            return solution
        finally:
            # Never retain solver frames, which own whole GPU trajectories.
            del frame

    def _physical_wrapper(self, o2, o4, h2, h4, t_val):
        index = self.forward_index
        l_value = float(self.grid[index])
        self.capture('forward_final', (h2, h4, o2, o4), l_value, index,
                     h_semantics='正式停止条件触发后的正向 H/O；尚未物理时间演化。')
        result = self.original_physical(o2, o4, h2, h4, t_val)
        self.capture('reverse_initial', (h2, h4, *result), l_value, index,
                     h_semantics='正向终点 H，加原公式完成 t=10 演化后的 O 实部/虚部。')
        # A requested H coordinate can coincide with the converged boundary.
        # Alias it to the already captured physical-time endpoint, not a second
        # distinct snapshot and not an impossible future reverse crossing.
        for stage, target in self.targets.items():
            if stage.startswith('reverse') and math.isclose(l_value, target,
                                                            rel_tol=1e-12, abs_tol=1e-14):
                self.capture(stage, (h2, h4, *result), l_value, index,
                             h_semantics='该 H 采样目标与反向起点重合，复用同一状态。')
        return result

    def __enter__(self):
        self.flow.torch_odeint = self._odeint_wrapper
        self.flow._time_evolve_memory_batch_real = self._physical_wrapper
        return self

    def __exit__(self, *unused):
        self.flow.torch_odeint = self.original_odeint
        self.flow._time_evolve_memory_batch_real = self.original_physical
        self.masks = None
        self.operator_rhs = None


def self_test():
    """Standard-library mock test: no Torch import, CUDA query or allocation."""
    seen = []

    def original(rhs, state, times, **kwargs):
        return tuple([value, value + 1] for value in state)

    fake = SimpleNamespace(torch_odeint=original,
                           _time_evolve_memory_batch_real=lambda *args: (1, 2, 3, 4))
    manifest = dict(run=dict(n=4), samples=[])
    np = SimpleNamespace(argmin=lambda x: min(range(len(x)), key=x.__getitem__),
                         abs=lambda x: [abs(v) for v in x])

    class Grid(list):
        def __sub__(self, value):
            return [v - value for v in self]

    with tempfile.TemporaryDirectory(prefix='ppi-tensor-hook-selftest-') as directory:
        capture = ReplayCapture(fake, None, np, directory, manifest,
                                Grid([0., .1, 1., 2.]), 0, h_targets=(), allow_mock=True)
        capture.capture = lambda stage, state, l_value, index, **kwargs: (
            seen.append((stage, float(l_value), index, tuple(state))), capture.captured.add(stage))

        def rhs(t, state):
            return state

        def _solve(state, counter):
            return fake.torch_odeint(rhs, state, [0., 1.])

        def _consume_operator_segment():
            replay_times = [0., .1, 1., 2.]
            result = None
            for local in range(2, -1, -1):
                result = _solve((1, 2, 3, 4, 5, 6), 'backward_joint')
            return result

        with capture:
            for unused in range(3):
                output = _solve((1, 2, 3, 4), 'forward_joint')
                assert output == ([1, 2], [2, 3], [3, 4], [4, 5])
            fake._time_evolve_memory_batch_real(3, 4, 1, 2, 10.)
            _consume_operator_segment()
        assert fake.torch_odeint is original
        assert capture.forward_index == 3 and capture.reverse_solves == 3
        assert capture.captured == set(OPERATOR_STAGES), (capture.captured, seen)
        assert len(seen) == 8, seen
        reverse = {name: value for name, value, _, _ in seen if name.startswith('reverse')}
        assert reverse == dict(reverse_initial=2., reverse_middle=1., reverse_late=.1,
                               reverse_final=0.), reverse
        seen.clear()
        dense_grid = Grid([0., *H_TARGETS, 7.])
        capture = ReplayCapture(fake, None, np, directory, manifest, dense_grid, 0,
                                allow_mock=True)
        capture.capture = lambda stage, state, l_value, index, **kwargs: (
            seen.append((stage, float(l_value), index, tuple(state))), capture.captured.add(stage))

        def _consume_operator_segment():
            replay_times = dense_grid
            for local in range(len(replay_times) - 2, -1, -1):
                _solve((1, 2, 3, 4, 5, 6), 'backward_joint')

        with capture:
            for unused in range(len(dense_grid) - 1):
                _solve((1, 2, 3, 4), 'forward_joint')
            fake._time_evolve_memory_batch_real(3, 4, 1, 2, 10.)
            _consume_operator_segment()
        assert capture.captured == set(STAGES), (capture.captured, seen)
        assert len(seen) == len(STAGES) == 24, seen
        assert capture.reverse_solves == 11
    from unittest.mock import patch
    with patch.object(os, 'kill', side_effect=ProcessLookupError):
        assert verify_formal_process(20214)['state'] == 'not_running'
    with patch.object(os, 'kill', return_value=None):
        with patch.object(Path, 'read_bytes', return_value=b'python\0profile_converged_run.py\0'):
            try:
                verify_formal_process(20214)
            except RuntimeError as exc:
                assert 'still running' in str(exc)
            else:
                raise AssertionError('Live formal PID was accepted')
        with patch.object(Path, 'read_bytes', return_value=b'python\0other_program.py\0'):
            assert verify_formal_process(20214)['state'] == 'pid_reused_by_other_program'
    assert verify_formal_process(0)['state'] == 'disabled_for_self_test'
    print(json.dumps(dict(self_test='passed', cuda_used=False, torch_imported=False,
                          operator_stages=8, dense_h_stages=24, solver_result_unchanged=True,
                          formal_pid_guards='passed')))


def cpu_smoke(args):
    """Validate serialization and original frozen RHS helpers on CPU only."""
    verification = verify_sources(args.source_root, args.frozen_manifest)
    flow = import_frozen(args.source_root)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    n = 4
    h2 = torch.diag(torch.arange(n, dtype=torch.float32))
    h2[0, 1] = h2[1, 0] = 1.
    h4 = torch.zeros((n,) * 4)
    h4[0, 0, 1, 1] = h4[1, 1, 0, 0] = .05
    o2, o4 = torch.zeros((1, n, n)), torch.zeros((1,) + (n,) * 4)
    o2[0, 0, 0] = 1.
    with tempfile.TemporaryDirectory(prefix='ppi-tensor-cpu-smoke-') as directory:
        manifest = dict(schema=SCHEMA, run=dict(n=n), samples=[])
        capture = ReplayCapture(flow, torch, np, directory, manifest,
                                np.asarray([0., .1, 1.]), 0)
        # The exact original batched operator contractions are captured from
        # source AST, rather than maintained as a second equation implementation.
        import ast
        source = (args.source_root / 'code/core/diag_routines/spinless_fermion copy.py').read_text()
        tree = ast.parse(source)
        function = next(node for node in ast.walk(tree)
                        if isinstance(node, ast.FunctionDef) and node.name == '_operator_rhs'
                        and node.lineno > 11500)
        module = ast.Module(body=[function], type_ignores=[])
        namespace = dict(torch=torch, n=n)
        exec(compile(ast.fix_missing_locations(module), str(flow.__file__), 'exec'), namespace)
        capture.operator_rhs = namespace['_operator_rhs']
        before = [value.clone() for value in (h2, h4, o2, o4)]
        capture.capture('forward_initial', (h2, h4, o2, o4), 0., 0,
                        h_semantics='CPU smoke test; not experimental data.')
        for value, expected in zip((h2, h4, o2, o4), before):
            assert torch.equal(value, expected), 'Capture mutated the input state'
        sample = manifest['samples'][0]
        assert len(sample['tensors']) == 10
        for row in sample['tensors']:
            path = Path(directory) / row['rawPath']
            raw = gzip.decompress(path.read_bytes())
            assert hashlib.sha256(raw).hexdigest() == row['rawSha256']
            array = np.frombuffer(raw, dtype='<f4').reshape(row['shape'])
            assert bool(np.isfinite(array).all())
        print(json.dumps(dict(cpu_smoke='passed', cuda_used=False, n=n,
                              tensors=len(sample['tensors']), source_verification=verification['passed'],
                              input_state_unchanged=True)))


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=EXPERIMENT / 'sources')
    parser.add_argument('--frozen-manifest', type=Path, default=EXPERIMENT / 'manifest.json')
    parser.add_argument('--formal-result', type=Path, default=EXPERIMENT / 'full_run/result.json')
    parser.add_argument('--formal-pid', type=int, default=20214,
                        help='same-container formal PID; 0 is allowed only in non-executing self-tests')
    parser.add_argument('--output', type=Path, default=EXPERIMENT / 'tensor_replay')
    parser.add_argument('--sites', default='0,3,24')
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--early-l', type=float, default=.1)
    parser.add_argument('--middle-l', type=float, default=1.)
    parser.add_argument('--self-test', action='store_true', help='stdlib mock; no Torch/CUDA')
    parser.add_argument('--cpu-smoke', action='store_true', help='small CPU-only serialization/RHS check')
    parser.add_argument('--execute', action='store_true', help='execute only after successful formal completion')
    return parser


def execute(args):
    if args.formal_pid == 0:
        raise ValueError('--formal-pid 0 cannot disable the guard for --execute')
    process_guard = verify_formal_process(args.formal_pid)
    formal = verify_formal_result(args.formal_result)
    source_verification = verify_sources(args.source_root, args.frozen_manifest)
    sites = [int(value) for value in args.sites.split(',')]
    if not sites or len(set(sites)) != len(sites) or any(site < 0 or site >= 49 for site in sites):
        raise ValueError('Sites must be unique integers in 0..48')
    if not 0 < args.early_l < args.middle_l:
        raise ValueError('Require 0 < early-l < middle-l')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Diagnostic output is nonempty; choose a new output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    config = formal['config']
    flow = import_frozen(args.source_root)
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for diagnostic replay')
    torch.set_num_threads(1)
    torch.cuda.set_device(args.gpu_id)
    # Explicitly regenerate the original 10,000-point grid, including l=0.
    grid = np.concatenate((np.array([0.], dtype=np.float64),
                           np.logspace(-3., 3., 9999, dtype=np.float64)))
    model = dict(formal.get('effective_model') or
                 dict(dim=config['dim'], dis_type='linear', d=config['d'], J=config['J'],
                      delta=config['delta'], seed=config['seed']))
    run = dict(id='n49_t10_three_site_diagnostic_replay', n=49, L=7, t=10., sites=sites,
               siteLabels={'0': '角点', '3': '边点', '24': '中心点'},
               startedAt=utc_now(), status='running', completed=False,
               source='independent_diagnostic_replay', formalRunResult=str(args.formal_result),
               formalRunResultSha256=sha256(args.formal_result),
               formalProcessGuard=process_guard,
               sourceVerification=source_verification, model=model,
               parameters=dict(gridPoints=10000, lmin=.001, lmax=1000., cutoff=.001,
                               rtol=1e-6, atol=1e-6, checkpointStep=40, segmentSlots=1,
                               maxSegmentSlots=1, solver='dopri5',
                               odeErrorControl='hamiltonian', checkOperatorFinite=True,
                               checkBackwardH=False),
               stageSelection='Both directions use the first common log-grid endpoint at or above the requested l.',
               limitations=[
                   'Separate single-O replays; values are not snapshots from the original 17/17/15 process.',
                   'Capture/derived-RHS work changes timing; this dataset is not a performance benchmark.',
                   'Backward H shown at sampled endpoints is the actual integrated endpoint, discarded before the next anchored interval.',
                   'Forward states are real; imaginary tensors do not exist before the physical-time step.',
                   'Reverse derivatives are with respect to increasing local s=l_right-l; negate to obtain d/dl.',
                   'Legacy quadratic cosine physical-time convention is retained unchanged.',
               ])
    manifest = dict(schema=SCHEMA, run=run, samples=[], siteRuns=[])
    write_json(args.output / 'manifest.json', manifest)
    start = time.perf_counter()
    formal_density = None
    formal_hamiltonians = None
    arrays_path = args.formal_result.parent / formal.get('arrays_file', 'arrays.npz')
    if arrays_path.is_file():
        with np.load(arrays_path, allow_pickle=False) as arrays:
            formal_density = arrays['result__Density'].copy()
            formal_hamiltonians = dict(H2=arrays['result__H0_diag'].copy(),
                                        H4=arrays['result__Hint'].copy())
        run['formalArraysSha256'] = sha256(arrays_path)
    try:
        for site in sites:
            site_start = time.perf_counter()
            capture = ReplayCapture(flow, torch, np, args.output, manifest, grid, site,
                                    early_l=args.early_l, middle_l=args.middle_l)

            def progress(record):
                if record.get('phase') in ('forward', 'forward_complete', 'reverse'):
                    print(json.dumps(dict(event='diagnostic_progress', site=site, **record)), flush=True)

            with capture:
                result = flow.flow_imb_memory_pipeline(
                    49, model, dl_list=None, cutoff=1e-3, t_val=10., gpu_ids=[args.gpu_id],
                    flow_lmax=1000., flow_grid_size=10000, flow_lmin=1e-3,
                    ckpt_step=40, checkpoint_compression=config.get('compression', 'auto'),
                    solver='dopri5', rtol=1e-6, atol=1e-6,
                    ode_error_control='hamiltonian', check_operator_finite=True,
                    check_backward_h=False, diagnostics=True, return_operators=False,
                    retry_joint_on_failure=False, segment_slots=1, max_segment_slots=1,
                    progress_callback=progress, _operator_site_range=(site, site + 1))
            final_l = float(result['dl_list'][-1])
            expected_stages = set(OPERATOR_STAGES) | {
                h_stage_id(direction, target) for direction in ('forward', 'reverse')
                for target in H_TARGETS if target <= final_l}
            missing = sorted(expected_stages - capture.captured)
            if missing:
                raise RuntimeError('Expected stages were not reached: ' + ', '.join(missing))
            if not result.get('converged') or result['H2_offdiag_max'] > 1e-3:
                raise RuntimeError('Diagnostic replay did not converge')
            if int(result['steps_evolved']) != int(formal['result']['steps_evolved']):
                raise RuntimeError('Diagnostic and formal runs stopped on different grid intervals')
            check = None
            if formal_density is not None:
                actual, reference = float(result['Density'][site]), float(formal_density[site])
                check = dict(actual=actual, formal=reference, absError=abs(actual - reference),
                             rtol=5e-5, atol=5e-6,
                             allclose=bool(np.isclose(actual, reference, rtol=5e-5, atol=5e-6)))
            h_check = None
            if formal_hamiltonians is not None:
                h_check = dict(
                    H2=compare_arrays(np, result['H0_diag'], formal_hamiltonians['H2'],
                                      rtol=1e-6, atol=1e-6),
                    H4=compare_arrays(np, result['Hint'], formal_hamiltonians['H4'],
                                      rtol=1e-6, atol=1e-6))
            record = dict(site=site, elapsed_s=time.perf_counter() - site_start,
                          converged=True, steps_evolved=int(result['steps_evolved']),
                          H2_offdiag_max=float(result['H2_offdiag_max']),
                          density=float(result['Density'][site]), densityComparison=check,
                          finalHamiltonianComparisons=h_check,
                          capturedStages=sorted(capture.captured), forwardSolves=capture.forward_index,
                          reverseSolves=capture.reverse_solves,
                          sharedHamiltonianChecks=capture.shared_checks,
                          nfe=result.get('nfe'), diagnostics=result.get('diagnostics'))
            manifest['siteRuns'].append(record)
            write_json(args.output / 'manifest.json', manifest)
            del result, capture
            gc.collect()
            torch.cuda.empty_cache()
        # Restore deterministic sample order for the viewer.
        manifest['samples'].sort(key=lambda row: (row['direction'] != 'forward',
                                                  row['l'] if row['direction'] == 'forward' else -row['l']))
        stages_complete = all(sorted(sample['capturedSites']) == sorted(sites)
                              for sample in manifest['samples']) and bool(manifest['samples'])
        shared_pass = all(check['allclose'] for site_run in manifest['siteRuns']
                          for check in site_run['sharedHamiltonianChecks'])
        density_checks = [row['densityComparison'] for row in manifest['siteRuns']]
        density_pass = all(check is not None and check['allclose'] for check in density_checks)
        h_checks = [row['finalHamiltonianComparisons'] for row in manifest['siteRuns']]
        h_pass = all(check is not None and check['H2']['allclose'] and check['H4']['allclose']
                     for check in h_checks)
        verification = dict(completed=True, stagesComplete=stages_complete,
                            sharedHamiltoniansConsistent=shared_pass,
                            densityComparedToFormal=formal_density is not None,
                            densityComparisonsPassed=density_pass,
                            hamiltoniansComparedToFormal=formal_hamiltonians is not None,
                            formalHamiltonianComparisonsPassed=h_pass,
                            sourcesUnchanged=verify_sources(args.source_root, args.frozen_manifest)['passed'],
                            passed=stages_complete and shared_pass and density_pass and h_pass)
        manifest['verification'] = verification
        run.update(completed=True, status='completed' if verification['passed'] else 'completed_with_validation_warning',
                   finishedAt=utc_now(), elapsed_s=time.perf_counter() - start)
        write_json(args.output / 'verification.json', verification)
    except BaseException as exc:
        run.update(completed=False, status='failed', finishedAt=utc_now(),
                   elapsed_s=time.perf_counter() - start, error=repr(exc), traceback=traceback.format_exc())
        write_json(args.output / 'manifest.json', manifest)
        raise
    write_json(args.output / 'manifest.json', manifest)
    print(json.dumps(dict(event='diagnostic_finished', output=str(args.output),
                          verification=manifest['verification']), ensure_ascii=False), flush=True)


def main():
    args = make_parser().parse_args()
    args.source_root = args.source_root.resolve()
    args.frozen_manifest = args.frozen_manifest.resolve()
    args.formal_result = args.formal_result.resolve()
    args.output = args.output.resolve()
    if sum((args.self_test, args.cpu_smoke, args.execute)) > 1:
        raise SystemExit('Choose only one of --self-test, --cpu-smoke, --execute')
    if args.self_test:
        self_test()
    elif args.cpu_smoke:
        cpu_smoke(args)
    elif args.execute:
        execute(args)
    else:
        print(json.dumps(dict(mode='plan_only', cudaUsed=False, torchImported=False,
                              prerequisite='Formal result completed, formal_measurement, converged, H2<=1e-3',
                              formalPid=args.formal_pid,
                              formalResult=str(args.formal_result), sourceRoot=str(args.source_root),
                              output=str(args.output), sites=args.sites,
                              stages=list(STAGES), estimatedUncompressedGiB=3.1,
                              execution='Reinvoke with --execute after the formal run finishes'),
                         ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
