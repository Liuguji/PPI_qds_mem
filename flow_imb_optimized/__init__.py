"""Independently packaged flow solver with explicit optimization switches.

Configuration inspection does not import Torch or initialize CUDA.
"""
from importlib import import_module
from .optimization import OptimizationOptions
from .memory_pipeline_scheduling import plan_static_operator_counts, select_static_schedule
from .eta_planner import EtaPlan, eta_candidates, plan_eta_operator_counts, plan_eta_schedule
from .segment_planner import plan_eta_segments, calibrate_segment_model
from .trajectory_sampling import (
    OnlineSamplingController, SamplingHardwareProfile, SamplingPlan,
    dense_hamiltonian_bytes, plan_ppt_checkpoint_schedule, plan_trajectory_sampling,
    thin_checkpoint_indices,
)

__all__ = ['OptimizationOptions', 'flow_imb_memory_pipeline',
           'solve_endpoint', 'solve_interval', 'hamiltonian_norm',
           'plan_static_operator_counts', 'select_static_schedule',
           'EtaPlan', 'eta_candidates', 'plan_eta_operator_counts', 'plan_eta_schedule',
           'plan_eta_segments', 'calibrate_segment_model',
           'OnlineSamplingController', 'SamplingHardwareProfile', 'SamplingPlan',
           'dense_hamiltonian_bytes', 'plan_ppt_checkpoint_schedule',
           'plan_trajectory_sampling', 'thin_checkpoint_indices']
__version__ = '1.1.0'


def __getattr__(name):
    module = {'flow_imb_memory_pipeline': '.pipeline', 'solve_endpoint': '.ode_lowmem',
              'solve_interval': '.ode_lowmem', 'hamiltonian_norm': '.ode_lowmem'}.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
