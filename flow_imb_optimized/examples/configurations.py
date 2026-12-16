"""Import these dictionaries into an existing experiment; no computation on import."""
from flow_imb_optimized import OptimizationOptions

ALL_ON = dict(optimizations=True)
ALL_OFF = dict(optimizations=False)

# Turn off peak reduction 1 only; leave the other optimizations on.
WITHOUT_ENDPOINT_OUTPUT = dict(optimizations=OptimizationOptions(endpoint_output=False))

# Turn on peak reductions 1 and 2 only, with reference RHS and upstream RK sums.
PEAK_1_AND_2_ONLY = dict(optimizations=OptimizationOptions.disabled().with_overrides(
    endpoint_output=True, h_only_error=True))

# Existing accuracy, checkpoint, and scheduling parameters remain independent.
REPRODUCIBLE_SINGLE_GPU = dict(
    gpu_ids='0', solver='dopri5', rtol=1e-6, atol=1e-6,
    ode_error_control='hamiltonian', ckpt_step=40,
    segment_slots=1, max_segment_slots=1, adaptive_scheduling=False,
)

# In an explicitly started experiment:
# result = flow_imb_memory_pipeline(n, hamiltonian, dl_list=grid,
#     **REPRODUCIBLE_SINGLE_GPU, **ALL_ON)
