#!/bin/bash
# Acceptance for the tiled t7: regressions + numerical/timing validation.
# Needs a CUDA GPU (the tiled path itself needs SM 12.0 and n>32).
# Override PY / PPI_ENV to point at another interpreter or sysroot.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
package=$(cd "$here/../.." && pwd)
srcdir=$(cd "$package/.." && pwd)
if [[ -f "${PPI_ENV:-$HOME/ppi_nsys/env.sh}" ]]; then
    source "${PPI_ENV:-$HOME/ppi_nsys/env.sh}"
fi
unset PYTHONPATH
PY=${PY:-$HOME/.venvs/ppi/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$srcdir"
PYTHONPATH="$srcdir" "$PY" -m unittest -v \
    flow_imb_optimized.tests.test_kernel_tail flow_imb_optimized.tests.test_axis_tail \
    flow_imb_optimized.tests.test_rhs_out flow_imb_optimized.tests.test_endpoint_lowmem \
    > "$here/regressions.log" 2>&1
PYTHONPATH="$srcdir" "$PY" "$here/validate.py" --source "$srcdir" \
    --output "$here/validation.json" > "$here/validation.log" 2>&1
echo 'Acceptance completed'
