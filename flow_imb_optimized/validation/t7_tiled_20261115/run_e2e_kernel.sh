#!/bin/bash
# Operator / full-RHS / one-interval A/B at the largest batches a 16 GiB card fits.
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
PYTHONPATH="$srcdir" exec "$PY" "$here/e2e_kernel.py" --source "$srcdir" \
    --output "$here/e2e_kernel.json" --sizes 33,36,41 --endpoint 33,36
