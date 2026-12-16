#!/bin/bash
# Real short pipeline A/B (production preset with a 9-point dl grid).
# n must be L**dim, so the 16 GiB ceiling gives n=36, not the production n=49.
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
PYTHONPATH="$srcdir" exec "$PY" "$here/pipeline_ab.py" --source "$srcdir" \
    --output "$here/pipeline_ab.json" --n 36 --points 9 --reps 2
