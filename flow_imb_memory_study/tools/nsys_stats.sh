#!/usr/bin/env bash
# Export the few Nsight Systems reports that matter for kernel work.
#
#   ./nsys_stats.sh rhs_micro.nsys-rep [outdir]
#
# Produces, next to the report:
#   *.kern_sum.csv   — GPU kernel time, grouped by kernel name (who is hot)
#   *.mem_sum.csv    — GPU memory transfer time
#   *.nvtx_sum.csv   — our NVTX ranges (one per backend)
#   *.cuda_api.csv   — CUDA API calls (launch overhead, syncs, allocs)
#   *.stats.txt      — the same summaries as plain text for a quick look
set -euo pipefail

REPORT="${1:?usage: nsys_stats.sh <report.nsys-rep> [outdir]}"
OUTDIR="${2:-$(dirname "$REPORT")}"
BASE="$(basename "$REPORT" .nsys-rep)"
if [[ -n "${NSYS:-}" ]]; then
    :                       # honour an explicit override
elif command -v nsys >/dev/null 2>&1; then
    NSYS="$(command -v nsys)"
elif [[ -x /usr/local/cuda/bin/nsys ]]; then
    NSYS=/usr/local/cuda/bin/nsys
else
    NSYS="$(ls -1 /usr/local/cuda-*/bin/nsys 2>/dev/null | head -1)"
fi
[[ -x "$NSYS" ]] || { echo "nsys not found; set NSYS=/path/to/nsys" >&2; exit 1; }

mkdir -p "$OUTDIR"

"$NSYS" stats --report cuda_gpu_kern_sum --format csv \
    --output "$OUTDIR/$BASE.kern_sum" "$REPORT" >/dev/null
"$NSYS" stats --report cuda_gpu_mem_time_sum --format csv \
    --output "$OUTDIR/$BASE.mem_sum" "$REPORT" >/dev/null
"$NSYS" stats --report nvtx_sum --format csv \
    --output "$OUTDIR/$BASE.nvtx_sum" "$REPORT" >/dev/null
"$NSYS" stats --report cuda_api_sum --format csv \
    --output "$OUTDIR/$BASE.cuda_api" "$REPORT" >/dev/null

{
    echo "########## GPU kernels (total time desc) ##########"
    "$NSYS" stats --report cuda_gpu_kern_sum "$REPORT" 2>/dev/null
    echo
    echo "########## NVTX ranges ##########"
    "$NSYS" stats --report nvtx_sum "$REPORT" 2>/dev/null
    echo
    echo "########## CUDA API ##########"
    "$NSYS" stats --report cuda_api_sum "$REPORT" 2>/dev/null
} > "$OUTDIR/$BASE.stats.txt"

ls -lh "$OUTDIR/$BASE".* | sed 's/^/  /'
