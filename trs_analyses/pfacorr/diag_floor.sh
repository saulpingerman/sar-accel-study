#!/usr/bin/env bash
# The inner-ring floor of FastSAR 0.4.1's polar format on Panama: the full picture (K = 1) with one controlled change
# at a time to the released constants (run_subimage.py --lanczos/--ov/--pass, runtime overrides, host backend), then
# subimage polar format with the better final read. Each run scores every ring; the inner ring is the diagnostic.
#   bash diag_floor.sh <log dir>
set -u
L=${1:-$DATA/trs_analyses/pfacorr}
H=$(cd "$(dirname "$0")" && pwd)
run() {
  systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \
    env FASTSAR_SRC=$FASTSAR_SRC NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=16 JAX_PLATFORMS=cpu \
    taskset -c 0-15 ${PY:-python3} -I "$H/run_subimage.py" "$@"
}
run --K 1 --lanczos 8 > "$L/diag_l8.log" 2>&1
run --K 1 --ov 4 > "$L/diag_ov4.log" 2>&1
run --K 1 --lanczos 8 --ov 4 > "$L/diag_l8_ov4.log" 2>&1
run --K 1 --pass 0.45 > "$L/diag_pass045.log" 2>&1
run --K 2,3,4,6 --lanczos 8 --ov 4 > "$L/sub_l8_ov4.log" 2>&1
