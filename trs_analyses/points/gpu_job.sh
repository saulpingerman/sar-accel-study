#!/usr/bin/env bash
# One GPU job of the points analysis:
#   gpu_job.sh <log> <configs> [script]
# Runs form_chips.py (or the given script with its own arguments after --) with CuPy and JAX capped at 20%.
set -euo pipefail
log=$1; cfgs=$2; shift 2
D=$DATA
R=$STUDY/results/trs_analyses/points
H=$(cd "$(dirname "$0")" && pwd)
exec env CUPY_GPU_MEMORY_LIMIT=20% XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 \
      NUMPY_MADVISE_HUGEPAGE=0 FASTSAR_JAX_CACHE=off OMP_NUM_THREADS=8 \
  taskset -c 16-23 ${PY:-python3} -I "$H/form_chips.py" "$D/panama.npz" \
      "$D/trs_analyses/points/sim_S.npy" "$R/points_sim.json" "$D/trs_analyses/points/chips" "$cfgs" "$@" \
  > "$log" 2>&1
