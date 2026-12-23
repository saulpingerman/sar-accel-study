#!/usr/bin/env bash
# One GPU job of the sweep: $1 = log file, the rest = a job script (job_pass1.sh, ...), run with FastSAR 0.4.1 from
# FASTSAR_SRC, with CuPy and JAX capped at 20% of the GPU memory.
log=$1; shift
exec env CUPY_GPU_MEMORY_LIMIT=20% XLA_PYTHON_CLIENT_PREALLOCATE=false \
      XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 JAX_PLATFORMS=cpu NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=8 \
      taskset -c 0-15 "$@" > "$log" 2>&1
