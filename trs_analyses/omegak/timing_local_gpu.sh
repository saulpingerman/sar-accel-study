#!/usr/bin/env bash
# Local GPU timing (RTX PRO 6000 Blackwell Max-Q) : timing_l4.py with JAX on
# the GPU for omega-k and RDA and the CUDA backend for factorized backprojection.
R=$STUDY/results/trs_analyses/omegak/timing
L=$DATA/trs_analyses/omegak/logs
env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 CUPY_GPU_MEMORY_LIMIT=20% NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 16-31 ${PY:-python3} -I $STUDY/trs_analyses/omegak/timing_l4.py \
  --fastsar $FASTSAR_SRC --out $R/timing_local_gpu.json --sizes ${SIZES:-8192x2048,16384x4096,32768x4096} --repeat 3 --ffbp-backend cuda \
  > $L/timing_gpu.log 2>&1
