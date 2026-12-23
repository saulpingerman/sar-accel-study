#!/usr/bin/env bash
# Local GPU timing, second job: the device-side omega-k and RDA (all sizes) with the GPU check, and the narrower
# problems for FastSAR's released omega-k and RDA and for factorized backprojection.
R=$STUDY/results/trs_analyses/omegak/timing
L=$DATA/trs_analyses/omegak/logs
S=$STUDY/trs_analyses/omegak/timing_l4.py
PY=${PY:-python3}
env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 CUPY_GPU_MEMORY_LIMIT=20% NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 16-31 bash -c "$PY -I $S --fastsar $FASTSAR_SRC --out $R/timing_local_gpu_dev.json --check \
     --sizes 16384x512,16384x2048,16384x4096,32768x4096 --algos omegak_dev,rda_dev --repeat 3; \
   $PY -I $S --fastsar $FASTSAR_SRC --out $R/timing_local_gpu_narrow.json \
     --sizes 16384x512,16384x2048 --algos omegak,rda,ffbp,ffbp_valid --repeat 3" \
  > $L/timing_gpu2.log 2>&1
