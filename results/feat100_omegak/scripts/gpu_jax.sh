#!/usr/bin/env bash
# GPU work after JAX's float32 remainders became the GPU default: the jax backend (and cuda for reference) against the
# 0.5.0 base on 4096 x 1024 and the airborne scenes, and the jax re-time at the T-RS sizes.
cd $STUDY/results/feat100_omegak
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 CUPY_GPU_MEMORY_LIMIT=20% NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=8
PY=${PY:-python3}
echo "== check $(date -u +%FT%TZ)"
taskset -c 40-47 $PY -I scripts/check_vs_base.py $FASTSAR_NEW $FASTSAR_050 data/check_gpu_$1.json --backends cuda,jax --size 4096x1024
echo "== timing jax $(date -u +%FT%TZ)"
taskset -c 40-47 $PY -I scripts/timing.py --out data/timing_gpu_new_$1.json --configs new:omegak:jax,new:rda:jax,new:omegak:cuda,new:rda:cuda --repeat 3
echo "== done $(date -u +%FT%TZ)"
