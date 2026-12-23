#!/usr/bin/env bash
# CPU timings at the T-RS sizes on 8 cores: 0.5.0 as released (its JAX on the CPU) and the new cpu and jax (JAX on the
# CPU) backends.  cpu_timing.sh TAG
cd $STUDY/results/feat100_omegak
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=8 XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=${PY:-python3}
CPUS=${CPUS:-40-47}
systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c $CPUS $PY -I scripts/timing.py \
  --new $FASTSAR_NEW --out data/timing_cpu_new_$1.json --configs new:omegak:cpu,new:rda:cpu,new:omegak:jax,new:rda:jax --repeat 3
systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c $CPUS $PY -I scripts/timing.py \
  --out data/timing_cpu_base_$1.json --configs base:omegak,base:rda --repeat 1
