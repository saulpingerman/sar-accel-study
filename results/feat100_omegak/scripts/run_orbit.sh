#!/usr/bin/env bash
# Simulated-orbit validation: sim_orbit.py (cpu backend), the float64 reference (uv numba),
# score_orbit.py; the FX history is deleted afterwards.  run_orbit.sh NAME [sim_orbit.py options]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
name=$1; shift
D=$DATA/feat100_omegak/$name
R=$STUDY/results/feat100_omegak/data
mkdir -p "$D" "$R"
export CUDA_VISIBLE_DEVICES= NUMPY_MADVISE_HUGEPAGE=0 JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8
export NUMBA_CACHE_DIR=$DATA/feat100_omegak/numba_cache
PY=${PY:-python3}
CPUS=${CPUS:-40-47}
if [ ! -f "$D/sim.npz" ]; then
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c $CPUS $PY -I "$here/sim_orbit.py" "$D" "$@"
fi
if [ ! -f "$D/ref.npz" ]; then
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c $CPUS \
    uv run --quiet --with numba --with numpy --with scipy python -I "$here/ref_orbit.py" "$D" ${UP:-32}
fi
taskset -c $CPUS $PY -I "$here/score_orbit.py" "$D" "$R/orbit_$name.json"
rm -f "$D/fx.npz"
