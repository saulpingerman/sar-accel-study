#!/usr/bin/env bash
# Real-data validation: real_orbit.py, the float64 reference (uv numba), score_orbit.py; the FX
# history copy is deleted afterwards.  run_real.sh NAME [real_orbit.py options]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
name=$1; shift
CPHD=${CPHD:-$DATA/fresh_c03sm_20211229_untrusted/CAPELLA_C03_SM_CPHD_HH_20211229053627_20211229053631.cphd}
D=$DATA/feat100_omegak/$name
R=$STUDY/results/feat100_omegak/data
mkdir -p "$D" "$R"
export CUDA_VISIBLE_DEVICES= NUMPY_MADVISE_HUGEPAGE=0 JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8
export NUMBA_CACHE_DIR=$DATA/feat100_omegak/numba_cache
PY=${PY:-python3}
CPUS=${CPUS:-32-39}
if [ ! -f "$D/sim.npz" ]; then
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c $CPUS $PY -I "$here/real_orbit.py" "$CPHD" "$D" "$@"
fi
if [ ! -f "$D/ref.npz" ]; then
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c $CPUS \
    uv run --quiet --with numba --with numpy --with scipy python -I "$here/ref_orbit.py" "$D" ${UP:-32}
fi
taskset -c $CPUS $PY -I "$here/score_orbit.py" "$D" "$R/real_$name.json"
rm -f "$D/fx.npz"
