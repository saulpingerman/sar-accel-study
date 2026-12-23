#!/usr/bin/env bash
# Real-data part: realdata.py (FastSAR venv, CPU JAX and C++), float64 reference (uv numba), score_real.py; the
# phase history copy is deleted afterwards (the image blocks and references are kept).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
CPHD=${CPHD:-$DATA/fresh_c03sm_20211229_untrusted/CAPELLA_C03_SM_CPHD_HH_20211229053627_20211229053631.cphd}
D=$DATA/trs_analyses/omegak/real
R=$STUDY/results/trs_analyses/omegak/real
mkdir -p "$D" "$R"
export NUMPY_MADVISE_HUGEPAGE=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu OMP_NUM_THREADS=16 NUMBA_NUM_THREADS=16
export FASTSAR_SRC NUMBA_CACHE_DIR=$DATA/trs_analyses/omegak/numba_cache
PY=${PY:-python3}
name=c03sm_20211229
if [ ! -f "$D/$name.npz" ] && [ ! -f "$D/${name}_small.npz" ]; then
  systemd-run --user --scope -q -p MemoryMax=${MEM:-16G} -p MemorySwapMax=0 taskset -c 0-15 $PY -I "$here/realdata.py" "$CPHD" "$D/$name.npz" ${PULSES:-13000} ${OFFS:-0,-1500,1500}
fi
if [ ! -f "$D/${name}_ref.npz" ]; then
  systemd-run --user --scope -q -p MemoryMax=${MEM:-16G} -p MemorySwapMax=0 taskset -c 0-15 \
    uv run --quiet --with numba --with numpy --with scipy python -I "$here/ref.py" "$D/$name.npz" "$D/${name}_ref.npz" ${UP:-32}
fi
src="$D/$name.npz"; [ -f "$src" ] || src="$D/${name}_small.npz"
taskset -c 0-15 $PY -I "$here/score_real.py" "$src" "$D/${name}_ref.npz" "$R/$name.json"
if [ -f "$D/$name.npz" ]; then
  $PY -I - "$D/$name.npz" "$D/${name}_small.npz" <<'PYEOF'
import sys, numpy as np
z = np.load(sys.argv[1])
np.savez(sys.argv[2], **{k: z[k] for k in z.files if k not in ('Sdist', 'ant', 'vhat', 'ref')})
PYEOF
  rm -f "${D:?}/${name:?}.npz"
fi
