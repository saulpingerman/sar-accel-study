#!/usr/bin/env bash
# One probe: simulate and form (FastSAR venv, CPU JAX), float64 reference (uv numba), score.
#   trs_analyses/omegak/run_probe.sh <spec.json>      (name taken from the spec)
# Intermediates in data_local/trs_analyses/omegak/probes, scores in results/trs_analyses/omegak/probes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
spec=$1
name=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$spec")
D=$DATA/trs_analyses/omegak/probes
R=$STUDY/results/trs_analyses/omegak/probes
mkdir -p "$D" "$R"
export NUMPY_MADVISE_HUGEPAGE=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu OMP_NUM_THREADS=16 NUMBA_NUM_THREADS=16
export FASTSAR_SRC NUMBA_CACHE_DIR=$DATA/trs_analyses/omegak/numba_cache
MEM=${MEM:-12G}
PY=${PY:-python3}
cp "$spec" "$R/$name.spec.json"
if [ ! -f "$D/$name.npz" ]; then
  systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 taskset -c 0-15 $PY -I "$here/probe.py" "$spec" "$D/$name.npz"
fi
if [ ! -f "$D/${name}_ref.npz" ]; then
  systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 taskset -c 0-15 \
    uv run --quiet --with numba --with numpy --with scipy python -I "$here/ref.py" "$D/$name.npz" "$D/${name}_ref.npz" ${UP:-32}
fi
taskset -c 0-15 $PY -I "$here/score.py" "$D/$name.npz" "$D/${name}_ref.npz" "$R/$name.json"
# compact: keep the image blocks, pixel points, targets and the reference; drop the phase histories
$PY -I - "$D/$name.npz" "$D/${name}_small.npz" <<'PYEOF'
import sys, numpy as np
z = np.load(sys.argv[1])
np.savez(sys.argv[2], **{k: z[k] for k in z.files if k not in ('Spts', 'Sdist', 'ant', 'vhat', 'ref')})
PYEOF
rm -f "${D:?}/${name:?}.npz"
