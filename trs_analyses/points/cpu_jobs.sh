#!/usr/bin/env bash
# CPU formers of the points analysis, one capped scope per configuration (16 cores, 12 GB):
#   cpu_jobs.sh <config> [<config> ...]
set -uo pipefail
D=$DATA
R=$STUDY/results/trs_analyses/points
H=$(cd "$(dirname "$0")" && pwd)
for c in "$@"; do
  echo "== $c $(date -u +%FT%TZ)"
  env NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 JAX_PLATFORMS=cpu FASTSAR_JAX_CACHE=off \
    systemd-run --user --scope -q -p MemoryMax=${MEMMAX:-12G} -p MemorySwapMax=0 \
    taskset -c 0-15 ${PY:-python3} -I "$H/form_chips.py" "$D/panama.npz" \
      "$D/trs_analyses/points/sim_S.npy" "$R/points_sim.json" "$D/trs_analyses/points/chips" "$c"
  echo "== $c exit $? $(date -u +%FT%TZ)"
done
