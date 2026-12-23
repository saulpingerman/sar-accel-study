#!/usr/bin/env bash
# Diagnostic: MatX's sarbp example with its pixel coordinates built in float64 (linspace<double>, worktree MatX_dvox;
# the operator accepts double3 voxels) instead of float32, on the same input, after run_local.sh has finished.
set -u
cd "$(dirname "$0")/local"
S=../../../oss; X=$S/matx_src/MatX_dvox/build/examples/sarbp; PY=${PY:-python3}
LOG=matx_dvox.log; echo "dvox start $(date -u +%T)" > $LOG
NX=$($PY -c "import numpy as np;d=np.load('panama.npz');print(int(d['nx']), int(d['ny']))")
for cfg in ${CONFIGS:-taylor_fast:8 double:8 fltflt:8 mixed:8}; do p=${cfg%:*}; u=${cfg#*:}
  for r in 1 2; do $X panama.sarbp -o img.raw -u $u -w none --precision $p --pixel-z zero --warmup > dvox_${p}_u${u}_$r.log 2>&1
    echo "-- dvox $p u$u run $r exit $? | $(grep -E 'Full reconstruction|Rate' dvox_${p}_u${u}_$r.log | tr '\n' ' ' | cut -c1-200)" >> $LOG
    [ $r = 1 ] && $PY -I $S/matx_score.py ref.npy img.raw $NX "dvox ${p} u$u" scores_dvox.json >> $LOG 2>&1; rm -f img.raw; done
done
echo "DONE $(date -u +%T)" >> $LOG
