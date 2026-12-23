#!/usr/bin/env bash
# MatX sar_bp on the Panama collection on the local RTX PRO 6000 Blackwell Max-Q (job.sh's protocol): waits until
# no other process uses the GPU, then the .sarbp input (oss/matx_prep.py), each configuration twice (the shorter time
# kept) and the first image scored against the float64 reference (oss/matx_score.py).
set -u
cd "$(dirname "$0")/local"
S=../../../oss; X=$S/matx_src/MatX/build/examples/sarbp; PY=${PY:-python3}
LOG=matx.log; { nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader; /usr/local/cuda-12.9/bin/nvcc --version | tail -1; echo "MatX $(cd $S/matx_src/MatX && git log -1 --format='%h %cd')"; } > $LOG
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 20; done; echo "GPU idle $(date -u +%T)" >> $LOG
[ -f panama.sarbp ] || $PY -I $S/matx_prep.py panama.npz panama.sarbp >> $LOG 2>&1
NX=$($PY -c "import numpy as np;d=np.load('panama.npz');print(int(d['nx']), int(d['ny']))")
for cfg in ${CONFIGS:-taylor_fast:1 taylor_fast:2 taylor_fast:4 taylor_fast:8 fltflt:8 mixed:8 double:8}; do p=${cfg%:*}; u=${cfg#*:}
  for r in 1 2; do $X panama.sarbp -o img.raw -u $u -w none --precision $p --pixel-z zero --warmup > run_${p}_u${u}_$r.log 2>&1
    echo "-- $p u$u run $r exit $? | $(grep -E 'Full reconstruction|BP kernels only|Rate' run_${p}_u${u}_$r.log | tr '\n' ' ' | cut -c1-300)" >> $LOG
    [ $r = 1 ] && $PY -I $S/matx_score.py ref.npy img.raw $NX "${p} u$u" scores.json >> $LOG 2>&1; rm -f img.raw; done
done
echo "DONE $(date -u +%T)" >> $LOG
