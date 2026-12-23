#!/usr/bin/env bash
# MatX sar_bp (NVIDIA/MatX examples/sarbp, commit $MATX) on the Panama collection: the example built for this GPU, the
# input written by oss/matx_prep.py from the study's arrays, each configuration run twice (the shorter time kept, as
# the protocol's two warm calls; the example warms its kernels and FFT plans with --warmup) and its first image
# scored by oss/matx_score.py against the float64 reference; DCONFIGS the same with the example's pixel coordinates
# built in float64 (dvox.patch).
set -u
MATX=3f3cc13326eced681f530cfa0de9335f5cfb6088
B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; O=$B/oss/matx/$GPU; W=/data/w; E=/opt/fastsar/env/bin/python
sudo mkdir -p /data && sudo chown $USER /data; mkdir -p $W && cd $W
LOG=matx.log; { lscpu | grep "Model name"; nproc; free -g | head -2; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; /usr/local/cuda/bin/nvcc --version | tail -2; gcc --version | head -1; } > $LOG
up() { gcloud storage cp $LOG "$@" $O/ >/dev/null 2>&1; }
gcloud storage cp $B/oss/matx/matx_prep.py $B/oss/matx/matx_score.py $B/oss/matx/dvox.patch . >/dev/null 2>&1
( gcloud storage cp $B/v2/data/panama.npz . && gcloud storage cp $B/v2/out/panama/ref/bp_numba_fp64.npy ref.npy ) >/dev/null 2>&1 &
$E -m pip install -q cmake ninja >> pip.log 2>&1; export PATH=$(dirname $E):/usr/local/cuda/bin:$PATH CUDA_PATH=/usr/local/cuda
git clone -q https://github.com/NVIDIA/MatX.git && (cd MatX && git checkout -q $MATX && echo "MatX $(git log -1 --format='%h %cd')" >> ../$LOG)
t=$(date +%s); (cd MatX && mkdir -p build && cd build && cmake .. -G Ninja -DMATX_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CXX_COMPILER=$(command -v g++) > ../../cmake.log 2>&1 && ninja -j$(nproc) sarbp > ../../make.log 2>&1); echo "build exit $? in $(( $(date +%s) - t )) s" >> $LOG
X=$(find MatX/build -type f -name sarbp -perm -u+x | head -1); echo "binary $X" >> $LOG
if [ -n "${DCONFIGS:-}" ]; then (cd MatX && git worktree add -q ../MatX_dvox HEAD && cd ../MatX_dvox && git apply ../dvox.patch && mkdir -p build && cd build && cmake .. -G Ninja -DMATX_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CXX_COMPILER=$(command -v g++) > ../../cmake_dvox.log 2>&1 && ninja -j$(nproc) sarbp > ../../make_dvox.log 2>&1); echo "dvox build exit $?" >> $LOG; fi
XD=MatX_dvox/build/examples/sarbp
[ -x "$X" ] || { tail -30 cmake.log >> $LOG; tail -30 make.log >> $LOG 2>/dev/null; up make.log cmake.log; echo DONE > done; up done; exit 1; }
wait
$E -I matx_prep.py panama.npz panama.sarbp >> $LOG 2>&1
NX=$($E -c "import numpy as np;d=np.load('panama.npz');print(int(d['nx']), int(d['ny']))")
for cfg in $CONFIGS; do p=${cfg%:*}; u=${cfg#*:}
  for r in 1 2; do $X panama.sarbp -o img.raw -u $u -w none --precision $p --pixel-z zero --warmup > run_${p}_u${u}_$r.log 2>&1
    echo "-- $p u$u run $r exit $? | $(grep -E 'Full reconstruction|BP kernels only|Rate|image tiles|block' run_${p}_u${u}_$r.log | tr '\n' ' ' | cut -c1-400)" >> $LOG
    [ $r = 1 ] && $E -I matx_score.py ref.npy img.raw $NX "${p} u$u" scores.json >> $LOG 2>&1; rm -f img.raw; done
  up run_${p}_u${u}_*.log scores.json
done
for cfg in ${DCONFIGS:-}; do p=${cfg%:*}; u=${cfg#*:}
  for r in 1 2; do $XD panama.sarbp -o img.raw -u $u -w none --precision $p --pixel-z zero --warmup > dvox_${p}_u${u}_$r.log 2>&1
    echo "-- dvox $p u$u run $r exit $? | $(grep -E 'Full reconstruction|BP kernels only|Rate' dvox_${p}_u${u}_$r.log | tr '\n' ' ' | cut -c1-300)" >> $LOG
    [ $r = 1 ] && $E -I matx_score.py ref.npy img.raw $NX "dvox ${p} u$u" scores_dvox.json >> $LOG 2>&1; rm -f img.raw; done
  up dvox_${p}_u${u}_*.log scores_dvox.json
done
up cmake.log make.log; echo DONE > done; up done
