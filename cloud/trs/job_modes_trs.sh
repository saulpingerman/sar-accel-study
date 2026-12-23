#!/usr/bin/env bash
# On a fresh fastsar-gpu instance with a smaller host (launch_vm_trs.sh, MT=g2-standard-16): FastSAR's whole image
# (spotlights) or mosaic (the others) of one Capella collection on the L4, as cloud/r041/job_modes_v041.sh ran it for
# the 0.4.1 records on g2-standard-32 hosts: the same install and preflight, the same data from the bucket's mirror,
# the same float64 references from the bucket's cache (read only here; nothing is written back), MOSAIC_PATCH 1024,
# no full image saved, OMP_NUM_THREADS and NUMBA_NUM_THREADS = nproc, /usr/bin/time -v. The harness is
# modes_strip_trs.py (the records' oss/modes_strip.py with the spotlight setup timed apart and the peak RSS stored)
# beside the bucket's modes_common.py. Beside the records' log: the host's MemAvailable every second (its minimum
# over the stage is the headroom the host had left).
# Outputs: gs://BUCKET/trs/modes/$TAG/{fastsar_cuda.json, region npz, strip_gpu.log, meminfo.csv}; done marker
# gs://BUCKET/trs/logs/done_$TAG. Deletes its own instance five minutes after the done marker.
# env: DATA (mirror name), TAG, MODE (strip | spot), REF, HASH, VER
set -u
B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; O=$B/trs/modes/$TAG; W=/data/w; E=/opt/fastsar/env/bin/python
sudo mkdir -p /data && sudo chown $USER /data; mkdir -p $W && cd $W
export FASTSAR_KERNELS=native
LOG=strip_gpu.log; t0=$(date +%s); ts() { echo "[$(( $(date +%s) - t0 )) s] $*" >> $LOG; }
selfdel() { local z; z=$(curl -s -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
  gcloud compute instances delete "$(hostname)" --zone "$z" --quiet > /dev/null 2>&1; }
up() { gcloud storage cp $LOG $O/$LOG >/dev/null 2>&1; }
finish() { ts "end"; up; echo "$1 $(date -u +%FT%TZ)" > done; gcloud storage cp done $B/trs/logs/done_$TAG >/dev/null 2>&1
  ( sleep 300; selfdel ) > /dev/null 2>&1 < /dev/null & }
{ lscpu | grep "Model name"; nproc; grep MemTotal /proc/meminfo; command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > $LOG
cp ~/preflight_v041.py ~/modes_strip_trs.py .
SNAP0=$($E preflight_v041.py snapshot 2>&1)
git clone -q --depth 1 -b $REF https://github.com/saulpingerman/FastSAR.git && (cd FastSAR && git log -1 --format="FastSAR %H %ci") >> $LOG
$E -m pip install -q --no-deps -e FastSAR >> install.log 2>&1
SNAP1=$($E preflight_v041.py snapshot 2>&1)
[ -d /usr/local/cuda ] && export CUDA_PATH=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
echo "before pip: $SNAP0" >> $LOG; echo "after pip:  $SNAP1" >> $LOG
echo "harness modes_strip_trs.py sha256 $(sha256sum modes_strip_trs.py | cut -c1-16)" >> $LOG
[ "$SNAP0" = "$SNAP1" ] || echo "PREFLIGHT FAILED: the environment's CuPy changed during the installation" >> $LOG
if [ "$SNAP0" != "$SNAP1" ] || ! $E preflight_v041.py check $HASH $VER gpu $W/FastSAR >> $LOG 2>&1 || ! $E -c "import sarpy, numba" >> $LOG 2>&1; then
  finish "PREFLIGHT FAILED"; exit 1; fi
ts "setup done"
SX=ntf; gcloud storage ls $B/data/$DATA/c.xml >/dev/null 2>&1 && SX=xml
gcloud storage cp $B/data/$DATA/c.cphd $B/data/$DATA/c.$SX . >/dev/null 2>&1
ls -la c.cphd c.$SX >> $LOG; ts "data in"
gcloud storage cp $B/oss/modes_common.py . >/dev/null 2>&1
mkdir -p refcache; gcloud storage rsync $B/oss/refcache/$DATA refcache >/dev/null 2>&1; ts "reference cache: $(ls refcache | wc -l) files"
export FASTSAR=$W/FastSAR REF_CACHE=$W/refcache MODES_SAVE_IMAGE=0
echo "== fastsar cuda" >> $LOG
( while :; do echo "$(date +%s) $(awk '/MemAvailable/ {print $2}' /proc/meminfo)"; sleep 1; done ) > meminfo.csv 2>/dev/null & MEMPID=$!
nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits -l 1 > gpu_util.csv 2>/dev/null & UTILPID=$!
MODE=${MODE:-strip} ISCE_OS=2 MODES_PROFILE= MOSAIC_PATCH=1024 OMP_NUM_THREADS=$(nproc) NUMBA_NUM_THREADS=$(nproc) \
  /usr/bin/time -v $E -I modes_strip_trs.py c.cphd c.$SX out fastsar cuda >> $LOG 2>&1
echo "exit $?" >> $LOG; ts "stage fastsar cuda done"
kill $MEMPID $UTILPID 2>/dev/null
awk -F', ' '{u+=$1; p+=$2; n++; if($1>=90) h++} END {if(n) printf "GPU utilization over the stage: mean %.0f%%, %.0f%% of samples at 90%% or more, mean power %.0f W (%d s)\n", u/n, 100*h/n, p/n, n}' gpu_util.csv >> $LOG
awk 'NR==1 || $2<m {m=$2} END {printf "host MemAvailable over the stage: minimum %.1f GiB\n", m/1048576}' meminfo.csv >> $LOG
gcloud storage cp out/*.json out/*.npz meminfo.csv $O/ >/dev/null 2>&1
finish DONE
