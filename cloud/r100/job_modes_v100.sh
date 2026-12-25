#!/usr/bin/env bash
# On a CPU or GPU instance (launch_modes_v100.sh): FastSAR's mosaic or whole image of one Capella collection
# (oss/modes_strip.py and oss/modes_common.py from the bucket, data from the bucket's mirror, float64 references from
# the bucket's cache, MOSAIC_PATCH 1024, no full image saved): FastSAR installed with --no-deps -e so that the image's
# CuPy stays, FASTSAR_KERNELS=native and the doctor's check that every CPU kernel is a native build, the clone at HASH
# and VER or nothing is timed.
# The harness itself (modes_common.py) reads the vendor's SICD with sarpy, which the image holds; FastSAR does not
# import it. The reference cache is keyed by a fingerprint of the samples, positions and reference ranges that
# read_cphd returns: the log line "reference cache: N files" shows the same count before and after the run when the
# references were found, and a count that grows means they were computed again (13 to 30 minutes per collection on a
# c4d-highmem-16).
# Five minutes after its done marker the job deletes its own instance if the launcher has not.
# env: GCS_BUCKET, DATA (mirror name), TAG, MODE (strip | spot), BACKEND (cpu | cuda), DEV_LOG (cpu | gpu), KIND, REF, HASH, VER
set -u
B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; W=/data/w; E=/opt/fastsar/env/bin/python; sudo mkdir -p /data && sudo chown $USER /data; mkdir -p $W && cd $W
export FASTSAR_KERNELS=native
LOG=strip_${DEV_LOG:-cpu}.log; t0=$(date +%s); ts() { echo "[$(( $(date +%s) - t0 )) s] $*" >> $LOG; }
selfdel() { local z; z=$(curl -s -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
  gcloud compute instances delete "$(hostname)" --zone "$z" --quiet > /dev/null 2>&1; }
up() { gcloud storage cp $LOG $B/oss/modes/$TAG/$LOG >/dev/null 2>&1; }
finish() { ts "end"; up; echo "$1 $(date -u +%FT%TZ)" > done; gcloud storage cp done $B/oss/done_fast_$TAG >/dev/null 2>&1
  ( sleep 300; selfdel ) > /dev/null 2>&1 < /dev/null & }
{ lscpu | grep "Model name"; nproc; command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > $LOG
cp ~/preflight_v100.py .
SNAP0=$($E preflight_v100.py snapshot 2>&1)
git clone -q --depth 1 -b $REF https://github.com/saulpingerman/FastSAR.git && (cd FastSAR && git log -1 --format="FastSAR %H %ci") >> $LOG
$E -m pip install -q --no-deps -e FastSAR >> install.log 2>&1
SNAP1=$($E preflight_v100.py snapshot 2>&1)
[ -d /usr/local/cuda ] && export CUDA_PATH=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
echo "before pip: $SNAP0" >> $LOG; echo "after pip:  $SNAP1" >> $LOG
[ "$SNAP0" = "$SNAP1" ] || echo "PREFLIGHT FAILED: the environment's CuPy changed during the installation" >> $LOG
if [ "$SNAP0" != "$SNAP1" ] || ! $E preflight_v100.py check $HASH $VER $KIND $W/FastSAR >> $LOG 2>&1 || ! $E -c "import sarpy, numba" >> $LOG 2>&1; then
  finish "PREFLIGHT FAILED"; exit 1; fi
ts "setup done"
SX=ntf; gcloud storage ls $B/data/$DATA/c.xml >/dev/null 2>&1 && SX=xml
gcloud storage cp $B/data/$DATA/c.cphd $B/data/$DATA/c.$SX . >/dev/null 2>&1
ls -la c.cphd c.$SX >> $LOG; ts "data in"
gcloud storage cp $B/oss/modes_common.py $B/oss/modes_strip.py . >/dev/null 2>&1
mkdir -p refcache; gcloud storage rsync $B/oss/refcache/$DATA refcache >/dev/null 2>&1; ts "reference cache: $(ls refcache | wc -l) files"
export FASTSAR=$W/FastSAR REF_CACHE=$W/refcache MODES_SAVE_IMAGE=0
echo "== fastsar $BACKEND" >> $LOG
command -v nvidia-smi >/dev/null && { nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits -l 1 > gpu_util.csv 2>/dev/null & UTILPID=$!; }
MODE=${MODE:-strip} ISCE_OS=2 MODES_PROFILE= MOSAIC_PATCH=1024 OMP_NUM_THREADS=$(nproc) NUMBA_NUM_THREADS=$(nproc) \
  /usr/bin/time -v $E -I modes_strip.py c.cphd c.$SX out fastsar $BACKEND >> $LOG 2>&1
echo "exit $?" >> $LOG; ts "stage fastsar $BACKEND done"
if [ -n "${UTILPID:-}" ]; then kill $UTILPID 2>/dev/null; awk -F', ' '{u+=$1; p+=$2; n++; if($1>=90) h++} END {if(n) printf "GPU utilization over the stage: mean %.0f%%, %.0f%% of samples at 90%% or more, mean power %.0f W (%d s)\n", u/n, 100*h/n, p/n, n}' gpu_util.csv >> $LOG; fi
gcloud storage cp out/*.json out/*.npz $B/oss/modes/$TAG/ >/dev/null 2>&1
ts "reference cache after the run: $(ls refcache | wc -l) files"
gcloud storage rsync refcache $B/oss/refcache/$DATA >/dev/null 2>&1
finish DONE
