#!/usr/bin/env bash
# On a fresh fastsar-cpu or fastsar-gpu instance (launch_vm_trs.sh): preparation, first-call and warm times of FastSAR
# 0.4.1 on the three Umbra scenes (prep_record_trs.py), installed exactly as cloud/r041/job_rec_v041.sh installed it
# for the release records: a depth-1 clone of the tag, pip install --no-deps -e (the image's CuPy compared before and
# after), jax[cuda12]==0.11.2 on a GPU host, FASTSAR_KERNELS=native, OMP_NUM_THREADS=nproc, and preflight_v041.py's
# check of the commit, the version, the native kernels and the device; nothing is timed if it fails.
#   pass1  panama, melbourne, iowa; one process per configuration, in the records' order (on a fresh instance: the
#          first process of each configuration meets empty compilation caches, unless the image carries some;
#          the job lists them before anything runs)
#   pass2  panama again, one process per configuration: a second process on the same instance, to show which
#          compilation caches persist across processes
# Outputs: gs://BUCKET/trs/prep/$LABEL/{<scene>.json, job.log, install.log}; done marker gs://BUCKET/trs/logs/done_$LABEL.
# Five minutes after the done marker the job deletes its own instance (the launcher normally does it at once;
# --max-run-duration with termination action DELETE stays the limit).
# env: LABEL, KIND (cpu | gpu), CONFIGS, REF, HASH, VER
set -u
B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; O=$B/trs/prep/$LABEL; PY=/opt/fastsar/env/bin/python
sudo mkdir -p /data && sudo chown $USER /data; cd /data
export FASTSAR_KERNELS=native
LOG=job.log
selfdel() { local z; z=$(curl -s -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
  gcloud compute instances delete "$(hostname)" --zone "$z" --quiet > /dev/null 2>&1; }
up() { gcloud storage cp $LOG $O/job.log >/dev/null 2>&1; gcloud storage cp install.log $O/install.log >/dev/null 2>&1; }
finish() { up; echo "$1 $(date -u +%FT%TZ)" > done; gcloud storage cp done $B/trs/logs/done_$LABEL >/dev/null 2>&1
  ( sleep 300; selfdel ) > /dev/null 2>&1 < /dev/null & }
ts() { echo "[$(date -u +%T)] $*" >> $LOG; }
el() { awk -v a=$1 -v b=$(date +%s.%N) 'BEGIN {printf "%.1f", b - a}'; }
ts "start on $(hostname), $(nproc) vCPUs, $(free -g | awk '/Mem/ {print $2}') GiB"
{ command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; } >> $LOG 2>&1
for d in ~/.cache/fastsar ~/.cupy/kernel_cache ~/.nv/ComputeCache; do echo "cache at start: $d $(find $d -type f 2>/dev/null | wc -l) files, $(du -sb $d 2>/dev/null | cut -f1) bytes" >> $LOG; done
cp ~/preflight_v041.py .; cp ~/prep_record_trs.py .
SNAP0=$($PY preflight_v041.py snapshot 2>&1)
t0=$(date +%s.%N)
git clone -q --depth 1 -b $REF https://github.com/saulpingerman/FastSAR.git && $PY -m pip install -q --no-deps -e FastSAR > install.log 2>&1
[ $KIND = gpu ] && $PY -m pip install -q 'jax[cuda12]==0.11.2' >> install.log 2>&1
SNAP1=$($PY preflight_v041.py snapshot 2>&1)
ts "install $(el $t0) s"
(cd FastSAR && git log -1 --format='FastSAR %H %ci') >> $LOG
export CUDA_PATH=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH OMP_NUM_THREADS=$(nproc)
lscpu | grep 'Model name' >> $LOG
echo "harness prep_record_trs.py sha256 $(sha256sum prep_record_trs.py | cut -c1-16)" >> $LOG
echo "before pip: $SNAP0" >> $LOG; echo "after pip:  $SNAP1" >> $LOG
[ "$SNAP0" = "$SNAP1" ] || echo "PREFLIGHT FAILED: the environment's CuPy changed during the installation" >> $LOG
if [ "$SNAP0" != "$SNAP1" ] || ! $PY preflight_v041.py check $HASH $VER $KIND /data/FastSAR >> $LOG 2>&1; then
  finish "PREFLIGHT FAILED"; exit 1; fi
up
for sc in panama melbourne iowa; do
  t0=$(date +%s.%N); gcloud storage cp $B/v2/data/$sc.npz . >/dev/null 2>&1; ts "$sc.npz in $(el $t0) s"
  for c in ${CONFIGS//,/ }; do $PY -I prep_record_trs.py $sc.npz $sc.json $LABEL $c pass1 >> $LOG 2>&1 || ts "FAILED $sc $c pass1"; done
  if [ $sc = panama ]; then
    for c in ${CONFIGS//,/ }; do $PY -I prep_record_trs.py $sc.npz $sc.json $LABEL $c pass2 >> $LOG 2>&1 || ts "FAILED $sc $c pass2"; done
  fi
  gcloud storage cp $sc.json $O/$sc.json >/dev/null 2>&1; rm -f $sc.npz; up
done
for d in ~/.cache/fastsar ~/.cache/fastsar/jax ~/.cupy/kernel_cache ~/.nv/ComputeCache; do echo "cache at end: $d $(find $d -type f 2>/dev/null | wc -l) files, $(du -sb $d 2>/dev/null | cut -f1) bytes" >> $LOG; done
finish DONE
