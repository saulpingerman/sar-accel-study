#!/usr/bin/env bash
# On a fresh TPU VM (launch_tpu_trs.sh): preparation, first-call and warm times of FastSAR 0.4.1 on the three Umbra
# scenes (prep_record_trs.py), installed exactly as cloud/r041/job_tpu_v041.sh installed it for the release records:
# a uv venv with jax[tpu]==0.11.2, numpy and scipy (libtpu from the jax-releases index), a depth-1 clone of the tag
# with --no-deps -e, the suite's packages by name, FASTSAR_KERNELS=native and preflight_v041.py's check (no CuPy,
# a TPU as JAX's first device, the commit, the version, native kernels). pass1 and pass2 as in job_prep_trs.sh.
# The VM deletes itself MAXMIN minutes after the job's start (cloud/r041/tpu_guard_v041.sh, sourced unchanged: a
# timer that survives a reboot, and a restart of the job once after a reboot) and 20 s after the done marker.
# Outputs: gs://BUCKET/trs/prep/$LABEL/; done marker gs://BUCKET/trs/logs/done_$LABEL.
# env: LABEL, CONFIGS, REF, HASH, VER, NAME, ZONE, MAXMIN
set -u
GUARD_JOB=$HOME/job_prep_tpu_trs.sh GUARD_VARS="GCS_BUCKET REF HASH VER LABEL CONFIGS NAME ZONE MAXMIN"; . ~/tpu_guard_v041.sh
B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; O=$B/trs/prep/$LABEL; W=~/w; [ "$ATTEMPT" = 1 ] || W=~/w$ATTEMPT; mkdir -p $W && cd $W
export FASTSAR_KERNELS=native
LOG=job.log
up() { gcloud storage cp $LOG $O/job.log >/dev/null 2>&1; gcloud storage cp install.log $O/install.log >/dev/null 2>&1; }
finish() { up; echo "$1 $(date -u +%FT%TZ)" > done; gcloud storage cp done $B/trs/logs/done_$LABEL >/dev/null 2>&1; guard_done; sleep 20; selfdel; }
ts() { echo "[$(date -u +%T)] $*" >> $LOG; }
el() { awk -v a=$1 -v b=$(date +%s.%N) 'BEGIN {printf "%.1f", b - a}'; }
ts "start on $(hostname), $(nproc) vCPUs, $(free -g | awk '/Mem/ {print $2}') GiB"; echo "$GUARD_NOTE" >> $LOG
for d in ~/.cache/fastsar ~/.cache/jax; do echo "cache at start: $d $(find $d -type f 2>/dev/null | wc -l) files" >> $LOG; done
t0=$(date +%s.%N)
curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1; export PATH=$HOME/.local/bin:$PATH
uv venv -q -p 3.12 env && uv pip install -q --python env/bin/python "jax[tpu]==0.11.2" numpy scipy \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html > install.log 2>&1
git clone -q --depth 1 -b $REF https://github.com/saulpingerman/FastSAR && uv pip install -q --python env/bin/python --no-deps -e FastSAR >> install.log 2>&1
(cd FastSAR && git log -1 --format='FastSAR %H %ci') >> $LOG
cp ~/prep_record_trs.py .
echo "harness prep_record_trs.py sha256 $(sha256sum prep_record_trs.py | cut -c1-16)" >> $LOG
env/bin/python -c "import jax, fastsar; print('jax', jax.__version__, jax.devices(), fastsar.__file__, fastsar.__version__)" >> $LOG 2>&1
{ lscpu | grep 'Model name'; nproc; g++ --version | head -1; } >> $LOG 2>&1
uv pip install -q --python env/bin/python sarpy sarkit rasterio finufft h5py numba pytest pytest-timeout pytest-xdist >> install.log 2>&1
ts "install $(el $t0) s"
if ! env/bin/python ~/preflight_v041.py check $HASH $VER tpu $W/FastSAR >> $LOG 2>&1; then finish "PREFLIGHT FAILED"; exit 1; fi
up
for sc in panama melbourne iowa; do
  t0=$(date +%s.%N); gcloud storage cp $B/v2/data/$sc.npz . >/dev/null 2>&1; ts "$sc.npz in $(el $t0) s"
  for c in ${CONFIGS//,/ }; do env/bin/python -I prep_record_trs.py $sc.npz $sc.json $LABEL $c pass1 >> $LOG 2>&1 || ts "FAILED $sc $c pass1"; done
  if [ $sc = panama ]; then
    for c in ${CONFIGS//,/ }; do env/bin/python -I prep_record_trs.py $sc.npz $sc.json $LABEL $c pass2 >> $LOG 2>&1 || ts "FAILED $sc $c pass2"; done
  fi
  gcloud storage cp $sc.json $O/$sc.json >/dev/null 2>&1; rm -f $sc.npz; up
done
for d in ~/.cache/fastsar ~/.cache/fastsar/jax ~/.cache/jax; do echo "cache at end: $d $(find $d -type f 2>/dev/null | wc -l) files, $(du -sb $d 2>/dev/null | cut -f1) bytes" >> $LOG; done
finish DONE
