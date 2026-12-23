#!/usr/bin/env bash
# On a fresh TPU VM (launch_tpu_job_trs.sh): trs_analyses/points/tpu_points.sh, the simulated
# point-target collection in the Panama geometry formed by FastSAR 0.4.1's TPU kernels natively (ffbp_tpu3 three-pass,
# ffbp_tpu1 single-pass), chips around the 13 points. FastSAR is installed as job_prep_tpu_trs.sh installed
# it: a uv venv with jax[tpu]==0.11.2, numpy and scipy, a depth-1 clone of the tag with --no-deps -e, the suite's
# packages by name (finufft among them, which fastsar.sim needs), FASTSAR_KERNELS=native and preflight_v041.py's
# check. panama.npz from the bucket (only its geometry and the shape of S are read). The points must equal the local
# run's (results/trs_analyses/points/points_sim.json; tpu_points.sh checks it).
# Outputs: gs://BUCKET/trs/tpu_points/{points.json, chips/*.npz, points.log, job.log}; done marker
# gs://BUCKET/trs/logs/done_tpu-points. The VM deletes itself MAXMIN minutes after the job's start (tpu_guard_v041.sh,
# unchanged) and 20 s after the done marker.
# env: REF, HASH, VER, NAME, ZONE, MAXMIN
set -u
GUARD_JOB=$HOME/job_points_tpu_trs.sh GUARD_VARS="GCS_BUCKET REF HASH VER NAME ZONE MAXMIN"; . ~/tpu_guard_v041.sh
B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; O=$B/trs/tpu_points; LABEL=tpu-points; W=~/w; [ "$ATTEMPT" = 1 ] || W=~/w$ATTEMPT; mkdir -p $W && cd $W
export FASTSAR_KERNELS=native
LOG=job.log
up() { gcloud storage cp $LOG $O/job.log >/dev/null 2>&1; gcloud storage cp install.log $O/install.log >/dev/null 2>&1; }
finish() { up; echo "$1 $(date -u +%FT%TZ)" > done; gcloud storage cp done $B/trs/logs/done_$LABEL >/dev/null 2>&1; guard_done; sleep 20; selfdel; }
ts() { echo "[$(date -u +%T)] $*" >> $LOG; }
el() { awk -v a=$1 -v b=$(date +%s.%N) 'BEGIN {printf "%.1f", b - a}'; }
ts "start on $(hostname), $(nproc) vCPUs, $(free -g | awk '/Mem/ {print $2}') GiB"; echo "$GUARD_NOTE" >> $LOG
t0=$(date +%s.%N)
curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1; export PATH=$HOME/.local/bin:$PATH
uv venv -q -p 3.12 env && uv pip install -q --python env/bin/python "jax[tpu]==0.11.2" numpy scipy \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html > install.log 2>&1
git clone -q --depth 1 -b $REF https://github.com/saulpingerman/FastSAR && uv pip install -q --python env/bin/python --no-deps -e FastSAR >> install.log 2>&1
(cd FastSAR && git log -1 --format='FastSAR %H %ci') >> $LOG
uv pip install -q --python env/bin/python sarpy sarkit rasterio finufft h5py numba pytest pytest-timeout pytest-xdist >> install.log 2>&1
env/bin/python -c "import jax, fastsar, finufft; print('jax', jax.__version__, jax.devices(), fastsar.__file__, fastsar.__version__, 'finufft', finufft.__version__)" >> $LOG 2>&1
{ lscpu | grep 'Model name'; nproc; } >> $LOG 2>&1
for f in tpu_points.sh sim_points.py form_chips.py; do echo "script $f sha256 $(sha256sum ~/$f | cut -c1-16)" >> $LOG; done
ts "install $(el $t0) s"
if ! env/bin/python ~/preflight_v041.py check $HASH $VER tpu $W/FastSAR >> $LOG 2>&1; then finish "PREFLIGHT FAILED"; exit 1; fi
up
t0=$(date +%s.%N); gcloud storage cp $B/v2/data/panama.npz . >/dev/null 2>&1; ts "panama.npz in $(el $t0) s"
export FASTSAR_SRC=$W/FastSAR PATH=$W/env/bin:$PATH NUMPY_MADVISE_HUGEPAGE=0
t0=$(date +%s.%N)
bash ~/tpu_points.sh panama.npz out ~/points_sim.json > points.log 2>&1; rc=$?
ts "tpu_points.sh exit $rc, $(el $t0) s"
gcloud storage cp points.log out/points.json $O/ >/dev/null 2>&1
gcloud storage cp out/chips/*.npz $O/chips/ >/dev/null 2>&1
rm -f out/sim_S.npy panama.npz
[ $rc = 0 ] && finish DONE || finish "DONE with tpu_points.sh exit $rc"
