#!/usr/bin/env bash
# On a TPU VM (launch_tpu_v100.sh): the Umbra release records at FastSAR REF (a fresh venv with jax[tpu] 0.11.2, an
# editable clone), with the harness the launcher copied (release_record_v100.py: polar format on the device, pfa_tpu,
# and with backend='auto', pfa_auto, under a tag of its own):
# - FastSAR with --no-deps and its dependencies by name. No CuPy on a TPU VM: preflight_v100.py fails the job if CuPy or
#   any cupy distribution is present after the last pip command;
# - FASTSAR_KERNELS=native and the doctor's check that every CPU kernel (the reader's among them) is a native build;
# - the clone at HASH and VER, and a TPU as JAX's device, or nothing is timed;
# - the suite (TESTS=1) runs with a 24 GB per-test guard.
# Deletes its VM MAXMIN minutes after its first start whatever happens, and starts again once after a reboot
# (tpu_guard_v100.sh; attempt 2 works in ~/w2 and its record log says RESTARTED).
# env: GCS_BUCKET, V, REF, HASH, VER, LABEL, CONFIGS, TESTS, NAME, ZONE, MAXMIN
set -u
GUARD_JOB=$HOME/job_tpu_v100.sh GUARD_VARS="GCS_BUCKET V REF HASH VER LABEL CONFIGS TESTS NAME ZONE MAXMIN"; . ~/tpu_guard_v100.sh
B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; W=~/w; [ "$ATTEMPT" = 1 ] || W=~/w$ATTEMPT; mkdir -p $W && cd $W
export FASTSAR_KERNELS=native
up() { gcloud storage cp rec.log $B/$V/logs/rec_$LABEL.log >/dev/null 2>&1; gcloud storage cp install.log $B/$V/logs/install_$LABEL.log >/dev/null 2>&1; }
finish() { up; echo "$1 $(date -u +%FT%TZ)" > done; gcloud storage cp done $B/$V/logs/done_$LABEL >/dev/null 2>&1; guard_done; sleep 20; selfdel; }
curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1; export PATH=$HOME/.local/bin:$PATH
uv venv -q -p 3.12 env && uv pip install -q --python env/bin/python "jax[tpu]==0.11.2" numpy scipy \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html > install.log 2>&1
git clone -q --depth 1 -b $REF https://github.com/saulpingerman/FastSAR && uv pip install -q --python env/bin/python --no-deps -e FastSAR >> install.log 2>&1
(cd FastSAR && git log -1 --format='FastSAR %H %ci') > rec.log
echo "$GUARD_NOTE" >> rec.log
cp ~/release_record_v100.py release_record.py
echo "harness release_record_v100.py sha256 $(sha256sum release_record.py | cut -c1-16)" >> rec.log
env/bin/python -c "import jax, fastsar; print('jax', jax.__version__, jax.devices(), fastsar.__file__, fastsar.__version__)" >> rec.log 2>&1
{ lscpu | grep 'Model name'; nproc; g++ --version | head -1; } >> rec.log 2>&1
# the suite's packages by name; none depends on CuPy
uv pip install -q --python env/bin/python sarpy sarkit rasterio finufft h5py numba pytest pytest-timeout pytest-xdist >> install.log 2>&1
if ! env/bin/python ~/preflight_v100.py check $HASH $VER tpu $W/FastSAR >> rec.log 2>&1 || [ ! -s release_record.py ]; then
  finish "PREFLIGHT FAILED"; exit 1; fi
up
if [ "${TESTS:-0}" = 1 ]; then
  (cd FastSAR && FASTSAR_TEST_MAX_GB=${TESTMAXGB:-24} ../env/bin/python tests/run_all.py --require tpu -t 1200 > ../tests.log 2>&1; echo "tests exit $?" >> ../tests.log)
  tail -4 tests.log >> rec.log; gcloud storage cp tests.log $B/$V/logs/tests_$LABEL.log >/dev/null 2>&1; up; fi
for sc in panama melbourne iowa; do
  gcloud storage cp $B/v2/data/$sc.npz . >/dev/null 2>&1
  env/bin/python release_record.py $sc.npz out_$sc $LABEL $CONFIGS >> rec.log 2>&1
  gcloud storage cp -r out_$sc/* $B/$V/out/$sc/$LABEL/ >/dev/null 2>&1; rm -rf out_$sc $sc.npz
  up
done
finish DONE
