#!/usr/bin/env bash
# On a CPU or GPU instance (launch_rec_v050.sh): the Umbra release records at FastSAR REF, one process per
# configuration, the three scenes, with the harness the launcher copied (release_record_v050.py):
# - FastSAR is installed with --no-deps -e; the image's CuPy must stay, and its version, file and distributions are
#   compared before the first and after the last pip command;
# - FASTSAR_KERNELS=native: the CPU kernels are compiled on this machine or the first use raises; preflight_v050.py
#   asks fastsar.doctor that every kernel family is a native build;
# - the clone must be at HASH and at version VER, else nothing is timed.
# Five minutes after its done marker the job deletes its own instance if the launcher has not (--max-run-duration
# stays the limit).
# env: GCS_BUCKET, V, REF, HASH, VER, LABEL, KIND (cpu | gpu), CONFIGS, NOLOOP, PANAMA_EXTRA, TESTS
set -u
B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; PY=/opt/fastsar/env/bin/python; sudo mkdir -p /data && sudo chown $USER /data; cd /data
export FASTSAR_KERNELS=native
selfdel() { local z; z=$(curl -s -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
  gcloud compute instances delete "$(hostname)" --zone "$z" --quiet > /dev/null 2>&1; }
up() { gcloud storage cp rec.log $B/$V/logs/rec_$LABEL.log >/dev/null 2>&1; gcloud storage cp install.log $B/$V/logs/install_$LABEL.log >/dev/null 2>&1; }
finish() { up; echo "$1 $(date -u +%FT%TZ)" > done; gcloud storage cp done $B/$V/logs/done_$LABEL >/dev/null 2>&1
  ( sleep 300; selfdel ) > /dev/null 2>&1 < /dev/null & }
{ command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; } > rec.log 2>&1
cp ~/preflight_v050.py .; cp ~/release_record_v050.py release_record.py
SNAP0=$($PY preflight_v050.py snapshot 2>&1)
git clone -q --depth 1 -b $REF https://github.com/saulpingerman/FastSAR.git && $PY -m pip install -q --no-deps -e FastSAR > install.log 2>&1
(cd FastSAR && git log -1 --format='FastSAR %H %ci') >> rec.log
[ $KIND = gpu ] && $PY -m pip install -q 'jax[cuda12]==0.11.2' >> install.log 2>&1
# the suite's packages by name (run_all.py fails on a missing one); none of them depends on CuPy
[ "${TESTS:-0}" = 1 ] && $PY -m pip install -q pytest pytest-timeout pytest-xdist sarpy sarkit rasterio finufft h5py >> install.log 2>&1
SNAP1=$($PY preflight_v050.py snapshot 2>&1)
export CUDA_PATH=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH OMP_NUM_THREADS=$(nproc)
$PY -c 'import jax, fastsar; print("jax", jax.__version__, jax.devices(), fastsar.__file__, fastsar.__version__)' >> rec.log 2>&1
lscpu | grep 'Model name' >> rec.log; nproc >> rec.log
echo "harness release_record_v050.py sha256 $(sha256sum release_record.py | cut -c1-16)" >> rec.log
echo "before pip: $SNAP0" >> rec.log; echo "after pip:  $SNAP1" >> rec.log
[ "$SNAP0" = "$SNAP1" ] || echo "PREFLIGHT FAILED: the environment's CuPy changed during the installation" >> rec.log
if [ "$SNAP0" != "$SNAP1" ] || ! $PY preflight_v050.py check $HASH $VER $KIND /data/FastSAR >> rec.log 2>&1 || [ ! -s release_record.py ]; then
  finish "PREFLIGHT FAILED"; exit 1; fi
up
if [ "${TESTS:-0}" = 1 ]; then REQ=io; [ $KIND = gpu ] && REQ=cuda
  (cd FastSAR && FASTSAR_TEST_MAX_GB=${TESTMAXGB:-24} $PY tests/run_all.py --require $REQ -t 1200 > ../tests.log 2>&1; echo "tests exit $?" >> ../tests.log)
  tail -4 tests.log >> rec.log; gcloud storage cp tests.log $B/$V/logs/tests_$LABEL.log >/dev/null 2>&1; up; fi
for sc in panama melbourne iowa; do
  gcloud storage cp $B/v2/data/$sc.npz . >/dev/null 2>&1
  C=$CONFIGS; [ $sc = panama ] && [ -n "${PANAMA_EXTRA:-}" ] && C=$C,$PANAMA_EXTRA
  for c in ${C//,/ }; do $PY release_record.py $sc.npz out_$sc $LABEL $c ${NOLOOP:-} >> rec.log 2>&1; done
  gcloud storage cp -r out_$sc/* $B/$V/out/$sc/$LABEL/ >/dev/null 2>&1; rm -rf out_$sc $sc.npz
  up
done
# the kernels this run compiled (the cache holds native objects only)
ls ${FASTSAR_CACHE_DIR:-~/.cache/fastsar} 2>/dev/null | head -40 | sed 's/^/kernel cache: /' >> rec.log
finish DONE
