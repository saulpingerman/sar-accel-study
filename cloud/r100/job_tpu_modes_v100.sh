#!/usr/bin/env bash
# On a TPU v6e VM (launch_tpu_modes_v100.sh): FastSAR's mosaic or whole image of one Capella collection on the TPU (a
# fresh venv with jax[tpu] 0.11.2, oss/modes_strip.py fastsar tpu, no reference cache, the shorter of two warm calls on
# the spotlights): FastSAR installed with --no-deps, no CuPy in the environment, FASTSAR_KERNELS=native and the doctor's
# check, the clone at HASH and VER. sarpy stays in the environment for the harness (modes_common.py), not for FastSAR.
# Deletes its VM MAXMIN minutes after its first start whatever happens, and starts again once after a reboot
# (tpu_guard_v100.sh).
# env: GCS_BUCKET, DATA, TAG, MODE (strip | spot), REF, HASH, VER, NAME, ZONE, MAXMIN
set -u
GUARD_JOB=$HOME/job_tpu_modes_v100.sh GUARD_VARS="GCS_BUCKET DATA TAG MODE REF HASH VER NAME ZONE MAXMIN"; . ~/tpu_guard_v100.sh
B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; W=~/w; [ "$ATTEMPT" = 1 ] || W=~/w$ATTEMPT; mkdir -p $W && cd $W
export FASTSAR_KERNELS=native
up() { gcloud storage cp strip.log $B/oss/modes/$TAG/strip_tpu.log >/dev/null 2>&1; }
finish() { up; echo "$1 $(date -u +%FT%TZ)" > done; gcloud storage cp done $B/oss/done_tpu_$TAG >/dev/null 2>&1; guard_done; sleep 20; selfdel; }
{ lscpu | grep "Model name"; nproc; echo "$GUARD_NOTE"; } > strip.log
curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1; export PATH=$HOME/.local/bin:$PATH
uv venv -q -p 3.12 env && uv pip install -q --python env/bin/python "jax[tpu]==0.11.2" numpy scipy numba sarpy h5py \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html >> install.log 2>&1
git clone -q --depth 1 -b $REF https://github.com/saulpingerman/FastSAR && (cd FastSAR && git log -1 --format='FastSAR %H %cd' >> ../strip.log)
uv pip install -q --python env/bin/python --no-deps -e FastSAR >> install.log 2>&1
env/bin/python -c "import jax; print('jax', jax.__version__, jax.devices())" >> strip.log 2>&1
if ! env/bin/python ~/preflight_v100.py check $HASH $VER tpu $W/FastSAR >> strip.log 2>&1; then finish "PREFLIGHT FAILED"; exit 1; fi
gcloud storage cp $B/data/$DATA/c.cphd $B/data/$DATA/c.ntf . >/dev/null 2>&1   # the study's data mirror
ls -la c.cphd c.ntf >> strip.log
gcloud storage cp $B/oss/modes_common.py $B/oss/modes_strip.py . >/dev/null 2>&1
export FASTSAR=$W/FastSAR
echo "== fastsar tpu" >> strip.log
FASTSAR_TIMING= MODES_SAVE_IMAGE=0 MODES_PROFILE= MODE=${MODE:-strip} NUMBA_NUM_THREADS=$(nproc) /usr/bin/time -v env/bin/python -I modes_strip.py c.cphd c.ntf out fastsar tpu >> strip.log 2>&1
echo "exit $?" >> strip.log
gcloud storage cp out/*.json out/*.npz $B/oss/modes/$TAG/ >/dev/null 2>&1
finish DONE
