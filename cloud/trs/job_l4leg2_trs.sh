#!/usr/bin/env bash
# On one fresh g2-standard-4 with an L4 (launch_vm_trs.sh): three timing scripts of trs_analyses/, one after the other
# on the GPU, never two at once:
#   1. trs_analyses/sweep/l4_timing_sweep.py       factorized backprojection over FastSAR's own parameters (Panama);
#                                                  first a --crop test, then the full run
#   2. trs_analyses/pfacorr/time_subimage_pfa_l4.py subimage (corrected) polar format, released polar format, float32
#                                                  factorized backprojection (Panama)
#   3. trs_analyses/omegak/timing_l4.py --check    omega-k, RDA and the factorized mosaic on generated stripmaps
# FastSAR 0.4.1 is installed exactly as job_prep_trs.sh and cloud/r041/job_rec_v041.sh installed it: a depth-1
# clone of the tag, pip install --no-deps -e (the image's CuPy compared before and after), jax[cuda12]==0.11.2,
# FASTSAR_KERNELS=native, preflight_v041.py's check; nothing runs if it fails. The scripts take the clone as
# --fastsar. Panama comes from gs://BUCKET/v2/data/panama.npz.
# Outputs: gs://BUCKET/trs/l4leg2/ (the three JSONs, the crop test, each script's log, host_info.json, nvidia_smi.txt,
# job.log, install.log); done marker gs://BUCKET/trs/logs/done_l4leg2. Deletes its own instance five minutes after
# the done marker (--max-run-duration with termination action DELETE stays the limit).
# env: REF, HASH, VER, SWEEP_SETTINGS
set -u
B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; O=$B/trs/l4leg2; PY=/opt/fastsar/env/bin/python; LABEL=l4leg2
sudo mkdir -p /data && sudo chown $USER /data; cd /data
export FASTSAR_KERNELS=native
LOG=job.log
selfdel() { local z; z=$(curl -s -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
  gcloud compute instances delete "$(hostname)" --zone "$z" --quiet > /dev/null 2>&1; }
up() { for f in $LOG install.log host_info.json nvidia_smi.txt lscpu.txt "$@"; do [ -e "$f" ] && gcloud storage cp "$f" $O/ >/dev/null 2>&1; done; }
finish() { up; echo "$1 $(date -u +%FT%TZ)" > done; gcloud storage cp done $B/trs/logs/done_$LABEL >/dev/null 2>&1
  ( sleep 300; selfdel ) > /dev/null 2>&1 < /dev/null & }
ts() { echo "[$(date -u +%T)] $*" >> $LOG; }
el() { awk -v a=$1 -v b=$(date +%s.%N) 'BEGIN {printf "%.1f", b - a}'; }
ts "start on $(hostname), $(nproc) vCPUs, $(free -g | awk '/Mem/ {print $2}') GiB"
cp ~/preflight_v041.py ~/l4_timing_sweep.py ~/time_subimage_pfa_l4.py ~/timing_l4.py .
for f in l4_timing_sweep.py time_subimage_pfa_l4.py timing_l4.py; do echo "script $f sha256 $(sha256sum $f | cut -c1-16)" >> $LOG; done
SNAP0=$($PY preflight_v041.py snapshot 2>&1)
t0=$(date +%s.%N)
git clone -q --depth 1 -b $REF https://github.com/saulpingerman/FastSAR.git && $PY -m pip install -q --no-deps -e FastSAR > install.log 2>&1
$PY -m pip install -q 'jax[cuda12]==0.11.2' >> install.log 2>&1
SNAP1=$($PY preflight_v041.py snapshot 2>&1)
ts "install $(el $t0) s"
(cd FastSAR && git log -1 --format='FastSAR %H %ci') >> $LOG
export CUDA_PATH=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH OMP_NUM_THREADS=$(nproc) NUMPY_MADVISE_HUGEPAGE=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "before pip: $SNAP0" >> $LOG; echo "after pip:  $SNAP1" >> $LOG
[ "$SNAP0" = "$SNAP1" ] || echo "PREFLIGHT FAILED: the environment's CuPy changed during the installation" >> $LOG
if [ "$SNAP0" != "$SNAP1" ] || ! $PY preflight_v041.py check $HASH $VER gpu /data/FastSAR >> $LOG 2>&1; then
  finish "PREFLIGHT FAILED"; exit 1; fi
# the instance: nvidia-smi in full, the CPU, and one JSON
nvidia-smi -q > nvidia_smi.txt 2>&1; lscpu > lscpu.txt 2>&1
$PY -I - > host_info.json 2>>$LOG <<'EOF'
import json, os, platform, subprocess, time, urllib.request
def md(p):
    try:
        return urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/' + p,
                                      headers={'Metadata-Flavor': 'Google'}), timeout=5).read().decode().rsplit('/', 1)[-1]
    except Exception as e:
        return f'unavailable: {e}'
q = '--query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.max,pcie.link.width.max,vbios_version'
smi = subprocess.run(['nvidia-smi', q, '--format=csv'], capture_output=True, text=True).stdout.strip().splitlines()
import cupy, fastsar
mem = dict(l.split(':', 1) for l in open('/proc/meminfo').read().splitlines()[:3])
print(json.dumps(dict(date_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), machine_type=md('machine-type'), zone=md('zone'),
                      host=platform.node(), ncpu=os.cpu_count(), cpu=[l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0],
                      meminfo={k: v.strip() for k, v in mem.items()}, kernel=platform.release(), python=platform.python_version(),
                      nvidia_smi=dict(zip([h.strip() for h in smi[0].split(',')], [v.strip() for v in smi[1].split(',')])) if len(smi) > 1 else smi,
                      cupy=cupy.__version__, cuda_runtime=cupy.cuda.runtime.runtimeGetVersion(), fastsar=fastsar.__version__,
                      fastsar_path=os.path.dirname(fastsar.__file__)), indent=1))
EOF
up
t0=$(date +%s.%N); gcloud storage cp $B/v2/data/panama.npz . >/dev/null 2>&1; ts "panama.npz in $(el $t0) s"
# 1. sweep: a cropped test, then the full run
t0=$(date +%s.%N)
$PY -I l4_timing_sweep.py --npz panama.npz --fastsar /data/FastSAR --out l4_sweep_croptest.json --settings default,f16_pmax70_atten60 \
  --crop 4096,2048,2048 --loop-seconds 2 --min-images 2 > l4_sweep_croptest.log 2>&1; rc=$?
ts "sweep crop test exit $rc, $(el $t0) s"; up l4_sweep_croptest.json l4_sweep_croptest.log
t0=$(date +%s.%N)
$PY -I l4_timing_sweep.py --npz panama.npz --fastsar /data/FastSAR --out l4_sweep.json --settings $SWEEP_SETTINGS > l4_sweep.log 2>&1; rc=$?
ts "sweep exit $rc, $(el $t0) s"; up l4_sweep.json l4_sweep.log
# 2. corrected polar format
t0=$(date +%s.%N)
$PY -I time_subimage_pfa_l4.py --data panama.npz --fastsar /data/FastSAR --out pfacorr_l4.json > pfacorr_l4.log 2>&1; rc=$?
ts "pfacorr exit $rc, $(el $t0) s"; up pfacorr_l4.json pfacorr_l4.log
rm -f panama.npz
# 3. omega-k (its own input)
t0=$(date +%s.%N)
$PY -I timing_l4.py --fastsar /data/FastSAR --out omegak_l4.json --check > omegak_l4.log 2>&1; rc=$?
ts "omegak exit $rc, $(el $t0) s"; up omegak_l4.json omegak_l4.log
finish DONE
