#!/usr/bin/env bash
# Preparation and first-call times on the six instance types, and the Capella collections on g2-standard-16. One PART per
# call:
#   GCP_PROJECT=... GCS_BUCKET=... PART=l4 bash cloud/trs/queue_trs.sh > cloud/trs/q_l4.log 2>&1
# Parts:
#   l4       g2-standard-4 with an L4 (the Umbra records' host), on demand
#   a100     a2-ultragpu-1g, on demand, us-central1-a and -c (the A100 80GB quota)
#   h100     a3-highgpu-1g: on demand first (one round over us-central1-a, -b, -c), then spot, as cloud/r041 ran it (on-demand
#            creation of this type failed with "Internal error")
#   cpu      c4d-highmem-16, on demand
#   v5e v6e  TPU VMs, on demand
#   capella  the five Capella collections on g2-standard-16 hosts with an L4, one fresh instance each, one after the
#            other (COLLS: a subset)
# Every instance: --max-run-duration and termination action DELETE (TPU VMs: the job's timer), deleted by the launcher
# at the done marker and on exit, and by its own job five minutes after the done marker.
D=$(cd "$(dirname "$0")" && pwd); . $D/common_trs.sh
: "${PART:?PART=l4 | a100 | h100 | cpu | v5e | v6e | capella}"
echo "trs $PART: FastSAR $REF = $HASH, $(date -u +%FT%TZ)"
GPUFILES="$D/prep_record_trs.py $R041/preflight_v041.py"
prep() {   # $1 label, then the instance settings in the environment
  NAME=trs-$1 JOB=job_prep_trs.sh FILES="$GPUFILES" DONE=$TB/logs/done_$1 JOBENV="LABEL=$1 KIND=$KIND CONFIGS=$CONFIGS" bash $D/launch_vm_trs.sh; }
C_GPU=ffbp_cuda32,ffbp_cuda16,pfa
L4Z="us-central1-a us-central1-b us-central1-c us-east1-b us-east1-c us-east4-a"   # the bucket's region first (reads from it are free)
# g2-standard-16 for Capella: stockouts in the six zones above at 11:22 to 11:28 on 2026-12-16; L4Z16 adds the other
# North American L4 zones (us-west1 at the us-central1 price; the tables price every zone at us-central1's rate)
L4Z16="$L4Z us-east1-d us-east4-c us-west1-a us-west1-b us-west1-c northamerica-northeast2-a northamerica-northeast2-b us-west4-a us-west4-c"
case $PART in
l4)   L=${LABEL:-gpu-l4}; KIND=gpu CONFIGS=$C_GPU MT=g2-standard-4 ACC=nvidia-l4 IMG=fastsar-gpu PM="" ZONES="${ZONES:-$L4Z}" MAXMIN=${MAXMIN:-60} prep $L;;
a100) KIND=gpu CONFIGS=$C_GPU MT=a2-ultragpu-1g ACC=nvidia-a100-80gb IMG=fastsar-gpu PM="" ZONES="us-central1-a us-central1-c" MAXMIN=45 prep ${LABEL:-gpu-a100};;
h100) L=${LABEL:-gpu-h100}
  KIND=gpu CONFIGS=$C_GPU MT=a3-highgpu-1g ACC=nvidia-h100-80gb EXTRA="--network-interface nic-type=GVNIC" IMG=fastsar-gpu PM="" TRIES=1 MAXMIN=45 prep $L; rc=$?
  if [ $rc = 1 ]; then echo "h100: no on-demand instance; spot as at r041"
    KIND=gpu CONFIGS=$C_GPU MT=a3-highgpu-1g ACC=nvidia-h100-80gb EXTRA="--network-interface nic-type=GVNIC" IMG=fastsar-gpu PM="--provisioning-model SPOT" MAXMIN=45 prep $L; fi;;
cpu)  KIND=cpu CONFIGS=ffbp_cpu,pfa MT=c4d-highmem-16 ACC="" IMG=fastsar-cpu PM="" ZONES="us-central1-a us-central1-b us-central1-c" MAXMIN=60 prep ${LABEL:-cpu-c4d16};;
v5e)  LABEL=${LABEL:-tpu-v5e} ACC=v5litepod-1 TPUVER=v2-alpha-tpuv5-lite ZONES="${ZONES:-us-central1-a us-west4-a us-south1-a}" CONFIGS=ffbp_tpu3,ffbp_tpu1,pfa_tpu MAXMIN=75 bash $D/launch_tpu_trs.sh;;
v6e)  LABEL=${LABEL:-tpu-v6e} ACC=v6e-1 TPUVER=v2-alpha-tpuv6e ZONES="${ZONES:-us-east5-a us-east5-b us-east1-d us-south1-a europe-west4-a}" CONFIGS=ffbp_tpu3,ffbp_tpu1,pfa_tpu MAXMIN=75 bash $D/launch_tpu_trs.sh;;
capella)
  SPECS=${COLLS:-"sp2024,spot sp2025,spot ss2022,strip sm2021,strip sm2025,strip"}
  for spec in $SPECS; do IFS=, read d m <<< "$spec"; echo "== $d $(date -u +%T)"
    t=g16${d}${SFX:-}
    NAME=trs-$t MT=g2-standard-16 ACC=nvidia-l4 IMG=fastsar-gpu PM="" MAXMIN=$([ $d = sm2025 ] && echo 50 || echo 35) \
      ZONES="${ZONES:-$L4Z16}" JOB=job_modes_trs.sh FILES="$D/modes_strip_trs.py $R041/preflight_v041.py" \
      DONE=$TB/logs/done_$t JOBENV="DATA=$d TAG=$t MODE=$m" bash $D/launch_vm_trs.sh < /dev/null || echo "capella: $t ended with status $?"
  done;;
*) echo "unknown PART $PART"; exit 1;;
esac
echo "trs $PART end $(date -u +%T)"
