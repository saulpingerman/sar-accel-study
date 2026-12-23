#!/usr/bin/env bash
# GPU release records of FastSAR 0.5.0, one GPU per call (PART): the three Umbra scenes with the six GPU configurations
# (launch_rec_v050.sh), then the five Capella collections one instance each (launch_modes_v050.sh).
# Records: gs://BUCKET/$V/out/<scene>/gpu-<part>/ and gs://BUCKET/oss/modes/{g,a,h}<collection>$SFX/. REF, V, SFX and
# HASH come from common_v050.sh.
#
#   PART=l4    g2-standard-4 for Umbra, g2-standard-32 for Capella, on demand
#   PART=l4r   the Umbra record again on a second fresh g2-standard-4 (prefix ${V}r): two L4 instances have differed by
#              3 to 7% on unchanged code
#   PART=h100  a3-highgpu-1g, SPOT: on-demand creation of this type failed with "Internal error" in every us-central1
#              zone, and spot creation works. Same hardware; the cost tables use the on-demand price. H100_PM="" tries
#              on demand. A preempted instance (no done marker) is run once more automatically
#   PART=a100  a2-ultragpu-1g, on demand, us-central1-a and -c. A100_SPOT=1 asks for spot
# TESTS (default 0): TESTS=1 runs the device's test suite before its Umbra record.
# Each instance deletes itself after its MAXMIN (--max-run-duration, termination action DELETE), its job deletes it
# five minutes after the done marker, and the launcher deletes it when the marker appears or when the launcher exits.
#
# A repeat of one collection on a fresh instance (never under a tag that holds results):
#   SFX=v050b COLLS="sm2021,strip" PHASE=capella WAIT_CPU=0 PART=l4 bash cloud/r050/queue_gpu_v050.sh
# PHASE=umbra | capella runs one of the two phases (default both).
# Zones by environment (defaults below): L4_ZONES and L4_ZONES_32 (common_v050.sh), L4R_ZONES for l4r; the H100
# takes ZONES from the environment (launch_rec_v050.sh and launch_modes_v050.sh default to us-central1-a, -b, -c).
# The Capella phase waits (WAIT_CPU=1, at most 90 minutes, no instance held) for the CPU queue's done marker of each
# collection, so that the CPU instances are the ones to compute a reference that is missing from the cache.
#
#   for p in l4 h100 a100 l4r; do PART=$p bash cloud/r050/queue_gpu_v050.sh > cloud/r050/q_$p.log 2>&1 & done
#   bash cloud/r050/pull_v050.sh        (after all queues; compare_times_v050.py and compare_v050.py compare releases)
D=$(cd "$(dirname "$0")" && pwd); . $D/common_v050.sh
: "${PART:?PART=l4 | l4r | h100 | a100}"
echo "gpu $PART: FastSAR $REF = $HASH, prefix $V, tags *$SFX, $(date -u +%FT%TZ)"
H100_PM=${H100_PM---provisioning-model SPOT}
A100_PM=""; [ "${A100_SPOT:-0}" = 1 ] && A100_PM="--provisioning-model SPOT"
H100_ZONES=${H100_ZONES:-"us-central1-a us-central1-b us-central1-c"}     # H100_ZONES, A100_ZONES from the environment widen them
A100_ZONES=${A100_ZONES:-"us-central1-a us-central1-c"}
T=${TESTS:-0}      # the device's test suite before its Umbra record (TESTS=1 runs it; see the header)
PHASE=${PHASE:-all}       # umbra | capella | all
umbra() {   # the Umbra record; a failed preflight (wrong commit, kernels not native, CuPy replaced) ends the queue
  [ $PHASE = capella ] && return 0
  bash $D/launch_rec_v050.sh; rc=$?
  if [ $rc = 3 ] && [ -n "${PM:-}" ]; then        # a spot instance lost before its done marker: once more, over what it left
    echo "gpu $PART: the spot instance of the Umbra record was lost; one more run (OVERWRITE=1)"
    OVERWRITE=1 bash $D/launch_rec_v050.sh; rc=$?; fi
  [ $rc = 2 ] && { echo "gpu $PART: the preflight of the Umbra job failed, no Capella runs"; exit 1; }
  [ $rc = 3 ] && echo "gpu $PART: the Umbra instance was lost before its done marker (rerun with OVERWRITE=1 after looking at the log)"; return 0; }
modes() {   # $1 = tag prefix (g, a, h); the instance settings in the environment
  [ $PHASE = umbra ] && return 0
  local again=""
  for spec in $SPECS; do IFS=, read d m <<< "$spec"; echo "== $1$d $(date -u +%T)"
    if [ "${WAIT_CPU:-1}" = 1 ]; then for i in $(seq 1 180); do gcloud storage ls $B/oss/done_fast_c${d}$SFX >/dev/null 2>&1 && break; [ $i = 1 ] && echo "waiting for the CPU record of $d (reference cache)"; sleep 30; done; fi
    KIND=gpu TAG=$1${d}$SFX DATA=$d MODE=$m BACKEND=cuda bash $D/launch_modes_v050.sh < /dev/null; [ $? = 3 ] && again="$again $spec"; done
  for spec in $again; do IFS=, read d m <<< "$spec"; echo "== $1$d once more (no done marker the first time) $(date -u +%T)"
    KIND=gpu TAG=$1${d}$SFX DATA=$d MODE=$m BACKEND=cuda bash $D/launch_modes_v050.sh < /dev/null || echo "gpu $PART: $1${d}$SFX has no record; see the log"; done; }
case $PART in
l4)
TESTS=$T LABEL=gpu-l4 KIND=gpu MT=g2-standard-4 ACCTYPE=nvidia-l4 PM="" ZONES="$L4_ZONES" CONFIGS=$C_GPU MAXMIN=240 umbra
MT=g2-standard-32 ACCTYPE=nvidia-l4 PM="" ZONES="$L4_ZONES_32" MAXMIN=120 modes g
;;
l4r)
V=${V}r TESTS=0 LABEL=gpu-l4 KIND=gpu MT=g2-standard-4 ACCTYPE=nvidia-l4 PM="" ZONES="${L4R_ZONES:-us-central1-b us-central1-c us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d us-central1-a}" CONFIGS=$C_GPU MAXMIN=240 umbra
;;
h100)
TESTS=$T LABEL=gpu-h100 KIND=gpu MT=a3-highgpu-1g ACCTYPE=nvidia-h100-80gb EXTRA="--network-interface nic-type=GVNIC" PM="$H100_PM" ZONES="$H100_ZONES" CONFIGS=$C_GPU MAXMIN=150 umbra
MT=a3-highgpu-1g ACCTYPE=nvidia-h100-80gb EXTRA="--network-interface nic-type=GVNIC" PM="$H100_PM" ZONES="$H100_ZONES" MAXMIN=90 modes h
;;
a100)
TESTS=$T LABEL=gpu-a100 KIND=gpu MT=a2-ultragpu-1g ACCTYPE=nvidia-a100-80gb PM="$A100_PM" ZONES="$A100_ZONES" CONFIGS=$C_GPU MAXMIN=150 umbra
MT=a2-ultragpu-1g ACCTYPE=nvidia-a100-80gb PM="$A100_PM" ZONES="$A100_ZONES" MAXMIN=90 modes a
;;
*) echo "PART=l4 | l4r | h100 | a100"; exit 1;;
esac
echo "gpu $PART done $(date -u +%T)"
