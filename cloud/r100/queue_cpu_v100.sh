#!/usr/bin/env bash
# CPU release records of FastSAR 1.0.0 on c4d-highmem-16 (AMD EPYC 9B45, 16 vCPUs): the Umbra records (ffbp_cpu and pfa
# on the three scenes, the JAX program and exact backprojection on Panama), beside the five Capella collections, three
# at a time. PHASE=umbra | capella runs one of the two (default both).
# Records: gs://BUCKET/$V/out/<scene>/cpu-c4d16/ and gs://BUCKET/oss/modes/c<collection>$SFX/.
#   GCP_PROJECT=... GCS_BUCKET=... bash cloud/r100/queue_cpu_v100.sh      (logs in cloud/r100/q_*_v100.log)
D=$(cd "$(dirname "$0")" && pwd); . $D/common_v100.sh
PHASE=${PHASE:-all}
echo "cpu: FastSAR $REF = $HASH, prefix $V, tags *$SFX, phase $PHASE, $(date -u +%FT%TZ)"
if [ $PHASE != capella ]; then
LABEL=cpu-c4d16 KIND=cpu MT=c4d-highmem-16 PM="" ZONES="${CPU_ZONES:-us-central1-a us-central1-b us-central1-c us-east1-b us-east4-a us-east4-c}" CONFIGS=ffbp_cpu,pfa,pfa_sub \
  NOLOOP=ffbp_jax,bp_cubic,bp_linear PANAMA_EXTRA=ffbp_jax,bp_cubic,bp_linear,omegak_cpu,rda_cpu TESTS=${TESTS:-0} MAXMIN=300 bash $D/launch_rec_v100.sh > $D/q_rec_cpu_v100.log 2>&1 &
fi
if [ $PHASE != umbra ]; then      # three collections at a time, each on a c4d-highmem-16
  export D SFX CPU_MODES_ZONES
  printf '%s\n' sm2025,strip ss2022,strip sp2024,spot sp2025,spot sm2021,strip | \
    xargs -P 3 -I{} bash -c 'IFS=, read d m <<< "{}"; KIND=cpu TAG=c${d}$SFX DATA=$d MODE=$m BACKEND=cpu PM="" MAXMIN=180 \
      ZONES="${CPU_MODES_ZONES:-us-central1-a us-central1-b us-central1-c us-central1-f us-east1-b us-east1-c us-east1-d us-east4-a us-east4-b us-east4-c}" bash $D/launch_modes_v100.sh < /dev/null > $D/q_modes_c${d}_v100.log 2>&1'
  for d in sp2024 sp2025 ss2022 sm2021 sm2025; do     # what the GPU queues wait for
    m=$(gcloud storage cat $B/oss/done_fast_c${d}$SFX 2>/dev/null); case "$m" in DONE*) ;; *) echo "cpu: c${d}$SFX has no DONE marker (${m:-none}): see q_modes_c${d}_v100.log";; esac; done
fi
wait
echo "cpu queue done $(date -u +%T)"
