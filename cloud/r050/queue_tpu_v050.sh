#!/usr/bin/env bash
# TPU release records of FastSAR 0.5.0: the v5e Umbra records; the v6e Umbra records; then the five Capella collections
# on v6e VMs, one collection per VM, in two chains side by side. Records: gs://BUCKET/$V/out/<scene>/tpu-{v5e,v6e}/ and
# gs://BUCKET/oss/modes/<collection>$SFX/. REF, V, SFX and HASH come from common_v050.sh. On demand only. Every VM
# deletes itself MAXMIN minutes after its job's first start (a timer in the job that survives a reboot,
# tpu_guard_v050.sh) and the launcher deletes it at the done marker or on exit.
#
#   PART=all (default)  v5e Umbra beside v6e Umbra; when the v6e Umbra VM is gone, chains a and b side by side
#   PART=umbra          the two Umbra records only, in parallel
#   PART=v5e | v6e      one Umbra record alone
#   ZONES5              the v5e's zones (default us-west4-a us-central1-a us-east5-a); the v6e Umbra VM takes ZONES_A
#   PART=chain_a        sp2024, sm2021, ss2022 (zones tried in the order ZONES_A, default us-east5-a us-east5-b)
#   PART=chain_b        sp2025, sm2025 (ZONES_B, default us-east5-b us-east5-a)
#   COLLS="sm2021,strip ss2022,strip" with PART=chain_a or chain_b runs only those collections (a rerun: the
#   launcher refuses a collection that already has results, since no tag is reused)
# The Umbra jobs record polar format twice (common_v050.sh, C_TPU): on the device (backend='tpu') and with
# backend='auto' (the host's cores on a TPU VM; tag pfa/fp32_taps_corr_auto).
# TESTS (default 0) runs the suite on the v6e before its record, with a 24 GB per-test guard.
# Capacity: v6e in us-east5 is intermittent (each chain tries both zones in every round, holds no VM while it waits
# and gives up on a collection after TRIES rounds of 5 minutes, default 30).
#
#   GCP_PROJECT=... GCS_BUCKET=... bash cloud/r050/queue_tpu_v050.sh      (logs in cloud/r050/q_*_v050.log)
D=$(cd "$(dirname "$0")" && pwd); . $D/common_v050.sh
PART=${PART:-all}; ZONES_A=${ZONES_A:-"us-east5-a us-east5-b"}; ZONES_B=${ZONES_B:-"us-east5-b us-east5-a"}
v6e_zone_guard "$ZONES_A"; v6e_zone_guard "$ZONES_B"; v6e_zone_guard "${ZONES6:-$ZONES_A}"
echo "tpu $PART: FastSAR $REF = $HASH, prefix $V, tags *$SFX, $(date -u +%FT%TZ)"
v5e() { LABEL=tpu-v5e ACC=v5litepod-1 TPUVER=v2-alpha-tpuv5-lite ZONES="${ZONES5:-us-west4-a us-central1-a us-east5-a}" TESTS=0 CONFIGS=$C_TPU MAXMIN=200 bash $D/launch_tpu_v050.sh; }
v6e() { LABEL=tpu-v6e ACC=v6e-1 TPUVER=v2-alpha-tpuv6e ZONES="${ZONES6:-$ZONES_A}" TESTS=${TESTS:-0} CONFIGS=$C_TPU MAXMIN=200 bash $D/launch_tpu_v050.sh; }
one() {     # $1 = zones, $2 = collection, $3 = mode
  local mm=60; [ $2 = sm2021 ] && mm=45
  DATA=$2 TAG=$2$SFX MODE=$3 MAXMIN=$mm ZONES="$1" bash $D/launch_tpu_modes_v050.sh < /dev/null; }
chain() {   # $1 = zones, $2 = "collection,mode ..."; a collection that ends without a done marker runs once more at the end
  local again="" spec d m
  for spec in $2; do IFS=, read d m <<< "$spec"; one "$1" $d $m; [ $? = 3 ] && again="$again $spec"; done
  for spec in $again; do IFS=, read d m <<< "$spec"; echo "== $d once more (no done marker the first time) $(date -u +%T)"
    one "$1" $d $m || echo "tpu: $d$SFX has no record; see the log"; done; }
case $PART in
all)
  v5e > $D/q_rec_v5e_v050.log 2>&1 &
  ( v6e > $D/q_rec_v6e_v050.log 2>&1; rc=$?
    [ $rc = 2 ] && { echo "tpu: the preflight of the v6e Umbra job failed, no Capella runs"; exit 1; }
    [ $rc = 3 ] && echo "tpu: the v6e Umbra VM was lost before its done marker (after the chains: OVERWRITE=1 PART=v6e, once the log is understood)"
    chain "$ZONES_A" "sp2024,spot sm2021,strip ss2022,strip" > $D/q_modes_v6e_a_v050.log 2>&1 &
    chain "$ZONES_B" "sp2025,spot sm2025,strip" > $D/q_modes_v6e_b_v050.log 2>&1 &
    wait ) &
  wait;;
umbra)                  # the two Umbra records only, in parallel
  v5e > $D/q_rec_v5e_v050.log 2>&1 &
  v6e > $D/q_rec_v6e_v050.log 2>&1 &
  wait;;
v5e) v5e;;
v6e) v6e;;
chain_a) chain "$ZONES_A" "${COLLS:-sp2024,spot sm2021,strip ss2022,strip}";;
chain_b) chain "$ZONES_B" "${COLLS:-sp2025,spot sm2025,strip}";;
*) echo "PART=umbra | all | v5e | v6e | chain_a | chain_b"; exit 1;;
esac
echo "tpu $PART done $(date -u +%T)"
