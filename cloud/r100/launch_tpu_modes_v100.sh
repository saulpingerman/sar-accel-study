#!/usr/bin/env bash
# One TPU v6e-1 VM for one Capella collection at FastSAR REF (commit HASH). Runs job_tpu_modes_v100.sh, waits for its
# done marker (at most MAXMIN minutes), deletes the VM; the VM also deletes itself MAXMIN minutes after the job's first
# start (tpu_guard_v100.sh). On demand only. Results under gs://BUCKET/oss/modes/$TAG/. Each round tries every zone of
# ZONES in order. A create that fails with the TPU API's "internal error" is tried again like one without capacity; a round
# in which every zone refuses for another reason ends this collection, and queue_tpu_v100.sh runs a collection that has no done marker once more at the
# end of its chain.
# env: DATA, TAG, MODE (strip | spot), ZONES, REF, HASH, VER, MAXMIN, TRIES (rounds of 5 minutes, default 30), OVERWRITE
# exit status: 0 the job finished, 1 no VM or results already there, 2 its preflight failed, 3 no done marker
P=${GCP_PROJECT:?set GCP_PROJECT to your Google Cloud project id}; B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; D=$(cd "$(dirname "$0")" && pwd)
: "${DATA:?}" "${TAG:?}" "${REF:?}" "${HASH:?}" "${VER:?}"
name=r100-tpu-$(echo $TAG | tr 'A-Z_' 'a-z-'); ZONES=${ZONES:-"us-east5-a us-east5-b"}; Z=""; CL=$D/create_tpu_$TAG.log
case " $ZONES " in *" us-east1-d "*|*" us-central1-b "*) echo "ZONES holds us-east1-d or us-central1-b, which refuse a v6e create (code 7): take them out"; exit 1;; esac
if [ "${OVERWRITE:-0}" != 1 ] && gcloud storage ls "$B/oss/modes/$TAG/*.json" >/dev/null 2>&1; then
  echo "results exist under $B/oss/modes/$TAG/: choose another SFX, or OVERWRITE=1"; exit 1; fi
gcloud storage rm $B/oss/done_tpu_$TAG >/dev/null 2>&1
for try in $(seq 1 ${TRIES:-30}); do bad=0; for z in $ZONES; do
  if gcloud compute tpus tpu-vm create $name --zone $z --accelerator-type v6e-1 --version v2-alpha-tpuv6e --project $P --labels study=sar,${LBL:-rerecord=v100} > $CL 2>&1; then Z=$z; break 2; fi
  # an error other than capacity in one zone does not end the collection: it is printed and the next zone is tried; a round in which every zone answered so ends it
  grep -q -i "no more capacity\|RESOURCE_EXHAUSTED\|stockout\|Insufficient\|internal error" $CL || { echo "create failed in $z: $(tail -3 $CL | tr '\n' ' ' | cut -c1-240)"; bad=$((bad + 1)); }
  gcloud compute tpus tpu-vm delete $name --zone $z --project $P --quiet > /dev/null 2>&1      # a refused create can leave a node behind
done; [ "$bad" -ge "$(echo $ZONES | wc -w)" ] && { echo "every zone refused the create for a reason other than capacity: stopped"; exit 1; }
echo "$(date -u +%T) no v6e capacity in $ZONES, retry $try"; sleep 300; done
[ -n "$Z" ] || { echo "no capacity after retries"; exit 1; }
echo "created $name in $Z $(date -u +%T)"
cleanup() { gcloud compute tpus tpu-vm delete $name --zone $Z --project $P --quiet > /dev/null 2>&1; echo "deleted $(date -u +%T)"; }
trap cleanup EXIT
for i in $(seq 1 20); do timeout 120 gcloud compute tpus tpu-vm scp --project $P --zone $Z --quiet $D/job_tpu_modes_v100.sh $D/tpu_guard_v100.sh $D/preflight_v100.py $name:~/ > /dev/null 2>&1 && break; sleep 15; done
started=$(timeout 300 gcloud compute tpus tpu-vm ssh $name --project $P --zone $Z --quiet --command "[ -s ~/job_tpu_modes_v100.sh ] && [ -s ~/tpu_guard_v100.sh ] && [ -s ~/preflight_v100.py ] || { echo nofiles; exit 1; }; DATA=$DATA TAG=$TAG MODE=${MODE:-strip} GCS_BUCKET=$GCS_BUCKET REF=$REF HASH=$HASH VER=$VER NAME=$name ZONE=$Z MAXMIN=${MAXMIN:-75} setsid nohup bash ~/job_tpu_modes_v100.sh > ~/job.log 2>&1 < /dev/null & echo started" < /dev/null 2>&1)
echo "$started" | tail -1
echo "$started" | grep -q "^started" || { echo "the job was not started on $name (the copy of the job files or the ssh session failed)"; exit 3; }
for i in $(seq 1 $(( ${MAXMIN:-75} * 2 ))); do
  gcloud storage ls $B/oss/done_tpu_$TAG >/dev/null 2>&1 && { echo "$(date -u +%T) done: $(gcloud storage cat $B/oss/done_tpu_$TAG 2>/dev/null)"; break; }
  [ $(( i % 10 )) = 0 ] && ! gcloud compute tpus tpu-vm describe $name --zone $Z --project $P >/dev/null 2>&1 && { echo "$(date -u +%T) the TPU VM is gone"; break; }
  sleep 30; done
case "$(gcloud storage cat $B/oss/done_tpu_$TAG 2>/dev/null)" in DONE*) exit 0;; *FAILED*) exit 2;; *) exit 3;; esac
