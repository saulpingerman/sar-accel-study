#!/usr/bin/env bash
# One Capella collection on one CPU or GPU instance at FastSAR REF (commit HASH). Runs job_modes_v050.sh on the
# fastsar-<KIND> image, waits for its done marker, deletes the instance; the instance also deletes itself after MAXMIN
# minutes, and the job deletes it five minutes after its done marker if this launcher is gone. Results under
# gs://BUCKET/oss/modes/$TAG/.
# env: KIND (cpu | gpu), TAG, DATA, MODE (strip | spot), BACKEND (cpu | cuda), REF, HASH, VER, MT, ACCTYPE (GPU type),
#      EXTRA (extra create flags), PM ("" = on demand, or "--provisioning-model SPOT"), ZONES, MAXMIN,
#      OVERWRITE (1 writes into a tag directory that already holds results)
# exit status: 0 the job finished, 1 no instance or results already there, 2 its preflight failed, 3 no done marker
P=${GCP_PROJECT:?set GCP_PROJECT to your Google Cloud project id}; B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; D=$(cd "$(dirname "$0")" && pwd)
: "${KIND:?}" "${TAG:?}" "${DATA:?}" "${BACKEND:?}" "${REF:?}" "${HASH:?}" "${VER:?}"
name=r050-$KIND-$(echo $TAG | tr 'A-Z_' 'a-z-'); Z=""; CL=$D/create_modes_$TAG.log
# a tag is never reused: results already in its directory would be read as records
if [ "${OVERWRITE:-0}" != 1 ] && gcloud storage ls "$B/oss/modes/$TAG/*.json" >/dev/null 2>&1; then
  echo "results exist under $B/oss/modes/$TAG/: choose another SFX, or OVERWRITE=1"; exit 1; fi
gcloud storage rm $B/oss/done_fast_$TAG >/dev/null 2>&1
if [ $KIND = gpu ]; then ACC="--accelerator type=$ACCTYPE,count=1 --maintenance-policy TERMINATE ${EXTRA:-}"; DL=gpu
else MT=${MT:-c4d-highmem-16}; ACC=""; DL=cpu; fi
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c"}
for try in $(seq 1 90); do for z in $ZONES; do
  if gcloud compute instances create $name --project $P --zone $z --machine-type $MT $ACC --image-family fastsar-$KIND --image-project $P \
      --boot-disk-size 150GB --boot-disk-type hyperdisk-balanced ${PM:-} --max-run-duration ${MAXMIN:-120}m --instance-termination-action DELETE --scopes cloud-platform --labels study=sar,$LBL > $CL 2>&1 \
     || gcloud compute instances create $name --project $P --zone $z --machine-type $MT $ACC --image-family fastsar-$KIND --image-project $P \
      --boot-disk-size 150GB --boot-disk-type pd-balanced ${PM:-} --max-run-duration ${MAXMIN:-120}m --instance-termination-action DELETE --scopes cloud-platform --labels study=sar,$LBL > $CL 2>&1; then Z=$z; break 2; fi
  # a create that answers failure can still make the instance: delete what it left in this zone before trying the next
  gcloud compute instances describe $name --zone $z --project $P >/dev/null 2>&1 && \
    { echo "$(date -u +%T) a failed create left $name in $z: deleted"; gcloud compute instances delete $name --zone $z --project $P --quiet >/dev/null 2>&1; }
  grep -q "Invalid value\|not found\|PERMISSION" $CL && { echo "create error: $(grep -m1 -o 'message.*' $CL | cut -c1-200)"; exit 1; }
done; echo "$(date -u +%T) no capacity or quota, retry $try"; sleep 90; done
[ -n "$Z" ] || { echo "no capacity after retries"; exit 1; }
echo "created $name ($MT, ${PM:-on demand}) in $Z $(date -u +%T)"
trap 'gcloud compute instances delete $name --zone $Z --project $P --quiet >/dev/null 2>&1; echo "deleted $(date -u +%T)"' EXIT
for i in $(seq 1 40); do gcloud compute ssh $name --project $P --zone $Z --quiet --command true -- -o ConnectTimeout=15 >/dev/null 2>&1 && break; sleep 10; done
for i in $(seq 1 5); do gcloud compute scp --project $P --zone $Z --quiet $D/job_modes_v050.sh $D/preflight_v050.py $name:~/ >/dev/null 2>&1 && break; sleep 10; done
started=$(gcloud compute ssh $name --project $P --zone $Z --quiet --command "[ -s ~/job_modes_v050.sh ] && [ -s ~/preflight_v050.py ] || { echo nofiles; exit 1; }; DATA=$DATA TAG=$TAG MODE=${MODE:-strip} BACKEND=$BACKEND DEV_LOG=$DL GCS_BUCKET=$GCS_BUCKET REF=$REF HASH=$HASH VER=$VER KIND=$KIND setsid nohup bash ~/job_modes_v050.sh > ~/job.log 2>&1 < /dev/null & echo started" -- -o ConnectTimeout=30 < /dev/null 2>&1)
echo "$started" | tail -1
echo "$started" | grep -q "^started" || { echo "the job was not started on $name (the copy of the job files or the ssh session failed)"; exit 3; }
for i in $(seq 1 $(( ${MAXMIN:-120} * 2 ))); do
  gcloud storage ls $B/oss/done_fast_$TAG >/dev/null 2>&1 && { echo "$(date -u +%T) done: $(gcloud storage cat $B/oss/done_fast_$TAG 2>/dev/null)"; break; }
  [ $(( i % 10 )) = 0 ] && ! gcloud compute instances describe $name --zone $Z --project $P >/dev/null 2>&1 && { echo "$(date -u +%T) the instance is gone (preempted, or its run duration ended)"; break; }
  sleep 30; done
case "$(gcloud storage cat $B/oss/done_fast_$TAG 2>/dev/null)" in DONE*) exit 0;; *FAILED*) exit 2;; *) exit 3;; esac
