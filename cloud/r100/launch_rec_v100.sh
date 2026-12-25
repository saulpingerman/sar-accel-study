#!/usr/bin/env bash
# Release records of the three Umbra scenes on one CPU or GPU instance at FastSAR REF (commit HASH), written under
# gs://BUCKET/$V/. The job runs on the instance from job_rec_v100.sh (detached, so a dropped ssh session does not end
# it) and this script waits for its done marker, then deletes the instance. The instance also deletes itself after
# MAXMIN minutes (--max-run-duration, termination action DELETE), and the job deletes it five minutes after its done
# marker if this launcher is no longer there to do it. The images fastsar-cpu and fastsar-gpu are Ubuntu 24.04 with
# a Python 3.12 environment in /opt/fastsar/env (NumPy, SciPy, Numba, sarpy; on the GPU image CUDA 12 and CuPy 14.2.0).
# env: LABEL (cpu-c4d16 | gpu-l4 | gpu-h100 | gpu-a100), KIND (cpu | gpu), MT, ACCTYPE, EXTRA (extra create flags),
#      PM ("" = on demand, or "--provisioning-model SPOT"), ZONES, REF, HASH, VER, V (bucket prefix), CONFIGS,
#      NOLOOP, PANAMA_EXTRA, MAXMIN, TESTS (1 runs the suite first), OVERWRITE (1 writes over records already there)
# Called by queue_gpu_v100.sh and queue_cpu_v100.sh, which source common_v100.sh for REF, HASH, VER and V.
# exit status: 0 the job finished, 1 no instance or records already there, 2 its preflight failed (nothing was
# timed), 3 no done marker (instance lost, or the job could not be started)
P=${GCP_PROJECT:?set GCP_PROJECT to your Google Cloud project id}; B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; D=$(cd "$(dirname "$0")" && pwd)
: "${LABEL:?}" "${KIND:?}" "${MT:?}" "${REF:?}" "${HASH:?}" "${VER:?}" "${V:?}" "${CONFIGS:?}"
name=r100-$LABEL-$V; CL=$D/create_${LABEL}_$V.log
# a prefix is never reused: records already under it would be read as this run's if this run failed part way
if [ "${OVERWRITE:-0}" != 1 ] && gcloud storage ls "$B/$V/out/*/$LABEL/timing.json" >/dev/null 2>&1; then
  echo "records exist under $B/$V/out/*/$LABEL/: choose another V, or OVERWRITE=1"; exit 1; fi
gcloud storage rm $B/$V/logs/done_$LABEL >/dev/null 2>&1
if [ $KIND = gpu ]; then ACC="--accelerator type=$ACCTYPE,count=1 --maintenance-policy TERMINATE ${EXTRA:-}"; IMG=fastsar-gpu; DT=pd-balanced
else ACC=""; IMG=fastsar-cpu; DT=hyperdisk-balanced; fi
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c"}; Z=""
for try in $(seq 1 90); do for z in $ZONES; do
  if gcloud compute instances create $name --project $P --zone $z --machine-type $MT $ACC --image-family $IMG --image-project $P --boot-disk-size 150GB --boot-disk-type $DT \
     ${PM:-} --max-run-duration ${MAXMIN:-180}m --instance-termination-action DELETE --scopes cloud-platform --labels study=sar,$LBL > $CL 2>&1; then Z=$z; break 2; fi
  # a create that answers failure can still make the instance: delete what it left in this zone before trying the next
  gcloud compute instances describe $name --zone $z --project $P >/dev/null 2>&1 && \
    { echo "$(date -u +%T) a failed create left $name in $z: deleted"; gcloud compute instances delete $name --zone $z --project $P --quiet >/dev/null 2>&1; }
done; echo "$(date -u +%T) no capacity or quota, retry $try ($(grep -m1 -o 'Internal error\|ZONE_RESOURCE_POOL_EXHAUSTED\|QUOTA[A-Z_]*\|already exists' $CL))"; sleep 90; done
[ -n "$Z" ] || { echo "no instance after 90 rounds"; exit 1; }
echo "created $name ($MT, ${PM:-on demand}) in $Z $(date -u +%T)"
trap 'gcloud compute instances delete $name --zone $Z --project $P --quiet >/dev/null 2>&1; echo "deleted $(date -u +%T)"' EXIT
for i in $(seq 1 40); do gcloud compute ssh $name --project $P --zone $Z --quiet --command true -- -o ConnectTimeout=15 >/dev/null 2>&1 && break; sleep 10; done
for i in $(seq 1 5); do gcloud compute scp --project $P --zone $Z --quiet $D/job_rec_v100.sh $D/preflight_v100.py $D/release_record_v100.py $name:~/ >/dev/null 2>&1 && break; sleep 10; done
started=$(gcloud compute ssh $name --project $P --zone $Z --quiet --command "[ -s ~/job_rec_v100.sh ] && [ -s ~/preflight_v100.py ] && [ -s ~/release_record_v100.py ] || { echo nofiles; exit 1; }; V=$V GCS_BUCKET=$GCS_BUCKET REF=$REF HASH=$HASH VER=$VER LABEL=$LABEL KIND=$KIND CONFIGS=$CONFIGS NOLOOP=${NOLOOP:-} PANAMA_EXTRA=${PANAMA_EXTRA:-} TESTS=${TESTS:-0} setsid nohup bash ~/job_rec_v100.sh > ~/job.log 2>&1 < /dev/null & echo started" -- -o ConnectTimeout=30 < /dev/null 2>&1)
echo "$started" | tail -1
echo "$started" | grep -q "^started" || { echo "the job was not started on $name (the copy of the job files or the ssh session failed)"; exit 3; }
for i in $(seq 1 $(( ${MAXMIN:-180} * 2 ))); do
  gcloud storage ls $B/$V/logs/done_$LABEL >/dev/null 2>&1 && { echo "$(date -u +%T) done: $(gcloud storage cat $B/$V/logs/done_$LABEL 2>/dev/null)"; break; }
  [ $(( i % 10 )) = 0 ] && ! gcloud compute instances describe $name --zone $Z --project $P >/dev/null 2>&1 && { echo "$(date -u +%T) the instance is gone (preempted, or its run duration ended)"; break; }
  sleep 30; done
gcloud storage cat $B/$V/logs/rec_$LABEL.log 2>/dev/null | grep -E "PREFLIGHT|passed|failed|tests exit" | tail -4
# the marker read again if the read fails: an empty answer here would run a finished spot instance's record a second time
st=""; for t in 1 2 3; do st=$(gcloud storage cat $B/$V/logs/done_$LABEL 2>/dev/null); [ -n "$st" ] && break; sleep 5; done
case "$st" in DONE*) exit 0;; *FAILED*) exit 2;; *) exit 3;; esac
