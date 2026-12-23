#!/usr/bin/env bash
# One CPU or GPU instance running one job, as cloud/r041/launch_rec_v041.sh does it:
# creates the instance on demand (PM="--provisioning-model SPOT" for the H100 only) with --max-run-duration MAXMIN
# minutes and --instance-termination-action DELETE, copies the job and its files, starts the job detached, waits for
# its done marker, deletes the instance (also on any exit of this launcher). The job deletes its own instance five
# minutes after its done marker if this launcher is gone.
# env: NAME (instance name), MT, ACC (accelerator type, empty for a CPU instance), IMG (fastsar-cpu | fastsar-gpu),
#      PM, ZONES, MAXMIN, JOB (file in this directory), FILES (more files to copy), JOBENV (VAR=value ... for the job),
#      DONE (gs:// path of the job's done marker), DISK (hyperdisk-balanced | pd-balanced; default by machine family)
# exit status: 0 done marker DONE, 1 no instance, 2 the job's preflight failed, 3 no done marker. "already exists" is retried: a
# create that stocks out while staging leaves the failed instance for a few seconds (g2-standard-16, 2026-12-16)
D=$(cd "$(dirname "$0")" && pwd); . $D/common_trs.sh
: "${NAME:?}" "${MT:?}" "${IMG:?}" "${MAXMIN:?}" "${JOB:?}" "${DONE:?}"
CL=$D/create_$NAME.log
gcloud storage rm $DONE >/dev/null 2>&1
ACCF=""; [ -n "${ACC:-}" ] && ACCF="--accelerator type=$ACC,count=1 --maintenance-policy TERMINATE ${EXTRA:-}"
case $MT in c4d-*) DT=${DISK:-hyperdisk-balanced};; *) DT=${DISK:-pd-balanced};; esac
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c"}; Z=""
for try in $(seq 1 ${TRIES:-40}); do for z in $ZONES; do
  if gcloud compute instances create $NAME --project $P --zone $z --machine-type $MT $ACCF --image-family $IMG --image-project $P \
     --boot-disk-size 150GB --boot-disk-type $DT ${PM:-} --max-run-duration ${MAXMIN}m --instance-termination-action DELETE \
     --scopes cloud-platform --labels study=sar,$LBL > $CL 2>&1; then Z=$z; break 2; fi
  grep -q "Invalid value\|PERMISSION" $CL && { echo "create error: $(grep -m1 -o 'message.*\|ERROR.*' $CL | cut -c1-240)"; exit 1; }
done; echo "$(date -u +%T) no capacity or quota, retry $try ($(grep -m1 -o 'Internal error\|ZONE_RESOURCE_POOL_EXHAUSTED\|QUOTA[A-Z_]*\|does not have enough resources' $CL))"; sleep 90; done
[ -n "$Z" ] || { echo "no instance after the retries"; exit 1; }
echo "created $NAME ($MT, ${PM:-on demand}) in $Z $(date -u +%T)"
trap 'gcloud compute instances delete $NAME --zone $Z --project $P --quiet >/dev/null 2>&1; echo "deleted $(date -u +%T)"' EXIT
for i in $(seq 1 40); do gcloud compute ssh $NAME --project $P --zone $Z --quiet --command true -- -o ConnectTimeout=15 >/dev/null 2>&1 && break; sleep 10; done
for i in $(seq 1 5); do gcloud compute scp --project $P --zone $Z --quiet $D/$JOB ${FILES:-} $NAME:~/ >/dev/null 2>&1 && break; sleep 10; done
started=$(gcloud compute ssh $NAME --project $P --zone $Z --quiet --command "[ -s ~/$JOB ] || { echo nofiles; exit 1; }; ${JOBENV:-} GCS_BUCKET=$GCS_BUCKET REF=$REF HASH=$HASH VER=$VER setsid nohup bash ~/$JOB > ~/job_stdout.log 2>&1 < /dev/null & echo started" -- -o ConnectTimeout=30 < /dev/null 2>&1)
echo "$started" | tail -1
echo "$started" | grep -q "^started" || { echo "the job was not started on $NAME"; exit 3; }
for i in $(seq 1 $(( MAXMIN * 2 ))); do
  gcloud storage ls $DONE >/dev/null 2>&1 && { echo "$(date -u +%T) done: $(gcloud storage cat $DONE 2>/dev/null)"; break; }
  [ $(( i % 10 )) = 0 ] && ! gcloud compute instances describe $NAME --zone $Z --project $P >/dev/null 2>&1 && { echo "$(date -u +%T) the instance is gone (preempted, or its run duration ended)"; break; }
  sleep 30; done
case "$(gcloud storage cat $DONE 2>/dev/null)" in DONE*) exit 0;; *FAILED*) exit 2;; *) exit 3;; esac
