#!/usr/bin/env bash
# One TPU VM (ACC, TPUVER, ZONES) for the Umbra release records at FastSAR REF (commit HASH). Runs job_tpu_v050.sh,
# waits for its done marker, deletes the VM; the VM also deletes itself MAXMIN minutes after the job's first start (a
# TPU VM has no --max-run-duration; the job carries the timer, tpu_guard_v050.sh). On demand only.
# - the job starts itself again once after a reboot (tpu_guard_v050.sh), within the same deadline;
# - every 10 minutes this launcher asks the VM whether the job's process is still the job. If it is not, twice in a
#   row, it runs the VM's resume script (which starts the job only after a reboot and only once); if that does not
#   start it, the job has ended without a done marker and the VM is deleted (exit status 3) instead of idling;
# - the copy of the job files is repeated until it succeeds, and the job is not started without them.
# env: LABEL (tpu-v5e | tpu-v6e), ACC (v5litepod-1 | v6e-1), TPUVER (v2-alpha-tpuv5-lite | v2-alpha-tpuv6e), ZONES,
#      REF, HASH, VER (FastSAR version), V, CONFIGS, MAXMIN, TESTS, OVERWRITE
# exit status: 0 the job finished, 1 no VM or records already there, 2 its preflight failed (nothing was timed),
# 3 no done marker (VM lost, or the job ended or could not be started)
P=${GCP_PROJECT:?set GCP_PROJECT to your Google Cloud project id}; B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; D=$(cd "$(dirname "$0")" && pwd)
: "${LABEL:?}" "${ACC:?}" "${TPUVER:?}" "${ZONES:?}" "${REF:?}" "${HASH:?}" "${VER:?}" "${V:?}" "${CONFIGS:?}"
name=r050-$LABEL; CL=$D/create_${LABEL}_$V.log; MAXMIN=${MAXMIN:-150}
# us-east1-d and us-central1-b refuse a v6e create with a permission error (code 7): never in a v6e list
[ "$ACC" != v6e-1 ] || case " $ZONES " in *" us-east1-d "*|*" us-central1-b "*) echo "ZONES holds us-east1-d or us-central1-b, which refuse a v6e create (code 7): take them out"; exit 1;; esac
if [ "${OVERWRITE:-0}" != 1 ] && gcloud storage ls "$B/$V/out/*/$LABEL/timing.json" >/dev/null 2>&1; then
  echo "records exist under $B/$V/out/*/$LABEL/: choose another V, or OVERWRITE=1"; exit 1; fi
gcloud storage rm $B/$V/logs/done_$LABEL >/dev/null 2>&1
Z=""
for try in $(seq 1 60); do for z in $ZONES; do
  if gcloud compute tpus tpu-vm create $name --zone $z --accelerator-type $ACC --version $TPUVER --project $P --labels study=sar,${LBL:-rerecord=v050} > $CL 2>&1; then Z=$z; break 2; fi
  grep -q "no more capacity\|RESOURCE_EXHAUSTED\|stockout\|Insufficient" $CL || { echo "create failed in $z: $(tail -3 $CL)"; }
  gcloud compute tpus tpu-vm delete $name --zone $z --project $P --quiet > /dev/null 2>&1      # a refused create can leave a node behind
done; echo "$(date -u +%T) no capacity, retry $try"; sleep 120; done
[ -n "$Z" ] || { echo "no TPU after 60 rounds"; exit 1; }
echo "created $name ($ACC) in $Z $(date -u +%T)"
trap 'gcloud compute tpus tpu-vm delete $name --zone $Z --project $P --quiet > /dev/null 2>&1; echo "deleted $(date -u +%T)"' EXIT
for i in $(seq 1 20); do timeout 120 gcloud compute tpus tpu-vm scp --project $P --zone $Z --quiet $D/job_tpu_v050.sh $D/tpu_guard_v050.sh $D/preflight_v050.py $D/release_record_v050.py $name:~/ > /dev/null 2>&1 && break; sleep 15; done
started=$(timeout 300 gcloud compute tpus tpu-vm ssh $name --project $P --zone $Z --quiet --command "[ -s ~/job_tpu_v050.sh ] && [ -s ~/tpu_guard_v050.sh ] && [ -s ~/preflight_v050.py ] && [ -s ~/release_record_v050.py ] || { echo nofiles; exit 1; }; TESTS=${TESTS:-0} V=$V GCS_BUCKET=$GCS_BUCKET REF=$REF HASH=$HASH VER=$VER LABEL=$LABEL CONFIGS=$CONFIGS NAME=$name ZONE=$Z MAXMIN=$MAXMIN setsid nohup bash ~/job_tpu_v050.sh > ~/job.log 2>&1 < /dev/null & echo started" < /dev/null 2>&1)
echo "$started" | tail -1
echo "$started" | grep -q "^started" || { echo "the job was not started on $name (the copy of the job files or the ssh session failed)"; exit 3; }
absent=0
for i in $(seq 1 $(( MAXMIN * 2 ))); do
  gcloud storage ls $B/$V/logs/done_$LABEL >/dev/null 2>&1 && { echo "$(date -u +%T) done: $(gcloud storage cat $B/$V/logs/done_$LABEL 2>/dev/null)"; break; }
  [ $(( i % 10 )) = 0 ] && ! gcloud compute tpus tpu-vm describe $name --zone $Z --project $P >/dev/null 2>&1 && { echo "$(date -u +%T) the TPU VM is gone"; break; }
  if [ $(( i % 20 )) = 0 ]; then      # every 10 minutes: is the job's process still the job?
    st=$(timeout 90 gcloud compute tpus tpu-vm ssh $name --project $P --zone $Z --quiet --command "p=\$(cat ~/r030_job.pid 2>/dev/null); grep -qa job_tpu /proc/\$p/cmdline 2>/dev/null && echo JOB_RUNNING || echo JOB_ABSENT; uptime -s" < /dev/null 2>/dev/null | tr '\n' ' ')
    case "$st" in
    *JOB_RUNNING*) absent=0;;
    *JOB_ABSENT*) absent=$(( absent + 1 )); echo "$(date -u +%T) the job is not running on the VM (${st% })"
      if [ $absent -ge 2 ]; then
        r=$(timeout 420 gcloud compute tpus tpu-vm ssh $name --project $P --zone $Z --quiet --command "bash ~/r030_resume.sh" < /dev/null 2>/dev/null | tail -1)
        echo "$(date -u +%T) resume: ${r:-no answer}"
        case "$r" in RESUMED*) absent=0;; *) echo "the job ended without a done marker and was not started again: the VM is deleted"; break;; esac
      fi;;
    esac
  fi
  sleep 30; done
gcloud storage cat $B/$V/logs/rec_$LABEL.log 2>/dev/null | grep -E "PREFLIGHT|RESTARTED|passed|failed|tests exit" | tail -5
case "$(gcloud storage cat $B/$V/logs/done_$LABEL 2>/dev/null)" in DONE*) exit 0;; *FAILED*) exit 2;; *) exit 3;; esac
