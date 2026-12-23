#!/usr/bin/env bash
# One TPU VM running job_prep_tpu_trs.sh, from cloud/r041/launch_tpu_v041.sh:
# created on demand through the TPU API; the job carries the self-delete timer (tpu_guard_v041.sh: MAXMIN minutes
# after its start, surviving a reboot); this launcher deletes the VM at the done marker and on any exit, and deletes
# it at once if the job is not running twice in a row (no resume).
# env: LABEL (tpu-v5e | tpu-v6e), ACC (v5litepod-1 | v6e-1), TPUVER (v2-alpha-tpuv5-lite | v2-alpha-tpuv6e), ZONES,
#      CONFIGS, MAXMIN
# exit status: 0 done, 1 no VM, 2 the preflight failed, 3 no done marker
D=$(cd "$(dirname "$0")" && pwd); . $D/common_trs.sh
: "${LABEL:?}" "${ACC:?}" "${TPUVER:?}" "${ZONES:?}" "${CONFIGS:?}"
NAME=trs-$LABEL; CL=$D/create_$NAME.log; MAXMIN=${MAXMIN:-60}; DONE=$TB/logs/done_$LABEL
gcloud storage rm $DONE >/dev/null 2>&1
Z=""
for try in $(seq 1 ${TRIES:-40}); do for z in $ZONES; do
  if gcloud compute tpus tpu-vm create $NAME --zone $z --accelerator-type $ACC --version $TPUVER --project $P --labels study=sar,$LBL > $CL 2>&1; then Z=$z; break 2; fi
  grep -q "no more capacity\|RESOURCE_EXHAUSTED\|stockout\|Insufficient" $CL || echo "create failed in $z: $(tail -2 $CL | cut -c1-200)"
  gcloud compute tpus tpu-vm delete $NAME --zone $z --project $P --quiet > /dev/null 2>&1      # a refused create can leave a node behind
done; echo "$(date -u +%T) no capacity, retry $try"; sleep 120; done
[ -n "$Z" ] || { echo "no TPU VM after the retries"; exit 1; }
echo "created $NAME ($ACC) in $Z $(date -u +%T)"
trap 'gcloud compute tpus tpu-vm delete $NAME --zone $Z --project $P --quiet > /dev/null 2>&1; echo "deleted $(date -u +%T)"' EXIT
for i in $(seq 1 20); do timeout 120 gcloud compute tpus tpu-vm scp --project $P --zone $Z --quiet $D/job_prep_tpu_trs.sh $D/prep_record_trs.py $R041/tpu_guard_v041.sh $R041/preflight_v041.py $NAME:~/ > /dev/null 2>&1 && break; sleep 15; done
started=$(timeout 300 gcloud compute tpus tpu-vm ssh $NAME --project $P --zone $Z --quiet --command "[ -s ~/job_prep_tpu_trs.sh ] && [ -s ~/tpu_guard_v041.sh ] && [ -s ~/preflight_v041.py ] && [ -s ~/prep_record_trs.py ] || { echo nofiles; exit 1; }; GCS_BUCKET=$GCS_BUCKET REF=$REF HASH=$HASH VER=$VER LABEL=$LABEL CONFIGS=$CONFIGS NAME=$NAME ZONE=$Z MAXMIN=$MAXMIN setsid nohup bash ~/job_prep_tpu_trs.sh > ~/job_stdout.log 2>&1 < /dev/null & echo started" < /dev/null 2>&1)
echo "$started" | tail -1
echo "$started" | grep -q "^started" || { echo "the job was not started on $NAME"; exit 3; }
absent=0
for i in $(seq 1 $(( MAXMIN * 2 ))); do
  gcloud storage ls $DONE >/dev/null 2>&1 && { echo "$(date -u +%T) done: $(gcloud storage cat $DONE 2>/dev/null)"; break; }
  [ $(( i % 10 )) = 0 ] && ! gcloud compute tpus tpu-vm describe $NAME --zone $Z --project $P >/dev/null 2>&1 && { echo "$(date -u +%T) the TPU VM is gone"; break; }
  if [ $(( i % 20 )) = 0 ]; then
    st=$(timeout 90 gcloud compute tpus tpu-vm ssh $NAME --project $P --zone $Z --quiet --command "p=\$(cat ~/r030_job.pid 2>/dev/null); grep -qa job_prep_tpu /proc/\$p/cmdline 2>/dev/null && echo JOB_RUNNING || echo JOB_ABSENT" < /dev/null 2>/dev/null)
    case "$st" in *JOB_ABSENT*) absent=$(( absent + 1 )); echo "$(date -u +%T) the job is not running ($absent)"; [ $absent -ge 2 ] && break;; *JOB_RUNNING*) absent=0;; esac
  fi
  sleep 30; done
case "$(gcloud storage cat $DONE 2>/dev/null)" in DONE*) exit 0;; *FAILED*) exit 2;; *) exit 3;; esac
