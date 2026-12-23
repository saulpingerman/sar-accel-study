#!/usr/bin/env bash
# job.sh (MatX sar_bp on Panama) on a GPU instance (MT, ACC, GPU; ZONES, PM, PM_AFTER optional), self-deleting.
P=${GCP_PROJECT:?set GCP_PROJECT to your Google Cloud project id}; B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; D=$(dirname "$0"); name=matx-$GPU; Z=""
gcloud storage rm $B/oss/matx/$GPU/done >/dev/null 2>&1
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d"}
for try in $(seq 1 60); do PMt=${PM:-}; [ -n "${PM_AFTER:-}" ] && [ $try -gt $PM_AFTER ] && PMt="--provisioning-model SPOT"; for z in $ZONES; do
  if gcloud compute instances create $name --project $P --zone $z --machine-type $MT $ACC $PMt \
      --maintenance-policy TERMINATE --image-family fastsar-gpu --image-project $P --boot-disk-size 150GB --boot-disk-type pd-balanced \
      --max-run-duration ${MAXMIN:-120}m --instance-termination-action DELETE --scopes cloud-platform --labels study=sar > $D/create.log 2>&1; then Z=$z; break 2; fi
done; echo "$(date -u +%T) no capacity, retry $try"; sleep 90; done
[ -n "$Z" ] || exit 1; echo "created $name in $Z $(date -u +%T)"
trap 'gcloud compute instances delete $name --zone $Z --project $P --quiet >/dev/null 2>&1; echo "deleted $(date -u +%T)"' EXIT
for i in $(seq 1 40); do gcloud compute ssh $name --project $P --zone $Z --quiet --command true -- -o ConnectTimeout=15 >/dev/null 2>&1 && break; sleep 10; done
gcloud compute scp --project $P --zone $Z --quiet $D/job.sh $name:~/ >/dev/null 2>&1
gcloud compute ssh $name --project $P --zone $Z --quiet --command "GCS_BUCKET=$GCS_BUCKET GPU=$GPU CONFIGS='$CONFIGS' DCONFIGS='${DCONFIGS:-}' setsid nohup bash ~/job.sh > ~/job.log 2>&1 < /dev/null & echo started" -- -o ConnectTimeout=30 < /dev/null 2>&1 | tail -1
for i in $(seq 1 240); do gcloud storage ls $B/oss/matx/$GPU/done >/dev/null 2>&1 && { echo "$(date -u +%T) done"; break; }; sleep 30; done
mkdir -p $D/out_$GPU && gcloud storage cp -q "$B/oss/matx/$GPU/*" $D/out_$GPU/ 2>/dev/null
