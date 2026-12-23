#!/usr/bin/env bash
# L4 timings of the plan sweep, corrected polar format and omega-k, and the TPU point targets. One PART per call:
#   GCP_PROJECT=... GCS_BUCKET=... PART=l4 bash cloud/trs/queue_leg2_trs.sh > cloud/trs/q_leg2_l4.log 2>&1
# Parts:
#   l4      one g2-standard-4 with an L4, on demand, us-central1 first (the bucket's region): job_l4leg2_trs.sh runs the
#           sweep, corrected polar format and omega-k timing scripts one after the other; self-deletes after 150 min
#   points  one TPU VM (v5e, else v6e), on demand: job_points_tpu_trs.sh runs trs_analyses/points/tpu_points.sh;
#           self-deletes 45 min after the job's start
D=$(cd "$(dirname "$0")" && pwd); . $D/common_trs.sh
A=$(cd "$D/../../trs_analyses" && pwd)
: "${PART:?PART=l4 | points}"
echo "trs leg 2 $PART: FastSAR $REF = $HASH, $(date -u +%FT%TZ)"
SW=default,atten60,atten80,pmax60,pmax65,pmax70,pmax70_atten55,pmax70_atten60,pmax70_atten80,f16_default,f16_pmax70,f16_pmax70_atten60
case $PART in
l4)
  NAME=trs-l4leg2 MT=g2-standard-4 ACC=nvidia-l4 IMG=fastsar-gpu PM="" MAXMIN=150 \
    ZONES="${ZONES:-us-central1-a us-central1-b us-central1-c us-east1-b us-east1-c us-east1-d us-east4-a us-east4-c us-west1-a us-west1-b}" \
    JOB=job_l4leg2_trs.sh DONE=$TB/logs/done_l4leg2 JOBENV="SWEEP_SETTINGS=$SW" \
    FILES="$R041/preflight_v041.py $A/sweep/l4_timing_sweep.py $A/pfacorr/time_subimage_pfa_l4.py $A/omegak/timing_l4.py" \
    bash $D/launch_vm_trs.sh;;
points)
  LABEL=tpu-points ACC=${ACC:-v5litepod-1} TPUVER=${TPUVER:-v2-alpha-tpuv5-lite} ZONES="${ZONES:-us-central1-a us-west4-a us-south1-a}" \
    JOB=job_points_tpu_trs.sh MAXMIN=45 \
    FILES="$A/points/tpu_points.sh $A/points/sim_points.py $A/points/form_chips.py $D/../../results/trs_analyses/points/points_sim.json" \
    bash $D/launch_tpu_job_trs.sh;;
*) echo "unknown PART $PART"; exit 1;;
esac
echo "trs leg 2 $PART end $(date -u +%T)"
