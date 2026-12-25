#!/usr/bin/env bash
# After the six Umbra record jobs (done markers under gs://BUCKET/$V/logs): on a c4d-highmem-16 at REF, exact
# backprojection on the Panama regions (oss/exact_regions.py, timed first, machine idle), the region errors
# (oss/region_errors.py), the polar-format region scores (oss/pfa_region_scores.py), and the metrics of every release
# image against the float64 reference (metrics.py, on the bucket as v2_metrics.py), with crops. About 20 minutes; the
# instance deletes itself after POST_MAXMIN minutes at most (120).
# The scoring scripts are read from gs://BUCKET/$V/scripts/. If they are not there, they are copied from an earlier
# release's prefix (SCRIPTS_FROM, default $OLDV) before anything else; ossrec.tgz there holds results/comparison.
# The TPU directories hold a second polar-format image (pfa_fp32_taps_corr_auto.npy, backend='auto', which forms on the
# VM's host); the metrics score it as a row of its own and nothing else reads it.
# truth_proxy_v100.py scores the CPU's and the TPUs' factorized Panama images, and the polar-format images of every
# device, on the three regions against exact backprojection (results/truth_proxy_v100.json).
# LABELS (default: all six) lists the devices whose done markers are awaited and whose images are scored.
#   bash cloud/r100/post_v100.sh > q_post_v100.log 2>&1
D=$(cd "$(dirname "$0")" && pwd); . $D/common_v100.sh
name=r100-post; LABELS=${LABELS:-"cpu-c4d16 gpu-l4 tpu-v6e tpu-v5e gpu-a100 gpu-h100"}; SCRIPTS_FROM=${SCRIPTS_FROM:-$OLDV}; POST_MAXMIN=${POST_MAXMIN:-120}
NEED="exact_regions.py region_errors.py pfa_region_scores.py v2_metrics.py ossrec.tgz"
staged() { local f; for f in $NEED; do gcloud storage ls $B/$V/scripts/$f >/dev/null 2>&1 || return 1; done; }
if ! staged; then
  echo "post: staging the scoring scripts from $B/$SCRIPTS_FROM/scripts/"
  gcloud storage cp "$B/$SCRIPTS_FROM/scripts/*" $B/$V/scripts/ >/dev/null 2>&1
  staged || { echo "the scoring scripts ($NEED) are not all under $B/$V/scripts/ and could not be copied from $B/$SCRIPTS_FROM/scripts/"; exit 1; }
fi
echo "post: FastSAR $REF = $HASH, prefix $V, waiting for: $LABELS"
for L in $LABELS; do until gcloud storage cat $B/$V/logs/done_$L 2>/dev/null | grep -q DONE; do
  gcloud storage cat $B/$V/logs/done_$L 2>/dev/null | grep -q FAILED && { echo "$L: PREFLIGHT FAILED, no post run"; exit 1; }; sleep 120; done; done
Z=""; for try in $(seq 1 40); do for z in ${POST_ZONES:-us-central1-a us-central1-b us-central1-c us-east1-b us-east4-a us-east4-c}; do
  if gcloud compute instances create $name --project $P --zone $z --machine-type c4d-highmem-16 --image-family fastsar-cpu --image-project $P \
     --boot-disk-size 300GB --boot-disk-type hyperdisk-balanced --max-run-duration ${POST_MAXMIN}m --instance-termination-action DELETE --scopes cloud-platform --labels study=sar,$LBL > $D/post_create.log 2>&1; then Z=$z; break 2; fi
  # a create that answers failure can still make the instance: delete what it left in this zone before trying the next
  gcloud compute instances describe $name --zone $z --project $P >/dev/null 2>&1 && \
    { echo "$(date -u +%T) a failed create left $name in $z: deleted"; gcloud compute instances delete $name --zone $z --project $P --quiet >/dev/null 2>&1; }
done; sleep 60; done
[ -n "$Z" ] || { echo "no instance for the post run"; exit 1; }; echo "created in $Z $(date -u +%T)"
trap 'gcloud compute instances delete $name --zone $Z --project $P --quiet >/dev/null 2>&1; echo "deleted $(date -u +%T)"' EXIT
for i in $(seq 1 40); do gcloud compute ssh $name --project $P --zone $Z --quiet --command true -- -o ConnectTimeout=15 >/dev/null 2>&1 && break; sleep 10; done
for i in $(seq 1 5); do gcloud compute scp --project $P --zone $Z --quiet $D/preflight_v100.py $D/truth_proxy_v100.py $D/../../results/fastsar/truth64/score_truth64.json $name:~/ >/dev/null 2>&1 && break; sleep 10; done
gcloud compute ssh $name --project $P --zone $Z --quiet --command "B=$B; V=$V; PY=/opt/fastsar/env/bin/python; sudo mkdir -p /data && sudo chown \$USER /data; cd /data
export FASTSAR_KERNELS=native
git clone -q --depth 1 -b $REF https://github.com/saulpingerman/FastSAR.git && \$PY -m pip install -q --no-deps -e FastSAR > install.log 2>&1
(cd FastSAR && git log -1 --format='FastSAR %H %ci') > post.log
\$PY ~/preflight_v100.py check $HASH $VER cpu /data/FastSAR >> post.log 2>&1 || { tail -3 post.log; gcloud storage cp post.log \$B/\$V/results/post.log >/dev/null 2>&1; echo POSTFAILED; exit 1; }
gcloud storage cp \"\$B/\$V/scripts/*\" . >/dev/null 2>&1; mkdir -p rec && tar xzf ossrec.tgz -C rec
mkdir -p panama/ref; gcloud storage cp \$B/v2/out/panama/ref/bp_numba_fp64.npy panama/ref/ >/dev/null 2>&1; gcloud storage cp \$B/v2/data/panama.npz . >/dev/null 2>&1
export OMP_NUM_THREADS=\$(nproc)
\$PY -I exact_regions.py panama.npz panama/ref/bp_numba_fp64.npy exact_regions.json >> post.log 2>&1
# the factorized Panama images of the CPU and the TPUs and the polar-format ones of every device on the three regions,
# against exact backprojection
A=''; for x in cpu-c4d16/ffbp_fp32_cpp tpu-v5e/ffbp_fp32_high_pallas2_direct tpu-v5e/ffbp_fp32_fast_pallas2_direct tpu-v6e/ffbp_fp32_high_pallas2_direct tpu-v6e/ffbp_fp32_fast_pallas2_direct cpu-c4d16/pfa_fp32_taps_corr gpu-l4/pfa_fp32_taps_corr gpu-a100/pfa_fp32_taps_corr gpu-h100/pfa_fp32_taps_corr tpu-v5e/pfa_fp32_taps_corr tpu-v6e/pfa_fp32_taps_corr; do
  case \" $LABELS \" in *\" \${x%/*} \"*) mkdir -p tp/\${x%/*}; gcloud storage cp \$B/\$V/out/panama/\$x.npy tp/\${x%/*}/ >/dev/null 2>&1 && A=\"\$A \${x%/*}=tp/\$x.npy\";; esac; done
[ -n \"\$A\" ] && \$PY -I ~/truth_proxy_v100.py panama.npz ~/score_truth64.json truth_proxy_v100.json \$A >> post.log 2>&1; rm -rf tp panama.npz
mkdir -p tmp; \$PY -I region_errors.py panama/ref/bp_numba_fp64.npy tmp \$B/\$V/out/panama rec pareto_regions_v3.json >> post.log 2>&1
gcloud storage cp \$B/\$V/out/panama/cpu-c4d16/pfa_fp32_taps_corr.npy tmp/pfa.npy >/dev/null 2>&1; \$PY -I pfa_region_scores.py tmp/pfa.npy panama/ref/bp_numba_fp64.npy fastsar_pfa_scores_v3.json >> post.log 2>&1; rm tmp/pfa.npy
gcloud storage cp exact_regions.json pareto_regions_v3.json fastsar_pfa_scores_v3.json truth_proxy_v100.json post.log \$B/\$V/results/ >/dev/null 2>&1
for sc in panama melbourne iowa; do
  mkdir -p \$sc/ref; [ -f \$sc/ref/bp_numba_fp64.npy ] || gcloud storage cp \$B/v2/out/\$sc/ref/bp_numba_fp64.npy \$sc/ref/ >/dev/null 2>&1
  T=''
  for L in $LABELS; do mkdir -p \$sc/\$L; gcloud storage cp \"\$B/\$V/out/\$sc/\$L/*\" \$sc/\$L/ >/dev/null 2>&1; T=\"\$T,\$sc/\$L\"; done
  C=''; [ \$sc = panama ] && C='locks:3400,6700,512,512;port:9500,1150,512,512;ships:6400,2650,512,512;corner:11400,8000,512,512'
  \$PY v2_metrics.py --ref \$sc/ref --test \${T#,} --out \${sc}_metrics.json --scene \$sc --figs figs --crops \"\$C\" > metrics_\$sc.log 2>&1
  tail -40 metrics_\$sc.log
  gcloud storage cp \${sc}_metrics.json \$B/\$V/results/ >/dev/null 2>&1; gcloud storage cp metrics_\$sc.log \$B/\$V/logs/ >/dev/null 2>&1
  rm -rf \$sc; done
gcloud storage cp -r figs \$B/\$V/results/ >/dev/null 2>&1; echo POSTDONE" -- -o ConnectTimeout=30 -o ServerAliveInterval=60 2>&1 | tail -150
for f in exact_regions.json pareto_regions_v3.json fastsar_pfa_scores_v3.json truth_proxy_v100.json panama_metrics.json melbourne_metrics.json iowa_metrics.json; do
  gcloud storage ls $B/$V/results/$f >/dev/null 2>&1 || echo "post: MISSING $B/$V/results/$f"; done
