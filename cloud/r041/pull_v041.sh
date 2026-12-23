#!/usr/bin/env bash
# Copy the 0.4.1 release records from the bucket (prefix $V, Capella tags *$SFX; common_v041.sh) to this repository.
# Read-only on the bucket.
# DEST (default results/release_0_4_1) receives fastsar/timing/<scene>_<device>.json, the second L4 instance under
# fastsar/timing/l4_second_instance_v041/, fastsar/logs/*_v041.log, the metrics and region scores (post_v041.sh) and
# comparison/modes/all/<tag>/.
# PHASE=umbra (the Capella phase was not run) leaves the Capella tags out of the pull and of the count.
D=$(cd "$(dirname "$0")" && pwd); . $D/common_v041.sh
ROOT=$(cd $D/../.. && pwd); R=${DEST:-$ROOT/results/release_0_4_1}; case $R in /*) ;; *) R=$ROOT/$R;; esac
DEVS="cpu-c4d16 tpu-v5e tpu-v6e gpu-l4 gpu-a100 gpu-h100"; miss=0
mkdir -p $R/fastsar/timing/l4_second_instance_v041 $R/fastsar/logs $R/comparison/modes/all
for sc in panama melbourne iowa; do for L in $DEVS; do
  gcloud storage cp -q $B/$V/out/$sc/$L/timing.json $R/fastsar/timing/${sc}_$L.json 2>/dev/null || { echo "missing $sc $L"; miss=$((miss + 1)); }; done
  gcloud storage cp -q $B/${V}r/out/$sc/gpu-l4/timing.json $R/fastsar/timing/l4_second_instance_v041/${sc}_gpu-l4.json 2>/dev/null || { echo "missing $sc gpu-l4 (second instance)"; miss=$((miss + 1)); }; done
for L in $DEVS; do for k in rec tests install; do
  gcloud storage cp -q $B/$V/logs/${k}_$L.log $R/fastsar/logs/${k}_${L}_v041.log 2>/dev/null; done; done
gcloud storage cp -q $B/${V}r/logs/rec_gpu-l4.log $R/fastsar/logs/rec_gpu-l4_v041_second_instance.log 2>/dev/null
[ "${PHASE:-all}" = umbra ] || for k in sp2024 sp2025 ss2022 sm2021 sm2025; do for t in c${k}$SFX ${k}$SFX g${k}$SFX a${k}$SFX h${k}$SFX; do
  mkdir -p $R/comparison/modes/all/$t; gcloud storage cp -q "$B/oss/modes/$t/*.json" "$B/oss/modes/$t/*.log" $R/comparison/modes/all/$t/ 2>/dev/null || { echo "missing $t"; miss=$((miss + 1)); rmdir $R/comparison/modes/all/$t 2>/dev/null; }; done; done
# the metrics of every release image against the float64 reference, the region errors and the polar-format scores,
# from post_v041.sh
for f in panama_metrics.json melbourne_metrics.json iowa_metrics.json exact_regions.json pareto_regions_v3.json fastsar_pfa_scores_v3.json truth_proxy_v041.json; do
  gcloud storage cp -q $B/$V/results/$f $R/fastsar/$f 2>/dev/null || { echo "missing $f"; miss=$((miss + 1)); }; done
gcloud storage cp -q $B/$V/results/post.log $R/fastsar/logs/post_v041.log 2>/dev/null
# post_v041.sh writes the region scores of the FastSAR configurations only; the open-source configurations (MatX, the
# polar-format codes), scored once, are merged back from results/fastsar so that paper/figs.py can draw them
[ -s $R/fastsar/pareto_regions_v3.json ] && (cd $ROOT && python3 - "$R/fastsar/pareto_regions_v3.json" <<'PY'
import json, sys
p = sys.argv[1]; new = json.load(open(p))
old = json.load(open('results/fastsar/pareto_regions_v3.json'))
for k, v in old['configurations'].items(): new['configurations'].setdefault(k, v)
json.dump(new, open(p, 'w'), indent=1)
PY
)
echo "pulled into $R: $(ls $R/fastsar/timing/*.json 2>/dev/null | wc -l) Umbra records of 18, $(ls -d $R/comparison/modes/all/*/ 2>/dev/null | wc -l) Capella tags of $([ "${PHASE:-all}" = umbra ] && echo 0 || echo 25), $miss missing"
[ $miss = 0 ]
