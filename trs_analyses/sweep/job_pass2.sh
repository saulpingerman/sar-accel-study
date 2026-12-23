#!/usr/bin/env bash
# GPU job 2 of the sweep (under run_gpu.sh): the cloud timing script's default list on a small crop
# (test), then the local sweep over the combinations, the refinements and float16 at the wide passband.
set -u
D=$DATA
H=$STUDY/trs_analyses/sweep
O=$STUDY/results/trs_analyses/sweep
PY="${PY:-python3} -I"
echo "== croptest2 $(date -u +%FT%TZ)"
$PY $H/l4_timing_sweep.py --npz $D/panama.npz --fastsar $FASTSAR_SRC --out $O/l4_timing_sweep_croptest_local.json \
    --crop 4096,1024,1024 --loop-seconds 1 --min-images 2
echo "== batch 3 $(date -u +%FT%TZ)"
$PY $H/sweep_local.py $D/panama.npz $D/bp_numba_fp64.npy $O/sweep_local.json $D/trs_analyses/sweep/crops \
    atten55,pmax65,pmax75,levels2,pmax60_atten60,pmax70_atten50,pmax70_atten55,pmax70_atten60,pmax70_atten80,f16_pmax70,f16_pmax70_atten60
echo "== end $(date -u +%FT%TZ)"
