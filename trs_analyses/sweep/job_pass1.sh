#!/usr/bin/env bash
# GPU job 1 of the sweep (under run_gpu.sh): the cloud timing script on a small crop (test), then the
# local sweep over the attenuation, final-stage and float16 settings, then over passband fraction, tile size and levels.
set -u
D=$DATA
H=$STUDY/trs_analyses/sweep
O=$STUDY/results/trs_analyses/sweep
PY="${PY:-python3} -I"
echo "== croptest $(date -u +%FT%TZ)"
$PY $H/l4_timing_sweep.py --npz $D/panama.npz --fastsar $FASTSAR_SRC --out $O/l4_timing_sweep_croptest_local.json \
    --crop 4096,1024,1024 --loop-seconds 2 --min-images 2 --settings default,atten50,T16,T64,levels4,T64_levels2,final_fp32,f16_default,pmax70
echo "== batch 1 $(date -u +%FT%TZ)"
$PY $H/sweep_local.py $D/panama.npz $D/bp_numba_fp64.npy $O/sweep_local.json $D/trs_analyses/sweep/crops \
    default,atten30,atten40,atten50,atten60,atten80,atten90,final_fp32,f16_default
echo "== batch 2 $(date -u +%FT%TZ)"
$PY $H/sweep_local.py $D/panama.npz $D/bp_numba_fp64.npy $O/sweep_local.json $D/trs_analyses/sweep/crops \
    pmax30,pmax50,pmax60,pmax70,pmax80,T16,T64,levels4,T64_levels2
echo "== end $(date -u +%FT%TZ)"
