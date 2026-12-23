#!/usr/bin/env bash
# GPU job 3 of the sweep (under run_gpu.sh): interleaved local timing of the fastest settings against the default.
D=$DATA
H=$STUDY/trs_analyses/sweep
O=$STUDY/results/trs_analyses/sweep
${PY:-python3} -I $H/timing_interleaved.py $D/panama.npz $O/timing_interleaved_local.json 5 \
  default,atten60,pmax50,pmax60,pmax65,pmax70,pmax75,pmax60_atten60,pmax70_atten50,pmax70_atten55,pmax70_atten60,f16_default,f16_pmax70,f16_pmax70_atten60
