#!/usr/bin/env bash
# GPU job 4 of the sweep (under run_gpu.sh): interleaved local timing of the remaining settings against the default.
D=$DATA
H=$STUDY/trs_analyses/sweep
O=$STUDY/results/trs_analyses/sweep
${PY:-python3} -I $H/timing_interleaved.py $D/panama.npz $O/timing_interleaved_local_b.json 4 \
  default,atten30,atten40,atten50,atten55,atten80,atten90,pmax30,pmax80,pmax70_atten80,T16,levels4,final_fp32
