"""One-time cost per configuration (device initialization, preparation, first call) from
results/trs_analyses/cloud/prep_summary.json.

    python3 trs_analyses/prep/prep_calc.py      (from the repository root)
"""
import json
R='results/trs_analyses/cloud/'
s=json.load(open(R+'prep_summary.json'))
price={'cpu-c4d16':0.996,'gpu-l4':0.707,'gpu-a100':5.069,'gpu-h100':11.061,'tpu-v5e':1.200,'tpu-v6e':2.700}
cfg={'cpu-c4d16':'ffbp_cpu','gpu-l4':'ffbp_cuda32','gpu-a100':'ffbp_cuda32','gpu-h100':'ffbp_cuda32','tpu-v5e':'ffbp_tpu3','tpu-v6e':'ffbp_tpu3'}
for dev,c in cfg.items():
    p1=s[dev]['panama']['pass1'][c]; p2=s[dev]['panama'].get('pass2',{}).get(c)
    once=(p1['setup']+p1['first'])*price[dev]/3.6
    once_i=(p1['init']+p1['setup']+p1['first'])*price[dev]/3.6
    warm=p1['run']*price[dev]/3.6
    line=f"{dev:10s} init {p1['init']:.2f} prep {p1['setup']:.2f} first {p1['first']:.2f} warm {p1['run']:.2f} rec_run {p1['record_run_s']} once {once:.2f} once+init {once_i:.2f} warmcost {warm:.2f}"
    if p2:
        once2=(p2['setup']+p2['first'])*price[dev]/3.6
        line+=f" | pass2 prep {p2['setup']:.2f} first {p2['first']:.2f} once {once2:.2f}"
    print(line)
# float16 and single-pass too
for dev,c in [('gpu-l4','ffbp_cuda16'),('gpu-a100','ffbp_cuda16'),('gpu-h100','ffbp_cuda16'),('tpu-v5e','ffbp_tpu1'),('tpu-v6e','ffbp_tpu1')]:
    p1=s[dev]['panama']['pass1'][c]
    print(dev,c,'once',round((p1['setup']+p1['first'])*price[dev]/3.6,2))
