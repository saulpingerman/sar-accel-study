"""Rows of the T-RS paper's preparation table (Table tab:prep) from results/trs_analyses/cloud/prep_summary.json.

    python3 trs_analyses/prep/prep_table.py      (from the repository root)
"""
import json
R='results/trs_analyses/cloud/'
s=json.load(open(R+'prep_summary.json'))
price={'cpu-c4d16':0.996,'gpu-l4':0.707,'gpu-a100':5.069,'gpu-h100':11.061,'tpu-v5e':1.200,'tpu-v6e':2.700}
cfg={'cpu-c4d16':'ffbp_cpu','gpu-l4':'ffbp_cuda32','gpu-a100':'ffbp_cuda32','gpu-h100':'ffbp_cuda32','tpu-v5e':'ffbp_tpu3','tpu-v6e':'ffbp_tpu3'}
name={'cpu-c4d16':'CPU','gpu-l4':'L4','gpu-a100':'A100','gpu-h100':'H100','tpu-v5e':'TPU v5e','tpu-v6e':'TPU v6e'}
rows=[]
for dev,c in cfg.items():
    p1=s[dev]['panama']['pass1'][c]; p2=s[dev]['panama']['pass2'][c]
    fresh=(p1['setup']+p1['first'])*price[dev]/3.6
    cached=(p2['setup']+p2['first'])*price[dev]/3.6
    rows.append((fresh,f"{name[dev]} & {p1['setup']:.2f} & {p1['first']:.2f} & {p1['run']:.2f} & {fresh:.2f} & {cached:.2f} \\\\", p1['record_run_s'], p1['run']))
for r in sorted(rows): print(r[1], '   run vs record', round((r[3]/r[2]-1)*100,1))
