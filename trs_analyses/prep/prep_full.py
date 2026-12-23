"""Rows of the T-RS supplement's table of preparation, first-call and warm times (Table tab:prepfull) from
results/trs_analyses/cloud/prep_summary.json.

    python3 trs_analyses/prep/prep_full.py      (from the repository root)
"""
import json
R='results/trs_analyses/cloud/'
s=json.load(open(R+'prep_summary.json'))
devs=[('cpu-c4d16','CPU',[('ffbp_cpu','Factorized, float32'),('pfa','Polar format')]),
      ('gpu-l4','L4',[('ffbp_cuda32','Factorized, float32'),('ffbp_cuda16','Factorized, float16 throughout'),('pfa','Polar format')]),
      ('gpu-a100','A100',[('ffbp_cuda32','Factorized, float32'),('ffbp_cuda16','Factorized, float16 throughout'),('pfa','Polar format')]),
      ('gpu-h100','H100',[('ffbp_cuda32','Factorized, float32'),('ffbp_cuda16','Factorized, float16 throughout'),('pfa','Polar format')]),
      ('tpu-v5e','TPU v5e',[('ffbp_tpu3','Factorized, three-pass'),('ffbp_tpu1','Factorized, single-pass'),('pfa_tpu','Polar format')]),
      ('tpu-v6e','TPU v6e',[('ffbp_tpu3','Factorized, three-pass'),('ffbp_tpu1','Factorized, single-pass'),('pfa_tpu','Polar format')])]
dev_rec=[]
for dev,name,cfgs in devs:
    for c,lab in cfgs:
        p1=s[dev]['panama']['pass1'][c]; p2=s[dev]['panama']['pass2'][c]
        io=s[dev]['iowa']['pass1'][c]
        newshape=io['first']-io['run']
        rr=p1.get('record_run_s'); dev_rec.append((p1['run']/rr-1)*100 if rr else None)
        prep = f"{p1['setup']:.2f}" if p1['setup']>0 else '-'
        print(f"{name} & {lab} & {p1['init']:.2f} & {prep} & {p1['first']:.2f} & {p1['run']:.2f} & {p2['first']:.2f} & {newshape:.2f} \\\\")
print('run vs record pct range', min(x for x in dev_rec if x is not None), max(x for x in dev_rec if x is not None))
