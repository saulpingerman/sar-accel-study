"""Summary of the records of cloud/trs/queue_leg2_trs.sh: pulls gs://BUCKET/trs/l4leg2/ into results/trs_analyses/cloud/l4leg2/ (the three JSONs,
their logs, host_info.json, nvidia_smi.txt, the job's log) and prints the key times with the cost per thousand images
at the L4's price of record (g2-standard-4, US$0.70683 an hour; results/trs_analyses/cloud/prices_of_record.json).
Writes results/trs_analyses/cloud/l4leg2/summary.json.

    python3 -I cloud/trs/summarize_leg2_trs.py [--pull]
"""
import json, os, subprocess, sys
D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(D, '..', '..'))
R = f'{ROOT}/results/trs_analyses/cloud/l4leg2'
os.makedirs(R, exist_ok=True)
if '--pull' in sys.argv:
    subprocess.run([os.path.expanduser('~/google-cloud-sdk/bin/gcloud'), 'storage', 'rsync', 'gs://' + os.environ.get('GCS_BUCKET', 'set-GCS_BUCKET') + '/trs/l4leg2', R], check=False)
PRICE = json.load(open(f'{ROOT}/results/trs_analyses/cloud/prices_of_record.json'))['g2-standard-4']['usd_per_hour']
usd = lambda s: PRICE / 3600 * s * 1000 if s else None
out = dict(_meta=dict(price_usd_per_hour=PRICE, source='results/trs_analyses/cloud/l4leg2/{l4_sweep,pfacorr_l4,omegak_l4}.json',
                      cost='US$ per thousand images = price x seconds per image; sweep: the loop time (as the paper\'s cost '
                           'column) and the warm single image; pfacorr and omega-k: the warm single image'))
p = f'{R}/l4_sweep.json'
if os.path.exists(p):
    d = json.load(open(p)); out['sweep'] = {}
    for k, r in d.items():
        if k.startswith('_'):
            continue
        if 'error' in r:
            out['sweep'][k] = dict(error=r['error']); continue
        out['sweep'][k] = dict(setup_s=r['setup_s'], first_s=r['first_s'], run_s=r['run_s'], loop_s=r['stream']['s_per_image'],
                               images=r['stream']['images'], usd_per_1000_loop=usd(r['stream']['s_per_image']), usd_per_1000_run=usd(r['run_s']),
                               watts=r['stream']['monitor'].get('gpu_watts_mean'), predicted_error_db=r['plan'].get('predicted_error_db'))
p = f'{R}/pfacorr_l4.json'
if os.path.exists(p):
    d = json.load(open(p)); out['pfacorr'] = {k: dict(first_s=r['first_s'], run_s=r['run_s'], usd_per_1000_run=usd(r['run_s']),
                                                      time_over_released=r.get('time_over_released'), time_over_ffbp32=r.get('time_over_ffbp32'))
                                              for k, r in d['configs'].items()}
p = f'{R}/omegak_l4.json'
if os.path.exists(p):
    d = json.load(open(p)); out['omegak'] = dict(check=d.get('check'), runs=[])
    for r in d['runs']:
        out['omegak']['runs'].append(dict(algo=r.get('algo'), size=f"{r.get('pulses', '')}x{r.get('samples', '')}" if 'pulses' in r else r.get('size'),
                                          first_s=r.get('first_call_s'), seconds=r.get('seconds'), mpixel_per_s=r.get('mpixel_per_s'),
                                          usd_per_1000=usd(r.get('seconds')), peak_host_rss_gb=r.get('peak_host_rss_gb'), error=r.get('error')))
json.dump(out, open(f'{R}/summary.json', 'w'), indent=1)
for k, v in out.get('sweep', {}).items():
    print('sweep', k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
for k, v in out.get('pfacorr', {}).items():
    print('pfacorr', k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
if 'omegak' in out:
    print('omegak check', out['omegak']['check'])
    for v in out['omegak']['runs']:
        print('omegak', {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if b is not None})
