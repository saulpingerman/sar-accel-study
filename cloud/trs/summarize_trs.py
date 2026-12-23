"""Summary of the records of cloud/trs/queue_trs.sh, pulled from the bucket into results/trs_analyses/cloud/:
  prep/<label>/<scene>.json        prep_record_trs.py per instance type and scene (pass1, pass2)
  modes/<tag>/fastsar_cuda.json    the Capella collections on g2-standard-16
Writes results/trs_analyses/cloud/prep_summary.json and capella_g2s16_summary.json and prints both.

    python3 -I cloud/trs/summarize_trs.py [--pull]
"""
import glob, json, os, re, subprocess, sys
D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(D, '..', '..'))
R = f'{ROOT}/results/trs_analyses/cloud'
B = 'gs://' + os.environ.get('GCS_BUCKET', 'set-GCS_BUCKET') + '/trs'
G = os.path.expanduser('~/google-cloud-sdk/bin/gcloud')
if '--pull' in sys.argv:
    for sub in ('prep', 'modes'):
        os.makedirs(f'{R}/{sub}', exist_ok=True)
        subprocess.run([G, 'storage', 'rsync', '-r', '-x', r'.*\.npz$', f'{B}/{sub}', f'{R}/{sub}'], check=False)
pr = json.load(open(f'{R}/prices_of_record.json'))
DEV = {'gpu-l4': 'L4', 'gpu-a100': 'A100', 'gpu-h100': 'H100', 'cpu-c4d16': 'CPU', 'tpu-v5e': 'TPU v5e', 'tpu-v6e': 'TPU v6e'}
summ = {'_meta': dict(source='results/trs_analyses/cloud/prep/<label>/<scene>.json (cloud/trs/prep_record_trs.py)',
                      fields='init: device initialization of the process; setup: the former\'s construction (polar format: none, '
                             'its geometry is inside every call: geo_first, geo_warm); first: the first call after it; run: the shorter of '
                             'two warm calls; pass2: a second process on the same instance, Panama only')}
for lab in DEV:
    for f in sorted(glob.glob(f'{R}/prep/{lab}*/*.json')):
        d = json.load(open(f))
        lab2 = os.path.basename(os.path.dirname(f))
        sc = os.path.basename(f)[:-5]
        for pas in ('pass1', 'pass2'):
            for c, r in d.get(pas, {}).items():
                geo = r.get('pfa_geometry_s') or {}
                row = dict(init=r['device_init_s'], setup=r['setup_s'], first=r['first_s'], run=r['run_s'], runs=r['runs'],
                           load=r['load_s'], geo_first=geo.get('first'), geo_warm=min([v for k, v in geo.items() if k.startswith('warm')], default=None),
                           setup_parts={k: round(v, 3) for k, v in r['setup_parts'].items()}, rss_gib=r['peak_rss_gib'],
                           jax_compile_s={k: round(v.get('/jax/core/compile/backend_compile_duration', 0.0), 3) for k, v in (r.get('jax_events') or {}).items()} or None,
                           jax_cache_hits={k: v.get('/jax/compilation_cache/cache_hits (count)', 0) for k, v in (r.get('jax_events') or {}).items()} or None,
                           caches_after={k: v.get('files') for k, v in r['caches_after'].items()})
                summ.setdefault(lab2, {}).setdefault(sc, {}).setdefault(pas, {})[c] = row
# the release records' times of the same configuration (results/release_0_4_1/fastsar/timing/<scene>_<label>.json)
TAG = {'ffbp_cpu': 'ffbp/fp32_cpp', 'ffbp_cuda32': 'ffbp/fp32_cuda', 'ffbp_cuda16': 'ffbp/f16_cuda', 'pfa': 'pfa/fp32_taps_corr',
       'ffbp_tpu3': 'ffbp/fp32_high_pallas2_direct', 'ffbp_tpu1': 'ffbp/fp32_fast_pallas2_direct', 'pfa_tpu': 'pfa/fp32_taps_corr'}
for lab, v in summ.items():
    if lab.startswith('_'):
        continue
    for sc, ps in v.items():
        tp = f'{ROOT}/results/release_0_4_1/fastsar/timing/{sc}_{lab}.json'
        rec = json.load(open(tp)) if os.path.exists(tp) else {}
        for c, r in ps.get('pass1', {}).items():
            t = rec.get(TAG[c])
            if t:
                r['record_run_s'], r['record_first_s'] = t['run_s'], t['first_s']
                r['run_vs_record_pct'] = 100 * (r['run'] / t['run_s'] - 1)
# one-time cost per process: device init + preparation + (first call - warm), on a fresh instance (Panama pass1, the
# first process of each configuration there), in a second process (Panama pass2) and for the later scenes (pass1)
one = {'_meta': dict(rule='one_time_s = init + setup + (first - run); totals per image: first-image total = init + setup + first',
                     source='results/trs_analyses/cloud/prep_summary.json')}
for lab, v in summ.items():
    if lab.startswith('_'):
        continue
    for sc, ps in v.items():
        for pas, cs in ps.items():
            for c, r in cs.items():
                key = 'fresh' if (sc == 'panama' and pas == 'pass1') else 'second_process' if pas == 'pass2' else f'{sc}_after_panama'
                one.setdefault(lab, {}).setdefault(c, {})[key] = dict(one_time_s=round(r['init'] + r['setup'] + r['first'] - r['run'], 2),
                    init_s=round(r['init'], 2), setup_s=round(r['setup'], 2), first_s=round(r['first'], 2), run_s=round(r['run'], 2),
                    first_image_total_s=round(r['init'] + r['setup'] + r['first'], 2))
json.dump(one, open(f'{R}/prep_onetime.json', 'w'), indent=1)
json.dump(summ, open(f'{R}/prep_summary.json', 'w'), indent=1)
for lab, v in summ.items():
    if lab.startswith('_'):
        continue
    for sc, ps in v.items():
        for pas, cs in ps.items():
            for c, r in cs.items():
                print(f"{lab:10s} {sc:9s} {pas} {c:12s} init {r['init']:6.2f} setup {r['setup']:6.2f} first {r['first']:6.2f} run {r['run']:6.2f}"
                      + (f" geo {r['geo_first']:.2f}/{r['geo_warm']:.2f}" if r['geo_first'] is not None else '')
                      + (f"  | record first {r['record_first_s']:.2f} run {r['record_run_s']:.2f} ({r['run_vs_record_pct']:+.1f}%)" if 'record_run_s' in r else ''))
# the Capella collections
cap = {'_meta': dict(source='results/trs_analyses/cloud/modes/g16<collection>/ (cloud/trs/job_modes_trs.sh, modes_strip_trs.py); '
                            'the g2-standard-32, A100 records: results/release_0_4_1/comparison/modes/all/{g,a}<collection>v041/',
                     price_g2s16=pr['g2-standard-16']['usd_per_hour'], price_g2s32=pr['g2-standard-32']['usd_per_hour'],
                     price_a100_record=pr['a2-ultragpu-1g']['usd_per_hour'], price_a100_paper=5.02)}
REC = f'{ROOT}/results/release_0_4_1/comparison/modes/all'
for c in ('sp2024', 'sp2025', 'ss2022', 'sm2021', 'sm2025'):
    p = f'{R}/modes/g16{c}/fastsar_cuda.json'
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    log = open(f'{R}/modes/g16{c}/strip_gpu.log').read() if os.path.exists(f'{R}/modes/g16{c}/strip_gpu.log') else ''
    m = re.search(r'Maximum resident set size \(kbytes\): (\d+)', log)
    ma = re.search(r'MemAvailable over the stage: minimum ([0-9.]+) GiB', log)
    g32 = json.load(open(f'{REC}/g{c}v041/fastsar_cuda.json'))
    a = json.load(open(f'{REC}/a{c}v041/fastsar_cuda.json'))
    l16 = cap['_meta']['price_g2s16'] * d['seconds'] / 3.6
    row = dict(seconds=d['seconds'], warm=d.get('warm_seconds'), setup_seconds=d.get('setup_seconds'),
               first_call_seconds=d.get('first_call_seconds'), first_call_only_seconds=d.get('first_call_only_seconds'),
               load_seconds=d['load_seconds'], full_speed=d['full_speed'], peak_rss_gib=d.get('peak_rss_gib'),
               time_v_max_rss_gib=int(m.group(1)) / 2 ** 20 if m else None, min_mem_available_gib=float(ma.group(1)) if ma else None,
               region_errors_db=[r['error_db'] for r in d.get('regions', {}).values()],
               g2s32_seconds=g32['seconds'], g2s32_first_call_seconds=g32['first_call_seconds'], a100_seconds=a['seconds'],
               usd_per_1000_l4_g2s16=l16, usd_per_1000_l4_g2s32=cap['_meta']['price_g2s32'] * g32['seconds'] / 3.6,
               usd_per_1000_a100_record=cap['_meta']['price_a100_record'] * a['seconds'] / 3.6,
               usd_per_1000_a100_paper=5.02 * a['seconds'] / 3.6)
    row['a100_vs_l4_g2s16_pct'] = 100 * (row['usd_per_1000_a100_record'] / l16 - 1)
    cap[c] = row
    print(c, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != 'warm'})
json.dump(cap, open(f'{R}/capella_g2s16_summary.json', 'w'), indent=1)
