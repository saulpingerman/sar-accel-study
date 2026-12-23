"""Builds results/trs_analyses/omegak/summary.json: the probe summary (summarize.py's content), the real-data scores
(real/*.json, condensed), the local timings (timing/*.json, condensed) and the analysis notes (notes.json, written by
hand: method, results, caveats).
    python -I final_summary.py
"""
import glob, json, os, subprocess, sys, datetime

R = os.path.expandvars('$STUDY/results/trs_analyses/omegak')
here = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, '-I', os.path.join(here, 'summarize.py'), f'{R}/probes_summary.json'], check=True,
               capture_output=True)
out = dict(date=datetime.datetime.utcnow().isoformat() + 'Z', fastsar='0.4.1',
           probes=json.load(open(f'{R}/probes_summary.json'))['probes'], real={}, timing={})
for f in sorted(glob.glob(f'{R}/real/*.json')):
    d = json.load(open(f))
    out['real'][os.path.basename(f)[:-5]] = dict(
        source=d['source'], collection={k: d['collection'][k] for k in ('P', 'K', 'prf', 'Vs', 'Vr_O', 'aperture_s', 'graze_deg',
                                                                         'sin_s', 'track_fit_residual_m', 'pulse_time_dev_s')},
        patches={t: dict(offset_m=p['info']['offset_m'], Vr_C=p['info']['Vr_C'],
                         results={n: dict(error_db=r['error_db'], phase_p99_deg=r['phase_p99_deg'], amp_p99_db=r['amp_p99_db'],
                                          grade=r['grade'], seconds=r['seconds'],
                                          peaks=[dict(peak_over_median_db=t2.get('peak_over_median_db'), error_db=t2.get('error_db'),
                                                      res_az=t2.get('res_az'), ref_res_az=t2.get('ref_res_az'), res_rg=t2.get('res_rg'),
                                                      ref_res_rg=t2.get('ref_res_rg'), pslr_az=t2.get('pslr_az'), ref_pslr_az=t2.get('ref_pslr_az'),
                                                      pslr_rg=t2.get('pslr_rg'), ref_pslr_rg=t2.get('ref_pslr_rg'),
                                                      peak_phase_err_deg=t2.get('peak_phase_err_deg')) for t2 in r['targets']])
                                  for n, r in p['results'].items()})
                 for t, p in d['patches'].items()})
for f in sorted(glob.glob(f'{R}/timing/*.json')):
    d = json.load(open(f))
    out['timing'][os.path.basename(f)[:-5]] = dict(
        device=d.get('device', {}).get('nvidia_smi'), backend=d.get('device', {}).get('jax_backend'), check=d.get('check'),
        runs=[{k: r.get(k) for k in ('algo', 'pulses', 'samples', 'pixels', 'seconds', 'mpixel_per_s', 'peak_host_rss_gb', 'error')}
              for r in d['runs']])
if os.path.exists(f'{R}/notes.json'):
    out['notes'] = json.load(open(f'{R}/notes.json'))
json.dump(out, open(f'{R}/summary.json', 'w'), indent=1, default=float)
print('wrote', f'{R}/summary.json')
