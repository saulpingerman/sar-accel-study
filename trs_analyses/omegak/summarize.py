"""Collects the probe scores (results/trs_analyses/omegak/probes/*.json) into one summary JSON with, for every probe
and processor: Eq. 2 error of the distributed scene, the paper's phase and amplitude statistics and grade, the worst
point-target patch error, the largest change of 3 dB width and PSLR against the reference, and the largest peak
offset from the expected position. Adds the quadratic-phase model of the single-velocity error,
    error = 20 log10(phi_e) + 10 log10(var_w(t^2)),  phi_e = (pi / (2 lambda)) Omega^2 |dr| T^2,
with Omega^2 = GM / Rs^3, T the processed aperture time and var_w the variance of t^2 over the azimuth band
(t in [-1, 1]) weighted by the squared spectral weight (Hann window times the simulated sinc^2 pattern).
    python -I summarize.py <out.json>
"""
import glob, json, os, sys, datetime
import numpy as np

R = os.path.expandvars('$STUDY/results/trs_analyses/omegak/probes')
C, GM = 299792458.0, 3.986004418e14
out = dict(date=datetime.datetime.utcnow().isoformat() + 'Z', note=__doc__, probes={})
for f in sorted(glob.glob(f'{R}/*.json')):
    if f.endswith('.spec.json'):
        continue
    d = json.load(open(f))
    s, g = d['spec'], d['geometry']
    lam = C / s['fc']
    t = np.linspace(-1, 1, 20001)
    up = (s['D'] / 2) / (lam / s['La_phys'])
    w = (0.5 * (1 + np.cos(np.pi * t)) * np.sinc(up * t) ** 2) ** 2
    w /= w.sum()
    var = float(np.sum(w * t ** 4) - np.sum(w * t ** 2) ** 2)
    phi = np.pi / (2 * lam) * GM / s['Rs'] ** 3 * abs(s.get('dr', 0.0)) * g['aperture_s'] ** 2
    row = dict(track=s['track'], dr_m=s.get('dr', 0.0), squint_deg=s.get('squint_deg', 0.0), B_MHz=s['B'] / 1e6, D=s['D'],
               aperture_s=g['aperture_s'], prf=g['prf'], pulses=g['P'], Vs=g['Vs'], Vr_O=g['Vr_O'], Vr_C=g['Vr_C'],
               model_single_velocity=dict(phi_edge_rad=float(phi), error_db=float(20 * np.log10(phi) + 10 * np.log10(var)) if phi > 0 else None,
                                          var_t2=var),
               results={})
    for name, r in d['results'].items():
        tg = [x for x in r['targets'] if x and 'res_az' in x]
        row['results'][name] = dict(
            dist_error_db=r['dist_error_db'], phase_p99_deg=r['phase_p99_deg'], amp_p99_db=r['amp_p99_db'], grade=r['grade'],
            targets_error_db_max=r['targets_error_db_max'],
            res_az_change_pct_max=float(max(abs(x['res_az'] / x['ref_res_az'] - 1) for x in tg) * 100) if tg else None,
            res_rg_change_pct_max=float(max(abs(x['res_rg'] / x['ref_res_rg'] - 1) for x in tg) * 100) if tg else None,
            pslr_az_change_db_max=float(max(abs(x['pslr_az'] - x['ref_pslr_az']) for x in tg)) if tg else None,
            pslr_rg_change_db_max=float(max(abs(x['pslr_rg'] - x['ref_pslr_rg']) for x in tg)) if tg else None,
            ref_res_az_m=float(np.mean([x['ref_res_az'] for x in tg])) if tg else None,
            ref_res_rg_m=float(np.mean([x['ref_res_rg'] for x in tg])) if tg else None,
            peak_offset_az_m_max=float(max(abs(x['peak_vs_expected_az_m']) for x in tg)) if tg else None,
            peak_offset_rg_m_max=float(max(abs(x['peak_vs_expected_rg_m']) for x in tg)) if tg else None,
            seconds=r.get('seconds'))
    out['probes'][os.path.basename(f)[:-5]] = row
json.dump(out, open(sys.argv[1], 'w'), indent=1, default=float)
for k, row in out['probes'].items():
    m = row['model_single_velocity']['error_db']
    print(f"{k:20s} T {row['aperture_s']:.2f} dr {row['dr_m']:6.0f} sq {row['squint_deg']:3.1f} model {m if m is None else round(m, 1)}")
    for n, r in row['results'].items():
        print(f"   {n:18s} {r['dist_error_db']:7.2f} dB  ph {r['phase_p99_deg']:7.3f}  amp {r['amp_p99_db']:.4f}  g{r['grade']}  "
              f"pts {r['targets_error_db_max']:7.2f}  dres {r['res_az_change_pct_max']:.2f}%/{r['res_rg_change_pct_max']:.2f}%  "
              f"dpslr {r['pslr_az_change_db_max']:.2f}/{r['pslr_rg_change_db_max']:.2f}  off {r['peak_offset_az_m_max']:.4f}/{r['peak_offset_rg_m_max']:.4f} m")
