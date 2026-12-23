"""Scores of one probe against its float64 reference: Eq. 2 error of the 256 x 256 distributed-scene block (one complex
least-squares gain), the paper's phase and amplitude statistics on it, and for each point target a 64 x 64 patch
error and fastsar.quality.point_target metrics (3 dB width, PSLR, ISLR, peak position) of the image and of the
reference, with the peak's offset from the target's expected pixel.
    python -I score.py <probe.npz> <ref.npz> <out.json>
"""
import os, sys, json, datetime
sys.path.insert(0, os.environ['FASTSAR_SRC'])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fastsar.quality import point_target
import omk_lib as L

z, zr = np.load(sys.argv[1]), np.load(sys.argv[2])
rec = json.loads(str(z['rec']))
meta = json.loads(str(zr['meta']))
Hh = 32
out = dict(probe=os.path.basename(sys.argv[1]), spec=rec['spec'], fastsar=rec['fastsar'], date_probe=rec['date'],
           date_score=datetime.datetime.utcnow().isoformat() + 'Z', reference=dict(up=meta['up'], seconds=meta['seconds']),
           geometry={k: rec[k] for k in ('P', 'K', 'N', 'df', 'fs', 'prf', 'Vs', 'Vr_O', 'eta0_O', 'r0_O', 'Vr_C', 'eta0_C',
                                          'r_C', 'graze_deg', 'aperture_s', 'n_scatterers', 'period')},
           device='CPU (AMD, 16 threads): JAX float32 for omega-k and RDA, C++ float32 for factorized backprojection',
           results={})


def score(img_pts, img_dist, ref_pts, ref_dist, tij, d_az, d_rg):
    r = dict(dist_error_db=L.err_db(img_dist, ref_dist), **L.thresholds(img_dist, ref_dist), targets=[])
    for (ti, tj) in tij:
        i, j = int(round(ti)), int(round(tj))
        a = img_pts[i - Hh:i + Hh, j - Hh:j + Hh]
        b = ref_pts[i - Hh:i + Hh, j - Hh:j + Hh]
        if a.shape != (2 * Hh, 2 * Hh):
            r['targets'].append(None)
            continue
        e = L.err_db(a, b)
        try:
            m = point_target(a, (Hh, Hh), d_az, d_rg, half=24)
            mr = point_target(b, (Hh, Hh), d_az, d_rg, half=24)
        except Exception as ex:          # noqa: BLE001
            r['targets'].append(dict(error_db=e, note=str(ex)))
            continue
        r['targets'].append(dict(error_db=e, res_az=m['res_az'], res_rg=m['res_rg'], pslr_az=m['pslr_az'], pslr_rg=m['pslr_rg'],
                                 islr_2d=m['islr_2d'], ref_res_az=mr['res_az'], ref_res_rg=mr['res_rg'], ref_pslr_az=mr['pslr_az'],
                                 ref_pslr_rg=mr['pslr_rg'], ref_islr_2d=mr['islr_2d'],
                                 shift_vs_ref_az_m=(m['i'] - mr['i']) * d_az, shift_vs_ref_rg_m=(m['j'] - mr['j']) * d_rg,
                                 peak_vs_expected_az_m=(m['i'] + i - Hh - ti) * d_az,
                                 peak_vs_expected_rg_m=(m['j'] + j - Hh - tj) * d_rg,
                                 peak_ratio=m['peak'] / mr['peak']))
    errs = [t['error_db'] for t in r['targets'] if t]
    r['targets_error_db_max'] = max(errs) if errs else None
    return r


for key in [k for k in z.files if k.endswith('_pts1') or k.endswith('_pts2')]:
    var, m = key.rsplit('_', 1)
    algs = ['ffbp'] if var == 'ffbp' else ['omegak', 'rda']
    info = rec[var]
    for alg in algs:
        ip, idd = (z['ffbp_pts'], z['ffbp_dist']) if var == 'ffbp' else (z[f'{var}_{alg}_pts'], z[f'{var}_{alg}_dist'])
        res = score(ip, idd, zr[f'{key}_pts'], zr[f'{key}_dist'], info['targets_ij'], info['d_az'], info['d_rg'])
        name = 'ffbp' if var == 'ffbp' else f'{alg}_{var}_{"M1" if m == "pts1" else "M2"}'
        res['seconds'] = info.get('seconds')
        out['results'][name] = res
        tg = [t for t in res['targets'] if t]
        print(f'{name:22s} dist {res["dist_error_db"]:7.2f} dB  phase p99 {res["phase_p99_deg"]:7.3f} deg  amp p99 '
              f'{res["amp_p99_db"]:.4f} dB  grade {res["grade"]}  targets max {res["targets_error_db_max"]:7.2f} dB  '
              f'res_az {np.mean([t.get("res_az", np.nan) for t in tg]):.3f} ({np.mean([t.get("ref_res_az", np.nan) for t in tg]):.3f}) '
              f'pos az {np.max(np.abs([t.get("peak_vs_expected_az_m", np.nan) for t in tg])):.4f} rg '
              f'{np.max(np.abs([t.get("peak_vs_expected_rg_m", np.nan) for t in tg])):.4f} m')
json.dump(out, open(sys.argv[3], 'w'), indent=1, default=float)
