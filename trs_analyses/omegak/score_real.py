"""Scores of realdata.py: for each patch and processor, the Eq. 2 error of the 512 x 512 block against the float64
reference at the same pixels (one complex least-squares gain), the paper's phase and amplitude statistics, and the
point-target metrics (fastsar.quality.point_target) of the brightest isolated peaks of the reference (up to 6 per
grid: local maxima at least 40 pixels apart and 24 pixels from the block edge, at least 15 dB above the block's
median amplitude), for the image and for the reference.
    python -I score_real.py <real.npz> <ref.npz> <out.json>
"""
import os, sys, json, datetime
sys.path.insert(0, os.environ['FASTSAR_SRC'])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.ndimage import maximum_filter
from fastsar.quality import point_target
import omk_lib as L

z, zr = np.load(sys.argv[1]), np.load(sys.argv[2])
rec = json.loads(str(z['rec']))
meta = json.loads(str(zr['meta']))
out = dict(source=rec['cphd'], fastsar=rec['fastsar'], date=datetime.datetime.utcnow().isoformat() + 'Z',
           device='CPU (AMD, 16 threads): JAX float32 for omega-k and RDA, C++ float32 for factorized backprojection',
           reference=dict(up=meta['up'], seconds=meta['seconds']),
           collection={k: rec[k] for k in rec if k not in ('patches', 'spec')}, patches={})
Hh = 32


def peaks(ref, n=6, sep=40, edge=Hh + 8):
    a = np.abs(ref)
    mx = maximum_filter(a, size=sep)
    cand = np.argwhere((a == mx) & (a > 10 ** (15 / 20) * np.median(a)))
    cand = [tuple(c) for c in cand if edge <= c[0] < a.shape[0] - edge and edge <= c[1] < a.shape[1] - edge]
    cand.sort(key=lambda c: -a[c])
    return cand[:n]


for tag, pr in rec['patches'].items():
    res = {}
    for var in [v for v in ('global', 'block') if v in pr] + ['ffbp']:
        key = f'{tag}_{var}_pts1'
        ref = zr[f'{key}_dist']
        algs = ['omegak', 'rda'] if var != 'ffbp' else ['ffbp']
        d_az, d_rg = pr[var]['d_az'], pr[var]['d_rg']
        pk = peaks(ref)
        for alg in algs:
            img = z[f'{tag}_{var}_{alg}'] if var != 'ffbp' else z[f'{tag}_ffbp']
            r = dict(error_db=L.err_db(img, ref), **L.thresholds(img, ref), seconds=pr[var]['seconds'] if var == 'ffbp' else pr[var]['seconds'][alg],
                     targets=[])
            g = L.lsgain(img, ref)
            for (i, j) in pk:
                a, b = img[i - Hh:i + Hh, j - Hh:j + Hh], ref[i - Hh:i + Hh, j - Hh:j + Hh]
                try:
                    m = point_target(a, (Hh, Hh), d_az, d_rg, half=24)
                    mr = point_target(b, (Hh, Hh), d_az, d_rg, half=24)
                except Exception as ex:          # noqa: BLE001
                    r['targets'].append(dict(ij=[int(i), int(j)], note=str(ex)))
                    continue
                r['targets'].append(dict(ij=[int(i), int(j)], peak_over_median_db=float(20 * np.log10(np.abs(ref[i, j]) / np.median(np.abs(ref)))),
                                         error_db=L.err_db(a, b, g), res_az=m['res_az'], res_rg=m['res_rg'], ref_res_az=mr['res_az'],
                                         ref_res_rg=mr['res_rg'], pslr_az=m['pslr_az'], pslr_rg=m['pslr_rg'], ref_pslr_az=mr['pslr_az'],
                                         ref_pslr_rg=mr['pslr_rg'], shift_az_m=(m['i'] - mr['i']) * d_az, shift_rg_m=(m['j'] - mr['j']) * d_rg,
                                         peak_phase_err_deg=float(np.degrees(np.angle(g * img[i, j] * np.conj(ref[i, j]))))))
            name = alg if var == 'ffbp' else f'{alg}_{var}'
            res[name] = r
            print(f'{tag} {name:15s} error {r["error_db"]:7.2f} dB  phase p99 {r["phase_p99_deg"]:7.3f} deg  amp p99 {r["amp_p99_db"]:.4f} dB '
                  f' grade {r["grade"]}  peaks {len(r["targets"])}: err max '
                  f'{max([t.get("error_db", np.nan) for t in r["targets"]] + [np.nan]):.1f} dB', flush=True)
    out['patches'][tag] = dict(info=pr, results=res)
json.dump(out, open(sys.argv[3], 'w'), indent=1, default=float)
