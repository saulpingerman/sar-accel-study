"""Closed form on Panama: for each of the paper's four regions and the four diagonal patches, the predicted error of
the midpoint reference against the receive-time model (rxtime), ISCE3's model (isce) and the CPHD precise model
(cphd), with the gain alone, after a fitted linear phase ramp, after a fitted shift, and after both; and the
parts (constant, linear, quadratic in slow time) of the model difference at each patch center.
    python -I cf_panama.py <out.json>"""
import os, sys, json, time, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.signal.windows import taylor
import geom, closed_form as cf
from form_panama import PATCHES, grid

out = sys.argv[1]
G = grid()
g = geom.panama_geometry()
P = len(g['tx']); K = 14399; h = K // 2
fref = G['fmin'] + h * G['df']
wp = taylor(P, nbar=4, sll=35.0, norm=False).astype(np.float32).astype(np.float64)
wk = taylor(K, nbar=4, sll=35.0, norm=False).astype(np.float32).astype(np.float64)
idx = np.arange(0, P, 8)
kf = np.linspace(0, K - 1, 33).round().astype(int)
fk = G['fmin'] + kf * G['df']; wk2 = wk[kf] ** 2; wk2 /= wk2.sum()
wts1 = wp[idx] ** 2; wts1 /= wts1.sum()
n, ns = 512, 5
offs = np.linspace(0, n - 1, ns)
res = dict(collection='Umbra Panama (2023-07-18-02-30-32_UMBRA-04)', fastsar='0.4.1 (reader only)', device='CPU (NumPy)',
           date=datetime.date.today().isoformat(), fref_hz=fref, pulses_used=f"every 8th of {P}", freqs_used=len(fk),
           sample_points=f'{ns} x {ns} per 512 x 512 patch', pixel_spacing_m=[G['spx'], G['spy']], patches={})
t0 = time.time()
for name, (i0, j0) in PATCHES.items():
    I, J = np.meshgrid(i0 + offs, j0 + offs, indexing='ij')
    X = ((I.ravel() - G['nx'] / 2.0) * G['spx'])[:, None] * G['e1'] + ((J.ravel() - G['ny'] / 2.0) * G['spy'])[:, None] * G['e2']
    xi = np.stack([(I.ravel() - I.mean()) * G['spx'], (J.ravel() - J.mean()) * G['spy']], 1)
    m = geom.models(g, X, which=('mid', 'rxtime', 'isce', 'cphd'), fref=fref, idx=idx)
    a = 0.5 * (g['tx'][idx] + g['rcv'][idx])
    w = X[None] - a[:, None]
    uu = w / np.linalg.norm(w, axis=-1, keepdims=True)                       # [P', K, 3]
    u = np.stack([uu @ G['e1'], uu @ G['e2']], -1).transpose(1, 0, 2)        # [K, P', 2]
    wts = np.broadcast_to(wts1, (len(X), len(idx)))
    ctr = len(X) // 2
    pr = dict(center_pixel=[int(i0 + 256), int(j0 + 256)],
              center_offset_from_srp_m=[float((i0 + 256 - G['nx'] / 2) * G['spx']), float((j0 + 256 - G['ny'] / 2) * G['spy'])])
    for tgt in ('rxtime', 'isce', 'cphd'):
        dcar = (m[tgt][1] - m['mid'][1]).T; denv = (m[tgt][0] - m['mid'][0]).T        # [K, P']
        r = cf.predict(dcar, denv, u, wts, fk, wk2, fref, xi, (G['spx'], G['spy']))
        r['center_carrier_parts'] = cf.poly_parts(dcar[ctr], wts1)
        r['center_envelope_parts'] = cf.poly_parts(denv[ctr], wts1)
        # each part alone (gain only), from per-point quadratic fits in slow time
        uu_ = np.linspace(-1, 1, len(idx))
        V = np.stack([np.ones_like(uu_), uu_, uu_ ** 2 - 1 / 3], 1)
        sw = np.sqrt(wts1)
        def split(d):
            c = np.linalg.lstsq(V * sw[:, None], (d * sw).T, rcond=None)[0]          # [3, K]
            parts = [np.outer(c[k], V[:, k]) for k in range(3)]
            return parts + [d - sum(parts)]
        pc, pe = split(dcar), split(denv)
        names = ('constant', 'linear', 'quadratic', 'remainder')
        r['part_alone_gain_only_db'] = {}
        for k, nm in enumerate(names):
            coh = cf.coherence_terms(pc[k], pe[k], u, wts, fk, wk2, fref)
            r['part_alone_gain_only_db'][nm] = cf.db(1 - abs(coh()) ** 2)
        coh = cf.coherence_terms(pc[2] + pc[3], pe[2] + pe[3], u, wts, fk, wk2, fref)
        r['above_linear_alone_gain_only_db'] = cf.db(1 - abs(coh()) ** 2)
        pr[tgt] = r
        print(name, tgt, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k.endswith('_db') or k in ('shift_px', 'ramp_rad_per_px')}, f'{time.time() - t0:.0f}s', flush=True)
    res['patches'][name] = pr
json.dump(res, open(out, 'w'), indent=1)
print('saved', out)
