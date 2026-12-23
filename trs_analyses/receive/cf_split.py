"""Closed form, split of the CPHD precise model into its parts: the midpoint reference against (a) the precise model
without the LFM range-Doppler terms (aFRR1 = aFRR2 = 0: receive APC motion and time dilation aFDOP only) and (b) the
full precise model, gain only and after a shift and ramp (and after an affine shift and ramp), at the Panama regions
and diagonal patches and the Capella ISCE3 regions (same points, apertures and weights as cf_panama.py and
cf_capella.py).
    python -I cf_split.py <out.json>"""
import os, sys, json, time, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.signal.windows import taylor
import geom, closed_form as cf
import cf_capella as cc
from form_panama import PATCHES, grid


def run(g, X, idx, w1, u, xi, fk, wk2, fref, spc, abs_rx=False):
    out = {}
    for lab, zero in (('dilation_no_frr', True), ('full', False)):
        h = dict(g); h['rx_abs'] = abs_rx
        if zero:
            h['afrr1'] = np.zeros_like(g['afrr1']); h['afrr2'] = np.zeros_like(g['afrr2'])
        m = geom.models(h, X, which=('mid', 'cphd'), fref=fref, idx=idx)
        dcar = (m['cphd'][1] - m['mid'][1]).T; denv = (m['cphd'][0] - m['mid'][0]).T
        coh = cf.coherence_terms(dcar, denv, u, np.broadcast_to(w1, (len(X), len(idx))), fk, wk2, fref)
        e0, _, _ = cf.fit(coh, xi, 1e-3, 1e-4, False, False)
        eb, sb, qb = cf.fit(coh, xi, 1e-3, 1e-4, True, True)
        ea, _, _, _ = cf.fit_affine(coh, xi)
        out[lab] = dict(gain_only_db=cf.db(e0), shift_and_ramp_removed_db=cf.db(eb), affine_shift_and_ramp_removed_db=cf.db(ea),
                        shift_px=(sb / np.asarray(spc)).tolist())
    return out


res = dict(fastsar='0.4.1 (readers only)', device='CPU (NumPy)', date=datetime.date.today().isoformat(), panama={}, capella={})
t0 = time.time()
# Panama
G = grid(); g = geom.panama_geometry()
P = len(g['tx']); K = 14399
fref = G['fmin'] + (K // 2) * G['df']
wp = taylor(P, nbar=4, sll=35.0, norm=False); wk = taylor(K, nbar=4, sll=35.0, norm=False)
idx = np.arange(0, P, 8); kf = np.linspace(0, K - 1, 33).round().astype(int)
fk = G['fmin'] + kf * G['df']; wk2 = wk[kf] ** 2; wk2 /= wk2.sum()
w1 = wp[idx] ** 2; w1 /= w1.sum()
offs = np.linspace(0, 511, 5)
for name, (i0, j0) in PATCHES.items():
    I, J = np.meshgrid(i0 + offs, j0 + offs, indexing='ij')
    X = ((I.ravel() - G['nx'] / 2.0) * G['spx'])[:, None] * G['e1'] + ((J.ravel() - G['ny'] / 2.0) * G['spy'])[:, None] * G['e2']
    xi = np.stack([(I.ravel() - I.mean()) * G['spx'], (J.ravel() - J.mean()) * G['spy']], 1)
    a = 0.5 * (g['tx'][idx] + g['rcv'][idx]); w = X[None] - a[:, None]
    uu = w / np.linalg.norm(w, axis=-1, keepdims=True)
    u = np.stack([uu @ G['e1'], uu @ G['e2']], -1).transpose(1, 0, 2)
    res['panama'][name] = run(g, X, idx, w1, u, xi, fk, wk2, fref, (G['spx'], G['spy']))
    print('panama', name, {k: {a: round(b, 1) for a, b in v.items() if a.endswith('db')} for k, v in res['panama'][name].items()}, f'{time.time() - t0:.0f}s', flush=True)
# Capella
for tag in cc.COLL:
    g, info = cc.collection(tag)
    P, K = info['P'], info['K']
    wk = taylor(K, nbar=4, sll=35.0, norm=False)
    kf = np.linspace(0, K - 1, 33).round().astype(int)
    fk = info['fmin'] + kf * info['df']; wk2 = wk[kf] ** 2; wk2 /= wk2.sum()
    wpf = taylor(P, nbar=4, sll=35.0, norm=False) if info['mode'] == 'spot' else np.ones(P)
    res['capella'][tag] = {}
    for kr, x0 in enumerate(info['centers']):
        lo, hi = cc.isce_cpi(g, info, x0)
        idx = np.arange(lo, hi, max(1, (hi - lo) // 2000))
        X, xi, e_az, e_gr, spc = cc.patch_points(g, info, x0, lo, hi)
        w1 = wpf[idx] ** 2; w1 = w1 / w1.sum()
        a = 0.5 * (g['tx'][idx] + g['rcv'][idx]); ww = X[None] - a[:, None]
        uu = ww / np.linalg.norm(ww, axis=-1, keepdims=True)
        u = np.stack([uu @ e_az, uu @ e_gr], -1).transpose(1, 0, 2)
        res['capella'][tag][f'r{kr}'] = run(g, X, idx, w1, u, xi, fk, wk2, info['fref'], spc)
        print(tag, kr, {k: {a: round(b, 1) for a, b in v.items() if a.endswith('db')} for k, v in res['capella'][tag][f'r{kr}'].items()}, f'{time.time() - t0:.0f}s', flush=True)
    json.dump(res, open(sys.argv[1], 'w'), indent=1)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
print('saved', sys.argv[1])
