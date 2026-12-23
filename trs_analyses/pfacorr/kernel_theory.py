"""Predicted error of FastSAR 0.4.1 polar format's resampling kernels on Panama, from the kernels' own weight tables
(quick._polyphase) and the occupancy of each resampled signal: the mean over fractional positions and over the
occupied band of |sum_t w_t(d) exp(2 pi j f (t - d)) - 1|^2, weighted by the signal's spectrum (flat scene content
for the two stage kernels, the Taylor window of the raster for the final read). Writes kernel_theory.json."""
import os, sys, json
sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
from fastsar import quick
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pfacorr_common as pc

def err_db(tab, taps, occ, weight=None, nf=801):
    q = tab.shape[0] - 1
    d = np.arange(q) / q                                   # fractional positions (row r = position r/q)
    off = np.arange(taps) - taps // 2 + 1                  # tap offsets, as _polyphase
    f = (np.arange(nf) + 0.5) / nf * occ - occ / 2         # cycles per sample over the occupied band
    w = np.ones(nf) if weight is None else weight(f / occ + 0.5)
    w2 = w ** 2
    # H(f, d) = sum_t w_t(d) exp(2 pi j f (t - d))
    ph = np.exp(2j * np.pi * f[None, None, :] * (off[None, :, None] - d[:, None, None]))   # [q, taps, nf]
    H = np.einsum('qt,qtf->qf', tab[:q].astype(np.float64), ph)
    e = np.mean(np.abs(H - 1) ** 2, axis=0)
    return float(10 * np.log10(np.sum(w2 * e) / np.sum(w2)))

def taylor_fn(x):                                          # x in [0, 1) across the band
    n = 4096
    t = quick._taylor(n)
    return np.interp(x, (np.arange(n) + 0.5) / n, t)

res = {}
kai = quick._polyphase('kaiser', 16, 2048)
lan6 = quick._polyphase('lanczos', 6, 2048)
lan8 = quick._polyphase('lanczos', 8, 2048)
for P in (0.65, 0.5, 0.45, 0.4):
    res[f'stage kaiser16 PASS {P} (flat)'] = err_db(kai, 16, P)
for ov, occ_x, occ_y in ((2, 10308 / 12500 / 2, 7403 / 9216 / 2), (4, 10308 / 12500 / 4, 7403 / 9216 / 4)):
    for name, tab, taps in (('lanczos6', lan6, 6), ('lanczos8', lan8, 8)):
        ex, ey = err_db(tab, taps, occ_x, taylor_fn), err_db(tab, taps, occ_y, taylor_fn)
        res[f'final {name} ov {ov}: azimuth, range, sum'] = [ex, ey, float(10 * np.log10(10 ** (ex / 10) + 10 ** (ey / 10)))]
for k, v in res.items():
    print(k, v)
pc.dump(dict(meta=pc.meta(note='occupancies from quick._geometry on Panama: raster 10308 x 7403 of periods 12500 x 9216; stage gates at PASS'), predicted_db=res),
        os.path.join(pc.RESULTS, 'kernel_theory.json'))
