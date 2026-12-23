"""Predicted effect of polar format's wavefront-curvature defocus on each simulated point's impulse response.

The planar-wavefront model leaves at a scatterer r the phase phi(p, k) = k (|a_p - r| - |a_p| + u_p . r) over the
aperture and band (k = 4 pi f / c, u_p = a_p / |a_p|). Its weighted least-squares linear part in (kx, ky) is the
displacement, which FastSAR's correction removes; the rest, left(p, k), defocuses the scatterer. This is the
estimate fastsar.quick._corner_error makes for the worst corner (FastSAR 0.4.1), here evaluated at every point.

The predicted chip is the point response sum_{p,k} w_p w_k exp(j left) exp(j k u_p(r) . (x - r)) on the vendor grid
around the point (Taylor windows, nbar 4, -35 dB, on 1024 pulses by 512 frequencies of the collection, enough to
keep the response's period far beyond the chip), and the same sum without `left` is the model's ideal. Both go
through fastsar.quality.point_target, as the formed chips do. The prediction leaves out the polar-format raster
interpolation and the resampling of the correction.

  FASTSAR_SRC=... python -I predict_pfa.py <panama.npz> <points.json> <out.json> [half=64]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
from scipy.signal.windows import taylor
import fastsar
from fastsar import quality, quick
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iq

C = 299792458.0
src, pts_path, out = sys.argv[1:4]
half = int(sys.argv[4]) if len(sys.argv) > 4 else 64
d = np.load(src)
ant, fmin, df = np.asarray(d['ant'], np.float64), float(d['fmin']), float(d['df'])
nx, ny, spx, spy = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy'])
e1, e2 = np.asarray(d['e1'], np.float64), np.asarray(d['e2'], np.float64)
meta = json.load(open(pts_path))
P, K = meta['P'], meta['K']
ip = np.unique(np.linspace(0, P - 1, 1024).round().astype(np.int64))
ik = np.unique(np.linspace(0, K - 1, 512).round().astype(np.int64))
wp = taylor(P, nbar=4, sll=35.0, norm=False)[ip]
wk = taylor(K, nbar=4, sll=35.0, norm=False)[ik]
a = ant[ip]
R = np.linalg.norm(a, axis=1)
u = a / R[:, None]
k = 4 * np.pi * (fmin + df * ik) / C
W = wp[:, None] * wk[None, :]
w2 = (W ** 2 / (W ** 2).sum()).ravel()
kx0, ky0 = ((u @ e1)[:, None] * k).ravel(), ((u @ e2)[:, None] * k).ravel()
A = np.stack([np.ones(w2.size), (kx0 - w2 @ kx0) / np.ptp(kx0), (ky0 - w2 @ ky0) / np.ptp(ky0)], 1)
fit = np.linalg.pinv(A * np.sqrt(w2)[:, None]) * np.sqrt(w2)

rows = []
for p in meta['points']:
    r = p['x_m'] * e1 + p['y_m'] * e2
    phi = ((np.linalg.norm(a - r, axis=1) - R + u @ r)[:, None] * k).ravel()
    coef = fit @ phi
    left = (phi - A @ coef).reshape(len(ip), len(ik))
    # the linear part: phi = c0 + kx dx + ky dy with dx = coef[1] / ptp(kx), dy = coef[2] / ptp(ky) (metres): the
    # planar-wavefront displacement that the correction resamples away, in pixels
    disp_px = (float(coef[1] / np.ptp(kx0) / spx), float(coef[2] / np.ptp(ky0) / spy))
    err = 1.0 - abs(np.sum(w2 * np.exp(1j * left.ravel()))) ** 2
    # chip pixel (m, n) is full pixel (i0 + m, j0 + n); offsets from the point in metres along e1, e2
    i0, j0 = int(round(p['fi'])) - half, int(round(p['fj'])) - half
    dx = (np.arange(i0, i0 + 2 * half) - p['fi']) * spx
    dy = (np.arange(j0, j0 + 2 * half) - p['fj']) * spy
    ur = (a - r) / np.linalg.norm(a - r, axis=1)[:, None]
    ux, uy = ur @ e1, ur @ e2
    chips = {}
    for tag, extra in (('model_ideal', np.ones_like(left)), ('model_pfa', np.exp(1j * left))):
        M = np.zeros((2 * half, 2 * half), np.complex128)
        Wc = W * extra
        for q in range(len(ik)):
            E1 = np.exp(1j * k[q] * ux[:, None] * dx[None, :])          # [p, m]
            E2 = np.exp(1j * k[q] * uy[:, None] * dy[None, :])          # [p, n]
            M += (E1 * Wc[:, q:q + 1]).T @ E2
        chips[tag] = M
    ms = {}
    for tag, M in chips.items():
        c = half
        w = np.abs(M[c - 10:c + 11, c - 10:c + 11])
        aa, bb = np.unravel_index(np.argmax(w), w.shape)
        ms[tag] = quality.point_target(M, (c - 10 + aa, c - 10 + bb), d_az=spx, d_rg=spy, half=32, up=16)
    # sidelobes with the main lobe fixed to the model ideal's (iq.py), as measure.py does for the formed chips
    c = half
    w = np.abs(chips['model_ideal'][c - 10:c + 11, c - 10:c + 11])
    aa, bb = np.unravel_index(np.argmax(w), w.shape)
    pi_, pj_ = c - 10 + aa, c - 10 + bb
    Pi = chips['model_ideal'][pi_ - 32:pi_ + 32, pj_ - 32:pj_ + 32]
    Pp = chips['model_pfa'][pi_ - 32:pi_ + 32, pj_ - 32:pj_ + 32]
    Ui = iq.upsample_like(Pi, Pi)
    _, off = iq.lobes(Ui)
    ms['model_ideal'].update(iq.fixed(Ui, off))
    ms['model_pfa'].update(iq.fixed(iq.upsample_like(Pp, Pi), off))
    mi, mp = ms['model_ideal'], ms['model_pfa']
    g = np.sum(np.conj(chips['model_pfa']) * chips['model_ideal']) / np.sum(np.abs(chips['model_pfa']) ** 2)
    sl = np.s_[half - 32:half + 32, half - 32:half + 32]
    perr = np.sum(np.abs(g * chips['model_pfa'][sl] - chips['model_ideal'][sl]) ** 2) / np.sum(np.abs(chips['model_ideal'][sl]) ** 2)
    rows.append(dict(name=p['name'], cls=p['cls'], displacement_px=disp_px, residual_phase_max_rad=float(np.abs(left).max()),
                     residual_phase_rms_rad=float(np.sqrt(w2 @ left.ravel() ** 2)),
                     predicted_err_db=float(10 * np.log10(max(err, 1e-15))),
                     predicted_patch_err_db=float(10 * np.log10(max(perr, 1e-15))),
                     irw_ratio_az=mp['res_az'] / mi['res_az'], irw_ratio_rg=mp['res_rg'] / mi['res_rg'],
                     dpslr_az=mp['pslr_az'] - mi['pslr_az'], dpslr_rg=mp['pslr_rg'] - mi['pslr_rg'],
                     dislr_az=mp['islr_az'] - mi['islr_az'], dislr_rg=mp['islr_rg'] - mi['islr_rg'],
                     dislr_2d=mp['islr_2d'] - mi['islr_2d'], peak_db=float(20 * np.log10(mp['peak'] / mi['peak'])),
                     **{'d' + k: mp[k] - mi[k] for k in ('pslr_az_f', 'pslr_rg_f', 'islr_az_f', 'islr_rg_f', 'islr_2d_f')},
                     model_ideal={kk: float(v) for kk, v in mi.items()}))
    print(p['name'], {kk: round(v, 4) for kk, v in rows[-1].items() if isinstance(v, float)}, flush=True)
# the corner estimate exactly as FastSAR computes it (worst of the four image corners)
ce = quick._corner_error(ant, fmin, df, K, nx, ny, spx, spy, e1, e2, True)
json.dump(dict(analysis='points', what='polar-format defocus prediction', fastsar_version=fastsar.__version__,
               date=time.strftime('%Y-%m-%d'), host=os.uname().nodename, device='cpu', pulses_used=len(ip), freqs_used=len(ik),
               fastsar_corner_error=dict(phase_rad=ce[0], db=ce[1]), points=rows), open(out, 'w'), indent=1)
print('fastsar corner estimate', ce, 'wrote', out)
