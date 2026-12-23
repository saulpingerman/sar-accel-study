"""Diagnostic: polar format without its displacement correction (fastsar.quick._pfa(correct=False), the stages that
form_image(algorithm='pfa') runs, before the image is read at the apparent positions), to separate what the
correction's resampling adds to each point response from what the planar wavefronts leave. The uncorrected image
takes even pixel counts, so the grid is 12,208 x 8,808 (half a pixel shifted in azimuth); the points are found
within 24 pixels of their nominal positions and measured on their own peaks, IRW and sidelobes only.

  FASTSAR_SRC=... python -I pfa_diag.py <panama.npz> <sim_S.npy> <points.json> <chips dir> <ideal> <out.json>
"""
import json
import os
import sys
import time

sys.path.insert(0, os.environ['FASTSAR_SRC'])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fastsar
from fastsar import quality, quick
import iq

src, s_path, pts_path, cdir, ideal_name, out = sys.argv[1:7]
d = np.load(src)
ant, fmin, df = np.asarray(d['ant'], np.float64), float(d['fmin']), float(d['df'])
nx, ny, spx, spy = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy'])
e1, e2 = np.asarray(d['e1'], np.float64), np.asarray(d['e2'], np.float64)
pts = json.load(open(pts_path))['points']
S = np.load(s_path)
nx2 = nx + (nx % 2)
t = time.perf_counter()
info = {}
img = quick._pfa(S, ant, fmin, df, nx2, ny, spx, spy, e1, e2, correct=False, window=True, backend='cpu', complex_image=True,
                 info=info, support='union', layout='azimuth')
el = time.perf_counter() - t
del S
z = np.load(f'{cdir}/{ideal_name}.npz')
ideal = z['chips'].astype(np.complex128)
rows = []
for n, p in enumerate(pts):
    # new grid pixel i sits at (i - nx2/2) spx = (i - 0.5 - nx/2) spx: the nominal point is at fi + 0.5
    ci, cj = int(round(p['fi'] + (nx2 - nx) / 2.0)), int(round(p['fj']))
    w = np.abs(img[ci - 24:ci + 25, cj - 24:cj + 25])
    a, b = np.unravel_index(np.argmax(w), w.shape)
    pa, pb = ci - 24 + a, cj - 24 + b
    m = quality.point_target(img, (pa, pb), d_az=spx, d_rg=spy, half=32, up=16)
    Ux = iq.upsample_like(img[pa - 32:pa + 32, pb - 32:pb + 32], img[pa - 32:pa + 32, pb - 32:pb + 32])
    c = ideal.shape[1] // 2
    wi = np.abs(ideal[n][c - 10:c + 11, c - 10:c + 11])
    ia, ja = np.unravel_index(np.argmax(wi), wi.shape)
    ia, ja = c - 10 + ia, c - 10 + ja
    Pi = ideal[n][ia - 32:ia + 32, ja - 32:ja + 32]
    Ui = iq.upsample_like(Pi, Pi)
    _, off = iq.lobes(Ui)
    mi = quality.point_target(ideal[n], (ia, ja), d_az=spx, d_rg=spy, half=32, up=16)
    fi, fx = iq.fixed(Ui, off), iq.fixed(Ux, off)
    rows.append(dict(name=p['name'], cls=p['cls'], displacement_px=(float(m['i'] - (p['fi'] + (nx2 - nx) / 2.0)), float(m['j'] - p['fj'])),
                     irw_ratio_az=m['res_az'] / mi['res_az'], irw_ratio_rg=m['res_rg'] / mi['res_rg'],
                     dpslr_az=m['pslr_az'] - mi['pslr_az'], dpslr_rg=m['pslr_rg'] - mi['pslr_rg'], dislr_2d=m['islr_2d'] - mi['islr_2d'],
                     **{'d' + k: fx[k] - fi[k] for k in fi}))
    r = rows[-1]
    print(f"{p['name']:10s} disp ({r['displacement_px'][0]:+.2f}, {r['displacement_px'][1]:+.2f}) | IRW az {100 * (r['irw_ratio_az'] - 1):+.2f}% "
          f"rg {100 * (r['irw_ratio_rg'] - 1):+.2f}% | fixed dPSLR az {r['dpslr_az_f']:+.2f} rg {r['dpslr_rg_f']:+.2f} dISLR2d {r['dislr_2d_f']:+.2f}", flush=True)
json.dump(dict(analysis='points', what='polar format without the displacement correction (diagnostic)', fastsar_version=fastsar.__version__,
               call="fastsar.quick._pfa(S, ..., nx=12208, correct=False, window=True, backend='cpu', support='union')",
               date=time.strftime('%Y-%m-%d'), host=os.uname().nodename, device='cpu', seconds=el, ideal=ideal_name,
               info={k: (v if isinstance(v, (int, float, str, list, tuple)) else str(v)) for k, v in info.items()}, points=rows),
          open(out, 'w'), indent=1, default=float)
print('wrote', out)
