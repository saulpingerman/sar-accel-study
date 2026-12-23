"""FastSAR 0.4.1's exact backprojection (ExactFormer, its defaults: cubic, 8-times range oversampling) of the four
Panama regions (512 x 512; locks, port, ships, corner), on the CPU, as cloud/r041/truth_proxy_v041.py forms them:
the region reference the paper uses for images the 64-times computation did not score (about -77.5 to -81.7 dB
from it, results/fastsar/truth64/truth64.json). Saved as complex64 crops for score_regions.py.

    FASTSAR_SRC=<clone at v0.4.1> JAX_PLATFORMS=cpu python -I exact_regions.py <panama.npz> <out .npz>
"""
import os
import sys
import time

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
import fastsar

npz, outp = sys.argv[1:3]
d = np.load(npz)
S, ant, fmin, df = d['S'], np.asarray(d['ant'], np.float64), float(d['fmin']), float(d['df'])
nx, ny, spx, spy = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy'])
e1, e2 = np.asarray(d['e1'], float), np.asarray(d['e2'], float)
K, n = S.shape[1], 512
REGIONS = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650), corner=(11400, 8000))
out = {}
for r, (i0, j0) in REGIONS.items():
    t = time.time()
    cen = (i0 + n / 2 - nx / 2.0) * spx * e1 + (j0 + n / 2 - ny / 2.0) * spy * e2
    out[r] = np.asarray(fastsar.ExactFormer(ant, fmin, df, K, n, n, spx, spy, e1, e2, backend='cpu', center=cen)(S)).astype(np.complex64)
    print(r, f'{time.time() - t:.1f} s', flush=True)
np.savez(outp, fastsar_version=np.array(fastsar.__version__), **out)
