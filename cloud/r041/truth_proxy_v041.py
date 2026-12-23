"""Release images on Panama's three regions (locks, port, ships; 512 by 512) against FastSAR's exact backprojection
of the same regions (ExactFormer, its defaults, on the CPU), each region with its own fitted complex gain: errors in
the form of truth64/score_truth64.json. oss/pfa_truth_proxy.py (0.3.1, polar format
only) for any image: each entry is named <device>_<image name>, as score_truth64.json names them.

score_truth64.json holds the CPU's and the TPUs' factorized images from earlier records, and FastSAR 0.4.0 changed
them (the CPU's by -119 dB on Panama; the TPUs' third-level rotation phases): post_v041.sh runs this on those images, and
paper/build.py lays the result over score_truth64.json.

The float64 truth of score_truth64.json (oss/truth64.py) was not kept as images, so a release whose polar format
changed is scored against exact backprojection instead. The two agree: on 0.3.0's polar-format image this script
gives -30.58, -39.01 and -41.58 dB (pooled -39.62) and score_truth64.json -30.55, -39.01 and -41.59 (pooled -39.62);
exact backprojection itself lies -81 dB from the truth.

   python -I truth_proxy_v041.py <panama.npz> <score_truth64.json> <out .json> <device>=<image .npy> ...
"""
import json, os, sys
import numpy as np
import fastsar

npz, scorep, outp = sys.argv[1:4]
d = np.load(npz)
S, ant, fmin, df = d['S'], np.asarray(d['ant'], np.float64), float(d['fmin']), float(d['df'])
nx, ny, spx, spy = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy'])
e1, e2 = np.asarray(d['e1'], float), np.asarray(d['e2'], float)
K, n = S.shape[1], 512
regions = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650))
E = json.load(open(scorep))['_energy']


def err(a, r):
    a, r = a.astype(np.complex128).ravel(), r.astype(np.complex128).ravel(); g = np.vdot(a, r) / np.vdot(a, a)
    return float(10 * np.log10(np.sum(np.abs(g * a - r) ** 2) / np.sum(np.abs(r) ** 2)))


ref = {}
for r, (i0, j0) in regions.items():
    cen = (i0 + n / 2 - nx / 2.0) * spx * e1 + (j0 + n / 2 - ny / 2.0) * spy * e2
    ref[r] = np.asarray(fastsar.ExactFormer(ant, fmin, df, K, n, n, spx, spy, e1, e2, backend='cpu', center=cen)(S))
out = dict(_method='against ExactFormer on the three regions (oss/pfa_truth_proxy.py)', _fastsar=fastsar.__version__)
for arg in sys.argv[4:]:
    dev, path = arg.split('=', 1)
    img = np.load(path, mmap_mode='r')
    v = {r: err(np.asarray(img[i0:i0 + n, j0:j0 + n]), ref[r]) for r, (i0, j0) in regions.items()}
    out[f'{dev}_{os.path.basename(path)[:-4]}'] = v
    pooled = 10 * np.log10(sum(10 ** (v[r] / 10) * E[r] for r in E) / sum(E.values()))
    print(dev, {k: round(x, 2) for k, x in v.items()}, 'pooled', round(float(pooled), 2), flush=True)
json.dump(out, open(outp, 'w'), indent=1)
