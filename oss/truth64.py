"""Independent float64 truth on the three Panama regions: the study's Numba reference code (dev/cpu_ref) with
range profiles oversampled 64 times, against ExactFormer at several settings and against the paper's reference."""
import os, sys, time, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from dev import cpu_ref, bp as sbp
from scipy.signal.windows import taylor
import fastsar
G = sys.argv[1]     # a directory holding panama.npz (the collection) and ref.npy (the paper's reference)
OS = int(sys.argv[2]) if len(sys.argv) > 2 else 64
d = np.load(f'{G}/panama.npz'); ref = np.load(f'{G}/ref.npy', mmap_mode='r')
S, ant, fmin, df = d['S'], np.asarray(d['ant'], np.float64), float(d['fmin']), float(d['df'])
nx, ny, spx, spy, e1, e2 = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy']), np.asarray(d['e1'], float), np.asarray(d['e2'], float)
P, K = S.shape; n = 512
fref = fmin + (K // 2) * df
regions = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650))
pos = {}
for k, (i0, j0) in regions.items():
    I, J = np.meshgrid(np.arange(i0, i0 + n), np.arange(j0, j0 + n), indexing='ij')
    pos[k] = ((I.ravel() - nx / 2.0) * spx)[:, None] * e1 + ((J.ravel() - ny / 2.0) * spy)[:, None] * e2
wp = taylor(P, nbar=4, sll=35.0, norm=False); wk = taylor(K, nbar=4, sll=35.0, norm=False)
nfft = 1 << int(np.ceil(np.log2(OS * K))); dr = sbp.range_bin(df, nfft)
u, r0 = sbp.host_geometry(ant)
acc = {k: np.zeros(n * n, np.complex128) for k in regions}
t = time.perf_counter(); ch = 128
for p0 in range(0, P, ch):
    p1 = min(P, p0 + ch)
    Sw = S[p0:p1].astype(np.complex128) * wp[p0:p1, None] * wk[None, :]
    rc = cpu_ref.range_compress(Sw, nfft)
    for k in regions:
        acc[k] += cpu_ref.bp(rc, u[p0:p1], r0[p0:p1], np.ascontiguousarray(pos[k][:, 0]), np.ascontiguousarray(pos[k][:, 1]), np.ascontiguousarray(pos[k][:, 2]), dr, fref)
print(f'float64 truth at {OS}x in {time.perf_counter() - t:.0f} s', flush=True)
np.savez(f'{G}/truth{OS}_regions.npz', **{k: v.reshape(n, n) for k, v in acc.items()})
def err(a, r):
    a, r = a.astype(np.complex128).ravel(), r.astype(np.complex128).ravel(); g = np.vdot(a, r) / np.vdot(a, a)
    return float(10 * np.log10(np.sum(np.abs(g * a - r) ** 2) / np.sum(np.abs(r) ** 2)))
res = {}
for k, (i0, j0) in regions.items():
    tr = acc[k]
    ci, cj = i0 + 256, j0 + 256
    c = (ci - nx / 2) * spx * e1 + (cj - ny / 2) * spy * e2
    out = {'paper reference (float64, linear 16x)': err(np.asarray(ref[i0:i0 + n, j0:j0 + n]), tr)}
    for lab, kw in (('ExactFormer cubic 4x', dict()), ('ExactFormer cubic 8x', dict(upsample=8)), ('ExactFormer cubic 16x', dict(upsample=16)), ('ExactFormer linear 64x', dict(interp='linear', upsample=64))):
        out[lab] = err(fastsar.ExactFormer(ant, fmin, df, K, n, n, spx, spy, e1, e2, center=c, backend='cpu', **kw)(S), tr)
    res[k] = out
    print(k, {a: round(b, 1) for a, b in out.items()}, flush=True)
json.dump(dict(oversample=OS, regions=res), open(f'{G}/truth64.json', 'w'), indent=1)
