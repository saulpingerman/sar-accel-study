"""Simulated point targets in the Panama geometry.

The antenna positions, fmin, df, pulse and sample counts are those of the prepared Panama collection (panama.npz);
the phase history follows FastSAR's convention (fastsar.sim, CPHD motion compensation to the scene reference
point): S[p, k] = sum_n a_n exp(-j 4 pi f_k dR_pn / c), dR_pn = |x_n - a_p| - |a_p|, synthesised in float64 by
fastsar.sim.simulate (a type-1 NUFFT per pulse at tolerance K * eps = 3e-12) and stored as complex64, the format of
the real S. A few pulses are checked against the direct float64 sum (fastsar.sim.simulate_brute's formula).

Points of unit amplitude lie in the image plane on the vendor grid: x = (fi - nx/2) spx e1 + (fj - ny/2) spy e2,
fi, fj fractional pixel indices (axis 0 azimuth, axis 1 range). Every point has its own row and column: no two
points come within 190 pixels of each other in either index, so no point lies on another's sidelobe arms.

  FASTSAR_SRC=<clone at v0.4.1> python -I sim_points.py <panama.npz> <out S .npy> <points .json>
"""
import json
import os
import sys
import time

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
import fastsar
from fastsar import sim

src, out_S, out_json = sys.argv[1:4]
d = np.load(src)
ant, fmin, df = d['ant'], float(d['fmin']), float(d['df'])
nx, ny, spx, spy = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy'])
e1, e2 = np.asarray(d['e1'], np.float64), np.asarray(d['e2'], np.float64)
import zipfile
with zipfile.ZipFile(src) as z, z.open('S.npy') as f:
    v = np.lib.format.read_magic(f)
    P, K = (np.lib.format.read_array_header_1_0(f) if v == (1, 0) else np.lib.format.read_array_header_2_0(f))[0]
assert P == len(ant)

cx, cy = nx / 2.0, ny / 2.0
qa, qr = round(nx / 4.0), round(ny / 4.0)
rng = np.random.default_rng(20261216)
fr = rng.uniform(0.05, 0.95, (13, 2))          # sub-pixel positions (the scene center is kept exact)
# name, class, nominal (fi, fj) before the sub-pixel part
nominal = [
    ('center', 'center', cx, cy),
    ('az_minus', 'mid_azimuth', cx - qa, cy - 200),
    ('az_plus', 'mid_azimuth', cx + qa, cy + 200),
    ('rg_minus', 'mid_range', cx - 200, cy - qr),
    ('rg_plus', 'mid_range', cx + 200, cy + qr),
    ('diag_mm', 'mid_diagonal', cx - qa - 200, cy - qr - 200),
    ('diag_mp', 'mid_diagonal', cx - qa + 200, cy + qr + 200),
    ('diag_pm', 'mid_diagonal', cx + qa - 200, cy - qr + 200),
    ('diag_pp', 'mid_diagonal', cx + qa + 200, cy + qr - 200),
    ('corner_00', 'corner', 100, 300),
    ('corner_01', 'corner', 300, ny - 1 - 300 + 200),
    ('corner_10', 'corner', nx - 1 - 100, 100),
    ('corner_11', 'corner', nx - 1 - 300, ny - 1 - 300),
]
pts = []
for n, (name, cls, fi, fj) in enumerate(nominal):
    if name != 'center':
        fi, fj = np.floor(fi) + fr[n, 0], np.floor(fj) + fr[n, 1]
    pos = (fi - cx) * spx * e1 + (fj - cy) * spy * e2
    pts.append(dict(name=name, cls=cls, fi=float(fi), fj=float(fj), x_m=float((fi - cx) * spx), y_m=float((fj - cy) * spy),
                    pos=pos.tolist()))
I = np.array([p['fi'] for p in pts]); J = np.array([p['fj'] for p in pts])
dI = np.abs(I[:, None] - I[None]) + 1e9 * np.eye(len(I)); dJ = np.abs(J[:, None] - J[None]) + 1e9 * np.eye(len(J))
print('min separation in i, j (pixels):', dI.min(), dJ.min(), flush=True)
assert dI.min() > 150 and dJ.min() > 150
assert I.min() >= 64 and J.min() >= 64 and I.max() <= nx - 65 and J.max() <= ny - 65

pos = np.array([p['pos'] for p in pts], np.float64)
amp = np.ones(len(pts), np.complex128)
col = sim.Collect(fmin=fmin, df=df, K=int(K), ant=np.asarray(ant, np.float64), res=0.5)
t = time.perf_counter()
S = sim.simulate(col, pos, amp, nthreads=16)
t_sim = time.perf_counter() - t
print(f'simulated {S.shape} in {t_sim:.1f} s', flush=True)

# check: a few pulses against the direct float64 sum (simulate_brute's formula)
chk = {}
for p in (0, P // 3, P // 2, P - 1):
    dr = sim.delta_range(col.ant[p:p + 1], pos)[0]
    ref = (amp[None, :] * np.exp(-4j * np.pi / sim.C * col.freqs[:, None] * dr[None, :])).sum(1)
    chk[int(p)] = float(np.abs(S[p] - ref).max() / np.abs(ref).max())
print('max relative deviation from the direct sum, per checked pulse:', chk, flush=True)
S64 = S.astype(np.complex64)
dev64 = float(np.sqrt(np.mean(np.abs(S64[::97] - S[::97]) ** 2) / np.mean(np.abs(S[::97]) ** 2)))
del S
np.save(out_S, S64)
json.dump(dict(analysis='points', fastsar_version=fastsar.__version__, fastsar_src=os.environ['FASTSAR_SRC'],
               date=time.strftime('%Y-%m-%d'), host=os.uname().nodename, source=os.path.abspath(src),
               P=int(P), K=int(K), fmin=fmin, df=df, nx=nx, ny=ny, spx=spx, spy=spy, e1=e1.tolist(), e2=e2.tolist(),
               convention='S[p,k] = sum_n a_n exp(-j 4 pi f_k (|x_n - a_p| - |a_p|) / c), f_k = fmin + k df (fastsar.sim)',
               synthesis='fastsar.sim.simulate, float64 NUFFT, tolerance K*eps; stored complex64',
               brute_check_max_rel=chk, complex64_storage_rel_rms=dev64, sim_seconds=t_sim,
               grid='x = (fi - nx/2) spx e1 + (fj - ny/2) spy e2; axis 0 azimuth (e1), axis 1 range (e2)',
               points=pts), open(out_json, 'w'), indent=1)
print('wrote', out_S, out_json)
