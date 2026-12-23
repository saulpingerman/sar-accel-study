"""The float64 reference former of the study (form.py `ref`) on chips around the simulated points.

Same arithmetic as form.py ref: the Taylor windows (nbar 4, -35 dB, float32 as form.py builds them) applied in
float64, each pulse range compressed by a zero-padded inverse FFT to nfft = 2^ceil(log2(oversample * K)) bins
(dev/cpu_ref.range_compress), and the study's Numba kernel dev/cpu_ref._bp (float64, linear interpolation, carrier
fref = fmin + (K // 2) df) summing over pulses. Backprojection is per pixel, so a chip of the vendor grid is the
reference image there; the pulses are taken in blocks (the sum is linear) so that the profiles fit in memory.
oversample 16 is the paper's reference (bp_numba_fp64.npy); 64 checks the reference's own interpolation error.

  uv run --with numba --with numpy --with scipy python -I ref_chips.py <panama.npz> <sim_S.npy> <points.json>
         <out .npz> <oversample> [half=64]
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import scipy.fft
from scipy.signal.windows import taylor

STUDY = os.path.expandvars('$STUDY')
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.expandvars('$DATA/trs_analyses/points/numba_cache'))
spec = importlib.util.spec_from_file_location('cpu_ref', f'{STUDY}/dev/cpu_ref.py')
cpu_ref = importlib.util.module_from_spec(spec)
sys.modules['cpu_ref'] = cpu_ref          # numba's cache pickles the module by name
spec.loader.exec_module(cpu_ref)
C = 299792458.0

src, s_path, pts_path, out, ov = sys.argv[1:6]
ov = int(ov)
half = int(sys.argv[6]) if len(sys.argv) > 6 else 64
d = np.load(src)
ant, fmin, df = np.asarray(d['ant'], np.float64), float(d['fmin']), float(d['df'])
nx, ny, spx, spy = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy'])
e1, e2 = np.asarray(d['e1'], np.float64), np.asarray(d['e2'], np.float64)
S = np.load(s_path, mmap_mode='r')
P, K = S.shape
pts = json.load(open(pts_path))['points']
fref = fmin + (K // 2) * df
nfft = 1 << int(np.ceil(np.log2(ov * K)))
dr = C / (2.0 * df * nfft)
r0 = np.linalg.norm(ant, axis=1)
u = ant / r0[:, None]
wp = taylor(P, nbar=4, sll=35.0, norm=False).astype(np.float32).astype(np.float64)
wk = taylor(K, nbar=4, sll=35.0, norm=False).astype(np.float32).astype(np.float64)

# chip pixel (a, b) is full-grid pixel (i0 + a, j0 + b)
offs, pos = [], []
for p in pts:
    i0, j0 = int(round(p['fi'])) - half, int(round(p['fj'])) - half
    offs.append((i0, j0))
    I, J = np.meshgrid(np.arange(i0, i0 + 2 * half), np.arange(j0, j0 + 2 * half), indexing='ij')
    pos.append(((I - nx / 2.0) * spx).ravel()[:, None] * e1 + ((J - ny / 2.0) * spy).ravel()[:, None] * e2)
pos = np.concatenate(pos)
px, py, pz = (np.ascontiguousarray(pos[:, k]) for k in range(3))
acc = np.zeros(len(pos), np.complex128)
blk = max(8, int((1 << 31) // (16 * nfft * 4)))       # four [blk, nfft] complex128 arrays in about 2 GB
t0 = time.perf_counter()
h = K // 2
for p0 in range(0, P, blk):
    p1 = min(P, p0 + blk)
    Sw = np.asarray(S[p0:p1]).astype(np.complex128)
    Sw *= wp[p0:p1, None]
    Sw *= wk[None, :]
    pad = np.zeros((p1 - p0, nfft), np.complex128)       # cpu_ref.range_compress, with 16 workers
    pad[:, :K - h] = Sw[:, h:]
    pad[:, nfft - h:] = Sw[:, :h]
    del Sw
    rc = scipy.fft.fftshift(scipy.fft.ifft(pad, axis=1, workers=16, overwrite_x=True), axes=1)
    del pad
    acc += cpu_ref.bp(rc, u[p0:p1], r0[p0:p1], px, py, pz, dr, fref)
    del rc
    if p0 == 0 or (p0 // blk) % 20 == 0:
        print(f'pulses {p1}/{P}  {time.perf_counter() - t0:.0f} s', flush=True)
chips = acc.reshape(len(pts), 2 * half, 2 * half)
np.savez(out, chips=chips, offsets=np.array(offs), names=np.array([p['name'] for p in pts]),
         meta=json.dumps(dict(former='form.py ref (float64, linear, dev/cpu_ref)', oversample=ov, nfft=nfft, P=P, K=K,
                              half=half, seconds=time.perf_counter() - t0, date=time.strftime('%Y-%m-%d'),
                              host=os.uname().nodename, device='cpu (16 threads)')))
print('wrote', out, f'{time.perf_counter() - t0:.0f} s')
