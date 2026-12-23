"""MatX sar_bp on the Umbra Panama collection: the .sarbp input of MatX's sarbp example (format version 2) written from
the study's arrays, as the other open-source implementations received them: the Taylor-windowed phase history
(nbar 4, -35 dB, both axes) and antenna positions of the reference, on the reference's pixel grid.

The example's grid is a start and a stride along the x and y axes of a local frame at z = 0. Here the frame is the
reference's: origin at the reference point, x along e1 (image rows i, nx pixels), y along e2 (columns j, ny pixels),
z along e1 x e2, so that pixel (i, j) lies at ((i - nx/2) spx, (j - ny/2) spy, 0) as in the reference. The example
writes its image as [height = ny][width = nx]. range_to_mcp is the distance from each antenna position to the
reference point, to which the phase history is motion compensated. FX domain, complex64 samples, sgn -1 (an inverse
FFT forms the profiles), phase reference the frequency of sample floor(K/2), which the example moves to bin zero.

    python -I matx_prep.py <panama.npz> <out.sarbp>
"""
import struct, sys
import numpy as np
from scipy.signal.windows import taylor

C = 299792458.0
src, out = sys.argv[1:3]
d = np.load(src)
S = d['S']; ant = d['ant'].astype(np.float64)
fmin, df = float(d['fmin']), float(d['df'])
nx, ny, spx, spy = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy'])
e1, e2 = d['e1'].astype(np.float64), d['e2'].astype(np.float64)
P, K = S.shape
n = np.cross(e1, e2)
pos = np.stack([ant @ e1, ant @ e2, ant @ n], 1)
rtm = np.linalg.norm(ant, axis=1)
assert np.allclose(np.linalg.norm(pos, axis=1), rtm, rtol=0, atol=1e-5)      # e1, e2 orthonormal to about 1e-10
wp = taylor(P, nbar=4, sll=35.0, norm=False).astype(np.float32)
wk = taylor(K, nbar=4, sll=35.0, norm=False).astype(np.float32)

h = bytearray(256)
h[0:8] = b'SARBP\x02\x00\x00'
struct.pack_into('<IIII', h, 8, P, K, nx, ny)
struct.pack_into('<d', h, 24, fmin + (K // 2) * df)          # phase reference: the sample moved to bin zero
struct.pack_into('<d', h, 32, C / (2 * K * df))               # range-bin spacing of a K-point inverse FFT
struct.pack_into('<d', h, 40, K * df)
struct.pack_into('<d', h, 48, spx)
struct.pack_into('<ddd', h, 56, -(nx / 2) * spx, -(ny / 2) * spy, 0.0)
struct.pack_into('<dd', h, 80, spx, spy)
struct.pack_into('<I', h, 96, 1)                              # FX domain, complex64 samples
struct.pack_into('<i', h, 100, -1)
struct.pack_into('<II', h, 104, K, 48)
dt = np.dtype([('pos', '<f8', 3), ('rtm', '<f8'), ('toa', '<f8', 2), ('s', '<c8', K)])
with open(out, 'wb') as f:
    f.write(h)
    for p0 in range(0, P, 1024):
        sl = slice(p0, min(P, p0 + 1024))
        rec = np.zeros(sl.stop - sl.start, dt)
        rec['pos'], rec['rtm'] = pos[sl], rtm[sl]
        rec['s'] = S[sl] * wp[sl, None] * wk[None, :]
        rec.tofile(f)
print(f'wrote {out}: {P} pulses, {K} samples, image {nx} x {ny} at {spx:.4f} x {spy:.4f} m, '
      f'range to the reference {rtm.min():.0f} to {rtm.max():.0f} m', flush=True)
