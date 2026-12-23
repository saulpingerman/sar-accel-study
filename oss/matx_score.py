"""Score MatX sarbp images of the Panama collection (written by its example as [ny][nx] complex64 on the reference's
grid, see matx_prep.py), or a FastSAR image saved as .npy [nx][ny], against the float64 reference: the error measure of the study on the lock, port and ship
regions (512 by 512 pixels, as for torchbp) and over the whole image.

    python -I matx_score.py <reference .npy> <image .raw> <nx> <ny> <label> <out json>
"""
import json, sys
import numpy as np

ref_p, raw, nx, ny, label, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
ref = np.load(ref_p, mmap_mode='r')
img = np.load(raw, mmap_mode='r') if raw.endswith('.npy') else np.fromfile(raw, np.complex64).reshape(ny, nx).T
crops = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650)); h = 512
nx = img.shape[0]


def err(a, b):
    a, b = a.astype(np.complex128).ravel(), b.astype(np.complex128).ravel()
    g = np.vdot(a, b) / np.vdot(a, a)
    return float(10 * np.log10(np.sum(np.abs(g * a - b) ** 2) / np.sum(np.abs(b) ** 2)))


res = dict(label=label, regions={k: err(img[i:i + h, j:j + h], np.asarray(ref[i:i + h, j:j + h])) for k, (i, j) in crops.items()})
num = den = 0.0
for i0 in range(0, nx, 1024):
    blk_a = img[i0:i0 + 1024].astype(np.complex128); blk_b = np.asarray(ref[i0:i0 + 1024]).astype(np.complex128)
    num += np.vdot(blk_a, blk_b); den += np.vdot(blk_a, blk_a)
g = num / den
e = r = 0.0
for i0 in range(0, nx, 1024):
    blk_a = img[i0:i0 + 1024].astype(np.complex128); blk_b = np.asarray(ref[i0:i0 + 1024]).astype(np.complex128)
    e += np.sum(np.abs(g * blk_a - blk_b) ** 2); r += np.sum(np.abs(blk_b) ** 2)
res['whole'] = float(10 * np.log10(e / r))
print(json.dumps(res), flush=True)
try:
    allr = json.load(open(out))
except (OSError, ValueError):
    allr = []
allr.append(res)
json.dump(allr, open(out, 'w'), indent=1)
