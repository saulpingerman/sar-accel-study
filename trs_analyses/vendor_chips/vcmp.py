"""Helpers of the vendor comparisons: a form_cphd product saved by form_ss.py against a vendor SICD on the SICD's
pixels (the product's plane image sampled where each SICD pixel's range and range rate meet that plane)."""
import os, sys
if os.environ.get('FASTSAR_SRC'):
    sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
from scipy.ndimage import map_coordinates
from fastsar import io, _sicdxml


def load_product(prefix):
    g = dict(np.load(prefix + '_grid.npz'))
    img = np.load(prefix + '_img.npy', mmap_mode='r')
    return img, g


class Rows:
    """The pixels of a SICD whose NITF holds the image in several segments (ICEYE's 13 GB file), left in the file:
    px[r0:r1, c0:c1] reads those rows from the segments' memory maps (io.read_sicd would join the segments in memory)."""

    def __init__(self, maps):
        self.maps = maps
        self.starts = np.concatenate([[0], np.cumsum([len(m) for m in maps])])
        self.shape = (int(self.starts[-1]),) + maps[0].shape[1:]
        self.ndim = maps[0].ndim

    def __getitem__(self, key):
        rs, cs = key
        r0, r1, _ = rs.indices(self.shape[0])
        out = []
        for k, m in enumerate(self.maps):
            a, b = max(r0, self.starts[k]), min(r1, self.starts[k + 1])
            if b > a:
                out.append(np.asarray(m[a - self.starts[k]:b - self.starts[k], cs]))
        return out[0] if len(out) == 1 else np.concatenate(out)


def vendor_pixels(path):
    from fastsar import _nitf
    sm = _sicdxml.read(path)
    nit = _nitf.read(path)
    nit.shape(0)
    maps = [nit._segment(nit.images[i])[0] for i in nit._group(0)]
    return (maps[0] if len(maps) == 1 else Rows(maps)), sm


def chip(px, r0, r1, c0, c1):
    """complex64 [r1 - r0, c1 - c0] of a SICD memory map (int16 pairs or complex)."""
    a = px[r0:r1, c0:c1]
    if a.ndim == 3:
        a = a.astype(np.float32)
        return (a[..., 0] + 1j * a[..., 1]).astype(np.complex64)
    return np.asarray(a).astype(np.complex64)


class Map:
    """SICD pixel (row, col) -> the product's fractional pixel (i, j), through the SICD's projection onto the
    product's plane; evaluated on a lattice and interpolated linearly."""

    def __init__(self, sm, g, shape, step=64):
        self.model = _sicdxml._Model(sm)
        R, o_ecf = g['R'], g['origin_ecf']
        self.R, self.o_ecf, self.g = R, o_ecf, g
        self.gref = g['origin'] @ R + o_ecf                # a point of the plane (pixel 0, 0), ECF
        self.uz = R[2]
        self.rows = np.arange(0, shape[0] + step, step, dtype=np.float64)
        self.cols = np.arange(0, shape[1] + step, step, dtype=np.float64)
        rr, cc = np.meshgrid(self.rows, self.cols, indexing='ij')
        ij = self.exact(rr.ravel(), cc.ravel())
        self.i = ij[0].reshape(rr.shape); self.j = ij[1].reshape(rr.shape)
        self.step = step

    def exact(self, rows, cols):
        ecf = _sicdxml.image_to_ground(self.model, np.stack([rows, cols], -1), projection_type='PLANE', gref=self.gref, ugpn=self.uz)
        loc = (ecf - self.o_ecf) @ self.R.T
        d = loc - self.g['origin']
        return (d @ self.g['e1']) / float(self.g['spx']), (d @ self.g['e2']) / float(self.g['spy'])

    def __call__(self, rows, cols):
        """rows [n], cols [m] -> i, j [n, m] (bilinear from the lattice)."""
        fr, fc = np.asarray(rows, np.float64) / self.step, np.asarray(cols, np.float64) / self.step
        co = np.meshgrid(fr, fc, indexing='ij')
        return (map_coordinates(self.i, co, order=1, mode='nearest'), map_coordinates(self.j, co, order=1, mode='nearest'))


def sample_power(img, i, j, order=1):
    """|img|^2 of a product (memory map) at fractional pixels i, j [n, m] (zeros outside)."""
    i0, i1 = int(np.floor(np.nanmin(i))) - 2, int(np.ceil(np.nanmax(i))) + 3
    j0, j1 = int(np.floor(np.nanmin(j))) - 2, int(np.ceil(np.nanmax(j))) + 3
    a0, a1, b0, b1 = max(i0, 0), min(i1, img.shape[0]), max(j0, 0), min(j1, img.shape[1])
    if a1 <= a0 or b1 <= b0:
        return np.zeros(i.shape, np.float32)
    p = np.abs(np.asarray(img[a0:a1, b0:b1])) ** 2
    return map_coordinates(p, [i - a0, j - b0], order=order, mode='constant', cval=0.0).astype(np.float32)


def ncc(a, b, search=24):
    """Normalized cross-correlation of two real tiles over shifts within +-search (circular, by FFT): -> (zero-shift
    value, peak value, shift of b relative to a in pixels (rows, cols), sub-pixel by parabolas)."""
    a = a - a.mean(); b = b - b.mean()
    na, nb = np.sqrt((a * a).sum()), np.sqrt((b * b).sum())
    if na == 0 or nb == 0:
        return 0.0, 0.0, (np.nan, np.nan)
    X = np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b), s=a.shape) / (na * nb)
    Xs = np.fft.fftshift(X)
    c0, c1 = a.shape[0] // 2, a.shape[1] // 2
    win = Xs[c0 - search:c0 + search + 1, c1 - search:c1 + search + 1]
    k = np.unravel_index(np.argmax(win), win.shape)
    pk = float(win[k])

    def sub(v, n):
        if 0 < n < len(v) - 1:
            d = v[n - 1] - 2 * v[n] + v[n + 1]
            return 0.5 * (v[n - 1] - v[n + 1]) / d if d != 0 else 0.0
        return 0.0
    dr = k[0] - search + sub(win[:, k[1]], k[0]); dc = k[1] - search + sub(win[k[0], :], k[1])
    return float(X[0, 0]), pk, (dr, dc)
