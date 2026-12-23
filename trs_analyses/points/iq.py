"""Sidelobe figures with a fixed main lobe, the companion of fastsar.quality.point_target for responses whose first
nulls fill in.

point_target bounds the main lobe of each cut at its first minima. A quadratic phase error fills the first nulls and
merges the near sidelobes into a shoulder of the main lobe, so the minima move out, the shoulder counts as main lobe,
and PSLR and ISLR can improve while the response degrades. Here the main lobe is instead the ideal's: on each cut the
interval between the ideal's first minima (as offsets from its peak), and in two dimensions the rectangle of the two,
placed at the measured response's own peak. Everything else in the 64 x 64 pixel patch is sidelobe.
"""
import numpy as np


def _bounds(P, c):
    lo = c
    while lo > 0 and P[lo - 1] < P[lo]:
        lo -= 1
    hi = c
    while hi < len(P) - 1 and P[hi + 1] < P[hi]:
        hi += 1
    return lo, hi


def lobes(U):
    """U: upsampled complex patch of the ideal -> (peak index (a, b), main-lobe offsets ((a_lo, a_hi), (b_lo, b_hi)))
    relative to the peak, from the first minima of the two cuts."""
    P = np.abs(U) ** 2
    a, b = np.unravel_index(np.argmax(P), P.shape)
    alo, ahi = _bounds(P[:, b], a)
    blo, bhi = _bounds(P[a, :], b)
    return (a, b), ((alo - a, ahi - a), (blo - b, bhi - b))


def fixed(U, off):
    """Sidelobe figures of the upsampled patch U with the main lobe of offsets `off` (from lobes() of the ideal) about
    U's own peak: dict(pslr_az_f, pslr_rg_f, islr_az_f, islr_rg_f, islr_2d_f) in dB."""
    P = np.abs(U) ** 2
    a, b = np.unravel_index(np.argmax(P), P.shape)
    (al, ah), (bl, bh) = off
    out = {}
    for tag, cut, c, lo, hi in (('az', P[:, b], a, a + al, a + ah), ('rg', P[a, :], b, b + bl, b + bh)):
        lo, hi = max(lo, 0), min(hi, len(cut) - 1)
        side = np.concatenate([cut[:lo], cut[hi + 1:]])
        out[f'pslr_{tag}_f'] = float(10 * np.log10(side.max() / cut[c]))
        out[f'islr_{tag}_f'] = float(10 * np.log10(side.sum() / cut[lo:hi + 1].sum()))
    main = P[max(a + al, 0):a + ah + 1, max(b + bl, 0):b + bh + 1].sum()
    out['islr_2d_f'] = float(10 * np.log10((P.sum() - main) / main))
    return out


def upsample_like(patch, ref_patch, up=16):
    """fastsar.quality.upsample of `patch` with the band shifts chosen on `ref_patch`, so that two patches of one
    point (a configuration and the ideal) share one band and their upsampled values compare sample by sample."""
    from fastsar import quality
    A = np.fft.fft(np.asarray(patch, np.complex128), axis=0)
    G = np.fft.fft(A, axis=1)
    Gr = np.fft.fft(np.fft.fft(np.asarray(ref_patch, np.complex128), axis=0), axis=1)
    s = quality._gap_shift(np.sum(np.abs(Gr) ** 2, 1))
    rows = quality._row_shifts(Gr, s)
    A = quality._up_axis1(G, up, rows)
    return quality._up_axis1(A.T, up, [s] * A.shape[1]).T
