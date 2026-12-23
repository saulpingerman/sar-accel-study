"""Chip comparison functions shared by ice_cmp.py and ss_chips.py."""
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter


def shift(img, dr, dc):
    """img displaced by (dr, dc) pixels (band-limited, circular): out(r, c) = img(r + dr, c + dc)."""
    F = np.fft.fft2(img)
    fr, fc = np.fft.fftfreq(img.shape[0])[:, None], np.fft.fftfreq(img.shape[1])[None, :]
    return np.fft.ifft2(F * np.exp(2j * np.pi * (fr * dr + fc * dc)))


def coherence(a, b, edge=32, win=16):
    """|sum a conj(b)| / sqrt(sum |a|^2 sum |b|^2) with the interferogram's linear phase removed (its fringe taken
    from the peak of its transform, refined), over the chip without its edges, and the median over win x win
    windows."""
    if edge:
        a, b = a[edge:-edge, edge:-edge], b[edge:-edge, edge:-edge]
    I = a * np.conj(b)
    Z = np.fft.fft2(I)
    k = np.unravel_index(np.argmax(np.abs(Z)), Z.shape)

    def sub(v, n):
        y0, y1, y2 = np.abs(v[(n - 1) % len(v)]), np.abs(v[n]), np.abs(v[(n + 1) % len(v)])
        d = y0 - 2 * y1 + y2
        return 0.5 * (y0 - y2) / d if d != 0 else 0.0
    kr, kc = k[0] + sub(Z[:, k[1]], k[0]), k[1] + sub(Z[k[0], :], k[1])
    r, c = np.arange(I.shape[0])[:, None], np.arange(I.shape[1])[None, :]
    I = I * np.exp(-2j * np.pi * (kr * r / I.shape[0] + kc * c / I.shape[1]))
    g = abs(I.sum()) / np.sqrt((np.abs(a) ** 2).sum() * (np.abs(b) ** 2).sum())
    num = uniform_filter(I.real, win) + 1j * uniform_filter(I.imag, win)
    den = np.sqrt(uniform_filter(np.abs(a) ** 2, win) * uniform_filter(np.abs(b) ** 2, win))
    loc = np.abs(num)[win // 2::win, win // 2::win] / np.maximum(den[win // 2::win, win // 2::win], 1e-30)
    fr = ((kr + I.shape[0] / 2) % I.shape[0] - I.shape[0] / 2) / I.shape[0], ((kc + I.shape[1] / 2) % I.shape[1] - I.shape[1] / 2) / I.shape[1]
    return float(g), float(np.median(loc)), fr


def points(v, nmax=12, min_db=22.0, iso=24, half=16):
    """Bright isolated peaks of the vendor chip [rows, cols]: the brightest pixel within `iso` pixels, min_db above the
    chip's median amplitude, 6 dB above everything within iso outside a 9 x 9 box."""
    a = np.abs(v)
    med = np.median(a)
    pk = (a == maximum_filter(a, 2 * iso + 1)) & (a > med * 10 ** (min_db / 20))
    out = []
    for r, c in zip(*np.nonzero(pk)):
        if not (half + 4 <= r < a.shape[0] - half - 4 and half + 4 <= c < a.shape[1] - half - 4):
            continue
        w = a[r - iso:r + iso + 1, c - iso:c + iso + 1].copy()
        w[iso - 4:iso + 5, iso - 4:iso + 5] = 0
        if w.max() < a[r, c] * 10 ** (-6 / 20):
            out.append((a[r, c], r, c))
    return [(r, c) for _, r, c in sorted(out, reverse=True)[:nmax]]




def transfer(F, V, axis=1, nb=64):
    """The transfer function between two co-registered chips along an axis: the cross-spectrum summed over the other
    axis in nb bins across the band (ordered from the band's lower edge; the gap between the spectrum's copies
    found on the second image), after the interferogram's linear phase is removed. -> (coherence [nb] per bin,
    phase [nb] (rad, unwrapped, zero at the band's middle), the fraction of the sampling rate the bins span)."""
    g, gloc, fr = coherence(F, V, edge=0)
    r, c = np.arange(F.shape[0])[:, None], np.arange(F.shape[1])[None, :]
    F = F * np.exp(-2j * np.pi * (fr[0] * r + fr[1] * c))
    A, B = np.fft.fft(F, axis=axis), np.fft.fft(V, axis=axis)
    o = 1 - axis
    X, pa, pb = (A * np.conj(B)).sum(o), (np.abs(A) ** 2).sum(o), (np.abs(B) ** 2).sum(o)
    n = len(X)
    k = max(1, n // 16)
    sm = np.convolve(np.concatenate([pb[-k:], pb, pb[:k]]), np.ones(2 * k + 1), 'valid')
    s0 = int(np.argmin(sm))
    X, pa, pb = (np.roll(v, -s0) for v in (X, pa, pb))
    on = np.flatnonzero(pb > 0.25 * np.median(pb[pb > 0.5 * pb.max()]))
    lo, hi = int(on[0]), int(on[-1]) + 1
    edges = np.linspace(lo, hi, nb + 1).astype(int)
    Xb = np.array([X[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])
    coh = np.abs(Xb) / np.sqrt(np.array([pa[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])
                               * np.array([pb[a:b].sum() for a, b in zip(edges[:-1], edges[1:])]))
    ph = np.unwrap(np.angle(Xb))
    return coh, ph - ph[nb // 2], (hi - lo) / n


def apply_phase(F, ph, axis=1):
    """F with the phase function ph [nb] (over the band, as transfer orders it) removed along an axis, the band found
    on F itself."""
    A = np.fft.fft(F, axis=axis)
    o = 1 - axis
    p = (np.abs(A) ** 2).sum(o)
    n = len(p)
    k = max(1, n // 16)
    sm = np.convolve(np.concatenate([p[-k:], p, p[:k]]), np.ones(2 * k + 1), 'valid')
    s0 = int(np.argmin(sm))
    pr = np.roll(p, -s0)
    on = np.flatnonzero(pr > 0.25 * np.median(pr[pr > 0.5 * pr.max()]))
    lo, hi = int(on[0]), int(on[-1]) + 1
    x = (np.arange(n) - lo) / max(hi - lo, 1)
    corr = np.interp(x, (np.arange(len(ph)) + 0.5) / len(ph), ph)
    corr = np.roll(corr, s0)
    shape = [1, 1]; shape[axis] = n
    return np.fft.ifft(A * np.exp(-1j * corr).reshape(shape), axis=axis)
