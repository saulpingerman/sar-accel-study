#!/usr/bin/env python3
"""Registration of the second pass to the first on the common ground grid (grid.json), and the registered second
pass. Both passes are formed on the four analysis blocks by FastSAR's exact backprojection (ExactFormer, cpu backend,
cubic, the block's centre given), the offset of the second pass is measured on each block (cross-correlation of the
5 by 5 averaged intensities in dB, then of the complex images, upsampled 64 times around its peak), and one
translation is taken: the orbit and timing knowledge of the two files. The registered second pass is the
collection whose antenna positions are moved by minus that translation and whose samples are re-referenced from
|ant| to |ant - d| (half the two-way path, as the file compensates): its image at pixel p is the original's at
p + d, formed directly (what FastSAR's stack.register(apply='reform') does), so no image is resampled.

  python -I register.py measure <panama.npz> <pass2.npz> <grid.json> <out.json> [block size]
  python -I register.py apply   <pass2.npz> <out.json> <pass2s.npz>
  python -I register.py check   <panama.npz> <pass2s.npz> <grid.json> <out.json> [block size]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402

import fastsar  # noqa: E402
from fastsar import io as fio  # noqa: E402


def block_center(g, blk, B):
    i0, j0, bi, bj = blk
    ci, cj = i0 + bi // 2 - B // 2, j0 + bj // 2 - B // 2          # a B x B block centred in the analysis block
    e1, e2 = np.array(g['e1']), np.array(g['e2'])
    c = ((ci + B / 2.0 - g['nx'] / 2.0) * g['spx']) * e1 + ((cj + B / 2.0 - g['ny'] / 2.0) * g['spy']) * e2
    return c, (ci, cj)


def form_blocks(path, g, B, cache=None):
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return {n: (z[n], tuple(z[n + '_ij'])) for n in g['blocks']}
    d = np.load(path)
    S = d['S']
    out = {}
    for name, blk in g['blocks'].items():
        c, ij = block_center(g, blk, B)
        t = time.time()
        f = fastsar.ExactFormer(d['ant'], float(d['fmin']), float(d['df']), S.shape[1], B, B, g['spx'], g['spy'],
                                np.array(g['e1']), np.array(g['e2']), backend='cpu', center=c)
        out[name] = (f(S), ij)
        print(path.split('/')[-1], name, ij, f'{time.time() - t:.1f} s', flush=True)
    if cache:
        np.savez(cache, **{n: v[0] for n, v in out.items()}, **{n + '_ij': np.array(v[1]) for n, v in out.items()})
    return out


def xcorr_peak(F, up=64, win=1.5):
    """Peak (subpixel) of |ifft2(F)|: integer peak, then a DFT of F upsampled `up` times over +-win pixels."""
    c = np.abs(np.fft.ifft2(F))
    n1, n2 = F.shape
    k = np.unravel_index(np.argmax(c), c.shape)
    s0 = np.array([k[0] if k[0] <= n1 // 2 else k[0] - n1, k[1] if k[1] <= n2 // 2 else k[1] - n2], float)
    sig = float(c.max() / np.sqrt((c ** 2).mean()))
    m = int(2 * win * up) + 1
    off = np.arange(m) / up - win
    f1, f2 = np.fft.fftfreq(n1), np.fft.fftfreq(n2)
    E1 = np.exp(2j * np.pi * np.outer(s0[0] + off, f1))
    E2 = np.exp(2j * np.pi * np.outer(f2, s0[1] + off))
    cu = np.abs(E1 @ F @ E2)
    k2 = np.unravel_index(np.argmax(cu), cu.shape)
    return s0 + off[list(k2)], sig, float(cu.max() / (n1 * n2))


def carrier(I):
    """Spectral centroid of a complex image (cycles per pixel along each axis, circular mean)."""
    P = np.abs(np.fft.fft2(I)) ** 2
    out = []
    for ax in (0, 1):
        p = P.sum(1 - ax)
        f = np.fft.fftfreq(len(p))
        out.append(float(np.angle(np.sum(p * np.exp(2j * np.pi * f))) / (2 * np.pi)))
    return np.array(out)


def offsets(I1, I2, patch=128, step=96, min_coh=0.4):
    """Shift s with I1(p + s) ~ I2(p) [pixels]: incoherent over the block, then coherent per patch (both images taken
    to baseband with their mean carrier, so that no part of their spectrum wraps), the median over the patches whose
    peak coherence exceeds min_coh."""
    def db(I):
        x = 10 * np.log10(uniform_filter(np.abs(I) ** 2, 5) + 1e-30)
        lo, hi = np.percentile(x, [1, 99.5])
        x = np.clip(x, lo, hi)
        return x - uniform_filter(x, 33)
    a, b = db(I1), db(I2)
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    s_inc, sig_inc, _ = xcorr_peak(np.fft.fft2(a * w) * np.conj(np.fft.fft2(b * w)), up=16)
    si = np.round(s_inc).astype(int)
    I2r = np.roll(I2, tuple(si), axis=(0, 1))
    fc = 0.5 * (carrier(I1) + carrier(I2))
    n1, n2 = I1.shape
    ramp = np.exp(-2j * np.pi * (fc[0] * np.arange(n1)[:, None] + fc[1] * np.arange(n2)[None, :]))
    J1, J2 = I1 * ramp, I2r * ramp
    wp = np.outer(np.hanning(patch), np.hanning(patch))
    found = []
    for i in range(16, n1 - patch - 16, step):
        for j in range(16, n2 - patch - 16, step):
            x, y = J1[i:i + patch, j:j + patch] * wp, J2[i:i + patch, j:j + patch] * wp
            nrm = np.sqrt(np.sum(np.abs(x) ** 2) * np.sum(np.abs(y) ** 2))
            if nrm == 0:
                continue
            sc, sig, pk = xcorr_peak(np.fft.fft2(x) * np.conj(np.fft.fft2(y)), up=32, win=1.0)
            coh = pk / nrm
            if coh > min_coh and np.all(np.abs(sc) < 3):
                found.append((sc[0], sc[1], coh))
    f = np.array(found).reshape(-1, 3)
    med = np.median(f[:, :2], 0) if len(f) else np.array([np.nan, np.nan])
    iqr = (np.percentile(f[:, :2], 75, 0) - np.percentile(f[:, :2], 25, 0)) if len(f) else np.array([np.nan, np.nan])
    return dict(incoherent=s_inc.tolist(), incoherent_significance=sig_inc, coherent=(med + si).tolist(), coherent_iqr=iqr.tolist(),
                patches_used=int(len(f)), patch_coherence_median=float(np.median(f[:, 2])) if len(f) else 0.0, carrier=fc.tolist())


def fshift(I, s, fc):
    """I(p - s) for a complex image on the carrier fc (cycles per pixel): taken to baseband, moved by a phase ramp on
    its spectrum, put back on the carrier at p - s. For the estimate only; the registered pass is formed, not shifted."""
    n1, n2 = I.shape
    g1, g2 = np.arange(n1)[:, None], np.arange(n2)[None, :]
    F = np.fft.fft2(I * np.exp(-2j * np.pi * (fc[0] * g1 + fc[1] * g2)))
    k1, k2 = np.fft.fftfreq(n1)[:, None], np.fft.fftfreq(n2)[None, :]
    J = np.fft.ifft2(F * np.exp(-2j * np.pi * (k1 * s[0] + k2 * s[1])))
    return J * np.exp(2j * np.pi * (fc[0] * (g1 - s[0]) + fc[1] * (g2 - s[1])))


def local_coherence(a, b, w):
    p = a * np.conj(b)
    num = uniform_filter(p.real, w) + 1j * uniform_filter(p.imag, w)
    return np.abs(num) / np.sqrt(uniform_filter(np.abs(a) ** 2, w) * uniform_filter(np.abs(b) ** 2, w) + 1e-30)


def refine(I1, I2, s0, half=0.5, step=0.05, w=9, thr=0.7, m=48):
    """The shift s (I1(p + s) = I2(p)) that maximizes the mean w x w coherence over the pixels coherent at s0 (above
    thr), searched over s0 +- half: (s, the mean coherence there, the number of pixels)."""
    fc = 0.5 * (carrier(I1) + carrier(I2))
    c0 = local_coherence(I1, fshift(I2, s0, fc), w)[m:-m, m:-m]
    mask = c0 > thr
    best = None
    grid = np.arange(-half, half + 1e-9, step)
    surf = np.zeros((len(grid), len(grid)))
    for a_, da in enumerate(grid):
        for b_, db in enumerate(grid):
            s = (s0[0] + da, s0[1] + db)
            v = float(local_coherence(I1, fshift(I2, s, fc), w)[m:-m, m:-m][mask].mean())
            surf[a_, b_] = v
            if best is None or v > best[0]:
                best = (v, s)
    # parabola through the peak's neighbours, per axis
    a_, b_ = np.unravel_index(np.argmax(surf), surf.shape)
    s = list(best[1])
    for ax, (k, n) in enumerate(((a_, len(grid)), (b_, len(grid)))):
        if 0 < k < n - 1:
            y = surf[k - 1:k + 2, b_] if ax == 0 else surf[a_, k - 1:k + 2]
            den = y[0] - 2 * y[1] + y[2]
            if den < 0:
                s[ax] += step * 0.5 * (y[0] - y[2]) / den
    return [float(v) for v in s], best[0], int(mask.sum())


def main():
    mode = sys.argv[1]
    if mode in ('measure', 'check'):
        p1, p2, gpath, opath = sys.argv[2:6]
        B = int(sys.argv[6]) if len(sys.argv) > 6 else 1024
        g = json.load(open(gpath))
        cdir = os.path.dirname(os.path.abspath(p2))
        b1 = form_blocks(p1, g, B, f'{cdir}/blocks_{mode}_pass1_{B}.npz')
        b2 = form_blocks(p2, g, B, f'{cdir}/blocks_{mode}_pass2_{B}.npz')
        res = {}
        for name in g['blocks']:
            res[name] = offsets(b1[name][0], b2[name][0])
            res[name]['block_origin'] = list(b1[name][1])
            print(name, {k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 4)) for k, v in res[name].items()}, flush=True)
        rec = json.load(open(opath)) if os.path.exists(opath) else {}
        sh = np.array([res[n]['coherent'] for n in res])
        rec[mode] = dict(block_size=B, blocks=res, median_px=np.median(sh, 0).tolist(), spread_px=(sh.max(0) - sh.min(0)).tolist(),
                         former="fastsar.ExactFormer(..., backend='cpu', center=block centre), cubic, 8x", fastsar_version=fastsar.__version__,
                         date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), convention='s with I1(p + s) = I2(p), pixels along (e1, e2)')
        if mode == 'measure':
            # weighted by the coherent significance
            wts = np.array([res[n]['patches_used'] for n in res], float)
            s = (sh * wts[:, None]).sum(0) / wts.sum()
            rec['translation_px'] = s.tolist()
            rec['translation_m'] = [float(-s[0] * g['spx']), float(-s[1] * g['spy'])]
            rec['note'] = 'the registered second pass is the original formed at p + d, d = -s (m along e1, e2)'
            rec['e1'], rec['e2'] = g['e1'], g['e2']
        json.dump(rec, open(opath, 'w'), indent=1)
        return
    if mode == 'refine':
        gpath, opath = sys.argv[2:4]
        names = sys.argv[4].split(',')
        B = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
        g = json.load(open(gpath))
        rec = json.load(open(opath))
        cdir = os.path.dirname(os.path.abspath(sys.argv[6])) if len(sys.argv) > 6 else None
        z1, z2 = np.load(f'{cdir}/blocks_measure_pass1_{B}.npz'), np.load(f'{cdir}/blocks_measure_pass2_{B}.npz')
        s0 = np.median(np.array([rec['measure']['blocks'][n]['coherent'] for n in names]), 0)
        out = {}
        for n in names:
            s, v, npx = refine(z1[n], z2[n], s0)
            out[n] = dict(shift_px=s, mean_coherence=v, pixels=npx)
            print(n, out[n], flush=True)
        wts = np.array([out[n]['pixels'] for n in names], float)
        sh = np.array([out[n]['shift_px'] for n in names])
        s = (sh * wts[:, None]).sum(0) / wts.sum()
        rec['refine'] = dict(start_px=s0.tolist(), blocks=out, method='mean 9 x 9 coherence over the pixels above 0.7 at the start, '
                             'second pass moved by Fourier shift at baseband, grid of 0.05 px over +-0.5 px and a parabola')
        rec['translation_px'] = s.tolist()
        rec['translation_m'] = [float(-s[0] * g['spx']), float(-s[1] * g['spy'])]
        rec['note'] = 'the registered second pass is the original formed at p + d, d = -s (m along e1, e2)'
        rec['e1'], rec['e2'] = g['e1'], g['e2']
        json.dump(rec, open(opath, 'w'), indent=1)
        print('translation px', s, 'm', rec['translation_m'])
        return
    if mode == 'apply':
        p2, opath, out = sys.argv[2:5]
        rec = json.load(open(opath))
        dm = rec['translation_m']
        delta = dm[0] * np.array(rec['e1']) + dm[1] * np.array(rec['e2'])
        d = np.load(p2)
        tx, rcv = d['tx'] - delta, d['rcv'] - delta
        ref_old = 0.5 * (np.linalg.norm(d['tx'], axis=1) + np.linalg.norm(d['rcv'], axis=1))
        ref_new = 0.5 * (np.linalg.norm(tx, axis=1) + np.linalg.norm(rcv, axis=1))
        S = fio.rereference(d['S'], float(d['fmin']), float(d['df']), ref_old - ref_new)
        info = json.loads(str(d['info']))
        info['registered'] = dict(delta_m=delta.tolist(), how='antenna positions moved by -delta, samples re-referenced (fastsar.io.rereference)')
        np.savez(out, S=S, ant=0.5 * (tx + rcv), tx=tx, rcv=rcv, fmin=d['fmin'], df=d['df'], nx=d['nx'], ny=d['ny'], spx=d['spx'], spy=d['spy'],
                 e1=d['e1'], e2=d['e2'], info=json.dumps(info))
        rec['applied'] = dict(delta_frame_m=delta.tolist(), out=os.path.basename(out))
        json.dump(rec, open(opath, 'w'), indent=1)
        print('wrote', out, delta)


if __name__ == '__main__':
    main()
