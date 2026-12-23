"""Form 512 x 512 patches of the Panama image in float64 with the receive models of kernel.py, from the study's own
prepared phase history (data_local/panama.npz) and the CPHD's per-vector parameters, with the reference former's
Taylor windows, 16-times oversampled profiles and linear interpolation (form.py ref).

  pass 1:  python -I form_panama.py 1 <out.npz> [--test]
           the paper's four regions and four patches on the diagonal from the scene reference point (the image
           center) to the corner region; models mid (with its e1, e2 derivatives), rxtime and cphd on every patch,
           isce on the corner region
  pass 2:  python -I form_panama.py 2 <out.npz> <shifts.json>
           the midpoint model at shifted pixel positions x + s (s per patch and target model, in m along e1, e2),
           with its derivatives, for the registration of the midpoint image to each other model."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import scipy.fft
from scipy.signal.windows import taylor
import geom, kernel

C = geom.C
NAMES = {0: 'mid', 2: 'rxtime', 3: 'cphd', 4: 'isce'}
PATCHES = {'locks': (3400, 6700), 'port': (9500, 1150), 'ships': (6400, 2650), 'corner': (11400, 8000)}
c0, c1 = (6103 - 256, 4404 - 256), PATCHES['corner']
for k, f in enumerate((0.0, 0.25, 0.5, 0.75)):
    PATCHES[f'diag{k}'] = (int(round(c0[0] + f * (c1[0] - c0[0]))), int(round(c0[1] + f * (c1[1] - c0[1]))))


def grid():
    d = np.load(geom.PANAMA_NPZ)
    return dict(nx=int(d['nx']), ny=int(d['ny']), spx=float(d['spx']), spy=float(d['spy']), e1=np.asarray(d['e1'], np.float64),
                e2=np.asarray(d['e2'], np.float64), fmin=float(d['fmin']), df=float(d['df']))


def patch_points(G, i0, j0, n=512, s=(0.0, 0.0)):
    """Pixel positions of an n x n patch, moved by s: (s1, s2) m along e1, e2, or {'s': [s1, s2], 'A': [[a11, a12],
    [a21, a22]]} for an affine move s + A xi, xi the pixel's offset (m) from the patch center along e1, e2."""
    I, J = np.meshgrid(np.arange(i0, i0 + n), np.arange(j0, j0 + n), indexing='ij')
    X = (I.ravel() - G['nx'] / 2.0) * G['spx']
    Y = (J.ravel() - G['ny'] / 2.0) * G['spy']
    if isinstance(s, dict):
        A = np.asarray(s['A'], float)
        xi1 = (I.ravel() - (i0 + (n - 1) / 2.0)) * G['spx']; xi2 = (J.ravel() - (j0 + (n - 1) / 2.0)) * G['spy']
        X, Y = X + s['s'][0] + A[0, 0] * xi1 + A[0, 1] * xi2, Y + s['s'][1] + A[1, 0] * xi1 + A[1, 1] * xi2
    else:
        X, Y = X + s[0], Y + s[1]
    return X[:, None] * G['e1'][None] + Y[:, None] * G['e2'][None]


def main():
    mode = int(sys.argv[1]); out = sys.argv[2]; test = '--test' in sys.argv
    n = 128 if test else 512  # (--test: a 128 x 128 corner of the lock region)
    G = grid()
    g = geom.panama_geometry()
    pa = kernel.pulse_arrays(g)
    jobs = []                                       # (patch, target label, model id, shift)
    if mode == 1:
        for name in (['locks'] if test else PATCHES):
            for md in (0, 2, 3):
                jobs.append((name, NAMES[md], md, (0.0, 0.0)))
            if name == 'corner' or test:
                jobs.append((name, 'isce', 4, (0.0, 0.0)))
    else:
        sh = json.load(open(sys.argv[3]))
        for name, d in sh.items():
            for tgt, s in d.items():
                jobs.append((name, f'mid@{tgt}', 0, s if isinstance(s, dict) else tuple(s)))
    pts, mid, sl = [], [], {}
    o = 0
    for name, lab, md, s in jobs:
        X = patch_points(G, *PATCHES[name], n=n, s=s)
        pts.append(X); mid.append(np.full(len(X), md, np.int64))
        sl[(name, lab)] = (o, o + len(X)); o += len(X)
    pts = np.ascontiguousarray(np.concatenate(pts)); mid = np.concatenate(mid)
    print(len(jobs), 'jobs', len(pts), 'points', flush=True)
    d = np.load(geom.PANAMA_NPZ)
    S = d['S']
    P, K = S.shape
    h = K // 2
    nf = 1 << int(np.ceil(np.log2(16 * K)))
    drr = C / (2.0 * G['df'] * nf)
    fref = G['fmin'] + h * G['df']
    wp = taylor(P, nbar=4, sll=35.0, norm=False).astype(np.float32).astype(np.float64)
    wk = taylor(K, nbar=4, sll=35.0, norm=False).astype(np.float32).astype(np.float64)
    acc = np.zeros(len(pts), np.complex128); d1 = np.zeros_like(acc); d2 = np.zeros_like(acc)
    blk = 128
    t0 = time.perf_counter(); tk = 0.0
    for p0 in range(0, P, blk):
        p1 = min(P, p0 + blk)
        Sw = S[p0:p1].astype(np.complex128)
        Sw *= wp[p0:p1, None]
        Sw *= wk[None, :]
        pad = np.zeros((p1 - p0, nf), np.complex128)
        pad[:, :K - h] = Sw[:, h:]; pad[:, nf - h:] = Sw[:, :h]
        del Sw
        prof = scipy.fft.fftshift(scipy.fft.ifft(pad, axis=1, workers=16), axes=1)
        del pad
        t1 = time.perf_counter()
        kernel.accum(acc, d1, d2, prof, p0, drr, float(nf // 2), 2.0 * fref / C, fref, pts, mid, G['e1'], G['e2'],
                     pa['tx'], pa['rcv'], pa['txv'], pa['rcvv'], pa['amid'], pa['DS'], pa['twoS'], pa['rdS'],
                     pa['afdop'], pa['a1'], pa['a2'], pa['fxc'])
        tk += time.perf_counter() - t1
        if p0 // blk % 20 == 0:
            print(f'pulses {p1}/{P}  {time.perf_counter() - t0:.0f} s (kernel {tk:.0f} s)', flush=True)
    res = {}
    for (name, lab), (a, b) in sl.items():
        res[f'{name}/{lab}'] = acc[a:b].reshape(n, n)
        if lab.startswith('mid'):
            res[f'{name}/{lab}/d1'] = d1[a:b].reshape(n, n)
            res[f'{name}/{lab}/d2'] = d2[a:b].reshape(n, n)
    meta = dict(mode=mode, n=n, patches={k: list(v) for k, v in PATCHES.items()}, nfft=nf, drr=drr, fref=fref,
                seconds=time.perf_counter() - t0, kernel_seconds=tk, jobs=[(a, b, c, s if isinstance(s, dict) else list(s)) for a, b, c, s in jobs],
                ant_check_max_m=g['ant_check_max_m'])
    np.savez(out, meta=json.dumps(meta), **res)
    print('saved', out, json.dumps({k: v for k, v in meta.items() if k != 'jobs'}), flush=True)
    if test:
        ref = np.load(f'{geom.DL}/bp_numba_fp64.npy', mmap_mode='r')
        i0, j0 = PATCHES['locks']
        r = np.array(ref[i0:i0 + n, j0:j0 + n])
        a = res['locks/mid']
        print('mid vs bp_numba_fp64 crop (dB):', 10 * np.log10(np.sum(np.abs(a - r) ** 2) / np.sum(np.abs(r) ** 2)))
        for lab in ('rxtime', 'cphd', 'isce'):
            b = res[f'locks/{lab}']
            gg = np.vdot(a, b) / np.vdot(a, a)
            print(lab, 'vs mid (dB):', 10 * np.log10(np.sum(np.abs(gg * a - b) ** 2) / np.sum(np.abs(b) ** 2)))


if __name__ == '__main__':
    main()
