#!/usr/bin/env python3
"""The float64 reference image (form.py `ref`: the study's Numba exact backprojection, Taylor windows nbar 4 and
-35 dB over pulses and samples, range profiles oversampled REF_OVERSAMPLE times, 16 as for bp_numba_fp64.npy, linear
interpolation) on blocks of a grid, with the pulses range compressed and backprojected in chunks so that the
oversampled profiles never exceed a few GB (the sum over pulses is the same; only its order changes).

  python -I ref_blocks.py <scene.npz> <grid.json | vendor> <out.npz> [block names | all] [chunk]

grid.json: the common ground grid and its blocks (ground_grid.py). 'vendor': the scene's own vendor grid with the
validation block given by INSAR_VENDOR_BLOCK=i0,j0,ni,nj. Writes complex128 blocks and the run's record.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.expandvars('$STUDY'))
import numpy as np  # noqa: E402
from scipy.signal.windows import taylor  # noqa: E402

from dev import cpu_ref  # noqa: E402
from dev.sim import Collect  # noqa: E402

C = 299792458.0


def main():
    scene, gspec, out = sys.argv[1:4]
    names = sys.argv[4] if len(sys.argv) > 4 else 'all'
    CH = int(sys.argv[5]) if len(sys.argv) > 5 else 256
    OS = int(os.environ.get('REF_OVERSAMPLE', '16'))
    d = np.load(scene)
    S = d['S']
    P, K = S.shape
    col = Collect(fmin=float(d['fmin']), df=float(d['df']), K=K, ant=np.asarray(d['ant'], np.float64), res=0.5)
    if gspec == 'vendor':
        g = dict(nx=int(d['nx']), ny=int(d['ny']), spx=float(d['spx']), spy=float(d['spy']), e1=np.asarray(d['e1']).tolist(),
                 e2=np.asarray(d['e2']).tolist(), blocks=dict(vendor=[int(v) for v in os.environ['INSAR_VENDOR_BLOCK'].split(',')]))
    else:
        g = json.load(open(gspec))
    blocks = g['blocks'] if names == 'all' else {n: g['blocks'][n] for n in names.split(',')}
    e1, e2 = np.asarray(g['e1'], np.float64), np.asarray(g['e2'], np.float64)
    pos, sizes = [], {}
    for n, (i0, j0, ni, nj) in blocks.items():
        X, Y = np.meshgrid((i0 + np.arange(ni) - g['nx'] / 2.0) * g['spx'], (j0 + np.arange(nj) - g['ny'] / 2.0) * g['spy'], indexing='ij')
        pos.append(X.ravel()[:, None] * e1[None, :] + Y.ravel()[:, None] * e2[None, :])
        sizes[n] = (ni, nj)
    pos = np.concatenate(pos)
    px, py, pz = (np.ascontiguousarray(pos[:, k]) for k in range(3))
    del pos
    # form.py ref: the windows, the profile length, the bin size and the geometry (dev.bp.range_bin, host_geometry)
    wp = taylor(P, nbar=4, sll=35.0, norm=False).astype(np.float32).astype(np.float64)
    wk = taylor(K, nbar=4, sll=35.0, norm=False).astype(np.float32).astype(np.float64)
    nfft = 1 << int(np.ceil(np.log2(OS * K)))
    dr = C / (2.0 * col.df * nfft)
    r0 = np.linalg.norm(col.ant, axis=1)
    u = col.ant / r0[:, None]
    acc = np.zeros(px.size, np.complex128)
    t0 = time.time()
    for p0 in range(0, P, CH):
        p1 = min(P, p0 + CH)
        Sw = S[p0:p1].astype(np.complex128)
        Sw *= wp[p0:p1, None]
        Sw *= wk[None, :]
        rc = cpu_ref.range_compress(Sw, nfft)
        del Sw
        acc += cpu_ref.bp(rc, u[p0:p1], r0[p0:p1], px, py, pz, dr, col.fref)
        del rc
        if p0 // CH % 10 == 0:
            el = time.time() - t0
            print(f'{p1}/{P} pulses, {el:.0f} s, eta {el / p1 * (P - p1):.0f} s', flush=True)
    res, k = {}, 0
    for n, (ni, nj) in sizes.items():
        res[n] = acc[k:k + ni * nj].reshape(ni, nj)
        k += ni * nj
    rec = dict(scene=os.path.basename(scene), grid=gspec if gspec == 'vendor' else os.path.basename(gspec), blocks={n: list(map(int, b)) for n, b in blocks.items()},
               oversample=OS, nfft=nfft, chunk=CH, pulses=P, samples=K, seconds=time.time() - t0,
               former='form.py ref (dev.cpu_ref, float64, linear interpolation), pulses in chunks', date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    np.savez(out, **res, record=json.dumps(rec))
    print(json.dumps(rec))


if __name__ == '__main__':
    main()
