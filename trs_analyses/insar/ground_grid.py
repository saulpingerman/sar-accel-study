#!/usr/bin/env python3
"""The common grid of the pair: a horizontal plane through the scene reference point (the frame origin), in
panama.npz's frame, with e2 along ground range (y) and e1 = -x (the vendor grid's handedness: e1 x e2 points down).
Its spacings give each pass's spectral support the oversampling the vendor's slant grid gives the first pass, and it
covers the vendor grid's footprint on flat terrain. The paper's four regions (vendor-grid crops) and four analysis
blocks are mapped to it through the first pass's geometry (flat terrain at the origin's height).

Why not the vendor grid itself: it is the first pass's slant plane, and flat terrain lies up to 3.5 km off it; the
second pass, 1.2 km away across the track, projects that terrain onto the plane up to 10 pixels in azimuth and 15 in
range from where the first pass puts it (geometry.json), an affine field whose shear (2.4 pixels over 2048) no
planar grid of the second pass can absorb. On a plane through the terrain the two passes coincide for flat ground.

  python -I ground_grid.py <panama.npz> <pass2.npz> <grid.json>
"""
import json
import sys

import numpy as np

C = 299792458.0
REGIONS = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650), corner=(11400, 8000))   # vendor grid, 512 x 512
N = 512


def support(ant, fmin, df, K, axes):
    """Extent (cycles/m) of the history's spatial frequencies 2 f / c u . axis over the pulses and the band."""
    u = ant / np.linalg.norm(ant, axis=1)[:, None]
    f = np.array([fmin, fmin + (K - 1) * df])
    out = []
    for e in axes:
        k = 2 * f[None, :] / C * (u @ e)[:, None]
        out.append(float(k.max() - k.min()))
    return out


def main():
    p1, p2, gjson = sys.argv[1:4]
    d1, d2 = np.load(p1, mmap_mode='r'), np.load(p2, mmap_mode='r')
    e1, e2 = np.asarray(d1['e1']), np.asarray(d1['e2'])
    nx, ny, spx, spy = int(d1['nx']), int(d1['ny']), float(d1['spx']), float(d1['spy'])
    a1 = np.asarray(d1['ant'], np.float64)
    a2 = np.asarray(d2['ant'], np.float64)
    K1, K2 = d1['S'].shape[1], d2['S'].shape[1]
    sup_v = support(a1, float(d1['fmin']), float(d1['df']), K1, (e1, e2))
    os_v = [1.0 / (spx * sup_v[0]), 1.0 / (spy * sup_v[1])]
    g1, g2 = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    s1 = support(a1, float(d1['fmin']), float(d1['df']), K1, (g1, g2))
    s2 = support(a2, float(d2['fmin']), float(d2['df']), K2, (g1, g2))
    sup_g = [max(s1[0], s2[0]), max(s1[1], s2[1])]
    spxg, spyg = 1.0 / (os_v[0] * sup_g[0]), 1.0 / (os_v[1] * sup_g[1])
    spxg, spyg = round(spxg, 4), round(spyg, 4)

    # flat-terrain map of the vendor grid of pass 1 to the ground: range and range rate at the aperture centre
    P = len(a1)
    ac = a1[P // 2]
    v = a1[P // 2 + 1] - a1[P // 2 - 1]
    v /= np.linalg.norm(v)

    def to_ground(i, j):
        i, j = np.atleast_1d(np.asarray(i, float)), np.atleast_1d(np.asarray(j, float))
        p = ((i - nx / 2.0) * spx)[:, None] * e1 + ((j - ny / 2.0) * spy)[:, None] * e2
        d = p - ac
        R, rr = np.linalg.norm(d, axis=1), (d @ v) / np.linalg.norm(d, axis=1)
        xy = p[:, :2].copy()
        for _ in range(12):
            xg = np.concatenate([xy, np.zeros((len(xy), 1))], 1)
            dd = xg - ac
            Rx = np.linalg.norm(dd, axis=1)
            rrx = (dd @ v) / Rx
            J = np.empty((len(xy), 2, 2))
            for k in range(2):
                e = np.eye(3)[k]
                dR = (dd @ e) / Rx
                J[:, 0, k] = dR
                J[:, 1, k] = (e @ v) / Rx - rrx * dR / Rx
            xy = xy - np.linalg.solve(J, np.stack([Rx - R, rrx - rr], 1)[:, :, None])[:, :, 0]
        return np.concatenate([xy, np.zeros((len(xy), 1))], 1)

    corners = to_ground([0, nx - 1, 0, nx - 1], [0, 0, ny - 1, ny - 1])
    c1, c2 = corners @ g1, corners @ g2
    # the grid about the origin (pixel i at (i - n / 2) spacing), even sizes covering the footprint
    nxg = int(2 * np.ceil(max(abs(c1.min()), abs(c1.max())) / spxg)) + 16
    nyg = int(2 * np.ceil(max(abs(c2.min()), abs(c2.max())) / spyg)) + 16
    nxg += nxg % 2
    nyg += nyg % 2

    def to_index(x):
        return (x @ g1) / spxg + nxg / 2.0, (x @ g2) / spyg + nyg / 2.0
    regions = {}
    for name, (i0, j0) in REGIONS.items():
        xc = to_ground(i0 + N / 2, j0 + N / 2)
        ic, jc = to_index(xc)
        regions[name] = dict(vendor=[i0, j0], center_ground_m=xc[0].tolist(), offset=[int(round(ic[0] - N / 2)), int(round(jc[0] - N / 2))])
    # analysis blocks of 2048 x 2048 around the regions, kept inside the grid
    B = 2048
    blocks = {}
    for name, r in regions.items():
        i0 = int(np.clip(r['offset'][0] + N // 2 - B // 2, 0, nxg - B))
        j0 = int(np.clip(r['offset'][1] + N // 2 - B // 2, 0, nyg - B))
        blocks[name] = [i0, j0, B, B]
        r['in_block'] = [r['offset'][0] - i0, r['offset'][1] - j0]
    out = dict(plane='horizontal through the frame origin (z = 0 in panama.npz frame)', e1=g1.tolist(), e2=g2.tolist(),
               spx=spxg, spy=spyg, nx=nxg, ny=nyg, convention='pixel (i, j) at ((i - nx / 2) spx) e1 + ((j - ny / 2) spy) e2',
               support_cycles_per_m=dict(vendor_pass1=sup_v, ground_pass1=s1, ground_pass2=s2),
               oversampling_vendor=os_v, oversampling_ground=[1.0 / (spxg * sup_g[0]), 1.0 / (spyg * sup_g[1])],
               footprint_ground_m=dict(e1=[float(c1.min()), float(c1.max())], e2=[float(c2.min()), float(c2.max())]),
               regions=regions, blocks=blocks, region_size=N)
    json.dump(out, open(gjson, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
