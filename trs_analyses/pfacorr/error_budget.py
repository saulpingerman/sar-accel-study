"""A predicted error budget of FastSAR 0.4.1's polar format on Panama, block by block (64-pixel blocks), for the full
picture and for K x K subimage polar format, against the measured block errors (blockmaps/ of run_subimage.py and
score_images.py):

  final read   the 6-tap Lanczos read of the transform padded ov times (quick._pfa_cpu step 4) at each pixel's
               apparent position. Its error depends on where that position falls between the padded samples: none
               on a sample, most halfway. Each pixel's fractional position is computed from the tile's own
               displacement polynomial (quick._geometry's dist, as the host kernel ql_gather evaluates it), and the
               kernel's error at that position is the band-averaged |sum_t w_t exp(2 pi j f (t - d)) - 1|^2 of its
               own weight table (quick._polyphase), weighted by the Taylor window over the raster's occupied band,
               per axis, the two axes added. A block's predicted error energy: the sum over its pixels of the
               reference's power times that error.
  defocus      the residual planar-wavefront phase at the block center relative to its tile's center, less its
               weighted linear part, as quick._corner_error measures it (relative energy of the change to the
               weighted point response), times the block's reference energy.

  python -I error_budget.py --K 1,2,3,4,6,8 [--margin 64] [--lanczos 6] [--ov 2] [--measured-prefix subimage_K{K}_m64]
Writes results/trs_analyses/pfacorr/error_budget[_l8_ov4].json."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                                    # noqa: E402
import pfacorr_common as pc                            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--K', default='1,2,3,4,6,8')
ap.add_argument('--margin', type=int, default=64)
ap.add_argument('--lanczos', type=int, default=6)
ap.add_argument('--ov', type=int, default=2)
ap.add_argument('--measured', default='subimage_K{K}_m64{suffix}')
a = ap.parse_args()
quick = pc.quick
Q = quick.PHASES
z = np.load(pc.DATA)
d = dict(ant=np.asarray(z['ant']), fmin=float(z['fmin']), df=float(z['df']), nx=int(z['nx']), ny=int(z['ny']),
         spx=float(z['spx']), spy=float(z['spy']), e1=np.asarray(z['e1']), e2=np.asarray(z['e2']))
KS = 14399
P = len(d['ant'])
ref = np.load(pc.REF, mmap_mode='r')
E, med, Eb = pc.ref_stats()
nx, ny, B = d['nx'], d['ny'], pc.BLOCK
mx, my = Eb.shape
TAY = quick._taylor(4096)


def etable(taps, occ, nf=401):
    """Band-averaged error power of the read at each of the Q + 1 fractional positions of the weight table."""
    tab = quick._polyphase('lanczos', taps, Q).astype(np.float64)
    dpos = np.arange(Q + 1) / Q
    off = np.arange(taps) - taps // 2 + 1
    f = (np.arange(nf) + 0.5) / nf * occ - occ / 2
    w2 = np.interp(f / occ + 0.5, (np.arange(4096) + 0.5) / 4096, TAY) ** 2
    out = np.empty(Q + 1)
    for r0 in range(0, Q + 1, 256):
        r1 = min(Q + 1, r0 + 256)
        ph = np.exp(2j * np.pi * f[None, None, :] * (off[None, :, None] - dpos[r0:r1, None, None]))
        H = np.einsum('qt,qtf->qf', tab[r0:r1], ph)
        out[r0:r1] = (np.abs(H - 1) ** 2) @ w2 / w2.sum()
    return out


def poly(c, powers, xn, yn):
    v = np.zeros(np.broadcast(xn, yn).shape)
    for k, (pa, pb) in enumerate(powers):
        v = v + c[k] * xn ** pa * yn ** pb
    return v


def defocus(ant_c, pts):
    """quick._corner_error's relative energy at each point pts [n, 3] (relative to the tile center) for the
    antenna positions relative to it."""
    ip = np.unique(np.linspace(0, P - 1, 65).round().astype(np.int64))
    ik = np.unique(np.linspace(0, KS - 1, 9).round().astype(np.int64))
    aa = ant_c[ip]
    R = np.linalg.norm(aa, axis=1)
    u = aa / R[:, None]
    k = 4 * np.pi * (d['fmin'] + d['df'] * ik) / pc.C
    w = (quick._taylor(len(ip))[:, None] * quick._taylor(len(ik))[None, :]) ** 2
    w = (w / w.sum()).ravel()
    kx, ky = ((u @ d['e1'])[:, None] * k).ravel(), ((u @ d['e2'])[:, None] * k).ravel()
    A = np.stack([np.ones(w.size), (kx - w @ kx) / np.ptp(kx), (ky - w @ ky) / np.ptp(ky)], 1)
    fit = np.linalg.pinv(A * np.sqrt(w)[:, None]) * np.sqrt(w)
    rr = np.linalg.norm(aa[None, :, :] - pts[:, None, :], axis=2) - R[None, :] + pts @ u.T       # [n, 65]
    phi = (rr[:, :, None] * k[None, None, :]).reshape(len(pts), -1)
    left = phi - (A @ (fit @ phi.T)).T
    return 1.0 - np.abs(np.exp(1j * left) @ w) ** 2


def rings_of(eb):
    rr = np.maximum(np.abs((np.arange(mx) * B + B / 2.0 - nx / 2.0) / (nx / 2.0))[:, None],
                    np.abs((np.arange(my) * B + B / 2.0 - ny / 2.0) / (ny / 2.0))[None, :])
    return [float(10 * np.log10(eb[(rr >= lo) & (rr < hi)].sum() / Eb[(rr >= lo) & (rr < hi)].sum()))
            for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01))]


suffix = '' if (a.lanczos, a.ov) == (6, 2) else f'_lanczos{a.lanczos}_oversample{a.ov}'
res = dict(meta=pc.meta(config=dict(lanczos=a.lanczos, ov=a.ov, margin=a.margin)), K={})
tables = {}
for K in [int(v) for v in a.K.split(',')]:
    lan = np.zeros((nx, ny), np.float32)          # predicted error energy of the final read, per pixel
    dfb = np.zeros((mx, my))                      # predicted defocus energy per block
    for (ax_, bx, lx, hx) in pc.tiles(nx, K, a.margin):
        for (ay, by, ly, hy) in pc.tiles(ny, K, a.margin):
            c = pc.tile_center(d, lx, hx, ly, hy)
            nxs, nys = hx - lx, hy - ly
            g = quick._geometry(d['ant'] - c, d['fmin'], d['df'], KS, nxs, nys, d['spx'], d['spy'], d['e1'], d['e2'], True, ov=a.ov)
            ox, oy = g['nka'] / (a.ov * g['nfx']), g['nkr'] / (a.ov * g['nfy'])
            key = (round(ox, 3), round(oy, 3))
            if key not in tables:
                tables[key] = (etable(a.lanczos, ox), etable(a.lanczos, oy))
            tx, ty = tables[key]
            dist = g['dist']
            xs = (np.arange(ax_, bx) - lx - nxs / 2.0) * d['spx']
            ys = (np.arange(ay, by) - ly - nys / 2.0) * d['spy']
            X, Y = xs[:, None], ys[None, :]
            xn, yn = X / dist['sx'], Y / dist['sy']
            fx = (X + poly(dist['cx'], dist['powers'], xn, yn)) * (a.ov / d['spx']) + a.ov * g['nfx'] / 2.0
            fy = (Y + poly(dist['cy'], dist['powers'], xn, yn)) * (a.ov / d['spy']) + a.ov * g['nfy'] / 2.0
            ix = ((fx - np.floor(fx)) * Q + 0.5).astype(np.int64)
            iy = ((fy - np.floor(fy)) * Q + 0.5).astype(np.int64)
            lan[ax_:bx, ay:by] = tx[ix] + ty[iy]
            # defocus at the centers of the blocks whose centers fall in the kept tile
            bi = [i for i in range(mx) if ax_ <= i * B + B // 2 < bx]
            bj = [j for j in range(my) if ay <= j * B + B // 2 < by]
            if bi and bj:
                BI, BJ = np.meshgrid(bi, bj, indexing='ij')
                pts = (((BI.ravel() * B + B / 2.0) - (lx + hx) / 2.0) * d['spx'])[:, None] * d['e1'] + \
                      (((BJ.ravel() * B + B / 2.0) - (ly + hy) / 2.0) * d['spy'])[:, None] * d['e2']
                dfb[BI, BJ] = defocus(d['ant'] - c, pts).reshape(BI.shape) * Eb[BI, BJ]
    # the read's error energy per block: the reference power times the pixel's error
    lb = np.zeros((mx, my))
    for i in range(0, mx * B, 1024):
        r = np.asarray(ref[i:i + 1024])
        pw = (r.real ** 2 + r.imag ** 2)[:, :my * B]
        n = pw.shape[0] // B
        lb[i // B:i // B + n] = (pw[:n * B] * lan[i:i + n * B, :my * B]).reshape(n, B, my, B).sum((1, 3))
    # the regions: the read's predicted error over each 512 x 512 region, the defocus of the blocks it covers
    regions = {}
    for name, (i0, j0) in pc.REGIONS.items():
        r = np.asarray(ref[i0:i0 + pc.RH, j0:j0 + pc.RH])
        pw = r.real ** 2 + r.imag ** 2
        er = float((pw * lan[i0:i0 + pc.RH, j0:j0 + pc.RH]).sum() / pw.sum())
        bsl = (slice(i0 // B, (i0 + pc.RH) // B), slice(j0 // B, (j0 + pc.RH) // B))
        ed = float(dfb[bsl].sum() / Eb[bsl].sum())
        regions[name] = dict(read_db=float(10 * np.log10(er)), defocus_db=float(10 * np.log10(max(ed, 1e-30))),
                             total_db=float(10 * np.log10(er + ed)))
    del lan
    tot = lb + dfb
    rec = dict(read_rings=rings_of(lb), defocus_rings=rings_of(dfb), total_rings=rings_of(tot),
               read_whole_db=float(10 * np.log10(lb.sum() / Eb.sum())), defocus_whole_db=float(10 * np.log10(dfb.sum() / Eb.sum())),
               total_whole_db=float(10 * np.log10(tot.sum() / Eb.sum())), regions_predicted=regions)
    mp = os.path.join(pc.RESULTS, 'blockmaps', a.measured.format(K=K, suffix=suffix) + '.npz')
    if K == 1 and suffix == '' and not os.path.exists(mp):
        mp = os.path.join(pc.RESULTS, 'blockmaps', 'release_pfa_cpu-c4d16.npz')
    if os.path.exists(mp):
        m = np.load(mp)
        meas = m['diff'].astype(np.float64)
        rec['measured_blockmap'] = os.path.basename(mp)
        rec['measured_rings'] = rings_of(meas)
        rec['measured_whole_db_blocks'] = float(10 * np.log10(meas.sum() / Eb.sum()))
        # agreement block by block (relative errors in dB, blocks with reference energy above the 10th percentile)
        ok = Eb > np.percentile(Eb, 10)
        mdb, pdb = 10 * np.log10(meas[ok] / Eb[ok]), 10 * np.log10(tot[ok] / Eb[ok])
        rec['block_corr_db'] = float(np.corrcoef(mdb, pdb)[0, 1])
        rec['block_median_meas_minus_pred_db'] = float(np.median(mdb - pdb))
        rr = np.maximum(np.abs((np.arange(mx) * B + B / 2.0 - nx / 2.0) / (nx / 2.0))[:, None],
                        np.abs((np.arange(my) * B + B / 2.0 - ny / 2.0) / (ny / 2.0))[None, :])
        inner = ok & (rr < 0.25)
        rec['inner_block_corr_db'] = float(np.corrcoef(10 * np.log10(meas[inner] / Eb[inner]), 10 * np.log10(tot[inner] / Eb[inner]))[0, 1])
        np.savez_compressed(os.path.join(pc.RESULTS, 'blockmaps', f'predicted_K{K}{suffix}.npz'), read=lb.astype(np.float32),
                            defocus=dfb.astype(np.float32), ref=Eb.astype(np.float32))
    res['K'][K] = rec
    print(K, {k: (np.round(v, 1).tolist() if isinstance(v, (list, float)) else v) for k, v in rec.items() if k != 'regions_predicted'},
          {n: round(v['total_db'], 1) for n, v in regions.items()}, flush=True)
pc.dump(res, os.path.join(pc.RESULTS, f'error_budget{"_l" + str(a.lanczos) + "_ov" + str(a.ov) if suffix else ""}.json'))
