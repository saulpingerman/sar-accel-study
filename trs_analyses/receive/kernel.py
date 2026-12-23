"""Numba float64 backprojection of 16-times oversampled linear range profiles (as form.py's reference former and
dev/cpu_ref.bp), with the differential range given by one of the receive models of geom.py, per point.

Model ids: 0 mid (the paper's reference; also accumulates the derivative of the image along e1 and e2),
2 rxtime (receive APC at the pixel's own receive time), 3 cphd (CPHD 1.0.1 precise TOA and phase model), 4 isce
(ISCE3's bistatic delay, receiver at Tx + V tau). Positions in the local frame with the scene reference point at the
origin (Panama: fixed SRP)."""
import numpy as np
import numba as nb

C = 299792458.0


@nb.njit(parallel=True, fastmath=False, cache=True)
def accum(out, d1, d2, prof, p0, drr, nf2, kcyc, fref, pts, mid, e1, e2,
          tx, rcv, txv, rcvv, amid, DS, twoS, rdS, afdop, a1, a2, fxc):
    n, nfft = prof.shape
    m = pts.shape[0]
    twopi = 2.0 * np.pi
    kk = twopi * kcyc
    blk = 2048
    nblk = (m + blk - 1) // blk
    for b in nb.prange(nblk):
      for q in range(n):
        p = p0 + q
        for i in range(b * blk, min(m, b * blk + blk)):
            x0, x1, x2 = pts[i, 0], pts[i, 1], pts[i, 2]
            md = mid[i]
            u0 = 0.0
            u1 = 0.0
            u2 = 0.0
            if md == 0:
                a0 = 0.5 * (tx[p, 0] + rcv[p, 0]); a1_ = 0.5 * (tx[p, 1] + rcv[p, 1]); a2_ = 0.5 * (tx[p, 2] + rcv[p, 2])
                w0, w1, w2 = x0 - a0, x1 - a1_, x2 - a2_
                r = np.sqrt(w0 * w0 + w1 * w1 + w2 * w2)
                env = r - amid[p]
                car = env
                u0, u1, u2 = w0 / r, w1 / r, w2 / r
            elif md == 4:
                w0, w1, w2 = x0 - tx[p, 0], x1 - tx[p, 1], x2 - tx[p, 2]
                rt = np.sqrt(w0 * w0 + w1 * w1 + w2 * w2)
                vv = txv[p, 0] * txv[p, 0] + txv[p, 1] * txv[p, 1] + txv[p, 2] * txv[p, 2]
                rv = w0 * txv[p, 0] + w1 * txv[p, 1] + w2 * txv[p, 2]
                env = 0.5 * (2.0 * C * (rv - C * rt) / (vv - C * C) - twoS[p])
                car = env
            else:
                w0, w1, w2 = x0 - tx[p, 0], x1 - tx[p, 1], x2 - tx[p, 2]
                rt = np.sqrt(w0 * w0 + w1 * w1 + w2 * w2)
                b0, b1, b2 = x0 - rcv[p, 0], x1 - rcv[p, 1], x2 - rcv[p, 2]
                rr = np.sqrt(b0 * b0 + b1 * b1 + b2 * b2)
                dt = (rt + rr - DS[p]) / C
                for _ in range(3):
                    c0 = b0 - rcvv[p, 0] * dt; c1 = b1 - rcvv[p, 1] * dt; c2 = b2 - rcvv[p, 2] * dt
                    dt = (rt + np.sqrt(c0 * c0 + c1 * c1 + c2 * c2) - DS[p]) / C
                if md == 2:
                    env = 0.5 * C * dt
                    car = env
                else:
                    # average range rate of the target (transmit APC at TxTime, receive APC at RcvTime of the SRP
                    # echo, as 4.4 (2) defines it) minus the SRP's
                    rdt = -(w0 * txv[p, 0] + w1 * txv[p, 1] + w2 * txv[p, 2]) / rt
                    rdr = -(b0 * rcvv[p, 0] + b1 * rcvv[p, 1] + b2 * rcvv[p, 2]) / rr
                    drd = 0.5 * (rdt + rdr) - rdS[p]
                    df_ = fref - fxc[p]
                    ph = fref * (1.0 + afdop[p]) * dt + a1[p] * df_ * drd + a2[p] * df_ * df_ * drd
                    gd = (1.0 + afdop[p]) * dt + a1[p] * drd + 2.0 * a2[p] * df_ * drd
                    env = 0.5 * C * gd
                    car = 0.5 * C * ph / fref
            t = env / drr + nf2
            fl = np.floor(t)
            if fl < 0 or fl > nfft - 2:
                continue
            k = int(fl)
            w = t - fl
            v = prof[q, k] + w * (prof[q, k + 1] - prof[q, k])
            cyc = car * kcyc
            ang = (cyc - np.rint(cyc)) * twopi
            e = np.cos(ang) + 1j * np.sin(ang)
            out[i] += v * e
            if md == 0:
                dv = (prof[q, k + 1] - prof[q, k]) / drr
                gg = (dv + 1j * kk * v) * e
                d1[i] += gg * (u0 * e1[0] + u1 * e1[1] + u2 * e1[2])
                d2[i] += gg * (u0 * e2[0] + u1 * e2[1] + u2 * e2[2])


def pulse_arrays(g):
    """Per-pulse constants for accum from a geometry dict of geom (SRP at the origin)."""
    tx, rcv, txv, rcvv = (np.ascontiguousarray(g[k], np.float64) for k in ('tx', 'rcv', 'txv', 'rcvv'))
    amid = np.linalg.norm(0.5 * (tx + rcv), axis=1)
    rtS, rrS = np.linalg.norm(tx, axis=1), np.linalg.norm(rcv, axis=1)
    DS = rtS + rrS
    vv = (txv * txv).sum(1)
    twoS = 2 * C * ((-tx * txv).sum(1) - C * rtS) / (vv - C * C)
    rdS = 0.5 * ((tx * txv).sum(1) / rtS + (rcv * rcvv).sum(1) / rrS)
    return dict(tx=tx, rcv=rcv, txv=txv, rcvv=rcvv, amid=amid, DS=DS, twoS=twoS, rdS=rdS,
                afdop=np.ascontiguousarray(g['afdop']), a1=np.ascontiguousarray(g['afrr1']),
                a2=np.ascontiguousarray(g['afrr2']), fxc=np.ascontiguousarray(g['fxc']))
