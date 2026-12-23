"""Per-pulse geometry of a CPHD file for the receive-model study, read with FastSAR's CPHD reader (PVPs only), and the
models of the differential range that the study compares.

Frames. Panama: prep.py's local frame (origin at the SRP, x along track, y ground range away from the radar, z up),
rebuilt here from the PVPs and checked against panama.npz's ant. Capella: FastSAR's read_cphd local frame (meta R,
origin), with the spotlight phase reference moved to the vendor footprint center as oss/modes_common.load does.

Models (all give a one-way differential range relative to the pulse's reference; the image former uses it for the
profile delay, dR_env, and for the carrier phase exp(j 4 pi fref dR_car / c)):
  mid      a = (Tx + Rcv) / 2, dR = |x - a| - |a - S|          (the paper's reference: form.py ref, modes_common)
  bist     0.5 (|x - Tx| + |x - Rcv|) - 0.5 (|S - Tx| + |S - Rcv|)        (CPHD 1.0.1 4.4 (4), simple model)
  rxtime   receive APC at the pixel's own receive time: Rcv(t) = RcvPos + RcvVel (t - RcvTime),
           t - RcvTime = (D(x) - D(S)) / c solved by fixed point; dR = (D(x) - D(S)) / 2           (4.4 (6), TOA)
  isce     ISCE3's bistaticDelay: receiver at Tx + V tau(x), tau = 2 (r.v - c|r|) / (|v|^2 - c^2), r = x - Tx
  cphd     rxtime's delay with the precise phase model of 4.5 (2): phase(f) = f (1 + aFDOP) dTOA
           + aFRR1 (f - fxC) dRdot + aFRR2 (f - fxC)^2 dRdot, dRdot the target's average range rate minus the SRP's
           (4.4 (1)-(3)); dR_car = c phase(fref) / (2 fref), dR_env = (c / 2) dphase/df at fref.
"""
import os, sys, json
sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np

C = 299792458.0
DL = os.path.expandvars('$DATA')
PANAMA_CPHD = f'{DL}/trs_analyses/receive/panama_hdr_untrusted/panama_sparse.cphd'
PANAMA_NPZ = f'{DL}/panama.npz'


def read_pvps(path):
    from fastsar._cphdxml import open_cphd
    r = open_cphd(path)
    pv = r.read_pvp_array(0)
    out = {n: np.asarray(pv[n], np.float64) for n in pv.dtype.names if n != 'SIGNAL'}
    out['SGN'] = int(r.cphd_meta.Global.SGN)
    return out


def panama_geometry(check=True):
    """PVPs of the Panama CPHD in prep.py's local frame -> dict of [P, 3] / [P] float64 arrays."""
    pv = read_pvps(PANAMA_CPHD)
    tx, rcv, srp = pv['TxPos'], pv['RcvPos'], pv['SRPPos']
    s0 = srp[0]
    apc = 0.5 * (tx + rcv) - s0
    P = len(apc)
    up = s0 / np.linalg.norm(s0)
    mid = apc[P // 2]
    los_h = mid - (mid @ up) * up
    yhat = -los_h / np.linalg.norm(los_h)
    xhat = np.cross(yhat, up)
    R = np.stack([xhat, yhat, up])
    g = dict(tx=(tx - s0) @ R.T, rcv=(rcv - s0) @ R.T, txv=pv['TxVel'] @ R.T, rcvv=pv['RcvVel'] @ R.T,
             ttx=pv['TxTime'], trc=pv['RcvTime'], afdop=pv['aFDOP'], afrr1=pv['aFRR1'], afrr2=pv['aFRR2'],
             fxc=0.5 * (pv['FX1'] + pv['FX2']), R=R, origin=s0, srp=np.zeros(3), sgn=pv['SGN'],
             tdtropo=pv.get('TDTropoSRP', np.zeros(P)))
    g['ant'] = 0.5 * (g['tx'] + g['rcv'])
    if check:
        ant = np.load(PANAMA_NPZ)['ant']
        g['ant_check_max_m'] = float(np.abs(ant - g['ant']).max())
        assert g['ant_check_max_m'] < 1e-6, g['ant_check_max_m']
    return g


def models(g, X, which=('mid', 'bist', 'rxtime', 'isce', 'cphd'), fref=None, idx=None):
    """Differential ranges [len(idx), m] for points X [m, 3] (local), pulses idx (default all), per model:
    dict name -> (dR_env, dR_car). NumPy, float64; for the closed form and checks (the image former has its own
    Numba version of the same formulas)."""
    idx = np.arange(len(g['tx'])) if idx is None else np.asarray(idx)
    tx, rcv, txv, rcvv = g['tx'][idx, None], g['rcv'][idx, None], g['txv'][idx, None], g['rcvv'][idx, None]
    S = np.asarray(g['srp'], np.float64)
    S = S[idx][:, None] if S.ndim == 2 else S[None, None]          # a moving SRP: each pulse's own
    X = np.asarray(X, np.float64)[None]
    rt = np.linalg.norm(X - tx, axis=-1)
    rr = np.linalg.norm(X - rcv, axis=-1)
    rtS = np.linalg.norm(S - tx, axis=-1)
    rrS = np.linalg.norm(S - rcv, axis=-1)
    DS = rtS + rrS
    # receive time of the pixel's echo minus RcvTime: (D(x) - D(S)) / c, plus, with rx_abs, the file's offset
    # TxTime + D(S) / c - RcvTime (zero for a file whose RcvTime is the geometric SRP echo time)
    toff = (g['ttx'][idx] + DS[:, 0] / C - g['trc'][idx])[:, None] if g.get('rx_abs') else 0.0
    out = {}
    if 'mid' in which:
        a = 0.5 * (tx + rcv)
        d = np.linalg.norm(X - a, axis=-1) - np.linalg.norm(a - S, axis=-1)
        out['mid'] = (d, d)
    if 'bist' in which:
        d = 0.5 * (rt + rr - DS)
        out['bist'] = (d, d)
    need_rx = 'rxtime' in which or 'cphd' in which
    if need_rx:
        dt = (rt + rr - DS) / C
        for _ in range(3):
            rr_t = np.linalg.norm(X - (rcv + rcvv * (dt + toff)[..., None]), axis=-1)
            dt = (rt + rr_t - DS) / C
        dtoa = dt                                   # precise dTOA (s)
        if 'rxtime' in which:
            d = 0.5 * C * dtoa
            out['rxtime'] = (d, d)
    if 'isce' in which:
        r = X - tx
        vv = (txv * txv).sum(-1)
        rv = (r * txv).sum(-1)
        two = 2 * C * (rv - C * rt) / (vv - C * C)          # c tau, two-way path (ISCE3 bistaticDelay)
        rS = (S - tx)[:, 0]
        twoS = 2 * C * ((rS * txv[:, 0]).sum(-1) - C * rtS[:, 0]) / ((txv[:, 0] ** 2).sum(-1) - C * C)
        d = 0.5 * (two - twoS[:, None])
        out['isce'] = (d, d)
    if 'cphd' in which:
        assert fref is not None
        afdop, a1, a2, fxc = (g[k][idx, None] for k in ('afdop', 'afrr1', 'afrr2', 'fxc'))
        rdt = ((tx - X) * txv).sum(-1) / rt
        rdr = ((rcv - X) * rcvv).sum(-1) / rr
        rdtS = ((tx - S)[:, 0] * txv[:, 0]).sum(-1) / rtS[:, 0]
        rdrS = ((rcv - S)[:, 0] * rcvv[:, 0]).sum(-1) / rrS[:, 0]
        drdot = 0.5 * (rdt + rdr) - 0.5 * (rdtS + rdrS)[:, None]
        ph = fref * (1 + afdop) * dtoa + a1 * (fref - fxc) * drdot + a2 * (fref - fxc) ** 2 * drdot
        gd = (1 + afdop) * dtoa + a1 * drdot + 2 * a2 * (fref - fxc) * drdot
        out['cphd'] = (0.5 * C * gd, 0.5 * C * ph / fref)
        out['_drdot'] = drdot
    return out
