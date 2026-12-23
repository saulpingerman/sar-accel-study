"""Closed form on the five Capella collections of the paper, at the three regions of the modes comparison
(oss/modes_common.regions: SICD row rows // 2, columns at 0.25, 0.5, 0.75 of the width, on the SCP's height), with
ISCE3's apertures (oss/modes_strip.py: spotlights every pulse, Taylor-weighted; stripmaps and the sliding spotlight
a uniform coherent processing interval about the pixel's Doppler-centroid time, ds = 1 / ImpRespBW) and 512 x 512
patches of ISCE3's spacing (SICD Col.SS along track, Row.SS in slant range). Geometry from the CPHD per-vector
parameters (FastSAR's reader; header and PVP blocks only) and the SICD metadata (FastSAR's SICD reader; the XML
alone), all in ECF.
    python -I cf_capella.py <out.json> [tags]"""
import os, sys, json, time, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
from scipy.signal.windows import taylor
import geom, closed_form as cf

C = geom.C
D = f'{geom.DL}/trs_analyses/receive/capella_hdr_untrusted'
SS = f'{geom.DL}/v040_c03ss_20220930_untrusted/CAPELLA_C03_SS_%s_HH_20220930212640_20220930212652.%s'
COLL = {'sp2024': (f'{D}/sp2024.cphd', f'{D}/sp2024_sicd.xml', 'spot', 'Spotlight, 2024'),
        'sp2025': (f'{D}/sp2025.cphd', f'{D}/sp2025_sicd.xml', 'spot', 'Spotlight, 2025'),
        'ss2022': (SS % ('CPHD', 'cphd'), SS % ('SICD', 'ntf'), 'strip', 'Sliding spotlight, 2022'),
        'sm2021': (f'{D}/sm2021.cphd', f'{D}/sm2021_sicd.xml', 'strip', 'Stripmap, 2021'),
        'sm2025': (f'{D}/sm2025.cphd', f'{D}/sm2025_sicd.xml', 'strip', 'Stripmap, 2025')}
ISCE3_RECORD = {'sp2024': [-25.848, -26.294, -25.917], 'sp2025': [-36.934, -36.276, -36.328],
                'ss2022': [-41.389, -41.579, -38.643], 'sm2021': [-50.579, -50.562, -50.605],
                'sm2025': [-26.885, -43.491, -29.32]}      # results/comparison/modes/all/*e|ib/isce3_cpu.json


def collection(tag):
    from fastsar import _sicdxml
    cphd, sicd, mode, label = COLL[tag]
    pv = geom.read_pvps(cphd)
    from fastsar._cphdxml import open_cphd
    K = int(open_cphd(cphd).cphd_meta.Data.Channels[0].NumSamples)
    sm = _sicdxml.read(sicd)
    P = len(pv['TxTime'])
    g = dict(tx=pv['TxPos'], rcv=pv['RcvPos'], txv=pv['TxVel'], rcvv=pv['RcvVel'], ttx=pv['TxTime'], trc=pv['RcvTime'],
             afdop=pv['aFDOP'], afrr1=pv['aFRR1'], afrr2=pv['aFRR2'], fxc=0.5 * (pv['FX1'] + pv['FX2']), srp=pv['SRPPos'],
             sgn=pv['SGN'])
    ok = np.isfinite(g['tx']).all(1) & np.isfinite(g['rcv']).all(1)
    if not ok.all():
        for k in ('tx', 'rcv', 'txv', 'rcvv', 'srp'):
            for c in range(3):
                g[k][~ok, c] = np.interp(np.nonzero(~ok)[0], np.nonzero(ok)[0], g[k][ok, c])
    fmin, df = float(pv['SC0'][0]), float(pv['SCSS'][0])
    fref = fmin + (K // 2) * df
    rows, cols = int(sm.ImageData.NumRows), int(sm.ImageData.NumCols)
    hae = float(sm.GeoData.SCP.LLH.HAE)
    cen = [sm.project_image_to_ground(np.array([[rows // 2, int(f * cols)]], np.float64), projection_type='HAE', hae0=hae)[0]
           for f in (0.25, 0.5, 0.75)]
    return g, dict(K=K, P=P, fmin=fmin, df=df, fref=fref, mode=mode, label=label, row_ss=float(sm.Grid.Row.SS),
                   col_ss=float(sm.Grid.Col.SS), bw=float(sm.Grid.Col.ImpRespBW), centers=np.array(cen),
                   pvp_rcv_time_offset_m=[float(np.min(C * (pv['RcvTime'] - pv['TxTime']) - np.linalg.norm(g['tx'] - g['srp'], axis=1) - np.linalg.norm(g['rcv'] - g['srp'], axis=1))),
                                          float(np.max(C * (pv['RcvTime'] - pv['TxTime']) - np.linalg.norm(g['tx'] - g['srp'], axis=1) - np.linalg.norm(g['rcv'] - g['srp'], axis=1)))])


def isce_cpi(g, info, x):
    """oss/modes_strip.py's coherent processing interval of ISCE3 for a point x (ECF) -> (lo, hi) pulses."""
    P, lam = info['P'], C / info['fref']
    tx, txv, ttx = g['tx'], np.gradient(g['tx'], g['ttx'], axis=0), g['ttx']
    if info['mode'] == 'spot':
        return 0, P
    ant = 0.5 * (g['tx'] + g['rcv'])
    d = np.gradient(ant, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
    w = g['srp'] - ant
    sp = (w * d).sum(1) / np.linalg.norm(w, axis=1)
    fD = float(np.mean(2.0 / lam * sp * np.linalg.norm(txv, axis=1)))
    r = x - tx
    dop = 2.0 / lam * (r * txv).sum(1) / np.linalg.norm(r, axis=1)
    # Doppler decreases through the aperture for a stationary point; find the fractional pulse where it equals fD
    k = np.nonzero(np.diff(np.sign(dop - fD)))[0]
    k = int(k[0]) if len(k) else int(np.argmin(np.abs(dop - fD)))
    fr = k + (dop[k] - fD) / (dop[k] - dop[k + 1]) if 0 <= k < P - 1 else float(k)
    dtm = float(np.mean(np.diff(ttx)))
    tt = fr * dtm                                         # ISCE3's uniform time axis
    p_ = tx[k]; v_ = txv[k]
    rr = np.linalg.norm(x - p_)
    cpi = lam * rr * (np.linalg.norm(p_) / np.linalg.norm(x)) / (2 * (1.0 / info['bw'])) / np.linalg.norm(v_)
    return max(int(np.floor((tt - 0.5 * cpi) / dtm)), 0), min(int(np.ceil((tt + 0.5 * cpi) / dtm)), P)


def patch_points(g, info, x0, lo, hi, n=512, ns=5):
    """ns x ns points spanning an n x n patch of ISCE3's spacing about x0, with the along-track (e_az) and ground-range
    (e_gr) axes at x0 and the spacing of a pixel along each (m)."""
    k = (lo + hi) // 2
    a = 0.5 * (g['tx'][k] + g['rcv'][k])
    up = x0 / np.linalg.norm(x0)
    v = g['txv'][k]
    e_az = v - (v @ up) * up; e_az /= np.linalg.norm(e_az)
    e_gr = np.cross(up, e_az)
    if (x0 - a) @ e_gr < 0:
        e_gr = -e_gr
    los = (x0 - a) / np.linalg.norm(x0 - a)
    gsp = info['row_ss'] / (los @ e_gr)                  # ground metres per slant-range pixel
    offs = np.linspace(-(n // 2), n // 2 - 1, ns)
    A, R = np.meshgrid(offs, offs, indexing='ij')
    xi = np.stack([A.ravel() * info['col_ss'], R.ravel() * gsp], 1)
    X = x0[None] + xi[:, :1] * e_az[None] + xi[:, 1:] * e_gr[None]
    return X, xi, e_az, e_gr, (info['col_ss'], gsp)


def main():
    out = sys.argv[1]
    tags = sys.argv[2].split(',') if len(sys.argv) > 2 else list(COLL)
    res = dict(fastsar='0.4.1 (CPHD and SICD readers only)', device='CPU (NumPy)', date=datetime.date.today().isoformat(),
               method='closed form (trs_analyses/receive/closed_form.py), ISCE3 regions and apertures of oss/modes_strip.py',
               collections={})
    t0 = time.time()
    for tag in tags:
        g, info = collection(tag)
        P, K = info['P'], info['K']
        wk = taylor(K, nbar=4, sll=35.0, norm=False)
        kf = np.linspace(0, K - 1, 33).round().astype(int)
        fk = info['fmin'] + kf * info['df']; wk2 = wk[kf] ** 2; wk2 /= wk2.sum()
        wpf = taylor(P, nbar=4, sll=35.0, norm=False) if info['mode'] == 'spot' else np.ones(P)
        rec = dict(label=info['label'], mode=info['mode'], pulses=P, samples=K, fref_hz=info['fref'],
                   aFDOP_range=[float(g['afdop'].min()), float(g['afdop'].max())], aFRR1=float(g['afrr1'][0]),
                   rcv_time_minus_geometric_srp_delay_m=info['pvp_rcv_time_offset_m'], regions={})
        for kr, x0 in enumerate(info['centers']):
            lo, hi = isce_cpi(g, info, x0)
            step = max(1, (hi - lo) // 2000)
            idx = np.arange(lo, hi, step)
            X, xi, e_az, e_gr, spc = patch_points(g, info, x0, lo, hi)
            w1 = wpf[idx] ** 2; w1 = w1 / w1.sum()
            wts = np.broadcast_to(w1, (len(X), len(idx)))
            a = 0.5 * (g['tx'][idx] + g['rcv'][idx])
            ww = X[None] - a[:, None]
            uu = ww / np.linalg.norm(ww, axis=-1, keepdims=True)
            u = np.stack([uu @ e_az, uu @ e_gr], -1).transpose(1, 0, 2)
            ctr = len(X) // 2
            rr = dict(cpi_pulses=[int(lo), int(hi)], isce3_recorded_fixed_receiver_db=ISCE3_RECORD[tag][kr],
                      srp_distance_m=float(np.linalg.norm(x0 - g['srp'][(lo + hi) // 2])),
                      srp_range_offset_m=float(np.linalg.norm(x0 - a[len(idx) // 2]) - np.linalg.norm(g['srp'][(lo + hi) // 2] - a[len(idx) // 2])))
            variants = [('rxtime', False), ('isce', False), ('cphd', False)]
            if tag == 'ss2022':
                variants += [('rxtime', True), ('cphd', True)]
            for tgt, absolute in variants:
                g['rx_abs'] = absolute
                m = geom.models(g, X, which=('mid', tgt), fref=info['fref'], idx=idx)
                dcar = (m[tgt][1] - m['mid'][1]).T; denv = (m[tgt][0] - m['mid'][0]).T
                r = cf.predict(dcar, denv, u, wts, fk, wk2, info['fref'], xi, spc, affine=(tgt != 'isce'))
                r['center_carrier_parts'] = cf.poly_parts(dcar[ctr], w1)
                r['center_envelope_parts'] = cf.poly_parts(denv[ctr], w1)
                lab = tgt + ('_abs_rcvtime' if absolute else '')
                rr[lab] = r
                print(tag, kr, lab, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k.endswith('_db')},
                      'rec', ISCE3_RECORD[tag][kr], f'{time.time() - t0:.0f}s', flush=True)
            g['rx_abs'] = False
            rec['regions'][f'r{kr}'] = rr
        res['collections'][tag] = rec
        json.dump(res, open(out, 'w'), indent=1)
    print('saved', out)


if __name__ == '__main__':
    main()
