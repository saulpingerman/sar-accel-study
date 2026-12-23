"""ss_chips.py <cphd> <vendor sicd> <out prefix>: chips of the 2022 Capella sliding spotlight formed by exact
backprojection on the vendor's own pixels (io.sicd_points), from the pulses of the vendor's azimuth band (about each
pixel's zero-Doppler time, Grid.Col.ImpRespBW wide, unweighted) with the vendor's range weighting, against the vendor's
chips: offset, complex coherence after co-registration, amplitude scale, and the widths of point-like returns."""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import vcmp, fastsar
from fastsar import io, quality
from ice_cmp_lib import shift, coherence, points
C = 299792458.0
cphd, sicd, outp = sys.argv[1:4]
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    col, meta = io.read_cphd(cphd, meta=True)
S, ant, ref = col['S'], col['ant'], meta['ref']
P, K = S.shape
f0, df = col['fmin'], col['df']
lam = C / (f0 + K / 2 * df)
px, sm = vcmp.vendor_pixels(sicd)
rows, cols = px.shape[:2]
ss_r, ss_c = float(sm.Grid.Row.SS), float(sm.Grid.Col.SS)
dsin = float(sm.Grid.Col.ImpRespBW) * lam / 2
d = np.gradient(ant, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
# the vendor's range weighting over the band (Grid.Row.WgtFunct, 32 values across the processed band, the whole band here)
wf = np.asarray(sm.Grid.Row.WgtFunct.get_array(), np.float64)
wk = np.interp(np.linspace(0, 1, K), np.linspace(0, 1, len(wf)), wf).astype(np.float32)
H = int(os.environ.get('CHIP', 256))
res = []
for r0 in (1650, 2738, 3900):
    for c0 in (400, 2100, 3800, 5500, 7200, 8900, 10600, 12000):
        rr, cc = np.meshgrid(np.arange(r0, r0 + H), np.arange(c0, c0 + H), indexing='ij')
        pts = io.sicd_points(sm, rr, cc, meta)
        xc = pts[H // 2, H // 2]
        w = xc[None] - ant
        sx = (w * d).sum(1) / np.linalg.norm(w, axis=1)
        on = np.nonzero(np.abs(sx) <= dsin / 2)[0]
        lo, hi = int(on[0]), int(on[-1]) + 1
        V = vcmp.chip(px, r0, r0 + H, c0, c0 + H)
        rec = dict(r0=r0, c0=c0, pulses=(lo, hi))
        for name, Sw in (('weighted', S[lo:hi] * wk[None, :]), ('uniform', S[lo:hi])):
            F = fastsar.backproject(Sw, ant[lo:hi], f0, df, pts, ref=ref[lo:hi], backend='cpu', window=False)
            zero, pk, (dr, dc) = vcmp.ncc(np.abs(V), np.abs(F), 12)
            Fs = shift(F, dr, dc)
            g, gloc, fr = coherence(Fs, V, edge=16)
            rec[name] = dict(corr_zero=zero, corr_peak=pk, dr=dr, dc=dc, range_m=dr * ss_r, azimuth_m=dc * ss_c, coherence=g,
                             coherence_local=gloc, scale=float(np.sqrt((np.abs(F) ** 2).sum() / (np.abs(V) ** 2).sum())))
            if name == 'weighted':
                pl = []
                for (r, c) in points(V, nmax=6, min_db=20.0, iso=16, half=12):
                    try:
                        mv = quality.point_target(V.T, (c, r), ss_c, ss_r, half=12)
                        rf, cf = int(round(r + dr)), int(round(c + dc))
                        ww = np.abs(F[rf - 3:rf + 4, cf - 3:cf + 4]); o = np.unravel_index(np.argmax(ww), ww.shape)
                        mf = quality.point_target(F.T, (cf - 3 + o[1], rf - 3 + o[0]), ss_c, ss_r, half=12)
                    except (ValueError, IndexError):
                        continue
                    pl.append(dict(r=int(r), c=int(c), v=dict(mv), f=dict(mf)))
                rec['points'] = pl
        res.append(rec)
        a, b = rec['weighted'], rec['uniform']
        line = (f"rows {r0} cols {c0}: pulses {lo}-{hi}; vendor's weighting: corr {a['corr_peak']:.3f} at ({a['dr']:+.2f}, {a['dc']:+.2f}) px "
                f"= {a['range_m']:+.2f} m range, {a['azimuth_m']:+.2f} m azimuth, coherence {a['coherence']:.3f} (local {a['coherence_local']:.3f}), "
                f"scale {a['scale']:.4g}; unweighted: corr {b['corr_peak']:.3f}, coherence {b['coherence']:.3f}; {len(rec['points'])} points")
        if rec['points']:
            md = lambda k, s: float(np.median([p[s][k] for p in rec['points']]))
            line += f": width rg {md('res_rg', 'f'):.3f}/{md('res_rg', 'v'):.3f} m, az {md('res_az', 'f'):.3f}/{md('res_az', 'v'):.3f} m (FastSAR/vendor)"
        print(line, flush=True)
json.dump(res, open(outp + '_chips.json', 'w'), indent=1, default=float)
