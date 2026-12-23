"""Omega-k and the range-Doppler algorithm on a real Capella stripmap, against FastSAR's factorized backprojection and
the float64 reference.

Input: a local Capella stripmap CPHD (default the 2021-12-29 capella-radar-3 collection, 40,290 pulses x 8,193
samples), read by FastSAR 0.4.1's reader (troposphere off, as the study's 0.1.0 records), PULSES pulses about the
middle of the collection, multiplied by a Taylor window (nbar 4, 35 dB) along frequency as oss/modes_common.load does.
Antenna positions are the reader's (midpoint receive model); the local frame is the reader's (origin at the
mid-aperture scene reference point O, z up), and the image surface is the plane z = 0 through O.

Azimuth processing as in the simulation: Hann window over |u| < 1, u = (sin(theta) - s) / (D/2), D = 0.0120 (the
paper's 2021 stripmap: ImpRespBW 0.773 cycles/m), with s the mean over the pulses of the beam center's sine (from the
per-pulse scene reference points); one constant s for every processor, since omega-k takes one squint.

Effective straight track: the hyperbola fitted to the range history of the patch center (or of O, 'global') over its
processed aperture: speed Vr, zero-Doppler range and time. The echoes (fx_to_echoes, exact) are cropped to 2,048
fast-time samples about each patch. Pixel positions of the omega-k and RDA grids: M1 (true zero-Doppler time and range
of the antenna track, as a degree-7 polynomial of time, with the fitted point's offsets removed), on z = 0.
Factorized backprojection (C++ float32) forms a ground grid about the same patch center.

    python -I realdata.py <cphd> <out.npz> [pulses] [patch offsets in m, comma separated]
"""
import os, sys, json, time, datetime
sys.path.insert(0, os.environ['FASTSAR_SRC'])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fastsar
from fastsar import io, stripmap as sm, patches
import omk_lib as L

C = L.C
cphd, out = sys.argv[1], sys.argv[2]
PSEL = int(sys.argv[3]) if len(sys.argv) > 3 else 13000
OFFS = [float(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '0,-1500,1500').split(',')]
D = 0.0120
H = 512
NR = 2048
t_all = time.perf_counter()

r = io._open_cphd(cphd)
Ptot = int(r.cphd_meta.Data.Channels[0].NumVectors)
lo = Ptot // 2 - PSEL // 2
t = time.perf_counter()
col, meta = io.read_cphd(cphd, meta=True, troposphere=False, pulses=(lo, lo + PSEL))
t_read = time.perf_counter() - t
S = col['S']
P, K = S.shape
wk = L.taylor(K).astype(np.float32)
for p0 in range(0, P, 1024):
    S[p0:p0 + 1024] *= wk[None, :]
fmin, df = float(col['fmin']), float(col['df'])
fref = fmin + (K // 2) * df
lam = C / fref
ant = np.asarray(col['ant'], np.float64)
ref = np.asarray(meta['ref'], np.float64)
tt = np.asarray(meta['tx_time'], np.float64)
tmid = tt[P // 2]
eta = tt - tmid
prf = float(1.0 / np.mean(np.diff(eta)))
dev = float(np.abs(eta - (eta[0] + np.arange(P) / prf)).max())
track = L.SampledTrack(eta, ant, deg=7)
vel = track.vel(eta)
vhat = vel / np.linalg.norm(vel, axis=1, keepdims=True)
srpp = np.asarray(meta['srp_pulses'], np.float64)
sp = ((srpp - ant) * vhat).sum(1) / np.linalg.norm(srpp - ant, axis=1)
sin_s = float(sp.mean())
Vs = float(np.linalg.norm(vel[P // 2]))
O = np.zeros((1, 3))
ez_O, rz_O = track.zero_doppler_coords(O)
rec = dict(fastsar=fastsar.__version__, date=datetime.datetime.utcnow().isoformat() + 'Z', cphd=os.path.basename(cphd),
           pulses_total=Ptot, pulses=[lo, lo + PSEL], P=P, K=K, fmin=fmin, df=df, fref=fref, prf=prf, pulse_time_dev_s=dev,
           track_fit_residual_m=track.fit_residual_m, sin_s=sin_s, sp_range=[float(sp.min()), float(sp.max())], Vs=Vs, D=D,
           O_zero_doppler=dict(eta=float(ez_O[0]), r=float(rz_O[0])), notes=meta['notes'], read_seconds=t_read,
           spec=dict(D=D, squint_deg=float(np.degrees(np.arcsin(sin_s))), name='capella_' + os.path.basename(cphd)[:40]))
print(f'{P} pulses x {K} samples, prf {prf:.2f}, pulse time deviation {dev:.2e} s, track fit residual '
      f'{track.fit_residual_m:.2e} m, sin_s {sin_s:.2e} ({sp.min():.1e} .. {sp.max():.1e}), |V| {Vs:.2f}, '
      f'O at zero-Doppler time {ez_O[0]:.4f} s, range {rz_O[0]:.1f} m', flush=True)


def aperture_times(T, n=3001):
    a = track.beam_center_time(T, sin_s + D / 2, guess=float(track.zero_doppler_coords(T)[0][0]))[0]
    b = track.beam_center_time(T, sin_s - D / 2, guess=float(track.zero_doppler_coords(T)[0][0]))[0]
    return np.linspace(a, b, n)


eO = aperture_times(O)
Vr_O, eta0_O, r_O = (float(v[0]) for v in L.fit_hyperbola(track, eO, O, sin_s, D))
rec.update(Vr_O=Vr_O, eta0_O=eta0_O, r_O=r_O, aperture_s=float(eO[-1] - eO[0]))
if eO[0] < eta[0] or eO[-1] > eta[-1]:
    raise RuntimeError('the processed aperture of O is not within the pulses read')
print(f'effective track at O: Vr {Vr_O:.3f} m/s (|V| {Vs:.3f}), eta0 {eta0_O:.3e} s, r {r_O:.3f} m, aperture '
      f'{eO[-1] - eO[0]:.3f} s', flush=True)

# echoes on the full period, then cropped per patch
period = C / (2 * df)
N = int(sm._fast(int(np.ceil(1.28 * K))))
fs = N * df
t0_full = 2 * (ref.min() - period / 2) / C
save = dict(ant=ant, vhat=vhat, ref=ref, Sdist=S)
graze = float(np.arcsin(-(O[0] - track.pos(ez_O)[0]) @ np.array([0, 0, 1.0]) / rz_O[0]))
rec['graze_deg'] = np.degrees(graze)
rec['patches'] = {}
fx = dict(S=S, fmin=fmin, df=df, ref=ref, band=(fmin, fmin + K * df))
pbeam = L.strip_params(fref, fs, prf, Vs, r_O, 2 * lam / D, np.arcsin(sin_s), P, N, t0_full, eta[0])
beam = patches.stripmap_beam(pbeam, ant, direction=vhat)
for off in OFFS:
    tag = f'p{int(off)}'.replace('-', 'm')
    Cp = track.zero_doppler_point(ez_O, rz_O + off)
    ez_C, rz_C = track.zero_doppler_coords(Cp, eta_guess=float(ez_O[0]))
    eC = aperture_times(Cp)
    Vr_C, eta0_C, r_C = (float(v[0]) for v in L.fit_hyperbola(track, eC, Cp, sin_s, D))
    pr = dict(offset_m=off, center=Cp[0].tolist(), Vr_C=Vr_C, eta0_C=eta0_C, r_C=r_C, zd_eta=float(ez_C[0]), zd_r=float(rz_C[0]))
    mc_ = int(round((2 * rz_C[0] / C - t0_full) * fs))
    m0 = mc_ - NR // 2
    t0 = t0_full + m0 / fs
    t = time.perf_counter()
    ech = L.fx_to_echoes(S, fmin, df, ref, N, t0_full, crop=(m0, m0 + NR))
    pr['convert_seconds'] = time.perf_counter() - t
    variants = [('global', Vr_O, r_O, eta0_O - ez_O[0], r_O - rz_O[0])]
    if off != 0:
        variants.append(('block', Vr_C, r_C, eta0_C - ez_C[0], r_C - rz_C[0]))
    for vname, v, r_ref, e_off, r_off in variants:
        sq = np.arcsin(np.clip(Vs * sin_s / v, -1, 1))
        p = L.strip_params(fref, fs, prf, v, r_ref, 2 * lam / D * v / Vs, sq, P, NR, t0, eta[0])
        r_ax, x_ax = sm.axes(p, r_ref, NR, P)
        ic = int(round(((ez_C[0] + e_off) * v - x_ax[0]) / (v / prf))) % P
        jc = int(round((rz_C[0] + r_off - r_ax[0]) / (r_ax[1] - r_ax[0])))
        i0, j0 = ic - H // 2, jc - H // 2
        if i0 < 0 or i0 + H > P or j0 < 0 or j0 + H > NR:
            raise RuntimeError(f'{tag} {vname}: block outside the image ({i0}, {j0})')
        xs, rs = x_ax[i0:i0 + H], r_ax[j0:j0 + H]
        save[f'{tag}_{vname}_pts1'] = track.zero_doppler_point(xs[:, None] / v - e_off, rs[None, :] - r_off)
        pr[vname] = dict(v=v, r_ref=r_ref, e_off=e_off, r_off=r_off, i0=i0, j0=j0, d_az=v / prf, d_rg=float(r_ax[1] - r_ax[0]),
                         squint_eff_deg=float(np.degrees(sq)), seconds={})
        for alg, fn in (('omegak', sm.omegak), ('rda', sm.rda)):
            kw = dict(compressed=True, awin='hann', umax=1.0, r_ref=r_ref)
            if alg == 'rda':
                kw['src'] = True
            t = time.perf_counter()
            img, _, _ = fn(ech, p, **kw)
            pr[vname]['seconds'][alg] = time.perf_counter() - t
            save[f'{tag}_{vname}_{alg}'] = img[i0:i0 + H, j0:j0 + H].astype(np.complex64)
            print(f'{tag} {vname} {alg}: {pr[vname]["seconds"][alg]:.1f} s', flush=True)
    # factorized backprojection on a ground grid about the patch center
    d = vhat[P // 2].copy(); d[2] = 0; e1 = d / np.linalg.norm(d)
    e2 = np.cross([0, 0, 1.0], e1)
    if (Cp[0] - track.pos(ez_C)[0]) @ e2 < 0:
        e2 = -e2
    spx = Vs * 6.371e6 / np.linalg.norm(track.pos(ez_C)[0] - np.array([0, 0, -6.371e6])) / prf
    spy = C / (2 * fs) / np.cos(graze)
    origin = Cp[0] - (H / 2) * spx * e1 - (H / 2) * spy * e2
    t = time.perf_counter()
    img = patches.form_mosaic(fx, ant, origin, H, H, spx, spy, e1, e2, patch=(H, H), beam=beam, umax=1.0, awin='hann',
                              backend='cpu')
    pr['ffbp'] = dict(seconds=time.perf_counter() - t, spx=spx, spy=spy, origin=origin.tolist(), e1=e1.tolist(), e2=e2.tolist(),
                      d_az=spx, d_rg=spy)
    save[f'{tag}_ffbp'] = img.astype(np.complex64)
    I, J = np.meshgrid(np.arange(H), np.arange(H), indexing='ij')
    save[f'{tag}_ffbp_pts1'] = origin + (I * spx)[..., None] * e1 + (J * spy)[..., None] * e2
    print(f'{tag} ffbp: {pr["ffbp"]["seconds"]:.1f} s', flush=True)
    rec['patches'][tag] = pr
rec['seconds'] = time.perf_counter() - t_all
rec['P'] = P
np.savez(out, **save, rec=json.dumps(rec, default=float))
print(f'saved {out} in {rec["seconds"]:.0f} s', flush=True)
