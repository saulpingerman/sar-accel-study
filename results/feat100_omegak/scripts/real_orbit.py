"""Validation on real data: the T-RS omega-k analysis's Capella stripmap (2021-12-29 capella-radar-3,
40,290 pulses x 8,193 samples; trs_analyses/omegak/realdata.py), focused by fastsar.stripmap.focus_orbit with one
effective velocity per range block (the default) and with one for the scene, against the float64 reference at the
pixels' points (ref_orbit.py) on the analysis's 512 x 512 patches at 0 and +-1.5 km of slant range from the
mid-aperture scene reference point O.

As the analysis: 13,000 pulses about the middle of the collection read by FastSAR's reader (troposphere off, the
midpoint receive model), a Taylor window (nbar 4, 35 dB) along frequency, Hann over the processed band D = 0.012 in
the sine of the look angle about one constant beam-center squint (the mean over the pulses of each pulse's SRP
direction), the image plane z = 0 through O. The FX history is converted exactly to echoes on one fast-time grid
(omk_lib.fx_to_echoes) and cropped to the slant ranges O +- WINDOW m, which focus_orbit takes whole.

    python -I real_orbit.py CPHD OUTDIR [--pulses 13000] [--offsets 0,-1500,1500] [--window 2000] [--backend cpu]
"""
import argparse, datetime, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('cphd'); ap.add_argument('out')
ap.add_argument('--fastsar', default=os.path.expandvars('$FASTSAR_NEW'))
ap.add_argument('--pulses', type=int, default=13000)
ap.add_argument('--offsets', default='0,-1500,1500')
ap.add_argument('--window', type=float, default=2000.0)
ap.add_argument('--variants', default='omegak:block,rda:block,omegak:scene,rda:scene')
ap.add_argument('--backend', default='cpu')
ap.add_argument('--target-db', type=float, default=-70.0)
a = ap.parse_args()
sys.path.insert(0, a.fastsar)
sys.path.insert(0, os.path.expandvars('$STUDY/trs_analyses/omegak'))
import numpy as np
import fastsar
from fastsar import io, stripmap as sm
import omk_lib as L

C = L.C
D = 0.0120
H = 512
os.makedirs(a.out, exist_ok=True)
t_all = time.perf_counter()
r = io._open_cphd(a.cphd)
Ptot = int(r.cphd_meta.Data.Channels[0].NumVectors)
lo = Ptot // 2 - a.pulses // 2
col, meta = io.read_cphd(a.cphd, meta=True, troposphere=False, pulses=(lo, lo + a.pulses))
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
O = np.zeros((1, 3))
ez_O, rz_O = track.zero_doppler_coords(O)
print(f'{P} pulses x {K} samples, prf {prf:.2f}, pulse time deviation {dev:.2e} s, sin_s {sin_s:.2e}, O at zero-Doppler '
      f'time {ez_O[0]:.4f} s, range {rz_O[0]:.1f} m', flush=True)
np.savez(os.path.join(a.out, 'fx.npz'), S=S, ant=ant, vhat=vhat, ref=ref,
         meta=json.dumps(dict(fmin=fmin, df=df, P=P, D=D, squint_deg=float(np.degrees(np.arcsin(sin_s))))))
# echoes on the full period, cropped to O +- window
period = C / (2 * df)
N = int(sm._fast(int(np.ceil(1.28 * K))))
fs = N * df
dR = C / (2 * fs)
t0_full = 2 * (ref.min() - period / 2) / C
m0 = int(np.floor((2 * (rz_O[0] - a.window) / C - t0_full) * fs))
m1 = int(np.ceil((2 * (rz_O[0] + a.window) / C - t0_full) * fs))
nr = int(sm._fast(m1 - m0))
t = time.perf_counter()
ech = L.fx_to_echoes(S, fmin, df, ref, N, t0_full, crop=(m0, m0 + nr))
t_conv = time.perf_counter() - t
del S, col
t0 = t0_full + m0 / fs
p = sm.StripParams(fc=fref, B=0.8 * fs, Tp=1e-12, fs=fs, prf=prf, v=float(np.linalg.norm(vel[P // 2])), r0=float(rz_O[0]),
                   La=2 * lam / D, squint=float(np.arcsin(sin_s)), na=P, nr=nr, t0=t0, eta0=float(eta[0]))
offs = [float(v) for v in a.offsets.split(',')]
rec = dict(fastsar=fastsar.__version__, fastsar_path=a.fastsar, date=datetime.datetime.utcnow().isoformat() + 'Z',
           args=vars(a), cphd=os.path.basename(a.cphd), pulses=[lo, lo + P], P=P, K=K, N=N, nr=nr, fs=fs, df=df, prf=prf,
           pulse_time_dev_s=dev, sin_s=sin_s, O_zero_doppler=dict(eta=float(ez_O[0]), r=float(rz_O[0])),
           track_fit_residual_m=track.fit_residual_m, offsets=offs, seconds=dict(convert=t_conv), variants={},
           notes=meta.get('notes', []))
save = {}
for var in a.variants.split(','):
    alg, vmode = var.split(':')
    t = time.perf_counter()
    res = sm.focus_orbit(ech, p, ant, algorithm=alg, compressed=True, awin='hann', umax=1.0, velocity=vmode,
                         target_db=a.target_db, backend=a.backend)
    dt = time.perf_counter() - t
    info = dict(seconds=dt, notes=res['notes'], predicted_error_db=res['predicted_error_db'],
                velocity_gradient=res['velocity_gradient'], aperture_s=res['aperture_s'],
                track_residual_m=res['track_residual_m'], nblocks=len(res['blocks']), probes={})
    for off in offs:
        Cp = track.zero_doppler_point(ez_O, rz_O + off)
        ez, rz = track.zero_doppler_coords(Cp, eta_guess=float(ez_O[0]))
        ic = int(round((ez[0] - res['eta'][0]) * prf))
        jc = int(round((rz[0] - res['r'][0]) / dR))
        rows, cols = np.arange(ic - H // 2, ic + H // 2), np.arange(jc - H // 2, jc + H // 2)
        if rows[0] < 0 or rows[-1] >= P or cols[0] < 0 or cols[-1] >= nr:
            raise RuntimeError(f'patch {off} outside the image')
        tag = f'{alg}_{vmode}_off{int(off)}'.replace('-', 'm')
        save[tag] = res['image'][np.ix_(rows, cols)].astype(np.complex64)
        save[tag + '_pts'] = res['points'](rows[:, None], cols[None, :])
        info['probes'][str(int(off))] = dict(row0=int(rows[0]), col0=int(cols[0]), zd_eta=float(ez[0]), zd_r=float(rz[0]))
    rec['variants'][var] = info
    print(f'{var}: {dt:.1f} s, {len(res["blocks"])} blocks; ' + ' | '.join(res['notes']), flush=True)
    del res
rec['seconds']['total'] = time.perf_counter() - t_all
np.savez(os.path.join(a.out, 'sim.npz'), **save, rec=json.dumps(rec, default=float))
print(f'saved {a.out}/sim.npz in {rec["seconds"]["total"]:.0f} s', flush=True)
