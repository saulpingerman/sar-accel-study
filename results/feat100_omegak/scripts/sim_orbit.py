"""Validation, simulated orbit: one Capella-like stripmap swath on the circular Keplerian orbit of the
T-RS omega-k analysis (trs_analyses/omegak/omk_lib.py: 9.65 GHz, 200 MHz, PRF 10,124 Hz, 525 km orbit over a
non-rotating sphere, 644 km slant range, sinc^2 antenna of 4 m, Hann over the processed band D = 0.012, 1.1 s of
aperture), with a distributed scene (complex Gaussian scatterers, 1 per m^2) about each probe center at the given
slant-range offsets from the scene center O (all at zero-Doppler time 0). The swath's echoes (exact conversion of the
FX history) are focused once by fastsar.stripmap.focus_orbit for each variant, and the 256 x 256-pixel block about
each probe center is kept with its pixels' points (focus_orbit's geolocation, the orbit's true zero-Doppler time and
range). ref_orbit.py computes the float64 reference at those points and score_orbit.py the errors.

    python -I sim_orbit.py OUTDIR [--offsets 0,300,600,1200,2500,5000,-2500] [--variants omegak:block,rda:block,...]
        [--backend cpu] [--squint-deg 0] [--track orbit|straight] [--target-db -70]
Writes OUTDIR/sim.npz (blocks, points, record) and OUTDIR/fx.npz (the FX history for the reference; delete after).
"""
import argparse, datetime, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--fastsar', default=os.path.expandvars('$FASTSAR_NEW'))
ap.add_argument('--offsets', default='0,300,600,1200,2500,5000,-2500')
ap.add_argument('--variants', default='omegak:block,rda:block,omegak:scene,rda:scene')
ap.add_argument('--backend', default='cpu')
ap.add_argument('--squint-deg', type=float, default=0.0)
ap.add_argument('--track', default='orbit')
ap.add_argument('--target-db', type=float, default=-70.0)
ap.add_argument('--D', type=float, default=0.012)
ap.add_argument('--B', type=float, default=200e6)
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
sys.path.insert(0, a.fastsar)
sys.path.insert(0, os.path.expandvars('$STUDY/trs_analyses/omegak'))
import numpy as np
import fastsar
from fastsar import stripmap as sm
import omk_lib as L

C = L.C
os.makedirs(a.out, exist_ok=True)
fc, B, prf, D, La_phys = 9.65e9, a.B, 10124.19, a.D, 4.0
r0, Rs, Re = 644035.2, 6896392.2, 6370169.1
H = 256
ths = np.radians(a.squint_deg)
sin_s = np.sin(ths)
lam = C / fc
rng = np.random.default_rng(a.seed)
orbit = L.Track('orbit', r0, Rs, Re)
O = np.zeros((1, 3))


def aperture_times(track, T, s_lo, s_hi, n=4001):
    return np.linspace(track.beam_center_time(T, s_hi)[0], track.beam_center_time(T, s_lo)[0], n)


Vr_b = float(L.fit_hyperbola(orbit, aperture_times(orbit, O, -D / 2, D / 2), O, 0.0, D)[0][0])
track = orbit if a.track == 'orbit' else L.Track('straight', r0, Rs, Re, V=Vr_b)
Vs = track.speed
offs = [float(v) for v in a.offsets.split(',')]
t_all = time.perf_counter()

# ---- scenes: a distributed scene about each probe center (zero-Doppler time 0, range r0 + dr)
paz = Vs * (Re / Rs if a.track == 'orbit' else 1.0) / prf
prg = C / (2 * B * 1.28) / np.cos(track.graze)
ax, ag = H / 2 * paz + 40.0, H / 2 * prg + 40.0
centers, pos, amp = [], [], []
for dr in offs:
    Cp = track.zero_doppler_point(0.0, r0 + dr)
    centers.append(Cp)
    nsc = int(round((2 * ax) * (2 * ag)))
    pos.append(Cp + np.c_[rng.uniform(-ax, ax, nsc), rng.uniform(-ag, ag, nsc), np.zeros(nsc)])
    amp.append((rng.standard_normal(nsc) + 1j * rng.standard_normal(nsc)) / np.sqrt(2))
pos, amp = np.vstack(pos), np.concatenate(amp)
centers = np.array(centers)
corners = np.vstack([c + np.array([[sx * ax, sy * ag, 0] for sx in (-1, 1) for sy in (-1, 1)]) for c in centers])

# ---- pulses: every scatterer's data aperture (|u_phys| <= 1)
dsin = lam / La_phys
ta = np.array([track.beam_center_time(c[None], sin_s + dsin)[0] for c in corners])
tb = np.array([track.beam_center_time(c[None], sin_s - dsin)[0] for c in corners])
e_start, e_stop = ta.min() - 0.01, tb.max() + 0.01
P = int(sm._fast(int(np.ceil((e_stop - e_start) * prf))))
eta = e_start + np.arange(P) / prf
ant = track.pos(eta)
vel = track.vel(eta)
vhat = vel / np.linalg.norm(vel, axis=1, keepdims=True)

# ---- frequency grid: the range period holds every scene range over every pulse, and the zero-Doppler ranges
Cref = track.zero_doppler_point(0.0, r0 + 0.5 * (min(offs) + max(offs)))
ref = np.linalg.norm(ant - Cref, axis=1)
Rall = np.linalg.norm(corners[None] - ant[:, None], axis=-1) - ref[:, None]
m = 80.0
rz_min = float(track.zero_doppler_coords(corners)[1].min())
abs_lo = min(ref.min() + Rall.min() - m, rz_min - m)
period = (ref.max() + Rall.max() + m) - abs_lo
df = C / (2 * period)
K = int(np.ceil(B / df / 2)) * 2
fmin = fc - (K // 2) * df
fref = fmin + (K // 2) * df
N = int(sm._fast(int(np.ceil(1.28 * K))))
fs = N * df
t0 = 2 * abs_lo / C
print(f'{a.track}: offsets {offs}, squint {a.squint_deg} deg, {P} pulses ({P / prf:.2f} s), K {K} (period {period:.0f} m), '
      f'N {N} (fs {fs / 1e6:.1f} MHz), {len(pos)} scatterers, Vs {Vs:.2f}', flush=True)
t = time.perf_counter()
S = L.simulate_fx(track, eta, ref, fmin, df, K, pos, amp, La_phys, sin_s, lam, nthreads=a.threads)
t_sim = time.perf_counter() - t
print(f'  simulated in {t_sim:.1f} s', flush=True)
del pos, amp
np.savez(os.path.join(a.out, 'fx.npz'), S=S, ant=ant, vhat=vhat, ref=ref,
         meta=json.dumps(dict(fmin=fmin, df=df, P=P, D=D, squint_deg=a.squint_deg)))
t = time.perf_counter()
ech = L.fx_to_echoes(S, fmin, df, ref, N, t0)
t_conv = time.perf_counter() - t
del S
p = sm.StripParams(fc=fref, B=0.8 * fs, Tp=1e-12, fs=fs, prf=prf, v=Vs, r0=r0, La=2 * lam / D, squint=ths, na=P, nr=N,
                   t0=t0, eta0=e_start)
rec = dict(fastsar=fastsar.__version__, fastsar_path=a.fastsar, date=datetime.datetime.utcnow().isoformat() + 'Z',
           args=vars(a), P=P, K=K, N=N, fs=fs, df=df, fmin=fmin, fref=fref, prf=prf, t0=t0, eta0=e_start, period=period,
           Vs=Vs, graze_deg=float(np.degrees(track.graze)), offsets=offs, centers=centers.tolist(),
           seconds=dict(simulate=t_sim, convert=t_conv), variants={})
save = {}
dR = C / (2 * fs)
for var in a.variants.split(','):
    alg, vel_mode = var.split(':')
    t = time.perf_counter()
    res = sm.focus_orbit(ech, p, ant, algorithm=alg, compressed=True, awin='hann', umax=1.0, velocity=vel_mode,
                         target_db=a.target_db, backend=a.backend)
    dt = time.perf_counter() - t
    img = res['image']
    info = dict(seconds=dt, notes=res['notes'], predicted_error_db=res['predicted_error_db'],
                velocity_gradient=res['velocity_gradient'], aperture_s=res['aperture_s'],
                track_residual_m=res['track_residual_m'], nblocks=len(res['blocks']), blocks=res['blocks'], probes={})
    for dr, Cp in zip(offs, centers):
        ez, rz = track.zero_doppler_coords(Cp[None])
        ic = int(round((ez[0] - res['eta'][0]) * prf))
        jc = int(round((rz[0] - res['r'][0]) / dR))
        i0, j0 = ic - H // 2, jc - H // 2
        rows, cols = np.arange(i0, i0 + H) % P, np.arange(j0, j0 + H)
        if j0 < 0 or j0 + H > N:
            raise RuntimeError(f'probe {dr}: block outside the image')
        tag = f'{alg}_{vel_mode}_dr{int(dr)}'.replace('-', 'm')
        save[tag] = img[np.ix_(rows, cols)].astype(np.complex64)
        save[tag + '_pts'] = res['points'](rows[:, None], cols[None, :])
        info['probes'][str(int(dr))] = dict(i0=i0, j0=j0, zd_eta=float(ez[0]), zd_r=float(rz[0]))
    rec['variants'][var] = info
    print(f'  {var}: {dt:.1f} s, {len(res["blocks"])} blocks; ' + ' | '.join(res['notes']), flush=True)
    del img, res
rec['seconds']['total'] = time.perf_counter() - t_all
np.savez(os.path.join(a.out, 'sim.npz'), **save, rec=json.dumps(rec, default=float))
print(f'saved {a.out}/sim.npz in {rec["seconds"]["total"]:.0f} s', flush=True)
