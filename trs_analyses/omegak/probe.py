"""One probe of the omega-k analysis: a scene patch at slant-range offset dr from the scene center, imaged by omega-k
and the range-Doppler algorithm (FastSAR 0.4.1 fastsar.stripmap, JAX float32, from range-compressed echoes) and by
FastSAR's factorized backprojection (fastsar.patches.form_mosaic, C++ float32, true antenna positions), on a straight
or an orbital track (omk_lib). Two scenes, formed separately: five point targets and a distributed scene (complex
Gaussian scatterers, uniform density). Saves the 256 x 256-pixel blocks of every image about the probe center and the
3-D ground points of their pixels; ref.py computes the float64 reference at those points and score.py the errors.

Wavenumber-domain variants (effective straight track):
  global   speed, reference range and squint of the hyperbola fitted to the scene center O (one effective velocity
           for the whole swath, as one omega-k pass over the scene uses)
  block    the same fitted at the probe center (a range block processed with its own effective velocity)
  line     (orbit) the platform's own speed (least-squares line through the positions): no effective velocity
Pixel positions: mapping M1, the true zero-Doppler time and slant range of the orbit, with the time and range
offsets of the fitted point (O, or the probe center for block) removed (the product's geolocation calibrated at one
point); with spec fitmap also M2, the position at which the effective hyperbola of each pixel matches (focus only).

    python -I probe.py <spec.json> <out.npz>
"""
import os, sys, json, time, datetime
sys.path.insert(0, os.environ['FASTSAR_SRC'])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fastsar
from fastsar import stripmap as sm, patches
import omk_lib as L

spec = json.load(open(sys.argv[1]))
out = sys.argv[2]
C = L.C
rng = np.random.default_rng(spec.get('seed', 1))
fc, B, prf, D, La_phys = spec['fc'], spec['B'], spec['prf'], spec['D'], spec['La_phys']
ths = np.radians(spec.get('squint_deg', 0.0))
sin_s = np.sin(ths)
lam = C / fc
orbit = L.Track('orbit', spec['r0'], spec['Rs'], spec['Re'])
t_all = time.perf_counter()

# ---- effective straight track at the scene center O (the orbit's, broadside, sets the straight track's speed)
O = np.zeros((1, 3))


def aperture_times(track, T, s_lo, s_hi, n=4001, pad=0.0):
    """n times from the beam's sin(theta) = s_hi to s_lo at T (sin(theta) decreases with time), widened by pad."""
    a = track.beam_center_time(T, s_hi)[0]
    b = track.beam_center_time(T, s_lo)[0]
    return np.linspace(a - pad, b + pad, n)


Vr_b, _, _ = L.fit_hyperbola(orbit, aperture_times(orbit, O, -D / 2, D / 2), O, 0.0, D)
track = orbit if spec['track'] == 'orbit' else L.Track('straight', spec['r0'], spec['Rs'], spec['Re'], V=float(Vr_b[0]))
Vs = track.speed
eO = aperture_times(track, O, sin_s - D / 2, sin_s + D / 2)
Vr0, eta0_O, r0_O = (float(v[0]) for v in L.fit_hyperbola(track, eO, O, sin_s, D))

# ---- probe center C (true zero-Doppler time 0, range r0 + dr) and its own fit
dr = spec.get('dr', 0.0)
Cp = track.zero_doppler_point(0.0, spec['r0'] + dr)[None]
eC = aperture_times(track, Cp, sin_s - D / 2, sin_s + D / 2)
Vr_C, eta0_C, r_C = (float(v[0]) for v in L.fit_hyperbola(track, eC, Cp, sin_s, D))

# ---- the scenes
graze = track.graze
H = spec.get('block', [256, 256])
paz = Vs * (spec['Re'] / spec['Rs'] if spec['track'] == 'orbit' else 1.0) / prf      # ground pixel sizes (m)
prg = C / (2 * B * spec.get('oversamp', 1.28)) / np.cos(graze)
ax = spec.get('half_az', H[0] / 2 * paz + 40.0)          # half extents of the scatterer area (m), 40 m margins
ag = spec.get('half_gr', H[1] / 2 * prg + 40.0)
oa, og = 0.3 * H[0] * paz, 0.28 * H[1] * prg
offs = np.array(spec.get('point_offsets', [[0, 0], [-oa, -og], [oa, og], [-oa, og], [oa, -og]]), np.float64)
tgt = Cp + np.c_[offs, np.zeros(len(offs))]
dens = spec.get('density', 1.0)
nsc = int(round(dens * (2 * ax) * (2 * ag)))
dist = Cp + np.c_[rng.uniform(-ax, ax, nsc), rng.uniform(-ag, ag, nsc), np.zeros(nsc)]
damp = (rng.standard_normal(nsc) + 1j * rng.standard_normal(nsc)) / np.sqrt(2)
corners = Cp + np.array([[sx * ax, sy * ag, 0] for sx in (-1, 1) for sy in (-1, 1)])

# ---- pulses: every scatterer's data aperture (|u_phys| <= 1)
dsin = lam / La_phys
ta = np.array([track.beam_center_time(c[None], sin_s + dsin)[0] for c in corners])
tb = np.array([track.beam_center_time(c[None], sin_s - dsin)[0] for c in corners])
e_start, e_stop = ta.min() - 0.01, tb.max() + 0.01
P = int(np.ceil((e_stop - e_start) * prf))
P = int(sm._fast(P))
eta = e_start + np.arange(P) / prf
ant = track.pos(eta)
vel = track.vel(eta)
vhat = vel / np.linalg.norm(vel, axis=1, keepdims=True)

# ---- frequency grid: range period covering the scene's ranges over every pulse
ref = np.linalg.norm(ant - Cp, axis=1)
Rall = np.linalg.norm(corners[None] - ant[:, None], axis=-1) - ref[:, None]
Rall = np.concatenate([Rall, (np.linalg.norm(tgt[None] - ant[:, None], axis=-1) - ref[:, None])], 1)
m = spec.get('range_margin', 80.0)
lo_rel, hi_rel = Rall.min() - m, Rall.max() + m
# absolute ranges the echo grid must hold: the echoes, and (for omega-k's zero-Doppler output grid, which is the
# input's fast-time axis) the zero-Doppler ranges of the scene, nearer than the echoes under squint
rz_min = float(track.zero_doppler_coords(np.vstack([corners, tgt]))[1].min())
abs_lo = min(ref.min() + lo_rel, rz_min - m)
span = (ref.max() + hi_rel) - abs_lo
period = span
df = C / (2 * period)
K = int(np.ceil(B / df / 2)) * 2
fmin = fc - (K // 2) * df
fref = fmin + (K // 2) * df
N = int(sm._fast(int(np.ceil(spec.get('oversamp', 1.28) * K))))
fs = N * df
t0 = 2 * abs_lo / C
print(f'{spec["name"]}: {spec["track"]}, dr {dr:.0f} m, squint {spec.get("squint_deg", 0)} deg, {P} pulses '
      f'({P / prf:.2f} s), K {K} (period {period:.0f} m), N {N} (fs {fs / 1e6:.1f} MHz), {nsc} scatterers; Vs {Vs:.2f}, '
      f'Vr(O) {Vr0:.3f}, Vr(C) {Vr_C:.3f} m/s, eta0(O) {eta0_O:.3e} s', flush=True)

t = time.perf_counter()
Spts = L.simulate_fx(track, eta, ref, fmin, df, K, tgt, np.ones(len(tgt)), La_phys, sin_s, lam)
Sdist = L.simulate_fx(track, eta, ref, fmin, df, K, dist, damp, La_phys, sin_s, lam)
t_sim = time.perf_counter() - t
print(f'  simulated in {t_sim:.1f} s', flush=True)

rec = dict(spec=spec, fastsar=fastsar.__version__, date=datetime.datetime.utcnow().isoformat() + 'Z',
           P=P, K=K, N=N, df=df, fs=fs, fmin=fmin, fref=fref, prf=prf, t0=t0, eta_start=e_start, period=period,
           Vs=Vs, Vr_O=Vr0, eta0_O=eta0_O, r0_O=r0_O, Vr_C=Vr_C, eta0_C=eta0_C, r_C=r_C, graze_deg=np.degrees(graze),
           aperture_s=float(eO[-1] - eO[0]), n_scatterers=nsc, seconds=dict(simulate=t_sim))
save = dict(Spts=Spts, Sdist=Sdist, ant=ant, vhat=vhat, ref=ref, tgt=tgt, Cp=Cp)

# ---- wavenumber-domain algorithms
ech = {k: L.fx_to_echoes(S, fmin, df, ref, N, t0) for k, S in (('pts', Spts), ('dist', Sdist))}
# global: one effective velocity (O's) with O's geolocation calibration. The reference range of the transforms is
# put at the probe center: with one velocity for every range the omega-k model, and so its image, does not depend on
# it, and a reference range outside the probe's narrow range window would move the bulk-compressed echoes toward the
# edge of the zero-padded range period, where the Stolt interpolation loses accuracy (a test with the reference 2.5 km
# outside a 525 m window moved the peak by 3 mm; a single pass over a full swath has its reference inside the window)
variants = [('global', Vr0, r_C if spec.get('global_ref_at_probe', True) else r0_O, eta0_O, 0.0, spec['r0'])]
if spec['track'] == 'orbit' and dr != 0 and spec.get('block_variant', True):
    variants.append(('block', Vr_C, r_C, eta0_C, 0.0, spec['r0'] + dr))
if spec['track'] == 'orbit' and spec.get('line_variant', False):
    A = np.c_[np.ones(P), eta - eta.mean()]
    vline = float(np.linalg.norm(np.linalg.lstsq(A, ant, rcond=None)[0][1]))
    variants.append(('line', vline, spec['r0'], 0.0, 0.0, spec['r0']))
for vname, v, r_ref, eta_cal_fit, eta_cal_true, r_cal_true in variants:
    sq = np.arcsin(np.clip(Vs * sin_s / v, -1, 1))
    La_eff = 2 * lam / D * v / Vs
    p = L.strip_params(fref, fs, prf, v, r_ref, La_eff, sq, P, N, t0, e_start)
    r_ax, x_ax = sm.axes(p, r_ref, N, P)
    # M1: pixel (i, j) <-> true zero-Doppler time x_i / v - (eta_fit - eta_true) and range r_j - (r_fit - r_true)
    r_fit = {'global': r0_O, 'block': r_C}.get(vname, r_ref)
    if vname == 'line':
        e_off, r_off = 0.0, 0.0
    else:
        e_off, r_off = eta_cal_fit - eta_cal_true, r_fit - r_cal_true
    eC_row = (0.0 + e_off) * v                 # probe center's row coordinate
    ic = int(round((eC_row - x_ax[0]) / (v / prf))) % P
    jc = int(round((spec['r0'] + dr + r_off - r_ax[0]) / (r_ax[1] - r_ax[0])))
    i0, j0 = ic - H[0] // 2, jc - H[1] // 2
    if i0 < 0 or i0 + H[0] > P or j0 < 0 or j0 + H[1] > N:
        raise RuntimeError(f'block outside the image: rows {i0}.., cols {j0}..')
    xs, rs = x_ax[i0:i0 + H[0]], r_ax[j0:j0 + H[1]]
    pts = track.zero_doppler_point(xs[:, None] / v - e_off, rs[None, :] - r_off)
    save[f'{vname}_pts1'] = pts
    rec[vname] = dict(v=v, r_ref=r_ref, squint_eff_deg=np.degrees(sq), La_eff=La_eff, i0=i0, j0=j0, d_az=v / prf,
                      d_rg=float(r_ax[1] - r_ax[0]), e_off=e_off, r_off=r_off, x0=float(xs[0]), r0=float(rs[0]))
    # expected pixel of each point target (M1)
    ez, rz = track.zero_doppler_coords(tgt)
    rec[vname]['targets_ij'] = np.c_[((ez + e_off) * v - xs[0]) / (v / prf), (rz + r_off - rs[0]) / (r_ax[1] - r_ax[0])].tolist()
    if spec.get('fitmap', False) and vname != 'line':
        # M2 on a 17 x 17 coarse grid: Newton on the ground point whose fixed-v hyperbola fit gives (x_i, r_j)
        ii, jj = np.linspace(0, H[0] - 1, 17), np.linspace(0, H[1] - 1, 17)
        I, J = np.meshgrid(ii, jj, indexing='ij')
        xt, rt = xs[0] + I.ravel() * v / prf, rs[0] + J.ravel() * (r_ax[1] - r_ax[0])
        T = track.zero_doppler_point(xt / v - e_off, rt - r_off)
        ef = aperture_times(track, Cp, sin_s - D / 2 - 0.002, sin_s + D / 2 + 0.002, n=1501, pad=0.05)
        # every pixel's processed aperture is within ef (the probe is small next to the beam footprint)

        def g(Tq):
            _, e0, rr = L.fit_hyperbola(track, ef, Tq, sin_s, D, Vr=np.full(len(Tq), v))
            return np.c_[e0 * v, rr]
        for it in range(6):
            g0 = g(T)
            res = g0 - np.c_[xt, rt]
            h = 0.01
            gx = (g(T + [h, 0, 0]) - g0) / h
            gy = (g(T + [0, h, 0]) - g0) / h
            det = gx[:, 0] * gy[:, 1] - gy[:, 0] * gx[:, 1]
            dX = (gy[:, 1] * res[:, 0] - gy[:, 0] * res[:, 1]) / det
            dY = (-gx[:, 1] * res[:, 0] + gx[:, 0] * res[:, 1]) / det
            T = T - np.c_[dX, dY, np.zeros_like(dX)]
            if max(np.abs(dX).max(), np.abs(dY).max()) < 1e-9:
                break
        from scipy.interpolate import RectBivariateSpline
        T1c = track.zero_doppler_point(xt / v - e_off, rt - r_off)
        dT = (T - T1c).reshape(17, 17, 3)
        Iq, Jq = np.arange(H[0]), np.arange(H[1])
        corr = np.stack([RectBivariateSpline(ii, jj, dT[..., k])(Iq, Jq) for k in range(2)] + [np.zeros(H)], -1)
        save[f'{vname}_pts2'] = pts + corr
        rec[vname]['m2_minus_m1_m'] = dict(max_abs_x=float(np.abs(dT[..., 0]).max()), max_abs_y=float(np.abs(dT[..., 1]).max()),
                                           newton_last_step=float(max(np.abs(dX).max(), np.abs(dY).max())))
    for alg, fn in (('omegak', sm.omegak), ('rda', sm.rda)):
        for scene in ('pts', 'dist'):
            kw = dict(compressed=True, awin='hann', umax=1.0, r_ref=r_ref)
            if alg == 'rda':
                kw['src'] = True
            t = time.perf_counter()
            img, r_, x_ = fn(ech[scene], p, **kw)
            dt = time.perf_counter() - t
            save[f'{vname}_{alg}_{scene}'] = img[i0:i0 + H[0], j0:j0 + H[1]].astype(np.complex64)
            rec[vname].setdefault('seconds', {})[f'{alg}_{scene}'] = dt
        print(f'  {vname}: {alg} done ({dt:.1f} s)', flush=True)

# ---- factorized backprojection on a ground grid about the probe center, true positions
spx = float(spec.get('spx', Vs / prf * (spec['Re'] / spec['Rs']) if spec['track'] == 'orbit' else Vs / prf))
dslant = C / (2 * fs)
spy = float(spec.get('spy', dslant / np.cos(graze)))
e1, e2 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
origin = Cp[0] - (H[0] / 2) * spx * e1 - (H[1] / 2) * spy * e2
pbeam = L.strip_params(fref, fs, prf, Vs, spec['r0'], 2 * lam / D, ths, P, N, t0, e_start)
beam = patches.stripmap_beam(pbeam, ant, direction=vhat)
fxb = dict(fmin=fmin, df=df, ref=ref, band=(fmin, fmin + K * df))
info = []
for scene, S in (('pts', Spts), ('dist', Sdist)):
    t = time.perf_counter()
    img = patches.form_mosaic(dict(fxb, S=S), ant, origin, H[0], H[1], spx, spy, e1, e2, patch=tuple(H), beam=beam,
                              umax=1.0, awin='hann', backend=spec.get('ffbp_backend', 'cpu'), info=info if scene == 'pts' else None)
    rec.setdefault('ffbp', {}).setdefault('seconds', {})[scene] = time.perf_counter() - t
    save[f'ffbp_{scene}'] = img.astype(np.complex64)
I, J = np.meshgrid(np.arange(H[0]), np.arange(H[1]), indexing='ij')
save['ffbp_pts1'] = origin + (I * spx)[..., None] * e1 + (J * spy)[..., None] * e2
rec['ffbp'].update(spx=spx, spy=spy, origin=origin.tolist(), patch_info=[{k: (v if not isinstance(v, np.ndarray) else v.tolist())
                   for k, v in d.items() if k in ('T', 'sub', 'levels', 'predicted_error_db', 'pulses', 'K')} for d in info],
                   targets_ij=np.c_[(tgt[:, 0] - origin[0]) / spx, (tgt[:, 1] - origin[1]) / spy].tolist(), d_az=spx, d_rg=spy)
print(f'  ffbp done ({rec["ffbp"]["seconds"]["dist"]:.1f} s)', flush=True)
rec['seconds']['total'] = time.perf_counter() - t_all
np.savez(out, **save, rec=json.dumps(rec, default=float))
print(f'  saved {out} ({os.path.getsize(out) / 1e6:.0f} MB) in {rec["seconds"]["total"]:.0f} s', flush=True)
