"""Shared pieces of the omega-k analysis (wavenumber-domain algorithms on spaceborne stripmap).

Geometry (local frame, meters): origin at the scene center O on the ground, z up, x along track (the satellite's
velocity at O's zero-Doppler time eta = 0), y ground range (away from the satellite). The ground is the plane z = 0.
  orbit:    a circular Keplerian orbit of radius Rs about the Earth center E = (0, 0, -Re), non-rotating Earth,
            S(eta) = E + Rs (cos(W eta) u + sin(W eta) x), u = (0, -sin g, cos g), W = sqrt(GM / Rs^3), with g the
            geocentric angle between O and the sub-satellite point at eta = 0, set by the slant range r0.
  straight: S(eta) = S_orbit(0) + V eta x (the tangent line at O's zero-Doppler time) at speed V.
The antenna is steered to a squint theta_s (direction cosine sin(theta_s) of the beam center with the velocity).

Phase history: the CPHD frequency-domain form with a per-pulse reference range, S[p, k] = W_r(k) sum_n a_n G(u_pn)
exp(-j 4 pi f_k (|T_n - S_p| - ref_p) / c), f_k = fmin + k df, W_r a Taylor window (nbar 4, 35 dB) as in the paper's
Capella runs, G the two-way sinc^2 pattern of an antenna of length La_phys over its main lobe, computed by one
type-1 NUFFT per pulse (finufft, as fastsar.sim.simulate). The same array feeds factorized backprojection
(fastsar.patches.form_mosaic) and the float64 reference (oss/modes_common.reference); omega-k and RDA
(fastsar.stripmap) take it converted to range-compressed echoes on one fast-time grid (fx_to_echoes), which is exact
(a change of reference and a zero-padded inverse DFT).

Azimuth processing, the same in every processor: a Hann window over |u| < 1, u = (sin(theta) - sin(theta_s)) / (D/2),
sin(theta) = v_hat . (T - S) / |T - S|, D the processed band in sin(theta) (Capella's 2021 stripmap: ImpRespBW
0.773 cycles/m, D = 0.0120). In fastsar.stripmap terms: awin='hann', umax=1, La = 2 lambda / D. The effective
straight track of the wavenumber-domain algorithms: speed Vr, zero-Doppler range r and time eta0 of the hyperbola
R^2 = r^2 + Vr^2 (eta - eta0)^2 fitted (Hann-weighted least squares) to the true range history of one point over its
processed aperture; the squint and La of the processing map through the Doppler: sin(theta_eff) = (Vs / Vr) sin(theta).
"""
import numpy as np

C = 299792458.0
GM = 3.986004418e14


# ------------------------------------------------------------------ geometry

class Track:
    def __init__(self, kind, r0, Rs, Re, V=None):
        self.kind, self.r0, self.Rs, self.Re = kind, float(r0), float(Rs), float(Re)
        cg = (Rs * Rs + Re * Re - r0 * r0) / (2 * Rs * Re)
        self.gamma = float(np.arccos(cg))
        self.u = np.array([0.0, -np.sin(self.gamma), np.cos(self.gamma)])
        self.E = np.array([0.0, 0.0, -Re])
        self.W = float(np.sqrt(GM / Rs ** 3))
        self.Vs_orbit = self.W * Rs
        self.S0 = self.E + Rs * self.u
        self.graze = float(np.arcsin(self.S0[2] / r0))
        if kind == 'straight':
            if V is None:
                raise ValueError('straight track needs V')
            self.V = float(V)
        elif kind != 'orbit':
            raise ValueError(kind)

    @property
    def speed(self):
        return self.V if self.kind == 'straight' else self.Vs_orbit

    def pos(self, eta):
        eta = np.asarray(eta, np.float64)[..., None]
        if self.kind == 'straight':
            return self.S0 + self.V * eta * np.array([1.0, 0, 0])
        a = self.W * eta
        return self.E + self.Rs * (np.cos(a) * self.u + np.sin(a) * np.array([1.0, 0, 0]))

    def vel(self, eta):
        eta = np.asarray(eta, np.float64)[..., None]
        if self.kind == 'straight':
            return np.broadcast_to(self.V * np.array([1.0, 0, 0]), eta.shape[:-1] + (3,)).copy()
        a = self.W * eta
        return self.Rs * self.W * (-np.sin(a) * self.u + np.cos(a) * np.array([1.0, 0, 0]))

    def acc(self, eta):
        S = self.pos(eta)
        return -self.W ** 2 * (S - self.E) if self.kind == 'orbit' else np.zeros_like(S)

    def sin_look(self, eta, T):
        """Direction cosine of T - S(eta) with the velocity: [len(eta), len(T)]."""
        S, V = self.pos(eta), self.vel(eta)
        Vh = V / np.linalg.norm(V, axis=-1, keepdims=True)
        w = np.asarray(T, np.float64)[None] - S[:, None]
        return (w * Vh[:, None]).sum(-1) / np.linalg.norm(w, axis=-1)

    def beam_center_time(self, T, sin_s, guess=0.0):
        """Time at which the beam center (sin(theta) = sin_s) crosses each point T [m, 3] (Newton)."""
        T = np.atleast_2d(T)
        eta = np.full(len(T), float(guess))
        for _ in range(60):
            s0 = np.array([self.sin_look([e], t[None])[0, 0] for e, t in zip(eta, T)])
            s1 = np.array([self.sin_look([e + 1e-3], t[None])[0, 0] for e, t in zip(eta, T)])
            d = (s0 - sin_s) / ((s1 - s0) / 1e-3)
            eta = eta - d
            if np.abs(d).max() < 1e-12:
                break
        return eta

    def zero_doppler_point(self, eta, r, iters=8):
        """Points T on the ground z = 0 with zero Doppler at time eta and slant range r (arrays of equal shape),
        on the far side (y > S_y). Newton on the two conditions, float64 to ~1e-9 m."""
        eta = np.asarray(eta, np.float64)
        r = np.asarray(r, np.float64)
        shp = np.broadcast(eta, r).shape
        eta, r = np.broadcast_to(eta, shp).ravel(), np.broadcast_to(r, shp).ravel()
        S, V = self.pos(eta), self.vel(eta)
        Vh = V / np.linalg.norm(V, axis=1, keepdims=True)
        # initial guess: flat geometry
        X = S[:, 0].copy()
        Y = S[:, 1] + np.sqrt(np.maximum(r * r - S[:, 2] ** 2, 0))
        for _ in range(iters):
            dx, dy, dz = X - S[:, 0], Y - S[:, 1], -S[:, 2]
            f1 = Vh[:, 0] * dx + Vh[:, 1] * dy + Vh[:, 2] * dz
            f2 = 0.5 * (dx * dx + dy * dy + dz * dz - r * r)
            # Jacobian [[Vx, Vy], [dx, dy]]
            det = Vh[:, 0] * dy - Vh[:, 1] * dx
            X = X - (dy * f1 - Vh[:, 1] * f2) / det
            Y = Y - (-dx * f1 + Vh[:, 0] * f2) / det
        return np.stack([X, Y, np.zeros_like(X)], -1).reshape(shp + (3,))

    def zero_doppler_coords(self, T, eta_guess=0.0, iters=40):
        """True zero-Doppler time and range of points T [m, 3]."""
        T = np.atleast_2d(np.asarray(T, np.float64))
        eta = np.full(len(T), float(eta_guess))
        for _ in range(iters):
            S, V = self.pos(eta), self.vel(eta)
            w = T - S
            f = (w * V).sum(1)
            # d/deta (w . V) = -|V|^2 + w . A, A the acceleration
            A = self.acc(eta)
            df = -(V * V).sum(1) + (w * A).sum(1)
            d = f / df
            eta = eta - d
            if np.abs(d).max() < 1e-13:
                break
        return eta, np.linalg.norm(T - self.pos(eta), axis=1)


class SampledTrack(Track):
    """A track given by positions ant [P, 3] at times t [P] (a collection's antenna phase centers), as a polynomial of
    degree deg in time (least squares; the residual is recorded in self.fit_residual_m). Same methods as Track."""

    def __init__(self, t, ant, deg=7):
        self.kind = 'sampled'
        self.tc, self.ts = float(np.mean(t)), float(np.ptp(t) / 2)
        x = (np.asarray(t) - self.tc) / self.ts
        self.coef = [np.polynomial.polynomial.polyfit(x, ant[:, k], deg) for k in range(3)]
        fit = self.pos(t)
        self.fit_residual_m = float(np.abs(fit - ant).max())
        self.dcoef = [np.polynomial.polynomial.polyder(c) for c in self.coef]
        self.ddcoef = [np.polynomial.polynomial.polyder(c, 2) for c in self.coef]

    def _ev(self, cs, eta, scale):
        x = (np.asarray(eta, np.float64) - self.tc) / self.ts
        return np.stack([np.polynomial.polynomial.polyval(x, c) for c in cs], -1) / scale

    def pos(self, eta):
        return self._ev(self.coef, eta, 1.0)

    def vel(self, eta):
        return self._ev(self.dcoef, eta, self.ts)

    def acc(self, eta):
        return self._ev(self.ddcoef, eta, self.ts ** 2)

    @property
    def speed(self):
        return float(np.linalg.norm(self.vel(self.tc)))


def hann(t):
    t = np.clip(np.asarray(t, np.float64), -1, 1)
    return 0.5 * (1 + np.cos(np.pi * t))


def proc_u(track, eta, T, sin_s, D):
    return (track.sin_look(eta, T) - sin_s) / (D / 2)


def fit_hyperbola(track, eta, T, sin_s, D, Vr=None):
    """Hann-weighted least-squares fit of R^2 = r^2 + Vr^2 (eta - eta0)^2 to the true range history of each point T
    [m, 3] over its processed aperture (pulse times eta). Vr free (-> Vr, eta0, r per point) or fixed.
    -> (Vr [m], eta0 [m], r [m])."""
    T = np.atleast_2d(T)
    u = proc_u(track, eta, T, sin_s, D)                       # [P, m]
    w = np.where(np.abs(u) < 1, hann(u), 0.0)
    R2 = ((T[None] - track.pos(eta)[:, None]) ** 2).sum(-1)   # [P, m]
    out = []
    for k in range(T.shape[0]):
        m = w[:, k] > 0
        e, y, ww = eta[m], R2[m, k], np.sqrt(w[m, k])
        ec = np.average(e, weights=w[m, k])
        t = e - ec
        if Vr is None:
            A = np.stack([np.ones_like(t), t, t * t], 1)
            c = np.linalg.lstsq(A * ww[:, None], (y - y.mean()) * ww, rcond=None)[0]
            a, b, cc = c[0] + y.mean(), c[1], c[2]
            v2 = cc
        else:
            v2 = Vr[k] ** 2 if np.ndim(Vr) else Vr ** 2
            A = np.stack([np.ones_like(t), t], 1)
            yy = y - v2 * t * t
            c = np.linalg.lstsq(A * ww[:, None], (yy - yy.mean()) * ww, rcond=None)[0]
            a, b = c[0] + yy.mean(), c[1]
        t0 = -b / (2 * v2)
        out.append((np.sqrt(v2), ec + t0, np.sqrt(a - v2 * t0 * t0)))
    return tuple(np.array(v) for v in zip(*out))


# ------------------------------------------------------------------ simulation

def taylor(K, nbar=4, sll=35.0):
    from scipy.signal.windows import taylor as tw
    return tw(K, nbar=nbar, sll=sll, norm=False)


def simulate_fx(track, eta, ref, fmin, df, K, pos, amp, La_phys, sin_s, fc_lam, wr=True, nthreads=16, block=64):
    """FX phase history [P, K] complex64 of scatterers pos [N, 3] with amplitudes amp [N] (see module docstring):
    the sinc^2 pattern of La_phys over its main lobe (|u| <= 1, u = La_phys (sin(theta) - sin_s) / lambda)."""
    import finufft
    from concurrent.futures import ThreadPoolExecutor
    P = len(eta)
    pos = np.asarray(pos, np.float64)
    amp = np.asarray(amp, np.complex128)
    fref = fmin + (K // 2) * df
    lam = fc_lam
    S_all, V_all = track.pos(eta), track.vel(eta)
    Vh_all = V_all / np.linalg.norm(V_all, axis=1, keepdims=True)
    out = np.empty((P, K), np.complex64)
    wk = taylor(K) if wr else np.ones(K)
    eps = max(1e-12, K * np.finfo(np.float64).eps)

    def run(p0):
        p1 = min(P, p0 + block)
        for p in range(p0, p1):
            w = pos - S_all[p]
            R = np.sqrt(np.einsum('nk,nk->n', w, w))
            u = La_phys * ((w @ Vh_all[p]) / R - sin_s) / lam
            on = np.abs(u) <= 1.0
            if not on.any():
                out[p] = 0
                continue
            dr = R[on] - ref[p]
            c = amp[on] * np.sinc(u[on]) ** 2 * np.exp(-1j * (4 * np.pi * fref / C) * dr)
            x = (4 * np.pi * df / C) * dr
            out[p] = (finufft.nufft1d1(x, c, K, eps=eps, isign=-1, nthreads=1) * wk).astype(np.complex64)
    with ThreadPoolExecutor(nthreads) as ex:
        list(ex.map(run, range(0, P, block)))
    return out


def fx_to_echoes(S, fmin, df, ref, N, t0, block=1024, crop=None):
    """Exact conversion of the FX phase history (per-pulse reference ranges ref [P]) to range-compressed echoes on
    one fast-time grid tau_m = t0 + m / fs, fs = N df, carrier fc = fmin + (K // 2) df removed, in the conventions of
    fastsar.stripmap (a scatterer at range R gives kernel(tau - 2R/c) exp(-j 4 pi fc R / c)). The record is periodic
    with period 1/df: ranges must lie within [c t0 / 2, c t0 / 2 + c / (2 df)). -> [P, N] complex64."""
    P, K = S.shape
    kc = K // 2
    k = np.arange(K)
    f = fmin + k * df
    idx = (k - kc) % N
    m0, m1 = (0, N) if crop is None else crop          # keep fast-time samples m0 .. m1 - 1 (t0 + m0 / fs on)
    out = np.empty((P, m1 - m0), np.complex64)
    for p0 in range(0, P, block):
        sl = slice(p0, min(P, p0 + block))
        ph = (-4 * np.pi / C) * f[None, :] * ref[sl, None] + 2 * np.pi * (k - kc)[None, :] * df * t0
        A = np.zeros((sl.stop - sl.start, N), np.complex128)
        A[:, idx] = S[sl] * np.exp(1j * np.mod(ph, 2 * np.pi))
        out[sl] = (np.fft.ifft(A, axis=1)[:, m0:m1] * (N / K)).astype(np.complex64)
    return out


def strip_params(fc, fs, prf, v, r_ref, La, squint, na, nr, t0, eta0):
    import fastsar.stripmap as sm
    return sm.StripParams(fc=fc, B=fs * 0.8, Tp=1e-12, fs=fs, prf=prf, v=v, r0=r_ref, La=La, squint=squint, na=na,
                          nr=nr, t0=t0, eta0=eta0)


# ------------------------------------------------------------------ scoring

def lsgain(x, ref):
    x = np.asarray(x, np.complex128).ravel(); ref = np.asarray(ref, np.complex128).ravel()
    return complex(np.vdot(x, ref) / np.vdot(x, x).real)


def err_db(x, ref, g=None):
    x = np.asarray(x, np.complex128); ref = np.asarray(ref, np.complex128)
    g = lsgain(x, ref) if g is None else g
    return float(10 * np.log10(np.sum(np.abs(g * x - ref) ** 2) / np.sum(np.abs(ref) ** 2)))


def thresholds(x, ref):
    """The paper's statistics on one region, after the region's complex least-squares gain: 99th percentile of
    |phase error| over the brightest 1% of reference pixels (degrees) and of |amplitude ratio| (dB) over the
    brighter half."""
    x = np.asarray(x, np.complex128).ravel(); ref = np.asarray(ref, np.complex128).ravel()
    y = lsgain(x, ref) * x
    a = np.abs(ref)
    m1 = a >= np.percentile(a, 99)
    ph = np.degrees(np.abs(np.angle(y[m1] * np.conj(ref[m1]))))
    mh = a >= np.median(a)
    am = np.abs(20 * np.log10(np.abs(y[mh]) / a[mh]))
    return dict(phase_p99_deg=float(np.percentile(ph, 99)), amp_p99_db=float(np.percentile(am, 99)),
                grade=1 if (np.percentile(ph, 99) <= 2.3 and np.percentile(am, 99) <= 0.1) else (2 if np.percentile(ph, 99) <= 2.3 else 3))
