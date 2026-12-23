"""Closed-form prediction of the image error between the midpoint receive model and another model, per region.

For a pixel x and a spectral sample (pulse p, frequency f) of the backprojection, the two models differ by the
phase Phi(x; p, f) = 2 pi (phi_T - phi_mid), phi in cycles, each model written as the reference former applies it:
phi = 2 fref dR_car / c + 2 (f - fref) dR_env / c. For a scene of uncorrelated scatterers of equal mean power, the
error measure of the paper (Eq. 2, one complex gain per region) is, by Parseval, 1 - |<exp(-j Phi)>|^2 with the mean
over the region's pixels and the energy weights W(p, f) = (window_p window_f)^2 of the spectrum. A linear phase ramp
q . x across the region, and a shift s of the midpoint image (the midpoint model evaluated at x + s, whose phase
changes by 2 f / c u_p . s, u_p the unit vector from the phase center to x), are fitted by maximizing the same
coherence; what neither removes is defocus (and the variation of the shift across the region).

The parts of the model difference at the region center are also given as a polynomial in normalized slow time
(constant, linear, quadratic) of the carrier and envelope differential ranges."""
import numpy as np
from scipy.optimize import minimize

C = 299792458.0


def coherence_terms(dcar, denv, u, wts, fk, wk2, fref):
    """dcar, denv [K, P]: model minus midpoint carrier and envelope one-way ranges (m) at K points; u [K, P, 2]
    projections of the midpoint unit vector on the region axes; wts [K, P] pulse energy weights (normalized per
    point); fk [F] frequencies, wk2 [F] energy weights (normalized). Returns coh(s, q, xi) (the mean coherence after
    a shift s (m) of the midpoint image and a ramp q (rad/m) over the point offsets xi [K, 2]) and lsq(use_s,
    use_q), the weighted least-squares fit of the unwrapped phase difference (small-error optimum)."""
    A = 2.0 * fref * dcar / C                      # cycles at fref
    B = 2.0 * denv / C                             # s (group delay)
    df = fk - fref

    def coh(s=(0.0, 0.0), q=(0.0, 0.0), xi=None, Aff=None):
        s = np.asarray(s, float)
        sk = np.broadcast_to(s, (u.shape[0], 2)) if Aff is None else s[None] + xi @ np.asarray(Aff).reshape(2, 2).T
        us = u[..., 0] * sk[:, :1] + u[..., 1] * sk[:, 1:]       # [K, P] m
        a = A - 2.0 * fref * us / C
        b = B - 2.0 * us / C
        Fb = np.exp(-2j * np.pi * b[..., None] * df[None, None, :]) @ wk2         # [K, P]
        per = (wts * np.exp(-2j * np.pi * a) * Fb).sum(1)                          # [K]
        if xi is not None:
            per = per * np.exp(1j * (xi @ np.asarray(q)))
        return per.mean()

    def lsq(xi, use_s, use_q, use_a=False):
        # phase (rad) at (k, p, f): 2 pi (A + df B); model: c0 + 2 pi (2 / c)(fref + df) u.s + q.xi_k
        Kp, Pp = A.shape
        Fn = len(df)
        W = (wts[..., None] * wk2[None, None, :]).ravel() / Kp
        y = (2 * np.pi * (A[..., None] + df[None, None, :] * B[..., None])).ravel()
        cols = [np.ones_like(y)]
        if use_s:
            for c in range(2):
                cols.append((2 * np.pi * 2.0 / C * (fref + df)[None, None, :] * u[..., c][..., None]).ravel())
        if use_q:
            for c in range(2):
                cols.append(np.broadcast_to(xi[:, c][:, None, None], (Kp, Pp, Fn)).ravel().astype(float))
        if use_a:
            for c in range(2):
                for d in range(2):
                    cols.append((2 * np.pi * 2.0 / C * (fref + df)[None, None, :] * (u[..., c] * xi[:, d][:, None])[..., None]).ravel())
        M = np.stack(cols, 1)
        sw = np.sqrt(W)
        sol = np.linalg.lstsq(M * sw[:, None], y * sw, rcond=None)[0]
        k = 1
        s = sol[k:k + 2] if use_s else np.zeros(2); k += 2 * use_s
        q = sol[k:k + 2] if use_q else np.zeros(2); k += 2 * use_q
        if use_a:
            return s, q, sol[k:k + 4]
        return s, q
    coh.lsq = lsq
    return coh


def fit(coh, xi, scale_s, scale_q, use_s, use_q, s0=None, q0=None):
    """Maximize |coh| over the shift s (m) and/or ramp q (rad/m), starting from the least-squares phase fit and
    polishing with Nelder-Mead -> (error, s, q)."""
    if not (use_s or use_q):
        return float(1 - abs(coh(xi=xi)) ** 2), np.zeros(2), np.zeros(2)
    sl, ql = coh.lsq(xi, use_s, use_q)
    s0 = sl if s0 is None else np.asarray(s0, float)
    q0 = ql if q0 is None else np.asarray(q0, float)

    def unpack(v):
        k = 0
        s, q = s0.copy(), q0.copy()
        if use_s:
            s = s + v[k:k + 2] * scale_s; k += 2
        if use_q:
            q = q + v[k:k + 2] * scale_q
        return s, q
    nv = 2 * (use_s + use_q)
    e_start = 1 - abs(coh(s0, q0, xi=xi)) ** 2
    f = lambda v: (1 - abs(coh(*unpack(v), xi=xi)) ** 2) / max(e_start, 1e-30)
    r = minimize(f, np.zeros(nv), method='Nelder-Mead',
                 options=dict(xatol=1e-4, fatol=1e-4, maxiter=600, initial_simplex=np.vstack([np.zeros(nv), 0.05 * np.eye(nv)])))
    s, q = unpack(r.x)
    e = 1 - abs(coh(s, q, xi=xi)) ** 2
    if e > e_start:
        s, q, e = s0, q0, e_start
    return float(e), s, q


def fit_affine(coh, xi):
    """Shift varying linearly over the region (s + A xi) and a ramp: least squares on the phase, then a short
    Nelder-Mead polish -> (error, s, q, A)."""
    s0, q0, A0 = coh.lsq(xi, True, True, True)
    e0 = 1 - abs(coh(s0, q0, xi=xi, Aff=A0)) ** 2
    sc = np.r_[1e-3, 1e-3, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6, 1e-6]
    f = lambda v: (1 - abs(coh(s0 + v[:2] * sc[:2], q0 + v[2:4] * sc[2:4], xi=xi, Aff=A0 + v[4:] * sc[4:])) ** 2) / max(e0, 1e-30)
    r = minimize(f, np.zeros(8), method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-3, maxiter=300))
    v = r.x if r.fun < 1 else np.zeros(8)
    s, q, A = s0 + v[:2] * sc[:2], q0 + v[2:4] * sc[2:4], A0 + v[4:] * sc[4:]
    return float(1 - abs(coh(s, q, xi=xi, Aff=A)) ** 2), s, q, A


def db(e):
    return float(10 * np.log10(max(e, 1e-30)))


def predict(dcar, denv, u, wts, fk, wk2, fref, xi, spacing, affine=True):
    """Errors (dB) with the gain alone, gain and ramp, gain and shift, gain, shift and ramp; fitted s (m, px) and q
    (rad/px). spacing = (along e1, along e2) pixel spacings (m)."""
    coh = coherence_terms(dcar, denv, u, wts, fk, wk2, fref)
    sp = np.asarray(spacing, float)
    out = {}
    e0, _, _ = fit(coh, xi, 1e-3, 1e-4, False, False)
    out['gain_only_db'] = db(e0)
    er, _, qr = fit(coh, xi, 1e-3, 1e-4, False, True)
    out['ramp_removed_db'] = db(er); out['ramp_alone_rad_per_px'] = (qr * sp).tolist()
    es, ss, _ = fit(coh, xi, 1e-3, 1e-4, True, False)
    out['shift_removed_db'] = db(es); out['shift_alone_m'] = ss.tolist(); out['shift_alone_px'] = (ss / sp).tolist()
    eb, sb, qb = fit(coh, xi, 1e-3, 1e-4, True, True)
    out['shift_and_ramp_removed_db'] = db(eb); out['shift_m'] = sb.tolist(); out['shift_px'] = (sb / sp).tolist()
    out['ramp_rad_per_px'] = (qb * sp).tolist()
    if affine:
        ea, sa, qa, A = fit_affine(coh, xi)
        out['affine_shift_and_ramp_removed_db'] = db(ea); out['affine_A'] = np.asarray(A).tolist()
    return out


def poly_parts(d, w):
    """Weighted fit of d [P] over normalized slow time u in [-1, 1]: constant, linear and quadratic coefficients (m)
    and the peak of the remainder (m), and the rms of the part above linear (m)."""
    P = len(d)
    u = np.linspace(-1, 1, P)
    V = np.stack([np.ones(P), u, u ** 2 - 1 / 3], 1)
    sw = np.sqrt(w)
    c = np.linalg.lstsq(V * sw[:, None], d * sw, rcond=None)[0]
    rest = d - V @ c
    return dict(const_m=float(c[0]), linear_peak_m=float(c[1]), quad_peak_m=float(c[2] * 2 / 3),
                remainder_peak_m=float(np.abs(rest[w > 1e-6 * w.max()]).max()))
