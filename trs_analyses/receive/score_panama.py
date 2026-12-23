"""Score the midpoint reference against the other receive models on the Panama patches (Eq. 2, one complex gain per
patch): raw; after a fitted linear phase ramp; after a fitted sub-pixel shift (the midpoint image evaluated at x + s
by backprojection in pass 2, with a final first-order correction from its derivative images); after both.
    python -I score_panama.py shifts <pass1.npz> <shifts.json>            (pass-1 shift estimates for pass 2)
    python -I score_panama.py score <pass1.npz> <pass2.npz> <out.json>"""
import os, sys, json, datetime
import numpy as np
from scipy.optimize import minimize

SPX, SPY = 0.4129195749749643, 0.3556292484019653


def err_db(test, ref):
    a, b = test.ravel(), ref.ravel()
    g = np.vdot(a, b) / np.vdot(a, a)
    return float(10 * np.log10(np.sum(np.abs(g * a - b) ** 2) / np.sum(np.abs(b) ** 2)))


def lin_fit(T, basis):
    """Least squares T ~ sum c_k basis_k -> (coefficients, error dB)."""
    A = np.stack([b.ravel() for b in basis], 1)
    c, *_ = np.linalg.lstsq(A, T.ravel(), rcond=None)
    r = T.ravel() - A @ c
    return c, float(10 * np.log10(np.sum(np.abs(r) ** 2) / np.sum(np.abs(T) ** 2)))


def with_ramp(T, basis, n):
    """Best linear phase ramp q (rad/px along axes 0, 1) with the linear fit of basis -> (q, coefficients, error)."""
    I, J = np.meshgrid(np.arange(n) - n / 2, np.arange(n) - n / 2, indexing='ij')
    xc = T * np.conj(basis[0])
    # start at the peak of the zero-padded spectrum of T conj(basis_0) (a ramp is a peak away from zero frequency)
    pad = 8 * n
    F = np.abs(np.fft.fft2(xc, (pad, pad)))
    k0, k1 = np.unravel_index(np.argmax(F), F.shape)
    q0 = [2 * np.pi * (((k0 + pad // 2) % pad) - pad // 2) / pad, 2 * np.pi * (((k1 + pad // 2) % pad) - pad // 2) / pad]

    def f(q):
        return lin_fit(T * np.exp(-1j * (q[0] * I + q[1] * J)), basis)[1]
    r = minimize(f, q0, method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-4, maxiter=400,
                 initial_simplex=np.array([q0, [q0[0] + 2e-4, q0[1]], [q0[0], q0[1] + 2e-4]])))
    c, e = lin_fit(T * np.exp(-1j * (r.x[0] * I + r.x[1] * J)), basis)
    return r.x, c, e


def main():
    mode = sys.argv[1]
    p1 = np.load(sys.argv[2])
    meta = json.loads(str(p1['meta']))
    n = meta['n']
    names = sorted({k.split('/')[0] for k in p1.files if '/' in k})
    targets = lambda name: [t for t in ('rxtime', 'cphd', 'isce') if f'{name}/{t}' in p1.files]
    if mode == 'shifts':
        sh = {}
        for name in names:
            M0, D1, D2 = (p1[f'{name}/mid{s}'] for s in ('', '/d1', '/d2'))
            sh[name] = {}
            I, J = np.meshgrid((np.arange(n) - (n - 1) / 2) * SPX, (np.arange(n) - (n - 1) / 2) * SPY, indexing='ij')
            for t in targets(name):
                if t == 'isce':
                    continue
                q, c, e = with_ramp(p1[f'{name}/{t}'], [M0, D1, D2], n)
                sh[name][t] = [float((c[1] / c[0]).real), float((c[2] / c[0]).real)]
                print(name, t, 'linearized shift (m)', np.round(sh[name][t], 5), 'err', round(e, 2), flush=True)
                if t == 'cphd':
                    # shift varying linearly over the patch: T ~ g M0 + sum_c (h_c + H_c1 xi1 + H_c2 xi2) D_c
                    qa, ca, ea = with_ramp(p1[f'{name}/{t}'], [M0, D1, D2, I * D1, J * D1, I * D2, J * D2], n)
                    r = (ca / ca[0]).real
                    sh[name][t + '_affine'] = dict(s=[float(r[1]), float(r[2])], A=[[float(r[3]), float(r[4])], [float(r[5]), float(r[6])]])
                    print(name, t, 'affine', sh[name][t + '_affine'], 'err', round(ea, 2), flush=True)
        json.dump(sh, open(sys.argv[3], 'w'), indent=1)
        return
    p2 = np.load(sys.argv[3])
    out = dict(collection='Umbra Panama', fastsar='0.4.1 (reader only); images by trs_analyses/receive/kernel.py',
               device='CPU, Numba float64, 16 threads', date=datetime.date.today().isoformat(),
               former='form.py ref: Taylor (nbar 4, 35 dB) windows, 16x oversampled profiles, linear interpolation',
               mid_vs_paper_reference_db=None, patches={})
    ref = np.load(os.path.expandvars('$DATA/bp_numba_fp64.npy'), mmap_mode='r')
    chk = {}
    for name in names:
        i0, j0 = meta['patches'][name]
        r = np.array(ref[i0:i0 + n, j0:j0 + n])
        chk[name] = float(10 * np.log10(np.sum(np.abs(p1[f'{name}/mid'] - r) ** 2) / np.sum(np.abs(r) ** 2)))
    out['mid_vs_paper_reference_db'] = chk
    for name in names:
        M0, D1, D2 = (p1[f'{name}/mid{s}'] for s in ('', '/d1', '/d2'))
        pr = dict(pixel=meta['patches'][name])
        for t in targets(name):
            T = p1[f'{name}/{t}']
            rec = dict(raw_db=err_db(M0, T))
            q, _, e = with_ramp(T, [M0], n)
            rec['ramp_removed_db'] = e; rec['ramp_alone_rad_per_px'] = q.tolist()
            key = f'{name}/mid@{t}'
            if key in p2.files:
                s = dict((j[0], j[3]) for j in json.loads(str(p2['meta']))['jobs'] if j[1] == f'mid@{t}' and j[0] == name)[name]
                M0s, D1s, D2s = p2[key], p2[key + '/d1'], p2[key + '/d2']
                rec['shift_m'] = s; rec['shift_px'] = [s[0] / SPX, s[1] / SPY]
                rec['shift_removed_db'] = err_db(M0s, T)
                c, e = lin_fit(T, [M0s, D1s, D2s])
                rec['shift_removed_refined_db'] = e
                rec['residual_shift_m'] = [float((c[1] / c[0]).real), float((c[2] / c[0]).real)]
                q2, c2, e2 = with_ramp(T, [M0s], n)
                rec['shift_and_ramp_removed_db'] = e2
                q3, c3, e3 = with_ramp(T, [M0s, D1s, D2s], n)
                rec['shift_and_ramp_removed_refined_db'] = e3; rec['ramp_rad_per_px'] = q3.tolist()
                rec['residual_shift_with_ramp_m'] = [float((c3[1] / c3[0]).real), float((c3[2] / c3[0]).real)]
            key = f'{name}/mid@{t}_affine'
            if key in p2.files:
                M0a, D1a, D2a = p2[key], p2[key + '/d1'], p2[key + '/d2']
                rec['affine'] = dict((j[0], j[3]) for j in json.loads(str(p2['meta']))['jobs'] if j[1] == f'mid@{t}_affine' and j[0] == name)[name]
                rec['affine_removed_db'] = err_db(M0a, T)
                qa, ca, ea = with_ramp(T, [M0a], n)
                rec['affine_and_ramp_removed_db'] = ea
                qa, ca, ea = with_ramp(T, [M0a, D1a, D2a], n)
                rec['affine_and_ramp_removed_refined_db'] = ea
            pr[t] = rec
            print(name, t, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
        if 'rxtime' in targets(name) and 'cphd' in targets(name):
            pr['rxtime_vs_cphd_raw_db'] = err_db(p1[f'{name}/rxtime'], p1[f'{name}/cphd'])
        if 'isce' in targets(name):
            pr['isce_vs_rxtime_raw_db'] = err_db(p1[f'{name}/isce'], p1[f'{name}/rxtime'])
        out['patches'][name] = pr
    json.dump(out, open(sys.argv[4], 'w'), indent=1)
    print('saved', sys.argv[4])


if __name__ == '__main__':
    main()
