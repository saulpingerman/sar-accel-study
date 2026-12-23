"""Scores of a full Panama image against the float64 reference (bp_numba_fp64.npy), as the paper computes them:
  err_db       Eq. 2 over the whole image, 10 log10(sum |g x - ref|^2 / sum |ref|^2), g the complex least-squares gain
               (metrics.lsgain) of the image itself, or for a 16-bit image the gain of the float32-class image of the
               same processor and plan (g_fam), as metrics.py's family gain
  err_fit_db   the same with the image's own gain; max_diff_db the largest pixel difference over the brightest pixel
  amp_db       |20 log10(|g x| / |ref|)| over the brighter half of the pixels (|ref|^2 >= its median): p50, p99, p99.9,
               max (metrics.py); p99 is the amplitude statistic of the grades (threshold 0.1 dB)
  phase_bright_half_deg  |phase of g x conj(ref)| over the same pixels (metrics.py's phase_deg)
  regions      Eq. 2 on the three scored 512 x 512 regions, each with its own complex gain, and pooled with the
               regions' reference energies as weights (oss/region_errors.py)
  bright       oss/bright_scatterer_errors.py on the four regions (locks, port, ships, corner): per region its own
               complex gain, the brightest 1% of reference pixels of each region, pooled; phase_p99_deg is the phase
               statistic of the grades (threshold 2.3 degrees)
  grade        1: phase_p99_deg < 2.3 and amp p99 <= 0.1 dB; 2: phase only; 3: neither (paper/build.py)
"""
import numpy as np

REGIONS = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650), corner=(11400, 8000))   # oss/v041_crops.py
SCORED = ('locks', 'port', 'ships')
N = 512
CH = 512
GRADE_PHASE_DEG, GRADE_AMP_DB = 2.3, 0.1


def grade(amp99, ph99):
    if ph99 is None or ph99 >= GRADE_PHASE_DEG:
        return 3
    return 1 if amp99 <= GRADE_AMP_DB else 2


class Reference:
    def __init__(self, path):
        self.ref = np.load(path)                                   # complex128 [nx, ny]
        assert self.ref.dtype == np.complex128
        nx = self.ref.shape[0]
        pw = np.empty(self.ref.shape, np.float64)
        for i in range(0, nx, CH):
            pw[i:i + CH] = np.abs(self.ref[i:i + CH]) ** 2
        self.e_ref = float(pw.sum())
        self.peak2 = float(pw.max())
        self.bright = pw >= np.median(pw)                          # metrics.py: the brighter half
        self.nbright = int(self.bright.sum())
        self.refamp = np.sqrt(pw[self.bright])                     # |ref| there, in C order
        del pw
        self.E = {n: float(np.sum(np.abs(self.ref[i:i + N, j:j + N]) ** 2)) for n, (i, j) in REGIONS.items() if n in SCORED}
        self.crops = {n: self.ref[i:i + N, j:j + N].astype(np.complex64) for n, (i, j) in REGIONS.items()}

    def gain(self, t):
        a, b = 0j, 0.0
        for i in range(0, t.shape[0], CH):
            x = np.asarray(t[i:i + CH]).astype(np.complex128)
            a += np.vdot(x, self.ref[i:i + CH])
            b += float(np.vdot(x, x).real)
        return complex(a / b)

    def score(self, t, g_fam=None):
        """t complex [nx, ny] (host); g_fam: the family gain (None: the image's own)."""
        assert t.shape == self.ref.shape, (t.shape, self.ref.shape)
        g_own = self.gain(t)
        g = g_own if g_fam is None else complex(g_fam)
        ed = ef = mx = 0.0
        amp = np.empty(self.nbright)
        ph = np.empty(self.nbright)
        k = 0
        finite = True
        for i in range(0, t.shape[0], CH):
            x = np.asarray(t[i:i + CH]).astype(np.complex128)
            finite &= bool(np.isfinite(x).all())
            r = self.ref[i:i + CH]
            d = np.abs(x * g - r) ** 2
            ed += float(d.sum())
            mx = max(mx, float(d.max()))
            ef += float(np.sum(np.abs(x * g_own - r) ** 2))
            m = self.bright[i:i + CH]
            tb = x[m] * g
            n = tb.size
            amp[k:k + n] = np.abs(20 * np.log10(np.maximum(np.abs(tb), 1e-300) / self.refamp[k:k + n]))
            ph[k:k + n] = np.abs(np.degrees(np.angle(tb * np.conj(r[m]))))
            k += n
        assert k == self.nbright
        out = dict(finite=finite, gain_own=[g_own.real, g_own.imag], gain_used=[g.real, g.imag],
                   err_db=10 * np.log10(ed / self.e_ref + 1e-300), err_fit_db=10 * np.log10(ef / self.e_ref + 1e-300),
                   gain_db=20 * np.log10(abs(g_own) / abs(g)), max_diff_db=10 * np.log10(mx + 1e-300) - 10 * np.log10(self.peak2))
        for key, v in (('amp_db', amp), ('phase_bright_half_deg', ph)):
            p = np.percentile(v, [50, 99, 99.9])
            out[key] = dict(p50=float(p[0]), p99=float(p[1]), p999=float(p[2]), max=float(v.max()))
        del amp, ph
        # regions: own complex gain per region (oss/region_errors.py)
        reg = {}
        for n in SCORED:
            i0, j0 = REGIONS[n]
            x = np.asarray(t[i0:i0 + N, j0:j0 + N]).astype(np.complex128).ravel()
            r = self.ref[i0:i0 + N, j0:j0 + N].ravel()
            gg = np.vdot(x, r) / np.vdot(x, x)
            reg[n] = float(10 * np.log10(np.sum(np.abs(gg * x - r) ** 2) / np.sum(np.abs(r) ** 2)))
        pooled = float(10 * np.log10(sum(10 ** (reg[n] / 10) * self.E[n] for n in SCORED) / sum(self.E.values())))
        out['regions'] = dict(errors_db=reg, pooled_db=pooled, worst_db=max(reg.values()))
        # bright scatterers (oss/bright_scatterer_errors.py), on complex64 crops as that script reads them
        crops = {n: np.asarray(t[i:i + N, j:j + N]).astype(np.complex64) for n, (i, j) in REGIONS.items()}
        out['bright'] = bright_stats(self.crops, crops)
        out['grade'] = grade(out['amp_db']['p99'], out['bright']['phase_p99_deg'])
        return out, crops


def bright_stats(refc, crops):
    ph, am = [], []
    for r in REGIONS:
        ref, x = refc[r].astype(np.complex128), crops[r].astype(np.complex128)
        g = np.vdot(x, ref) / np.vdot(x, x)
        y = g * x
        a = np.abs(ref)
        m = a >= np.percentile(a, 99)
        ph.append(np.degrees(np.abs(np.angle(y[m] * np.conj(ref[m])))))
        am.append(np.abs(20 * np.log10(np.abs(y[m]) / a[m])))
    ph, am = np.concatenate(ph), np.concatenate(am)
    thr = np.percentile(np.concatenate([np.abs(v).ravel() for v in refc.values()]), 99)
    pp = []
    for r in REGIONS:
        ref, x = refc[r].astype(np.complex128), crops[r].astype(np.complex128)
        g = np.vdot(x, ref) / np.vdot(x, x)
        m = np.abs(ref) >= thr
        pp.append(np.degrees(np.abs(np.angle((g * x)[m] * np.conj(ref[m])))))
    pp = np.concatenate(pp)
    return dict(phase_p99_deg=float(np.percentile(ph, 99)), phase_max_deg=float(ph.max()), amp_p99_db=float(np.percentile(am, 99)),
                amp_max_db=float(am.max()), pooled_top1pct_phase_p99_deg=float(np.percentile(pp, 99)), n=int(ph.size))
