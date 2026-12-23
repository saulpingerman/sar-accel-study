"""Phase and amplitude error at bright scatterers, the pixels persistent-scatterer interferometry relies on.

For each Panama region crop (results/fastsar/figs/panama_crops.npz) and each configuration, fit one gain to the
reference over the region (complex for the backprojections, real for polar format, as in the paper's error
measure), take the brightest 1% of reference pixels of each region, pool those pixels over the four regions, and
report the 99th percentile and maximum of |phase error| (degrees) and of |amplitude error| (dB). The pooled-1%
variant (brightest 1% over the four regions together) is reported under "pooled_top1pct" for comparison.
    python3 oss/bright_scatterer_errors.py > results/quality/bright_scatterers.json
"""
import json
import numpy as np

d = np.load('results/fastsar/figs/panama_crops.npz')
regions = ['locks', 'port', 'ships', 'corner']
cfgs = sorted({k.split('/', 1)[1] for k in d.files if not k.endswith('/coh') and not k.endswith('/ref')})
out = {}
for c in cfgs:
    ph, am = [], []
    for r in regions:
        ref, x = d[f'{r}/ref'].astype(np.complex128), d[f'{r}/{c}'].astype(np.complex128)
        g = np.vdot(x, ref) / np.vdot(x, x)          # least-squares gain, as in the paper's error measure
        if 'pfa' in c:
            g = np.real(np.vdot(x, ref)) / np.real(np.vdot(x, x))   # real gain for polar format
        y = g * x
        a = np.abs(ref)
        m = a >= np.percentile(a, 99)                # brightest 1% of the reference
        ph.append(np.degrees(np.abs(np.angle(y[m] * np.conj(ref[m])))))
        am.append(np.abs(20 * np.log10(np.abs(y[m]) / a[m])))
    ph, am = np.concatenate(ph), np.concatenate(am)
    # pooled variant: brightest 1% over the four regions together
    refs = {r: d[f'{r}/ref'].astype(np.complex128) for r in regions}
    thr = np.percentile(np.concatenate([np.abs(v).ravel() for v in refs.values()]), 99)
    pp = []
    for r in regions:
        ref, x = refs[r], d[f'{r}/{c}'].astype(np.complex128)
        g = np.vdot(x, ref) / np.vdot(x, x)
        if 'pfa' in c:
            g = np.real(np.vdot(x, ref)) / np.real(np.vdot(x, x))
        m = np.abs(ref) >= thr
        pp.append(np.degrees(np.abs(np.angle((g * x)[m] * np.conj(ref[m])))))
    pp = np.concatenate(pp)
    out[c] = dict(pooled_top1pct_phase_p99_deg=round(float(np.percentile(pp, 99)), 2),phase_p99_deg=round(float(np.percentile(ph, 99)), 2), phase_max_deg=round(float(ph.max()), 1),
                  amp_p99_db=round(float(np.percentile(am, 99)), 3), amp_max_db=round(float(am.max()), 2), n=int(ph.size))
print(json.dumps(out, indent=1))
