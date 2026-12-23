#!/usr/bin/env python3
"""The 0.3.1 polar-format release images of Panama on the paper's four regions: crops with their 5 by 5 coherence
maps (as metrics.py writes them into figs/panama_crops.npz) and the bright-scatterer statistics of
oss/bright_scatterer_errors.py, computed locally from the release images pulled for the 0.3.1 teaser
(data_local/pfa031_records: CPU, L4, v5e, v6e; the A100 and H100 images were not pulled).

Each image gets the real gain metrics.py gives a polar-format image (energies matched over the whole image), and
its whole-image error is printed against the value in results/release_0_3_1/fastsar/panama_metrics.json as a check
that the local file is the release image.

    python3 oss/pfa031_crops.py data_local/bp_numba_fp64.npy data_local/pfa031_records \
        results/release_0_3_1/fastsar/figs/panama_crops_pfa.npz results/release_0_3_1/quality/bright_scatterers_pfa.json
"""
import json
import sys

import numpy as np
from scipy.ndimage import uniform_filter

refp, imgdir, outnpz, outjson = sys.argv[1:5]
REGIONS = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650), corner=(11400, 8000))   # post_v031.sh
N, M, WIN = 512, 8, 5
DEVS = ('cpu-c4d16', 'gpu-l4', 'tpu-v5e', 'tpu-v6e')
ref = np.load(refp, mmap_mode='r')
nx = ref.shape[0]
CH = 512


def energies(t):
    """Energy of the reference, of the image, and of their difference after the real energy-matching gain."""
    er = et = 0.0
    for i in range(0, nx, CH):
        r = np.asarray(ref[i:i + CH]); x = np.asarray(t[i:i + CH]).astype(np.complex128)
        er += float(np.vdot(r, r).real); et += float(np.vdot(x, x).real)
    g = np.sqrt(er / et)
    ed = 0.0
    for i in range(0, nx, CH):
        r = np.asarray(ref[i:i + CH]); x = np.asarray(t[i:i + CH]).astype(np.complex128) * g
        ed += float(np.sum(np.abs(x - r) ** 2))
    return er, g, 10 * np.log10(ed / er)


metrics = {r['label']: r for r in json.load(open('results/release_0_3_1/fastsar/panama_metrics.json'))['rows'] if r['tag'] == 'pfa/fp32_taps_corr'}
saved, stats = {}, {}
for name, (i0, j0) in REGIONS.items():
    saved[f'{name}/ref'] = np.asarray(ref[i0:i0 + N, j0:j0 + N]).astype(np.complex64)
for dev in DEVS:
    t = np.load(f'{imgdir}/pfa_{dev}.npy', mmap_mode='r')
    er, g, err = energies(t)
    print(f'{dev}: whole-image error {err:.3f} dB, release record {metrics[dev]["err_db"]:.3f} dB', flush=True)
    assert abs(err - metrics[dev]['err_db']) < 0.005, dev
    ph, am = [], []
    for name, (i0, j0) in REGIONS.items():
        r = np.asarray(ref[i0 - M:i0 + N + M, j0 - M:j0 + N + M])
        x = np.asarray(t[i0 - M:i0 + N + M, j0 - M:j0 + N + M]).astype(np.complex128) * g
        p = x * np.conj(r)
        num = uniform_filter(p.real, WIN) + 1j * uniform_filter(p.imag, WIN)
        coh = np.abs(num) / np.sqrt(np.maximum(uniform_filter(np.abs(x) ** 2, WIN) * uniform_filter(np.abs(r) ** 2, WIN), 1e-300))
        saved[f'{name}/{dev}/pfa_fp32_taps_corr'] = x[M:-M, M:-M].astype(np.complex64)
        saved[f'{name}/{dev}/pfa_fp32_taps_corr/coh'] = coh[M:-M, M:-M].astype(np.float32)
        # bright scatterers (oss/bright_scatterer_errors.py): the crops as stored, a real gain refitted per region,
        # the brightest 1% of the reference pixels of each region, pooled over the four regions
        rc, xc = saved[f'{name}/ref'].astype(np.complex128), saved[f'{name}/{dev}/pfa_fp32_taps_corr'].astype(np.complex128)
        gg = np.real(np.vdot(xc, rc)) / np.real(np.vdot(xc, xc))
        y, a = gg * xc, np.abs(rc)
        m = a >= np.percentile(a, 99)
        ph.append(np.degrees(np.abs(np.angle(y[m] * np.conj(rc[m])))))
        am.append(np.abs(20 * np.log10(np.abs(y[m]) / a[m])))
    refs = {r_: saved[f'{r_}/ref'].astype(np.complex128) for r_ in REGIONS}
    thr = np.percentile(np.concatenate([np.abs(v).ravel() for v in refs.values()]), 99)
    pp = []
    for r_ in REGIONS:
        rc, xc = refs[r_], saved[f'{r_}/{dev}/pfa_fp32_taps_corr'].astype(np.complex128)
        gg = np.real(np.vdot(xc, rc)) / np.real(np.vdot(xc, xc))
        mm = np.abs(rc) >= thr
        pp.append(np.degrees(np.abs(np.angle((gg * xc)[mm] * np.conj(rc[mm])))))
    ph, am, pp = np.concatenate(ph), np.concatenate(am), np.concatenate(pp)
    stats[f'{dev}/pfa_fp32_taps_corr'] = dict(pooled_top1pct_phase_p99_deg=round(float(np.percentile(pp, 99)), 2), phase_p99_deg=round(float(np.percentile(ph, 99)), 2),
                                              phase_max_deg=round(float(ph.max()), 1), amp_p99_db=round(float(np.percentile(am, 99)), 3),
                                              amp_max_db=round(float(am.max()), 2), n=int(ph.size))
    print(dev, stats[f'{dev}/pfa_fp32_taps_corr'], flush=True)
np.savez_compressed(outnpz, **saved)
stats['_source'] = ('FastSAR 0.3.1 release images (tag v0.3.1, 4c22fd5) of the CPU, L4, v5e and v6e, crops of oss/pfa031_crops.py; '
                    'the A100 and H100 images were not pulled and have no entry')
json.dump(stats, open(outjson, 'w'), indent=1)
print('wrote', outnpz, outjson)
