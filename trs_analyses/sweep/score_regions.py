"""Region errors of the sweep's images against FastSAR's exact backprojection of the regions (exact_regions.py; the
paper's region reference for images the 64-times computation did not score), from the crops sweep_local.py kept:
Eq. 2 on each of the three scored regions with its own complex gain, pooled with the regions' energies of
results/fastsar/truth64/score_truth64.json as cloud/r041/truth_proxy_v041.py pools them. Also the 16-times
reference's own crops against the exact regions (the floor of region errors measured against the 16-times
reference), and a check: the release CPU image (bit for bit 0.4.1's) scored here against
results/release_0_4_1/fastsar/truth_proxy_v041.json.

    python3 score_regions.py <exact_regions.npz> <crops dir> <bp_numba_fp64.npy> <release cpu image .npy> <this repository> <out.json>
"""
import glob
import json
import os
import sys
import time

import numpy as np

exactp, cropd, refp, cpup, root, outp = sys.argv[1:7]
REGIONS = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650), corner=(11400, 8000))
SCORED = ('locks', 'port', 'ships')
N = 512
ex = np.load(exactp)
E = json.load(open(f'{root}/results/fastsar/truth64/score_truth64.json'))['_energy']


def err(a, r):
    a, r = a.astype(np.complex128).ravel(), r.astype(np.complex128).ravel()
    g = np.vdot(a, r) / np.vdot(a, a)
    return float(10 * np.log10(np.sum(np.abs(g * a - r) ** 2) / np.sum(np.abs(r) ** 2)))


def scores(crops):
    v = {r: err(np.asarray(crops[r]), ex[r]) for r in REGIONS}
    pooled = float(10 * np.log10(sum(10 ** (v[r] / 10) * E[r] for r in SCORED) / sum(E[r] for r in SCORED)))
    return dict(errors_db=v, pooled_db=pooled, worst_db=max(v[r] for r in SCORED))


out = dict(method='Eq. 2 per region (own complex gain) against ExactFormer cubic 8x of the region (exact_regions.py); pooled over '
                  'locks, port and ships with the energies of score_truth64.json; corner reported, not pooled',
           date=time.strftime('%Y-%m-%d'), fastsar_version=str(ex['fastsar_version']), settings={})
ref = np.load(refp, mmap_mode='r')
out['reference_16x_vs_exact'] = scores({r: np.asarray(ref[i:i + N, j:j + N]) for r, (i, j) in REGIONS.items()})
cpu = np.load(cpup, mmap_mode='r')
got = scores({r: np.asarray(cpu[i:i + N, j:j + N]) for r, (i, j) in REGIONS.items()})
rec = json.load(open(f'{root}/results/release_0_4_1/fastsar/truth_proxy_v041.json'))['cpu-c4d16_ffbp_fp32_cpp']
out['check_release_cpu_image'] = {r: [got['errors_db'][r], rec[r]] for r in SCORED}
print('check (here, release record):', {r: [round(a, 4), round(b, 4)] for r, (a, b) in out['check_release_cpu_image'].items()})
print('16x reference vs exact regions:', {k: round(v, 2) for k, v in out['reference_16x_vs_exact']['errors_db'].items()},
      round(out['reference_16x_vs_exact']['pooled_db'], 2))
for p in sorted(glob.glob(f'{cropd}/*.npz')):
    name = os.path.basename(p)[:-4]
    c = np.load(p)
    out['settings'][name] = scores({r: c[r] for r in REGIONS})
    s = out['settings'][name]
    print(f"{name:14s} " + ' '.join(f"{r} {s['errors_db'][r]:.2f}" for r in REGIONS) + f" pooled {s['pooled_db']:.2f}", flush=True)
json.dump(out, open(outp, 'w'), indent=1)
