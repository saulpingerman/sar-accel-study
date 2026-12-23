#!/usr/bin/env python3
"""The Panama images FastSAR 0.4.0 changed, as the 0.4.1 release records hold them (bit for bit 0.4.0's), on the
paper's four regions: crops with their 5 by 5 coherence maps (as metrics.py writes them into figs/panama_crops.npz)
and the bright-scatterer statistics of oss/bright_scatterer_errors.py. oss/pfa031_crops.py for the factorized images
that 0.4.0 changed: the TPUs' three-pass and single-pass bfloat16 images (the third level's phases) and the CPU's
JAX program and C++ kernels (the same phases in the JAX program; the C++ pulse filter, -119 dB). The polar-format and
every other image of 0.4.1 is 0.3.1's, bit for bit.

The images come from the release bucket's 0.4.1 prefix (v16/out/panama/<device>/<image>.npy), pulled to
data_local/v041_records/<device>/. Each image gets the gain metrics.py gives it, the least-squares gain of its
device's float32-class image (metrics.py's family gain: the three-pass image on a TPU, the JAX program's image
ffbp_fp32.npy on the CPU), and its whole-image error, its error with its own gain, that gain and its largest pixel
difference are checked against results/release_0_4_1/fastsar/panama_metrics.json (to 0.001 dB) as proof that the
local file is the release image. Given the crops file of the release's own metrics run (the post run's
figs/panama_crops.npz, optional), the crops and coherence maps written here are compared with its.

    NUMPY_MADVISE_HUGEPAGE=0 python3 oss/v041_crops.py data_local/bp_numba_fp64.npy data_local/v041_records \
        results/release_0_4_1/fastsar/figs/panama_crops_v041.npz results/release_0_4_1/quality/bright_scatterers_v041.json \
        [data_local/v041_records/post_figs/panama_crops.npz]
"""
import hashlib
import json
import os
import sys

import numpy as np
from scipy.ndimage import uniform_filter

refp, imgdir, outnpz, outjson = sys.argv[1:5]
postnpz = sys.argv[5] if len(sys.argv) > 5 else None
REGIONS = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650), corner=(11400, 8000))   # post_v041.sh
N, M, WIN = 512, 8, 5
IMAGES = {'tpu-v6e': ('ffbp_fp32_high_pallas2_direct', 'ffbp_fp32_fast_pallas2_direct'),
          'tpu-v5e': ('ffbp_fp32_high_pallas2_direct', 'ffbp_fp32_fast_pallas2_direct'),
          'cpu-c4d16': ('ffbp_fp32', 'ffbp_fp32_cpp')}
FAMILY = {'tpu-v6e': 'ffbp_fp32_high_pallas2_direct', 'tpu-v5e': 'ffbp_fp32_high_pallas2_direct', 'cpu-c4d16': 'ffbp_fp32'}
ref = np.load(refp, mmap_mode='r')
nx = ref.shape[0]
CH = 512


def sums(t, g=None):
    """vdot(t, ref) and vdot(t, t) over the whole image; with a gain g, the energy of g t - ref and its largest
    pixel."""
    a = b = 0.0
    ed, mx = 0.0, 0.0
    for i in range(0, nx, CH):
        r = np.asarray(ref[i:i + CH]); x = np.asarray(t[i:i + CH]).astype(np.complex128)
        if g is None:
            a += np.vdot(x, r); b += float(np.vdot(x, x).real)
        else:
            d = np.abs(x * g - r) ** 2
            ed += float(d.sum()); mx = max(mx, float(d.max()))
    return (complex(a), b) if g is None else (ed, mx)


e_ref, peak2 = 0.0, 0.0
for i in range(0, nx, CH):
    r = np.abs(np.asarray(ref[i:i + CH])) ** 2
    e_ref += float(r.sum()); peak2 = max(peak2, float(r.max()))
rec = {(r['label'], r['tag']): r for r in json.load(open('results/release_0_4_1/fastsar/panama_metrics.json'))['rows']}
saved, stats, checks = {}, {}, {}
for name, (i0, j0) in REGIONS.items():
    saved[f'{name}/ref'] = np.asarray(ref[i0:i0 + N, j0:j0 + N]).astype(np.complex64)
for dev, names in IMAGES.items():
    a, b = sums(np.load(f'{imgdir}/{dev}/{FAMILY[dev]}.npy', mmap_mode='r'))
    g_fam = a / b                                                    # metrics.lsgain of the device's float32-class image
    for img in names:
        t = np.load(f'{imgdir}/{dev}/{img}.npy', mmap_mode='r')
        assert t.shape == ref.shape and t.dtype == np.complex64, (dev, img, t.shape, t.dtype)
        a, b = sums(t)
        g_own = a / b
        ed, mx = sums(t, g_fam)
        ef, _ = sums(t, g_own)
        got = dict(err_db=10 * np.log10(ed / e_ref), err_fit_db=10 * np.log10(ef / e_ref), gain_db=20 * np.log10(abs(g_own) / abs(g_fam)),
                   max_diff_db=10 * np.log10(mx) - 10 * np.log10(peak2))
        r0 = rec[(dev, img.replace('_', '/', 1))]
        checks[f'{dev}/{img}'] = {k: [round(float(v), 4), round(float(r0[k]), 4)] for k, v in got.items()}
        print(f'{dev} {img}: ' + ', '.join(f'{k} {v:.4f} (record {r0[k]:.4f})' for k, v in got.items()), flush=True)
        for k, v in got.items():
            assert abs(v - r0[k]) < 0.001, (dev, img, k, v, r0[k])
        ph, am = [], []
        for name, (i0, j0) in REGIONS.items():
            r = np.asarray(ref[i0 - M:i0 + N + M, j0 - M:j0 + N + M])
            x = np.asarray(t[i0 - M:i0 + N + M, j0 - M:j0 + N + M]).astype(np.complex128) * g_fam
            p = x * np.conj(r)
            num = uniform_filter(p.real, WIN) + 1j * uniform_filter(p.imag, WIN)
            coh = np.abs(num) / np.sqrt(np.maximum(uniform_filter(np.abs(x) ** 2, WIN) * uniform_filter(np.abs(r) ** 2, WIN), 1e-300))
            saved[f'{name}/{dev}/{img}'] = x[M:-M, M:-M].astype(np.complex64)
            saved[f'{name}/{dev}/{img}/coh'] = coh[M:-M, M:-M].astype(np.float32)
            # bright scatterers (oss/bright_scatterer_errors.py): the crops as stored, a complex gain refitted per
            # region (a factorized image), the brightest 1% of the reference pixels of each region, pooled over the regions
            rc, xc = saved[f'{name}/ref'].astype(np.complex128), saved[f'{name}/{dev}/{img}'].astype(np.complex128)
            y, am_ = (np.vdot(xc, rc) / np.vdot(xc, xc)) * xc, np.abs(rc)
            m = am_ >= np.percentile(am_, 99)
            ph.append(np.degrees(np.abs(np.angle(y[m] * np.conj(rc[m])))))
            am.append(np.abs(20 * np.log10(np.abs(y[m]) / am_[m])))
        refs = {r_: saved[f'{r_}/ref'].astype(np.complex128) for r_ in REGIONS}
        thr = np.percentile(np.concatenate([np.abs(v).ravel() for v in refs.values()]), 99)
        pp = []
        for r_ in REGIONS:
            rc, xc = refs[r_], saved[f'{r_}/{dev}/{img}'].astype(np.complex128)
            mm = np.abs(rc) >= thr
            pp.append(np.degrees(np.abs(np.angle(((np.vdot(xc, rc) / np.vdot(xc, xc)) * xc)[mm] * np.conj(rc[mm])))))
        ph, am, pp = np.concatenate(ph), np.concatenate(am), np.concatenate(pp)
        stats[f'{dev}/{img}'] = dict(pooled_top1pct_phase_p99_deg=round(float(np.percentile(pp, 99)), 2), phase_p99_deg=round(float(np.percentile(ph, 99)), 2),
                                     phase_max_deg=round(float(ph.max()), 1), amp_p99_db=round(float(np.percentile(am, 99)), 3),
                                     amp_max_db=round(float(am.max()), 2), n=int(ph.size))
        print(dev, img, stats[f'{dev}/{img}'], flush=True)
if postnpz:                     # the release's own crops of the same images (metrics.py on the post instance)
    post = np.load(postnpz)
    worst = {'image': 0.0, 'coh': 0.0}
    for k, v in saved.items():
        if k.endswith('/ref'):
            continue
        w = post[k]
        if k.endswith('/coh'):
            worst['coh'] = max(worst['coh'], float(np.abs(w - v).max()))
        else:
            worst['image'] = max(worst['image'], float(np.abs(w - v).max() / np.abs(w).max()))
    print('against the release crops: largest image difference relative to the crop peak', worst['image'], 'largest coherence difference', worst['coh'], flush=True)
    checks['_release_crops'] = worst
os.makedirs(os.path.dirname(outnpz), exist_ok=True)
np.savez_compressed(outnpz, **saved)
stats['_source'] = ('FastSAR 0.4.1 release images (tag v0.4.1, f7d7e68; bit for bit 0.4.0\'s) of the TPU v6e and v5e (three-pass and single-pass '
                    'bfloat16) and of the CPU (JAX program, C++ kernels), the images 0.4.0 changed; crops of oss/v041_crops.py, statistics of '
                    'oss/bright_scatterer_errors.py; every other entry of results/quality/bright_scatterers.json and '
                    'results/release_0_3_1/quality/bright_scatterers_pfa.json stands (their images are unchanged)')
stats['_checks'] = checks
os.makedirs(os.path.dirname(outjson), exist_ok=True)
json.dump(stats, open(outjson, 'w'), indent=1)
h = hashlib.sha256(open(outnpz, 'rb').read()).hexdigest()
side = os.path.join(os.path.dirname(outjson), os.path.basename(outnpz)[:-4] + '_sha256.json')
json.dump(dict(file=outnpz, bytes=os.path.getsize(outnpz), sha256=h, keys=sorted(saved),
               made_by='oss/v041_crops.py (git-ignored as every *.npz; regenerate from the release images)'), open(side, 'w'), indent=1)
print('wrote', outnpz, outjson, side, h)
