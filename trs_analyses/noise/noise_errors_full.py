#!/usr/bin/env python3
"""Thermal noise, part 3a: the processing error of every Panama image that is held locally at full size,
against the thermal noise N_ref of the float64 reference (noise_floor_panama.py), over the whole image and over
pixel classes defined on the reference:

  top1          the brightest 1% of the reference's pixels (whole image)
  beside_top1   pixels within 4 pixels (Chebyshev distance) of a top1 pixel, top1 pixels excluded: the weak pixels
                next to strong returns
  dark_half     the darker half of the pixels (power below the median): distributed scatterers and water
  dark_far      dark_half pixels more than 16 pixels from any top1 pixel
  all           every pixel

and over the four rings of metrics.py (largest normalised axis offset from the scene centre, 64-pixel blocks).

For each class: the mean error power over N_ref (dB), the error energy over the reference energy in the class
(error relative to the local clutter, dB), the fraction of pixels whose error power exceeds N_ref, and the 50th
and 99th percentiles of the pixel error power over N_ref (dB). The gains are metrics.py's: the least-squares
complex gain of the device's float32-class image for every factorized image (the three-pass image on a TPU, the
JAX program's float32 image on the CPU), the real energy-matching gain of the image itself for polar format. The
whole-image error of each image is checked against results/release_0_4_1/fastsar/panama_metrics.json.

Images: data_local/v041_records/<device>/ (FastSAR 0.4.1 release images of the TPUs and the CPU) and
data_local/pfa031_records/pfa_<device>.npy (polar format, 0.3.1's images, bit for bit 0.4.1's). The L4, A100 and
H100 factorized images are not held locally at full size; noise_errors_regions.py covers them on the four regions.

    FASTSAR_SRC=<clone at v0.4.1> python -I trs_analyses/noise/noise_errors_full.py
"""
import datetime
import json
import os
import sys

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np                                                       # noqa: E402
from scipy.ndimage import maximum_filter                                 # noqa: E402
import fastsar                                                           # noqa: E402

DATA = os.path.expandvars('$DATA')
REPO = os.path.expandvars('$STUDY')
OUTD = f'{REPO}/results/trs_analyses/noise'
FLOOR = json.load(open(f'{OUTD}/noise_floor_panama.json'))
N = FLOOR['noise_in_reference_units']['N_ref']
REC = {(r['label'], r['tag']): r for r in json.load(open(f'{REPO}/results/release_0_4_1/fastsar/panama_metrics.json'))['rows'] if not r.get('bad')}
V041 = f'{DATA}/v041_records'
PFA = f'{DATA}/pfa031_records'
IMAGES = [   # (name, device, metrics tag, path, gain rule, family image path)
    ('v6e single-pass bfloat16', 'tpu-v6e', 'ffbp/fp32_fast_pallas2_direct', f'{V041}/tpu-v6e/ffbp_fp32_fast_pallas2_direct.npy', 'family', f'{V041}/tpu-v6e/ffbp_fp32_high_pallas2_direct.npy'),
    ('v6e three-pass bfloat16', 'tpu-v6e', 'ffbp/fp32_high_pallas2_direct', f'{V041}/tpu-v6e/ffbp_fp32_high_pallas2_direct.npy', 'family', f'{V041}/tpu-v6e/ffbp_fp32_high_pallas2_direct.npy'),
    ('v5e single-pass bfloat16', 'tpu-v5e', 'ffbp/fp32_fast_pallas2_direct', f'{V041}/tpu-v5e/ffbp_fp32_fast_pallas2_direct.npy', 'family', f'{V041}/tpu-v5e/ffbp_fp32_high_pallas2_direct.npy'),
    ('v5e three-pass bfloat16', 'tpu-v5e', 'ffbp/fp32_high_pallas2_direct', f'{V041}/tpu-v5e/ffbp_fp32_high_pallas2_direct.npy', 'family', f'{V041}/tpu-v5e/ffbp_fp32_high_pallas2_direct.npy'),
    ('CPU float32 (C++ kernels)', 'cpu-c4d16', 'ffbp/fp32_cpp', f'{V041}/cpu-c4d16/ffbp_fp32_cpp.npy', 'family', f'{V041}/cpu-c4d16/ffbp_fp32.npy'),
    ('CPU float32 (JAX program)', 'cpu-c4d16', 'ffbp/fp32', f'{V041}/cpu-c4d16/ffbp_fp32.npy', 'family', f'{V041}/cpu-c4d16/ffbp_fp32.npy'),
    ('L4 polar format', 'gpu-l4', 'pfa/fp32_taps_corr', f'{PFA}/pfa_gpu-l4.npy', 'amp', None),
    ('CPU polar format', 'cpu-c4d16', 'pfa/fp32_taps_corr', f'{PFA}/pfa_cpu-c4d16.npy', 'amp', None),
    ('v6e polar format', 'tpu-v6e', 'pfa/fp32_taps_corr', f'{PFA}/pfa_tpu-v6e.npy', 'amp', None),
    ('v5e polar format', 'tpu-v5e', 'pfa/fp32_taps_corr', f'{PFA}/pfa_tpu-v5e.npy', 'amp', None),
]
CH = 256
R_NEAR, R_FAR = 4, 16


def db(x):
    return float(10 * np.log10(x)) if x > 0 else -999.0


def main():
    ref = np.load(f'{DATA}/bp_numba_fp64.npy', mmap_mode='r')
    nx, ny = ref.shape
    pw = np.empty((nx, ny), np.float32)
    for i in range(0, nx, 1024):
        pw[i:i + 1024] = np.abs(np.asarray(ref[i:i + 1024])) ** 2
    e_ref = float(pw.sum(dtype=np.float64))
    thr1, med = float(np.percentile(pw, 99)), float(np.median(pw))
    top1 = pw >= thr1
    near = maximum_filter(top1.view(np.uint8), size=2 * R_NEAR + 1).astype(bool)
    far = ~maximum_filter(top1.view(np.uint8), size=2 * R_FAR + 1).astype(bool)
    dark = pw < med
    cls = dict(top1=top1, beside_top1=near & ~top1, dark_half=dark, dark_far=dark & far)
    del near, far
    counts = {k: int(v.sum()) for k, v in cls.items()}
    print('classes', counts, flush=True)
    B = 64
    mx, my = nx // B, ny // B
    rr = np.maximum(np.abs((np.arange(mx) * B + B / 2.0 - nx / 2.0) / (nx / 2.0))[:, None],
                    np.abs((np.arange(my) * B + B / 2.0 - ny / 2.0) / (ny / 2.0))[None, :])
    rings = ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01))
    Eb = pw[:mx * B, :my * B].reshape(mx, B, my, B).sum((1, 3), dtype=np.float64)
    gains = {}
    out = dict(_meta=dict(script='trs_analyses/noise/noise_errors_full.py', fastsar=fastsar.__version__, release_images='FastSAR 0.4.1 release records '
                          '(TPU and CPU factorized images; polar format: 0.3.1 images, bit for bit 0.4.1)', device='CPU (workstation)',
                          date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                          N_ref=N, N_ref_db=db(N), noise_rel_mean_db=FLOOR['reference_image']['noise_rel_mean_db'],
                          classes=dict(top1=f'brightest 1% of reference pixels (whole image), power >= {db(thr1 / N):.2f} dB over N_ref',
                                       beside_top1=f'within {R_NEAR} px (Chebyshev) of a top1 pixel, not top1',
                                       dark_half=f'reference power below the median ({db(med / N):.2f} dB over N_ref)',
                                       dark_far=f'dark_half and more than {R_FAR} px from every top1 pixel'),
                          class_pixels=counts,
                          class_reference_power_over_noise_db={k: db(float(pw[v].mean(dtype=np.float64)) / N) for k, v in cls.items()},
                          gain_rule='metrics.py: factorized images take the least-squares complex gain of the device\'s float32-class image; '
                                    'polar format the real energy-matching gain of its own image'),
               images={})
    blocks = {}
    for name, dev, tag, path, rule, fam in IMAGES:
        t = np.load(path, mmap_mode='r')
        assert t.shape == ref.shape, (path, t.shape)
        if rule == 'family':
            if fam not in gains:
                a = b = 0.0
                f = np.load(fam, mmap_mode='r')
                for i in range(0, nx, CH):
                    x = np.asarray(f[i:i + CH]).astype(np.complex128)
                    a += np.vdot(x, np.asarray(ref[i:i + CH])); b += float(np.vdot(x, x).real)
                gains[fam] = complex(a / b)
            g = gains[fam]
        else:
            b = 0.0
            for i in range(0, nx, CH):
                b += float(np.sum(np.abs(np.asarray(t[i:i + CH]).astype(np.complex128)) ** 2))
            g = float(np.sqrt(e_ref / b))
        acc = {k: dict(e=0.0, r=0.0, gt=0, hist=np.zeros(400, np.int64)) for k in list(cls) + ['all']}
        eb = np.zeros((mx, my))
        for i in range(0, nx, CH):
            r = np.asarray(ref[i:i + CH])
            e2 = np.abs(np.asarray(t[i:i + CH]).astype(np.complex128) * g - r) ** 2
            p = pw[i:i + CH]
            q = e2 / N
            lq = np.clip(np.floor((10 * np.log10(np.maximum(q, 1e-30)) + 120) * 2).astype(np.int64), 0, 399)   # 0.5 dB bins from -120 dB
            masks = {k: v[i:i + CH] for k, v in cls.items()}
            masks['all'] = None
            for k, m in masks.items():
                if m is None:
                    acc[k]['e'] += float(e2.sum()); acc[k]['r'] += float(p.sum(dtype=np.float64)); acc[k]['gt'] += int((q > 1).sum())
                    acc[k]['hist'] += np.bincount(lq.ravel(), minlength=400)
                else:
                    acc[k]['e'] += float(e2[m].sum()); acc[k]['r'] += float(p[m].sum(dtype=np.float64)); acc[k]['gt'] += int((q[m] > 1).sum())
                    acc[k]['hist'] += np.bincount(lq[m], minlength=400)
            r0 = i // B
            nb = min(CH // B, mx - r0)
            if nb > 0:
                eb[r0:r0 + nb] = e2[:nb * B, :my * B].reshape(nb, B, my, B).sum((1, 3))
        res = {}
        for k, a in acc.items():
            n = counts.get(k, nx * ny)
            cdf = np.cumsum(a['hist']) / n
            pct = lambda f: float(np.searchsorted(cdf, f) / 2.0 - 120 + 0.25)   # bin centre, dB
            res[k] = dict(err_over_noise_db=db(a['e'] / n / N), err_over_local_db=db(a['e'] / a['r']), frac_err_above_noise=a['gt'] / n,
                          p50_err_over_noise_db=pct(0.5), p99_err_over_noise_db=pct(0.99))
        res['rings'] = [dict(ring=list(rg), err_over_noise_db=db(eb[(rr >= rg[0]) & (rr < rg[1])].sum() / ((rr >= rg[0]) & (rr < rg[1])).sum() / B ** 2 / N),
                             err_over_local_db=db(eb[(rr >= rg[0]) & (rr < rg[1])].sum() / Eb[(rr >= rg[0]) & (rr < rg[1])].sum()))
                        for rg in rings]
        bl = 10 * np.log10(np.maximum(eb / B ** 2 / N, 1e-30))
        res['blocks64_err_over_noise_db'] = {q: float(np.percentile(bl, v)) for q, v in (('p50', 50), ('p90', 90), ('p99', 99), ('max', 100))}
        res['blocks64_frac_above_noise'] = float((bl > 0).mean())
        blocks[name] = bl.astype(np.float32)
        err_db = db(acc['all']['e'] / e_ref)
        rec = REC[(dev, tag)]['err_db']
        assert abs(err_db - rec) < 0.01, (name, err_db, rec)
        out['images'][name] = dict(device=dev, tag=tag, path=os.path.relpath(path, DATA), gain=[g.real, g.imag] if isinstance(g, complex) else g,
                                   gain_rule=rule, err_db=err_db, err_db_record=rec, **res)
        print(f"{name:28s} err {err_db:7.2f} (rec {rec:7.2f}) | " + ' | '.join(f"{k} {res[k]['err_over_noise_db']:6.1f} dB/N {res[k]['err_over_local_db']:6.1f} dB/loc {100 * res[k]['frac_err_above_noise']:5.2f}%>N"
                                                                         for k in ('all', 'top1', 'beside_top1', 'dark_half', 'dark_far')), flush=True)
    json.dump(out, open(f'{OUTD}/noise_errors_full.json', 'w'), indent=1)
    np.savez_compressed(f'{OUTD}/panama_err_blocks64.npz', **{k: v for k, v in blocks.items()})
    print('wrote', f'{OUTD}/noise_errors_full.json')


if __name__ == '__main__':
    main()
