#!/usr/bin/env python3
"""Thermal noise, part 3b: the processing error of every configuration on the four Panama regions (lock,
port, ship, vegetation; 512 x 512 pixels) against the thermal noise N_ref of the reference (noise_floor_panama.py).

Crops: the FastSAR 0.4.1 release's own crops of every image (data_local/v041_records/post_figs/panama_crops.npz,
written by metrics.py on the release's post instance; they reproduce results/release_0_4_1/fastsar/pareto_regions_v3.json
to 0.001 dB). The crop files are compared: results/release_0_4_1/fastsar/figs/panama_crops_v041.npz
and results/release_0_3_1/fastsar/figs/panama_crops_pfa.npz hold the same images; results/fastsar/figs/panama_crops.npz
holds older L4, A100 and H100 factorized images (region errors within 0.1 dB of the release's).

Gain rule (the paper's region errors, oss/region_errors.py): one least-squares complex gain per region, fitted to
the image itself. For the 16-bit images the error with the float32-class image's region gain is also given.

Per region and pixel class (top1: the region's brightest 1% of reference pixels; beside_top1: within 4 pixels of a
top1 pixel, top1 excluded; dark_half: reference power below the region's median; all): the mean error power over
N_ref (dB), the error energy over the reference energy of the class (dB), the fraction of pixels whose error power
exceeds N_ref, and the 99th percentile of the pixel error power over N_ref (dB).

    FASTSAR_SRC=<clone at v0.4.1> python -I trs_analyses/noise/noise_errors_regions.py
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
CROPS = f'{DATA}/v041_records/post_figs/panama_crops.npz'
CROP_FILES = {'v041': f'{REPO}/results/release_0_4_1/fastsar/figs/panama_crops_v041.npz', 'pfa': f'{REPO}/results/release_0_3_1/fastsar/figs/panama_crops_pfa.npz',
         'old': f'{REPO}/results/fastsar/figs/panama_crops.npz'}
PARETO = json.load(open(f'{REPO}/results/release_0_4_1/fastsar/pareto_regions_v3.json'))['configurations']
REGIONS = ('locks', 'port', 'ships', 'corner')
OFFSETS = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650), corner=(11400, 8000))   # oss/v041_crops.py
NAMES = {'bp_cubic': 'exact BP, cubic 8x', 'bp_linear': 'exact BP, linear 8x', 'bp_linear_ov16': 'exact BP, linear 16x',
         'ffbp_f16_cuda': 'factorized, float16 throughout', 'ffbp_fp32_cuda': 'factorized, float32 (three-pass bfloat16 final product)',
         'ffbp_fp32': 'factorized, float32 (JAX program)', 'ffbp_fp32_cpp': 'factorized, float32 (C++ kernels)',
         'ffbp_fp32_high_pallas2_direct': 'factorized, three-pass bfloat16', 'ffbp_fp32_fast_pallas2_direct': 'factorized, single-pass bfloat16',
         'pfa_fp32_taps_corr': 'polar format', 'pfa_fp32_taps_corr_auto': 'polar format (automatic orientation)'}
FLOAT32_CLASS = {'ffbp_f16_cuda': 'ffbp_fp32_cuda', 'ffbp_fp32_fast_pallas2_direct': 'ffbp_fp32_high_pallas2_direct'}
PARETO_KEY = {('gpu-l4', 'ffbp_f16_cuda'): 'L4 float16', ('gpu-l4', 'ffbp_fp32_cuda'): 'L4 float32', ('gpu-l4', 'pfa_fp32_taps_corr'): 'L4 polar format',
              ('tpu-v6e', 'ffbp_fp32_fast_pallas2_direct'): 'v6e single-pass', ('tpu-v6e', 'ffbp_fp32_high_pallas2_direct'): 'v6e three-pass',
              ('tpu-v5e', 'ffbp_fp32_fast_pallas2_direct'): 'v5e single-pass', ('tpu-v5e', 'ffbp_fp32_high_pallas2_direct'): 'v5e three-pass',
              ('cpu-c4d16', 'ffbp_fp32_cpp'): 'CPU float32', ('gpu-l4', 'bp_cubic'): 'FastSAR exact, L4', ('cpu-c4d16', 'bp_cubic'): 'FastSAR exact, CPU',
              ('gpu-l4', 'bp_linear'): 'FastSAR exact linear, L4', ('tpu-v6e', 'pfa_fp32_taps_corr'): 'v6e polar format',
              ('tpu-v5e', 'pfa_fp32_taps_corr'): 'v5e polar format', ('cpu-c4d16', 'pfa_fp32_taps_corr'): 'CPU polar format'}
R_NEAR = 4


def db(x):
    return float(10 * np.log10(x)) if x > 0 else -999.0


def gain(a, b):
    a, b = a.astype(np.complex128).ravel(), b.astype(np.complex128).ravel()
    return complex(np.vdot(a, b) / np.vdot(a, a))


def classes(r):
    p = np.abs(r) ** 2
    top = p >= np.percentile(p, 99)
    near = maximum_filter(top.view(np.uint8), size=2 * R_NEAR + 1).astype(bool) & ~top
    return p, dict(top1=top, beside_top1=near, dark_half=p < np.median(p), all=np.ones_like(top))


def stats(e2, p, m):
    q = e2[m] / N
    return dict(err_over_noise_db=db(q.mean()), err_over_local_db=db(e2[m].sum() / p[m].sum()), frac_err_above_noise=float((q > 1).mean()),
                p99_err_over_noise_db=db(np.percentile(q, 99)))


def main():
    Z = np.load(CROPS)
    refs = {r: Z[f'{r}/ref'].astype(np.complex128) for r in REGIONS}
    keys = sorted({k.split('/', 1)[1] for k in Z.files if not k.endswith('/coh') and not k.endswith('/ref')})
    out = dict(_meta=dict(script='trs_analyses/noise/noise_errors_regions.py', fastsar=fastsar.__version__, device='CPU (workstation)',
                          date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), crops=os.path.relpath(CROPS, DATA),
                          N_ref=N, region_offsets=OFFSETS, region_size=512,
                          gain_rule='one least-squares complex gain per region fitted to the image (the paper\'s region errors); '
                                    'err_f32gain_*: 16-bit images with the float32-class image\'s region gain'),
               regions={}, configurations={}, checks={})
    cl = {}
    for r in REGIONS:
        p, c = classes(refs[r])
        cl[r] = (p, c)
        out['regions'][r] = dict(mean_power_over_noise_db=db(p.mean() / N), median_power_over_noise_db=db(np.median(p) / N),
                                 top1_mean_power_over_noise_db=db(p[c['top1']].mean() / N),
                                 beside_top1_mean_power_over_noise_db=db(p[c['beside_top1']].mean() / N),
                                 dark_half_mean_power_over_noise_db=db(p[c['dark_half']].mean() / N),
                                 pixels={k: int(v.sum()) for k, v in c.items()})
    for key in keys:
        dev, img = key.split('/')
        rec = dict(device=dev, image=img, name=NAMES.get(img, img), regions={})
        for r in REGIONS:
            t = Z[f'{r}/{key}'].astype(np.complex128)
            g = gain(t, refs[r])
            e2 = np.abs(g * t - refs[r]) ** 2
            p, c = cl[r]
            row = dict(err_db=db(e2.sum() / p.sum()), **{k: stats(e2, p, m) for k, m in c.items()})
            if img in FLOAT32_CLASS and f'{r}/{dev}/{FLOAT32_CLASS[img]}' in Z.files:
                g32 = gain(Z[f'{r}/{dev}/{FLOAT32_CLASS[img]}'], refs[r])
                e32 = np.abs(g32 * t - refs[r]) ** 2
                row['err_f32gain_db'] = db(e32.sum() / p.sum())
                row['err_f32gain_over_noise_db'] = db(e32.mean() / N)
            rec['regions'][r] = row
        pk = PARETO_KEY.get((dev, img))
        if pk:
            d = {r: round(rec['regions'][r]['err_db'] - PARETO[pk]['regions'][r], 4) for r in ('locks', 'port', 'ships')}
            out['checks'][key] = d
            assert max(abs(v) for v in d.values()) < 0.001, (key, d)
        # the scored regions pooled (energy-weighted, as the paper), and all four
        for name, rs in (('scored', ('locks', 'port', 'ships')), ('four', REGIONS)):
            E = sum(cl[r][0].sum() for r in rs)
            err = sum(10 ** (rec['regions'][r]['err_db'] / 10) * cl[r][0].sum() for r in rs)
            rec[f'pooled_{name}_err_db'] = db(err / E)
            rec[f'pooled_{name}_err_over_noise_db'] = db(err / (len(rs) * 512 * 512) / N)
        out['configurations'][key] = rec
        print(f"{key:44s} " + ' | '.join(f"{r[:5]} {rec['regions'][r]['err_db']:6.1f} dB, {rec['regions'][r]['all']['err_over_noise_db']:6.1f} dB/N, "
                                          f"beside {rec['regions'][r]['beside_top1']['err_over_noise_db']:6.1f}, dark {rec['regions'][r]['dark_half']['err_over_noise_db']:6.1f}"
                                          for r in REGIONS), flush=True)
    # the crop files: same reference crops, and the region error of each common image
    cmp = {}
    for tag, f in CROP_FILES.items():
        if not os.path.exists(f):
            continue
        W = np.load(f)
        same_ref = all(np.array_equal(W[f'{r}/ref'], Z[f'{r}/ref']) for r in REGIONS)
        per = {}
        for k in W.files:
            if k.endswith('/coh') or k.endswith('/ref') or k.split('/', 1)[1] not in keys:
                continue
            r, key = k.split('/', 1)
            t = W[k].astype(np.complex128)
            g = gain(t, refs[r])
            d = db(np.sum(np.abs(g * t - refs[r]) ** 2) / cl[r][0].sum()) - out['configurations'][key]['regions'][r]['err_db']
            per[key] = max(per.get(key, 0.0), abs(d))
        cmp[tag] = dict(file=os.path.relpath(f, REPO), same_reference_crops=bool(same_ref), largest_region_error_difference_db=max(per.values()),
                        images_differing_over_0_001_db={k: round(v, 3) for k, v in sorted(per.items()) if v > 1e-3})
    out['checks']['crop_files'] = cmp
    json.dump(out, open(f'{OUTD}/noise_errors_regions.json', 'w'), indent=1)
    print(json.dumps(out['regions'], indent=1)); print(json.dumps(cmp, indent=1))


if __name__ == '__main__':
    main()
