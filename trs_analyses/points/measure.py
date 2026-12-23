"""Point-target image quality of every configuration against the float64 reference former (the ideal).

For each simulated point and configuration: fastsar.quality.point_target (FastSAR 0.4.1) on the 64 x 64 pixel patch
around the peak, 16-times band-limited upsampling; IRW (3 dB) in azimuth (axis 0, e1) and range (axis 1, e2) in m,
PSLR and ISLR on the two cuts through the peak, the 2-D ISLR (main lobe: the rectangle of the cuts' main lobes;
window: the whole patch), the fractional peak position. Against the ideal: IRW ratio, PSLR and ISLR differences,
peak position difference in pixels, the peak phase difference (the upsampled complex value at the ideal's
upsampled peak, the two patches upsampled with the same band shifts) and the main-lobe phase (angle of the sum of
x conj(ideal) over the ideal's -6 dB main lobe), the peak amplitude ratio. Each configuration also gets one gain
fitted over all points' patches as the paper's Eq. 2 does (complex for backprojection, real for polar format), and
the patch error 10 log10(sum |g x - ideal|^2 / sum |ideal|^2) per point.

  FASTSAR_SRC=<clone at v0.4.1> python -I measure.py <points.json> <chips dir> <out.json> <ideal> <cfg,...>
"""
import json
import os
import sys
import time

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
import fastsar
from fastsar import quality
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iq

pts_path, cdir, out, ideal_name, cfgs = sys.argv[1:6]
meta = json.load(open(pts_path))
pts = meta['points']
spx, spy = meta['spx'], meta['spy']
HALF, UP = 32, 16


def load(name):
    z = np.load(f'{cdir}/{name}.npz')
    return z['chips'].astype(np.complex128), z['offsets'], json.loads(str(z['meta']))


def peak_px(chip, h):
    c = chip.shape[0] // 2
    w = np.abs(chip[c - 10:c + 11, c - 10:c + 11])
    a, b = np.unravel_index(np.argmax(w), w.shape)
    return c - 10 + a, c - 10 + b


upsample_like = iq.upsample_like


ideal, ioffs, imeta = load(ideal_name)
ref_m = []
for n, p in enumerate(pts):
    ia, ja = peak_px(ideal[n], HALF)
    m = quality.point_target(ideal[n], (ia, ja), d_az=spx, d_rg=spy, half=HALF, up=UP)
    patch = ideal[n][ia - HALF:ia + HALF, ja - HALF:ja + HALF]
    U = upsample_like(patch, patch)
    a, b = np.unravel_index(np.argmax(np.abs(U)), U.shape)
    _, off = iq.lobes(U)
    m.update(iq.fixed(U, off))
    m.update(ia=int(ia), ja=int(ja), ua=int(a), ub=int(b), peak_c=U[a, b], lobe_off=off,
             pos_err_vs_truth_px=(float(ioffs[n][0] + m['i'] - p['fi']), float(ioffs[n][1] + m['j'] - p['fj'])))
    ref_m.append(m)

KEYS = ('res_az', 'res_rg', 'pslr_az', 'pslr_rg', 'islr_az', 'islr_rg', 'islr_2d')
FKEYS = ('pslr_az_f', 'pslr_rg_f', 'islr_az_f', 'islr_rg_f', 'islr_2d_f')


def clean(v):
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, complex) or isinstance(v, np.complexfloating):
        return [float(v.real), float(v.imag)]
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


result = dict(analysis='points', fastsar_version=fastsar.__version__, date=time.strftime('%Y-%m-%d'), host=os.uname().nodename,
              ideal=ideal_name, ideal_meta=imeta, spx=spx, spy=spy, patch=2 * HALF, upsample=UP,
              definitions=dict(
                  res='3 dB impulse response width (m) on the cut through the upsampled peak along the axis',
                  pslr='peak sidelobe ratio (dB) on the cut; main lobe between the first minima', islr='integrated sidelobe ratio (dB) on the cut',
                  islr_2d='sidelobe energy over the 64x64 patch outside the rectangle of the two main lobes, over the main-lobe energy (dB)',
                  irw_ratio='res / res(ideal)', dpslr='pslr - pslr(ideal) (dB)', dislr='islr - islr(ideal) (dB)',
                  pos_err_px='peak position minus the ideal peak position, pixels (azimuth, range)',
                  phase_peak_deg='angle of the upsampled complex value at the ideal upsampled peak, relative to the ideal (both upsampled with the band shifts of the ideal patch)',
                  phase_main_deg='angle(sum over the ideal -6 dB main lobe pixels of x conj(ideal))',
                  peak_db='20 log10 of the upsampled peak amplitude ratio to the ideal',
                  gain='one least-squares gain over all points 64x64 patches (complex; real for polar format), as Eq. 2',
                  patch_err_db='10 log10(sum |g x - ideal|^2 / sum |ideal|^2) over the 64x64 patch, with the fitted gain',
                  patch_err_local_db='the same with a complex gain fitted to this patch alone (shape error only)',
                  peak_db_gain='20 log10 of the peak amplitude ratio after the global gain: the scene-dependent part of the gain',
                  fixed_lobe='*_f: PSLR and ISLR with the main lobe fixed to the ideal point response (the interval between the ideal first minima on each cut, their rectangle in 2-D) about the measured peak (iq.py); d*_f the change from the ideal. point_target bounds the main lobe at the measured first minima, which move out when a phase error fills the nulls'),
              ideal_points=[clean(dict(name=p['name'], cls=p['cls'], fi=p['fi'], fj=p['fj'], x_m=p['x_m'], y_m=p['y_m'],
                                       **{k: r[k] for k in KEYS + FKEYS}, pos_err_vs_truth_px=r['pos_err_vs_truth_px'],
                                       peak=r['peak']))
                            for p, r in zip(pts, ref_m)],
              configs={})

for cfg in cfgs.split(','):
    if ':' in cfg:
        cfg, gain_kind = cfg.split(':')
    else:
        gain_kind = 'real' if cfg.startswith('pfa') else 'complex'
    chips, offs, cmeta = load(cfg)
    assert (offs == ioffs).all()
    num = den = 0.0
    for n in range(len(pts)):
        ia, ja = ref_m[n]['ia'], ref_m[n]['ja']
        x = chips[n][ia - HALF:ia + HALF, ja - HALF:ja + HALF]
        r = ideal[n][ia - HALF:ia + HALF, ja - HALF:ja + HALF]
        num = num + np.sum(np.conj(x) * r)
        den = den + np.sum(np.abs(x) ** 2)
    g = num / den
    if gain_kind == 'real':
        g = complex(g.real)
    rows = []
    for n, p in enumerate(pts):
        rm = ref_m[n]
        ia, ja = rm['ia'], rm['ja']
        x = chips[n]
        pa, pb = peak_px(x, HALF)
        m = quality.point_target(x, (pa, pb), d_az=spx, d_rg=spy, half=HALF, up=UP)
        xp = x[ia - HALF:ia + HALF, ja - HALF:ja + HALF]
        rp = ideal[n][ia - HALF:ia + HALF, ja - HALF:ja + HALF]
        U = upsample_like(xp, rp)
        vc = U[rm['ua'], rm['ub']]
        fx = iq.fixed(U, rm['lobe_off'])
        main = np.abs(rp) ** 2 >= 0.25 * np.abs(rp).max() ** 2
        row = dict(name=p['name'], cls=p['cls'], **{k: m[k] for k in KEYS}, **fx,
                   **{'d' + k: fx[k] - rm[k] for k in FKEYS},
                   irw_ratio_az=m['res_az'] / rm['res_az'], irw_ratio_rg=m['res_rg'] / rm['res_rg'],
                   dpslr_az=m['pslr_az'] - rm['pslr_az'], dpslr_rg=m['pslr_rg'] - rm['pslr_rg'],
                   dislr_az=m['islr_az'] - rm['islr_az'], dislr_rg=m['islr_rg'] - rm['islr_rg'], dislr_2d=m['islr_2d'] - rm['islr_2d'],
                   pos_err_px=(float(m['i'] - rm['i']), float(m['j'] - rm['j'])),
                   phase_peak_deg=float(np.degrees(np.angle(vc / rm['peak_c']))),
                   phase_main_deg=float(np.degrees(np.angle(np.sum(xp[main] * np.conj(rp[main]))))),
                   peak_db=float(20 * np.log10(np.abs(vc) / np.abs(rm['peak_c']))),
                   peak_db_gain=float(20 * np.log10(np.abs(g * vc) / np.abs(rm['peak_c']))),
                   phase_peak_deg_gain=float(np.degrees(np.angle(g * vc / rm['peak_c']))),
                   patch_err_db=float(10 * np.log10(np.sum(np.abs(g * xp - rp) ** 2) / np.sum(np.abs(rp) ** 2))),
                   patch_err_local_db=float(10 * np.log10(np.sum(np.abs(xp * (np.vdot(xp, rp) / np.vdot(xp, xp)) - rp) ** 2)
                                                          / np.sum(np.abs(rp) ** 2))))
        rows.append(clean(row))
    summ = {}
    for k in ('irw_ratio_az', 'irw_ratio_rg'):
        v = np.array([r[k] for r in rows]) - 1.0
        summ[k + '_maxdev_pct'] = float(100 * v[np.argmax(np.abs(v))])
    for k in ('dpslr_az', 'dpslr_rg', 'dislr_az', 'dislr_rg', 'dislr_2d', 'dpslr_az_f', 'dpslr_rg_f', 'dislr_az_f', 'dislr_rg_f',
              'dislr_2d_f', 'phase_peak_deg', 'phase_main_deg', 'peak_db',
              'phase_peak_deg_gain', 'peak_db_gain'):
        v = np.array([r[k] for r in rows])
        summ[k + '_maxabs'] = float(v[np.argmax(np.abs(v))])
    pe = np.array([r['pos_err_px'] for r in rows])
    summ['pos_err_px_maxabs'] = [float(pe[np.argmax(np.abs(pe[:, 0])), 0]), float(pe[np.argmax(np.abs(pe[:, 1])), 1])]
    summ['patch_err_db_max'] = float(max(r['patch_err_db'] for r in rows))
    summ['patch_err_local_db_max'] = float(max(r['patch_err_local_db'] for r in rows))
    summ['worst_point_patch_err'] = rows[int(np.argmax([r['patch_err_db'] for r in rows]))]['name']
    # by position class: the largest deviation of each figure over the class's points (signed)
    by_class = {}
    for cls in dict.fromkeys(r['cls'] for r in rows):
        rr = [r for r in rows if r['cls'] == cls]

        def big(vals):
            vals = np.asarray(vals, np.float64)
            return float(vals[np.argmax(np.abs(vals))])
        by_class[cls] = dict(points=[r['name'] for r in rr],
                             irw_az_pct=big([100 * (r['irw_ratio_az'] - 1) for r in rr]), irw_rg_pct=big([100 * (r['irw_ratio_rg'] - 1) for r in rr]),
                             dpslr_az=big([r['dpslr_az'] for r in rr]), dpslr_rg=big([r['dpslr_rg'] for r in rr]),
                             dislr_az=big([r['dislr_az'] for r in rr]), dislr_rg=big([r['dislr_rg'] for r in rr]),
                             dislr_2d=big([r['dislr_2d'] for r in rr]), phase_peak_deg=big([r['phase_peak_deg'] for r in rr]),
                             dpslr_az_f=big([r['dpslr_az_f'] for r in rr]), dpslr_rg_f=big([r['dpslr_rg_f'] for r in rr]),
                             dislr_az_f=big([r['dislr_az_f'] for r in rr]), dislr_rg_f=big([r['dislr_rg_f'] for r in rr]),
                             dislr_2d_f=big([r['dislr_2d_f'] for r in rr]),
                             peak_db_gain=big([r['peak_db_gain'] for r in rr]),
                             pos_az_px=big([r['pos_err_px'][0] for r in rr]), pos_rg_px=big([r['pos_err_px'][1] for r in rr]),
                             patch_err_db=float(max(r['patch_err_db'] for r in rr)),
                             patch_err_local_db=float(max(r['patch_err_local_db'] for r in rr)))
    result['configs'][cfg] = dict(meta=clean(cmeta), gain_kind=gain_kind, gain_db=float(20 * np.log10(abs(g))),
                                  gain_phase_deg=float(np.degrees(np.angle(g))), summary=summ, by_class=by_class, points=rows)
    print(f"{cfg:16s} gain {20 * np.log10(abs(g)):+.4f} dB {np.degrees(np.angle(g)):+.3f} deg | IRW az {summ['irw_ratio_az_maxdev_pct']:+.3f}% "
          f"rg {summ['irw_ratio_rg_maxdev_pct']:+.3f}% | dPSLR {summ['dpslr_az_maxabs']:+.3f} {summ['dpslr_rg_maxabs']:+.3f} | "
          f"dISLR2d {summ['dislr_2d_maxabs']:+.3f} | fixed lobe: dPSLR {summ['dpslr_az_f_maxabs']:+.2f} {summ['dpslr_rg_f_maxabs']:+.2f} dISLR2d {summ['dislr_2d_f_maxabs']:+.2f} | ph {summ['phase_peak_deg_maxabs']:+.3f} deg | pos {summ['pos_err_px_maxabs']} | "
          f"patch err max {summ['patch_err_db_max']:.1f} dB ({summ['worst_point_patch_err']})", flush=True)
json.dump(result, open(out, 'w'), indent=1)
print('wrote', out)
