#!/usr/bin/env python3
"""The interferogram of the Panama pair (2023-07-18 Umbra-04, 2023-07-25 Umbra-05) formed by each FastSAR 0.4.1
configuration, against the interferogram of the two float64 reference images, on the common ground grid's four
2048 by 2048 blocks (and the paper's four regions inside them).

Per configuration c and pass k the image x_k gets one complex least-squares gain against the reference r_k over the
four blocks (a constant phase per image is not observable in an interferogram); the interferograms are x_1 conj(x_2)
and r_1 conj(r_2). Measured on the pixels of each set:
  - single-look phase change: angle(x_1 conj(x_2) conj(r_1 conj(r_2))), degrees;
  - multilooked phase change over w x w (5, 9): angle(sum_w x_1 conj(x_2) conj(sum_w r_1 conj(r_2)));
  - coherence change: |sum_w x_1 conj(x_2)| / sqrt(sum_w |x_1|^2 sum_w |x_2|^2) minus the same of the references,
    w = 5, 9, 15;
  - the pair's own phase noise: the standard deviation of the interferometric phase for the reference pair's
    coherence (w x w estimate) and L looks, from a Monte Carlo of circular Gaussian pairs: L = 1 for the single-look
    phase, L = w^2 / (oversampling in e1 x oversampling in e2) for the multilooked phase.
Sets: bright (the brightest 1% of min(|r_1|, |r_2|), bright in both passes), bright and coherent (of those, reference
5 x 5 coherence at least 0.8), beside bright (within 4 pixels of a bright pixel, not bright), distributed (no bright
pixel within 4 pixels), distributed and coherent (of those, reference 9 x 9 coherence at least 0.5). Domains: the
four blocks (16.8 million pixels less a 16-pixel margin) and the paper's four regions (512 by 512).
Also per pass: the single-image error of Eq. 2 over the blocks and the paper's phase statistic (99th percentile of
the phase error over the brightest 1% of the reference pixels of the four regions, pooled, a complex gain per region),
and, on the vendor grid of the first pass, the same statistics for the single-pass emulation against the TPUs'
release images of the four regions.

  python -I analyze.py <ref dir> <gpu dir> <grid.json> <geometry.json> <registration.json> <out.json>
"""
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

CFGS = ['cuda32', 'cuda16', 'jax32', 'jaxbf16', 'pfa']
LABEL = dict(cuda32='factorized, float32 class (CUDA)', cuda16='factorized, float16 throughout (CUDA)',
             jax32='factorized, JAX program float32 (control)', jaxbf16='factorized, single-pass bfloat16 (JAX program, bfloat16 operands, on the GPU)',
             pfa='polar format, released path (CUDA stages)')
FAMILY = dict(cuda16='cuda32', jaxbf16='jax32')
WINDOWS = (5, 9, 15)
M = 16
STUDY = os.path.expandvars('$STUDY')


def pct(x, qs=(50, 90, 99, 99.9)):
    x = np.asarray(x)
    if x.size == 0:
        return None
    out = {f'p{q:g}': round(float(np.percentile(x, q)), 4) for q in qs}
    out['max'] = round(float(x.max()), 4)
    out['n'] = int(x.size)
    return out


def boxsum(z, w):
    if np.iscomplexobj(z):
        return uniform_filter(z.real, w) + 1j * uniform_filter(z.imag, w)
    return uniform_filter(z, w)


def coherence(a, b, w):
    p = boxsum(a * np.conj(b), w)
    return np.abs(p) / np.sqrt(np.maximum(boxsum(np.abs(a) ** 2, w) * boxsum(np.abs(b) ** 2, w), 1e-300)), p


FRAC = np.logspace(-4, 0, 41)


def ccdf(x):
    """Values exceeded by the fractions FRAC of x (for a plot of the fraction above against the value)."""
    return [round(float(v), 5) for v in np.percentile(np.asarray(x), 100 * (1 - FRAC))]


def phase_noise_table(Ls, n=40000, seed=1):
    """sigma (degrees) of the phase of sum over L looks of z1 conj(z2), circular Gaussian with coherence g."""
    rng = np.random.default_rng(seed)
    gs = np.concatenate([np.linspace(0, 0.95, 96), 1 - np.logspace(np.log10(0.05), -4, 60)[1:]])
    tab = {}
    for L in Ls:
        s = []
        for g in gs:
            z1 = (rng.standard_normal((n, L)) + 1j * rng.standard_normal((n, L))) / np.sqrt(2)
            z2 = g * z1 + np.sqrt(max(0.0, 1 - g * g)) * (rng.standard_normal((n, L)) + 1j * rng.standard_normal((n, L))) / np.sqrt(2)
            ph = np.angle(np.sum(z1 * np.conj(z2), 1))
            s.append(np.degrees(np.sqrt(np.mean(ph ** 2))))
        tab[L] = (gs, np.array(s))
    return tab


def sigma_of(tab, L, g):
    gs, s = tab[L]
    return np.interp(np.clip(g, 0, gs[-1]), gs, s)


def lsgain(xs, rs, real=False):
    a = sum(np.vdot(x.astype(np.complex128), r) for x, r in zip(xs, rs))
    b = sum(float(np.vdot(x.astype(np.complex128), x.astype(np.complex128)).real) for x in xs)
    g = a / b
    return complex(g.real) if real else complex(g)


def main():
    refd, gpud, gpath, geopath, regpath, outp = sys.argv[1:7]
    t0 = time.time()
    g = json.load(open(gpath))
    geo = json.load(open(geopath))
    reg = json.load(open(regpath))
    names = list(g['blocks'])
    R = [np.load(f'{refd}/ref_pass{k}.npz') for k in (1, 2)]
    ref = {k: {n: R[k - 1][n] for n in names} for k in (1, 2)}
    rrec = [json.loads(str(R[k]['record'])) for k in (0, 1)]
    os_ = g['oversampling_ground']
    Leff = {w: max(1, int(round(w * w / (os_[0] * os_[1])))) for w in WINDOWS}
    tab = phase_noise_table(sorted({1, Leff[5], Leff[9]}))
    out = dict(_meta=dict(date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), script='trs_analyses/insar/analyze.py',
                          pair='Umbra Panama Canal spotlights 2023-07-18 02:30 UTC (Umbra-04, the paper\'s collection) and 2023-07-25 02:30 UTC (Umbra-05)',
                          grid=dict((k, g[k]) for k in ('e1', 'e2', 'spx', 'spy', 'nx', 'ny', 'plane', 'oversampling_ground')),
                          blocks=g['blocks'], regions={n: g['regions'][n]['offset'] for n in names},
                          reference=rrec, effective_looks=Leff,
                          baseline=geo['baseline_m'], height_of_ambiguity_m=geo['height_of_ambiguity_m'], aperture_overlap=geo['aperture_deg']['overlap_fraction'],
                          registration=dict(translation_m=reg['translation_m'], refine=reg.get('refine')),
                          gpu=json.load(open(f'{gpud}/gpu_forms.json')).get('_meta'), labels=LABEL,
                          method=[
                              'Second pass: Umbra-05 2023-07-25 02:30:33 UTC, the only collect of the 188 in the Panama open-data folder near the '
                              'paper\'s geometry; read by fastsar.io.read_cphd (troposphere=False, no per-pulse regrid, as prep.py), put in '
                              'panama.npz\'s frame (prep2.py; the frame recovered from the first pass\'s SICD, checked to 0.3 mm against its '
                              'aperture reference point; both files share the scene reference point).',
                              'Common grid: a horizontal plane through the scene reference point covering the vendor grid\'s footprint, '
                              'spacings giving the vendor grid\'s oversampling (ground_grid.py). The vendor slant grid cannot be shared: '
                              'flat terrain lies up to 3.5 km off it and the 1.2 km baseline moves its image by up to 15 pixels, with a '
                              'shear no planar grid of the second pass absorbs (geometry.json).',
                              'Registration: one translation (orbit and timing knowledge, 1.2 m and 3.2 m) measured on the coherent lock '
                              'and port blocks, applied by re-forming the second pass on the displaced grid (antenna moved, samples '
                              're-referenced), so no image is resampled (register.py, registration.json).',
                              'Reference: form.py ref (float64, 16 times oversampled, linear), on four 2048 x 2048 blocks per pass, '
                              'pulses in chunks; checked against bp_numba_fp64.npy on a vendor-grid crop (-284.6 dB).',
                              'FastSAR 0.4.1 on the RTX PRO 6000 (gpu_forms.py): CUDA float32 class and float16 throughout, the JAX '
                              'program in float32 and with bfloat16 operands (single-pass emulation; checked on the vendor grid against '
                              'the TPU release images: region errors within 0.02 dB), polar format by form_image.'],
                          caveats=[
                              'The pair is mostly incoherent (tropical vegetation and water over one week, port containers moved, height '
                              'of ambiguity 6.9 m): median 5 x 5 coherence 0.33 on distributed areas; the stable structures (lock walls, '
                              'buildings) carry the coherent pixels.',
                              'Terrain height off the grid plane misregisters the pair by about 0.08 pixel per 10 m (equal for every '
                              'configuration, as the pair is formed identically).',
                              'Pair noise from coherence assumes distributed (Gaussian) scattering; for point scatterers the SCR estimate is '
                              'given beside it; 5 x 5 coherence is biased upward at low coherence and lowered by dense fringes.',
                              'Blocks and regions only (16.8 million pixels per image), not the whole image.']))
    inner = (slice(M, -M), slice(M, -M))

    # reference pair: sets and the pair's own noise
    sets_b, sets_r = {}, {}
    amin = {n: np.minimum(np.abs(ref[1][n]), np.abs(ref[2][n])) for n in names}
    thr_b = np.percentile(np.concatenate([amin[n][inner].ravel() for n in names]), 99)
    reg_sl = {n: (slice(g['regions'][n]['in_block'][0], g['regions'][n]['in_block'][0] + g['region_size']),
                  slice(g['regions'][n]['in_block'][1], g['regions'][n]['in_block'][1] + g['region_size'])) for n in names}
    thr_r = np.percentile(np.concatenate([amin[n][reg_sl[n]].ravel() for n in names]), 99)
    cref, scr_noise = {}, {}
    for n in names:
        r1, r2 = ref[1][n], ref[2][n]
        cref[n] = {w: coherence(r1, r2, w) for w in WINDOWS}
        # point-scatterer phase noise from the signal-to-clutter ratio of each pass: |r|^2 over the mean intensity of
        # the 15 x 15 window less its central 5 x 5; sigma = sqrt(1 / (2 SCR_1) + 1 / (2 SCR_2)) rad
        sig_scr = 0.0
        for r in (r1, r2):
            p_ = np.abs(r) ** 2
            clutter = (uniform_filter(p_, 15) * 225 - uniform_filter(p_, 5) * 25) / 200
            sig_scr = sig_scr + 0.5 * clutter / np.maximum(p_, 1e-300)
        scr_noise[n] = np.minimum(np.degrees(np.sqrt(sig_scr)), 180 / np.sqrt(3))   # at most a uniform phase's
        for dom, thr, sl in (('blocks', thr_b, inner), ('regions', thr_r, reg_sl[n])):
            bright = amin[n] >= thr
            near = maximum_filter(bright, size=9) & ~bright
            dist = ~maximum_filter(bright, size=9)
            m = np.zeros_like(bright)
            m[sl] = True
            s = dict(bright=bright & m, bright_coherent=bright & m & (cref[n][5][0] >= 0.8), beside_bright=near & m,
                     distributed=dist & m, distributed_coherent=dist & m & (cref[n][9][0] >= 0.5))
            (sets_b if dom == 'blocks' else sets_r)[n] = s
    pair = {}
    for dom, sets in (('blocks', sets_b), ('regions', sets_r)):
        pair[dom] = {}
        for sname in sets[names[0]]:
            d = dict(pixels=int(sum(sets[n][sname].sum() for n in names)))
            for w in WINDOWS:
                gam = np.concatenate([cref[n][w][0][sets[n][sname]] for n in names])
                d[f'coherence_{w}x{w}'] = pct(gam, (10, 50, 90))
                # standard deviation of the w x w coherence estimate itself, (1 - g^2) / sqrt(2 L) (Touzi et al. 1999)
                d[f'coherence_estimate_sd_{w}x{w}'] = pct((1 - gam ** 2) / np.sqrt(2 * max(1, w * w / (os_[0] * os_[1]))), (10, 50, 90))
                if w == 5:
                    d['phase_noise_single_look_deg'] = pct(sigma_of(tab, 1, gam), (10, 50, 90))
                if w in (5, 9):
                    d[f'phase_noise_{w}x{w}_deg'] = pct(sigma_of(tab, Leff[w], gam), (10, 50, 90))
            if sname.startswith('bright'):
                d['phase_noise_point_scatterer_scr_deg'] = pct(np.concatenate([scr_noise[n][sets[n][sname]] for n in names]), (10, 50, 90))
            pair[dom][sname] = d
    out['pair'] = pair
    out['pair']['_note'] = ('phase noise: standard deviation of the interferometric phase of circular Gaussian pairs with the '
                            'reference pair\'s estimated coherence (biased upward at low coherence, so the noise is if anything '
                            'underestimated there), L = 1 for single-look phase and L = w^2 / oversampling for the w x w phase')
    print('pair done', f'{time.time() - t0:.0f} s', flush=True)

    # per configuration
    res = {}
    gains = {}
    for c in CFGS:
        try:
            X = {k: np.load(f'{gpud}/pass{k}_ground_{c}.npz') for k in (1, 2)}
        except FileNotFoundError:
            res[c] = dict(missing=True)
            continue
        x = {k: {n: X[k][n] for n in names} for k in (1, 2)}
        rc = dict(label=LABEL[c])
        # single-image error (Eq. 2) and the paper's phase statistic, per pass
        for k in (1, 2):
            xs, rs = [x[k][n] for n in names], [ref[k][n] for n in names]
            own = lsgain(xs, rs, real=(c == 'pfa'))
            gains[(c, k)] = own
            gfam = gains.get((FAMILY[c], k)) if c in FAMILY else own
            if gfam is None:
                gfam = own
            e_ref = sum(float(np.sum(np.abs(r) ** 2)) for r in rs)
            err = 10 * np.log10(sum(float(np.sum(np.abs(gfam * xx - r) ** 2)) for xx, r in zip(xs, rs)) / e_ref)
            err_own = 10 * np.log10(sum(float(np.sum(np.abs(own * xx - r) ** 2)) for xx, r in zip(xs, rs)) / e_ref)
            per = {n: round(10 * np.log10(float(np.sum(np.abs(own * x[k][n] - ref[k][n]) ** 2)) / float(np.sum(np.abs(ref[k][n]) ** 2))), 2) for n in names}
            # the paper's statistic on the regions: pooled top 1% of the reference, one complex gain per region
            rr = {n: ref[k][n][reg_sl[n]] for n in names}
            thr = np.percentile(np.concatenate([np.abs(v).ravel() for v in rr.values()]), 99)
            pp = []
            for n in names:
                xc = x[k][n][reg_sl[n]].astype(np.complex128)
                gr = np.vdot(xc, rr[n]) / np.vdot(xc, xc)
                mm = np.abs(rr[n]) >= thr
                pp.append(np.degrees(np.abs(np.angle((gr * xc)[mm] * np.conj(rr[n][mm])))))
            pp = np.concatenate(pp)
            coh5 = np.concatenate([coherence(own * x[k][n], ref[k][n], 5)[0][inner].ravel() for n in names])
            rc[f'pass{k}'] = dict(error_db=round(err, 2), error_own_gain_db=round(err_own, 2), error_per_block_db=per,
                                  gain_abs=abs(own), gain_arg_deg=float(np.degrees(np.angle(own))),
                                  pooled_top1pct_phase_p99_deg=round(float(np.percentile(pp, 99)), 3), pooled_top1pct_phase_max_deg=round(float(pp.max()), 2),
                                  image_coherence_5x5=pct(coh5, (0.1, 1, 50)))
        # interferometric comparison
        cx = {}
        dphi = {}
        for n in names:
            x1 = x[1][n].astype(np.complex128) * gains[(c, 1)]
            x2 = x[2][n].astype(np.complex128) * gains[(c, 2)]
            if c == 'pfa':      # a real gain leaves the constant phase; for the interferogram take the complex gain
                x1 *= np.exp(1j * np.angle(lsgain([x[1][n] for n in names], [ref[1][n] for n in names])))
                x2 *= np.exp(1j * np.angle(lsgain([x[2][n] for n in names], [ref[2][n] for n in names])))
            ifx = x1 * np.conj(x2)
            ifr = ref[1][n] * np.conj(ref[2][n])
            dphi[n] = {1: np.degrees(np.angle(ifx * np.conj(ifr))),
                       'e1': np.degrees(np.angle(x1 * np.conj(ref[1][n]))), 'e2': np.degrees(np.angle(x2 * np.conj(ref[2][n])))}
            cx[n] = {}
            for w in WINDOWS:
                gx, px = coherence(x1, x2, w)
                cx[n][w] = gx
                if w in (5, 9):
                    dphi[n][w] = np.degrees(np.angle(px * np.conj(cref[n][w][1])))
            del x1, x2, ifx, ifr
        for dom, sets in (('blocks', sets_b), ('regions', sets_r)):
            rc[dom] = {}
            for sname in sets[names[0]]:
                d = {}
                d['phase_change_single_look_deg'] = pct(np.abs(np.concatenate([dphi[n][1][sets[n][sname]] for n in names])))
                # do the two passes' phase errors repeat (and cancel) or add? rms of the interferometric change over the
                # rms that independent errors would give: 0 full cancellation, 1 independent, 1.41 opposite
                e1 = np.concatenate([dphi[n]['e1'][sets[n][sname]] for n in names])
                e2 = np.concatenate([dphi[n]['e2'][sets[n][sname]] for n in names])
                dd = np.concatenate([dphi[n][1][sets[n][sname]] for n in names])
                d['per_pass_phase_error_deg'] = dict(pass1=pct(np.abs(e1), (50, 99)), pass2=pct(np.abs(e2), (50, 99)))
                d['cancellation'] = dict(rms_ratio=round(float(np.sqrt(np.mean(dd ** 2)) / np.sqrt(np.mean(e1 ** 2) + np.mean(e2 ** 2))), 3),
                                         correlation=round(float(np.corrcoef(e1, e2)[0, 1]), 3))
                for w in (5, 9):
                    d[f'phase_change_{w}x{w}_deg'] = pct(np.abs(np.concatenate([dphi[n][w][sets[n][sname]] for n in names])))
                for w in WINDOWS:
                    dg = np.concatenate([(cx[n][w] - cref[n][w][0])[sets[n][sname]] for n in names])
                    d[f'coherence_change_{w}x{w}'] = dict(p0_1=round(float(np.percentile(dg, 0.1)), 5), p1=round(float(np.percentile(dg, 1)), 5),
                                                          p50=round(float(np.percentile(dg, 50)), 5), p99=round(float(np.percentile(dg, 99)), 5),
                                                          max_abs=round(float(np.abs(dg).max()), 4), mean=round(float(dg.mean()), 5))
                # processing phase against the pair's own noise, pixel by pixel (single look and 5 x 5)
                s1 = np.concatenate([sigma_of(tab, 1, cref[n][5][0][sets[n][sname]]) for n in names])
                a1 = np.abs(np.concatenate([dphi[n][1][sets[n][sname]] for n in names]))
                s5 = np.concatenate([sigma_of(tab, Leff[5], cref[n][5][0][sets[n][sname]]) for n in names])
                a5 = np.abs(np.concatenate([dphi[n][5][sets[n][sname]] for n in names]))
                d['ratio_to_pair_noise'] = dict(single_look=pct(a1 / s1, (50, 90, 99)), w5x5=pct(a5 / s5, (50, 90, 99)),
                                                single_look_fraction_above_noise=round(float(np.mean(a1 > s1)), 6),
                                                w5x5_fraction_above_noise=round(float(np.mean(a5 > s5)), 6))
                if sname.startswith('bright'):
                    sp = np.concatenate([scr_noise[n][sets[n][sname]] for n in names])
                    d['ratio_to_pair_noise']['single_look_vs_scr_noise'] = pct(a1 / sp, (50, 90, 99))
                    d['ratio_to_pair_noise']['single_look_fraction_above_scr_noise'] = round(float(np.mean(a1 > sp)), 6)
                    if dom == 'blocks':
                        out.setdefault('ccdf', dict(fraction=[float(v) for v in FRAC]))
                        out['ccdf'][f'pair_noise_scr/{sname}/single_look'] = ccdf(sp)
                rc[dom][sname] = d
                if dom == 'blocks' and sname in ('bright', 'distributed', 'bright_coherent', 'distributed_coherent'):
                    out.setdefault('ccdf', dict(fraction=[float(v) for v in FRAC]))
                    out['ccdf'][f'{c}/{sname}/single_look'] = ccdf(a1)
                    out['ccdf'][f'{c}/{sname}/5x5'] = ccdf(a5)
                    out['ccdf'][f'pair_noise/{sname}/single_look'] = ccdf(s1)
                    out['ccdf'][f'pair_noise/{sname}/5x5'] = ccdf(s5)
        res[c] = rc
        print(c, 'done', f'{time.time() - t0:.0f} s', {k: rc[f'pass{k}']['error_db'] for k in (1, 2)},
              rc['regions']['bright']['phase_change_single_look_deg'], flush=True)
        del X, x, cx, dphi
    out['configs'] = res

    # vendor grid of the first pass: the single-pass emulation against the TPU release images of the four regions
    crops = np.load(f'{STUDY}/results/release_0_4_1/fastsar/figs/panama_crops_v041.npz')
    rnames = ['locks', 'port', 'ships', 'corner']
    vend = {}
    cand = {f'local/{c}': (lambda n, c=c: np.load(f'{gpud}/pass1_vendor_{c}.npz')[n]) for c in ('cuda32', 'jax32', 'jaxbf16') if os.path.exists(f'{gpud}/pass1_vendor_{c}.npz')}
    for dev in ('tpu-v6e', 'tpu-v5e'):
        for img in ('ffbp_fp32_high_pallas2_direct', 'ffbp_fp32_fast_pallas2_direct'):
            cand[f'release/{dev}/{img}'] = (lambda n, dev=dev, img=img: crops[f'{n}/{dev}/{img}'])
    refc = {n: crops[f'{n}/ref'].astype(np.complex128) for n in rnames}
    thr = np.percentile(np.concatenate([np.abs(v).ravel() for v in refc.values()]), 99)
    for key, get in cand.items():
        pp, errs, coh = [], {}, []
        for n in rnames:
            xc = get(n).astype(np.complex128)
            gr = np.vdot(xc, refc[n]) / np.vdot(xc, xc)
            y = gr * xc
            errs[n] = round(10 * np.log10(np.sum(np.abs(y - refc[n]) ** 2) / np.sum(np.abs(refc[n]) ** 2)), 2)
            mm = np.abs(refc[n]) >= thr
            pp.append(np.degrees(np.abs(np.angle(y[mm] * np.conj(refc[n][mm])))))
            coh.append(coherence(y, refc[n], 5)[0][8:-8, 8:-8].ravel())
        pp = np.concatenate(pp)
        vend[key] = dict(region_error_db=errs, pooled_top1pct_phase_p99_deg=round(float(np.percentile(pp, 99)), 3),
                         pooled_top1pct_phase_max_deg=round(float(pp.max()), 2), coherence_5x5=pct(np.concatenate(coh), (0.1, 1, 50)))
    # the emulation against the TPU's own single-pass image, region by region
    if 'local/jaxbf16' in cand:
        vend['jaxbf16_vs_tpu_v6e_single_pass_db'] = {n: round(float(10 * np.log10(np.sum(np.abs(
            (lambda a, b: (np.vdot(a, b) / np.vdot(a, a)) * a - b)(cand['local/jaxbf16'](n).astype(np.complex128),
                                                                   crops[f'{n}/tpu-v6e/ffbp_fp32_fast_pallas2_direct'].astype(np.complex128))) ** 2)
            / np.sum(np.abs(refc[n]) ** 2))), 2) for n in rnames}
    out['vendor_grid_check'] = vend
    out['_meta']['seconds'] = time.time() - t0
    json.dump(out, open(outp, 'w'), indent=1)
    print('wrote', outp)


if __name__ == '__main__':
    main()
