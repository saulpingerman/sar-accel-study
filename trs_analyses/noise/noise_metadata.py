#!/usr/bin/env python3
"""Thermal noise, part 1: the thermal noise level each collection's metadata states, as a noise-equivalent
sigma zero (NESZ) and, where the image power is known locally, as noise power relative to the mean image power.

Sources (all read with FastSAR 0.4.1's own XML, CPHD and SICD readers):
  - CPHD XML blocks of the three Umbra collections and of the Capella spotlights of 2024 and 2025, from the study's
    header cache (data_local/header_cache_untrusted; one JSON line with the bucket key, then the XML block):
    Channel/Parameters/NoiseLevel (PNRef, BNRef) and TgtRefLevel (PTRef);
  - the local Capella sliding spotlight of 2022 (CPHD and SICD, data_local/v040_c03ss_20220930_untrusted);
  - Panama's SICD metadata (results/fastsar/panama_sicd.xml): Radiometric/NoiseLevel and RCSSFPoly;
  - the Capella STAC items (data_local/capella_stac_untrusted) and Umbra's METADATA.json of Panama (downloaded by the
    insar analysis), checked for noise fields.

NESZ from a CPHD (PTRef, PNRef, BNRef). With PN = PNRef / BNRef the noise power of a delay sample inside the receive
band (FastSAR's rgiqe._levels convention) and PTRef the per-sample power of a 1 m^2 point at the scene reference
point, an image formed from P x K samples with any windows w has noise power PN sum(w^2) / n^2 per pixel and, for
a distributed scene of slant-plane reflectivity beta0, a mean pixel power beta0 PTRef sum(w^2) / (n^2 dA), where dA
is the slant-plane spatial-frequency area per phase-history sample (Parseval). Hence
    NESZ_beta0 = PN dA / PTRef,
independent of the windows and of the image's scaling. dA = (2 df / c) (2 fc / c) dtheta, dtheta the in-plane angle
per pulse; for Panama it is computed exactly from the antenna positions and the image plane (panama.npz) and also
from the info file's aperture angle, the approximation used for Iowa. sigma0 = beta0 cos(slope angle), gamma0 =
sigma0 / sin(graze), the SICD conventions (sarpy's Radiometric derivation, which FastSAR's SICD writer follows).

NESZ from a SICD: NoisePoly (dB, ABSOLUTE) times the BetaZero scale factor, RCSSFPoly / slant-plane area of the
impulse response (sarpy's Grid.get_slant_plane_area: weighting factors over Row.ImpRespBW * Col.ImpRespBW) when the
SICD gives only RCSSFPoly; SigmaZeroSFPoly as written when it is given.

    FASTSAR_SRC=<clone at v0.4.1> python -I trs_analyses/noise/noise_metadata.py
"""
import datetime
import glob
import json
import os
import sys

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np                                                       # noqa: E402
import fastsar                                                           # noqa: E402
from fastsar import _xmlmeta, _cphdxml, _sicdxml, io                     # noqa: E402

C = 299792458.0
DATA = os.path.expandvars('$DATA')
REPO = os.path.expandvars('$STUDY')
OUT = f'{REPO}/results/trs_analyses/noise/noise_metadata.json'
CACHE = f'{DATA}/header_cache_untrusted'
HEADERS = {   # collection -> cached CPHD XML block (bucket key in the file's first line)
    'panama': '04e7de323c51530f.xml',      # 2023-07-18-02-30-32_UMBRA-04
    'melbourne': '3a869c7a6b5be01a.xml',   # 2023-02-08-11-51-12_UMBRA-04
    'iowa': '9e5c4a8ba341da44.xml',        # 2023-10-20-15-53-21_UMBRA-04
    'sp2024': 'd0c7802365cd09b1.xml',      # CAPELLA_C10_SP_CPHD_HH_20241004204250_20241004204257
    'sp2025': 'a4fa4906c53d9a94.xml',      # CAPELLA_C09_SP_CPHD_HH_20250303131729_20250303131735
}
SS2022 = f'{DATA}/v040_c03ss_20220930_untrusted'
SS2022_CPHD = f'{SS2022}/CAPELLA_C03_SS_CPHD_HH_20220930212640_20220930212652.cphd'
SS2022_SICD = f'{SS2022}/CAPELLA_C03_SS_SICD_HH_20220930212640_20220930212652.ntf'
STAC = {'sp2024': 'CAPELLA_C10_SP_CPHD_HH_20241004204250_20241004204257', 'sp2025': 'CAPELLA_C09_SP_CPHD_HH_20250303131729_20250303131735',
        'ss2022': 'CAPELLA_C03_SS_CPHD_HH_20220930212640_20220930212652', 'sm2021': 'CAPELLA_C03_SM_CPHD_HH_20211112205103_20211112205107',
        'sm2025': 'CAPELLA_C14_SM_CPHD_HH_20251208125808_20251208125824'}
NOISE_WORDS = ('nesz', 'noise', 'nes0', 'sigma0', 'calibration')


def db(x):
    return None if x is None else float(10 * np.log10(x))


def cphd_levels(meta):
    """(PTRef, PNRef, BNRef, FxNoiseProfile present) of channel 0 from parsed CPHD metadata."""
    par = meta.Channel.Parameters[0]
    t, n = getattr(par, 'TgtRefLevel', None), getattr(par, 'NoiseLevel', None)
    f = lambda v: None if v is None else float(v)
    return dict(PTRef=f(getattr(t, 'PTRef', None)), PNRef=f(getattr(n, 'PNRef', None)), BNRef=f(getattr(n, 'BNRef', None)),
                FxNoiseProfile=getattr(n, 'FxNoiseProfile', None) is not None)


def cached_cphd(name):
    raw = open(f'{CACHE}/{HEADERS[name]}', 'rb').read()
    first, xml = raw.split(b'\n', 1)
    key = json.loads(first)['key']
    m = _xmlmeta.parse(xml, _cphdxml.SPEC, 'CPHD XML block')
    coll = getattr(m, 'CollectionID', None)
    ch = m.Data.Channels[0]
    return dict(source=f'header cache {HEADERS[name]}', key=key, collector=str(getattr(coll, 'CollectorName', '')),
                core_name=str(getattr(coll, 'CoreName', '')), domain=str(m.Global.DomainType),
                signal_format=str(m.Data.SignalArrayFormat), vectors=int(ch.NumVectors), samples=int(ch.NumSamples),
                **cphd_levels(m))


def slope_from_plane(e1, e2):
    n = np.cross(np.asarray(e1, float), np.asarray(e2, float))
    return float(np.degrees(np.arccos(abs(n[2]) / np.linalg.norm(n))))


def dA_exact(npz):
    """Slant-plane spatial-frequency area per sample, exact over the aperture, from the antenna positions (relative
    to the scene reference point, local frame) and the image plane (e1 azimuth, e2 range)."""
    d = np.load(npz)
    ant, e1, e2 = d['ant'], d['e1'], d['e2']
    fmin, df, K = float(d['fmin']), float(d['df']), int(json.loads(str(d['info']))['samples'])
    u = ant / np.linalg.norm(ant, axis=1, keepdims=True)
    v = np.stack([u @ e1, u @ e2], 1)                       # LOS projected into the image plane
    dv = np.gradient(v, axis=0)                              # per pulse
    cross = np.abs(v[:, 0] * dv[:, 1] - v[:, 1] * dv[:, 0])
    fc = fmin + df * (K - 1) / 2.0
    return float(4 * fc * df / C ** 2 * cross.mean()), float(fc)


def dA_info(info):
    """The same from the info file: (2 df / c) (2 fc / c) aperture / (P - 1), the aperture the 3D angle between the
    first and last line of sight."""
    fc = info['f0'] + info['df'] * (info['samples'] - 1) / 2.0
    dth = np.radians(info['aperture_deg']) / (info['vectors'] - 1)
    return float(4 * fc * info['df'] / C ** 2 * dth), float(fc)


def nesz_cphd(lv, dA, slope_deg, graze_deg):
    if lv['PTRef'] is None or lv['PNRef'] is None:
        return None
    pn = lv['PNRef'] / (lv['BNRef'] or 1.0)
    b0 = pn * dA / lv['PTRef']
    s0 = b0 * np.cos(np.radians(slope_deg))
    return dict(noise_per_sample=pn, noise_per_sample_db=db(pn), dA_per_m2=dA, beta0_db=db(b0), sigma0_db=db(s0),
                gamma0_db=db(s0 / np.sin(np.radians(graze_deg))),
                beta0_db_if_PN_is_PNRef=db(lv['PNRef'] * dA / lv['PTRef']))


def poly2(c, x, y):
    c = np.asarray(c, float)
    return np.polynomial.polynomial.polyval2d(x, y, c)


def sicd_nesz(sm):
    """NESZ (beta0, sigma0, gamma0 dB) at the SCP from a SICD's Radiometric block, with how it was derived."""
    rad = getattr(sm, 'Radiometric', None)
    nl = getattr(rad, 'NoiseLevel', None)
    if nl is None or getattr(nl, 'NoisePoly', None) is None:
        return dict(available=False, note='no Radiometric/NoiseLevel')
    npoly = nl.NoisePoly.get_array()
    noise_db = float(npoly[0, 0])
    g = sm.Grid
    wf = []
    for ax in (g.Row, g.Col):
        w = getattr(ax, 'WgtFunct', None)
        if w is None:
            wf.append(1.0)
        else:
            a = np.asarray(w.get_array(), float)
            wf.append(1.0 + a.var() / a.mean() ** 2)
    area = wf[0] * wf[1] / (float(g.Row.ImpRespBW) * float(g.Col.ImpRespBW))
    slope, graze = float(sm.SCPCOA.SlopeAng), float(sm.SCPCOA.GrazeAng)
    sf = {}
    for k in ('RCSSFPoly', 'BetaZeroSFPoly', 'SigmaZeroSFPoly', 'GammaZeroSFPoly'):
        v = getattr(rad, k, None)
        sf[k] = None if v is None else float(v.get_array()[0, 0])
    if sf['BetaZeroSFPoly'] is None:
        b0sf, how = sf['RCSSFPoly'] / area, 'RCSSFPoly / slant-plane IPR area (sarpy rule)'
    else:
        b0sf, how = sf['BetaZeroSFPoly'], 'BetaZeroSFPoly as written'
    s0sf = sf['SigmaZeroSFPoly'] if sf['SigmaZeroSFPoly'] is not None else b0sf * np.cos(np.radians(slope))
    n = 10 ** (0.1 * noise_db)
    return dict(available=True, noise_type=str(nl.NoiseLevelType), noise_poly_shape=list(npoly.shape), noise_db_at_scp=noise_db,
                scale_factors_at_scp=sf, ipr_area_m2=area, weight_factors=wf, beta0_sf=b0sf, beta0_sf_from=how,
                slope_deg=slope, graze_deg=graze, beta0_db=db(n * b0sf), sigma0_db=db(n * s0sf),
                gamma0_db=db(n * s0sf / np.sin(np.radians(graze))))


def sicd_image_power(path, sm, boxes):
    """Mean pixel power of a SICD image and of boxes {name: (r0, r1, c0, c1)}, with the mean NoisePoly power over the
    same pixels (the NoisePoly evaluated on the image coordinates in metres from the SCP)."""
    pix, _ = io.read_sicd(path)
    rows, cols = int(sm.ImageData.NumRows), int(sm.ImageData.NumCols)
    r0s, c0s = int(sm.ImageData.SCPPixel.Row) - int(sm.ImageData.FirstRow), int(sm.ImageData.SCPPixel.Col) - int(sm.ImageData.FirstCol)
    rss, css = float(sm.Grid.Row.SS), float(sm.Grid.Col.SS)
    npoly = sm.Radiometric.NoiseLevel.NoisePoly.get_array()
    ycol = (np.arange(cols) - c0s) * css
    tot = dict(p=0.0, n=0.0, cnt=0)
    acc = {k: dict(p=0.0, n=0.0, cnt=0) for k in boxes}
    nonzero = 0
    B = 64
    mb = cols // B
    bsum = []
    for i in range(0, rows, 256):
        blk = np.asarray(pix[i:i + 256])
        if blk.ndim == 3:                                     # RE16I_IM16I: [rows, cols, 2]
            p = blk[..., 0].astype(np.float64) ** 2 + blk[..., 1].astype(np.float64) ** 2
        else:
            p = np.abs(blk.astype(np.complex128)) ** 2
        nb = p.shape[0] // B
        if nb:
            bsum.append(p[:nb * B, :mb * B].reshape(nb, B, mb, B).mean((1, 3)))
        xr = (np.arange(i, i + p.shape[0]) - r0s) * rss
        X, Y = np.meshgrid(xr, ycol, indexing='ij')
        nz = 10 ** (0.1 * poly2(npoly, X, Y))
        valid = p > 0
        nonzero += int(valid.sum())
        tot['p'] += float(p.sum()); tot['n'] += float(nz.sum()); tot['cnt'] += p.size
        for k, (a, b, c, d) in boxes.items():
            lo, hi = max(a, i), min(b, i + p.shape[0])
            if lo < hi:
                acc[k]['p'] += float(p[lo - i:hi - i, c:d].sum()); acc[k]['n'] += float(nz[lo - i:hi - i, c:d].sum())
                acc[k]['cnt'] += (hi - lo) * (d - c)
    out = dict(mean_power=tot['p'] / tot['cnt'], mean_noise=tot['n'] / tot['cnt'], pixels=tot['cnt'], nonzero_pixels=nonzero)
    out['noise_rel_mean_db'] = db(out['mean_noise'] / out['mean_power'])
    out['noise_rel_mean_nonzero_db'] = db(out['mean_noise'] / (tot['p'] / max(nonzero, 1)))
    bm = np.concatenate(bsum, 0)
    rel = 10 * np.log10(bm / out['mean_power'])
    out['blocks64_rel_mean_db'] = dict(min=float(rel.min()), p0_1=float(np.percentile(rel, 0.1)), p1=float(np.percentile(rel, 1)),
                                       p5=float(np.percentile(rel, 5)), p50=float(np.percentile(rel, 50)), count=int(rel.size),
                                       note='mean power of 64 x 64 pixel blocks of the vendor SICD over its mean power: the darkest '
                                            'blocks bound the noise from above')
    out['boxes'] = {k: dict(box=list(boxes[k]), mean_power=v['p'] / v['cnt'], mean_noise=v['n'] / v['cnt'],
                            noise_rel_mean_db=db(v['n'] / v['p'])) for k, v in acc.items()}
    return out


def stac_noise_fields(item):
    hits = glob.glob(f'{DATA}/capella_stac_untrusted/by-datetime/**/{item}/{item}.json', recursive=True)
    if not hits:
        return dict(found=False)
    d = json.load(open(hits[0]))
    keys = [k for k in d.get('properties', {}) if any(w in k.lower() for w in NOISE_WORDS)]
    return dict(found=True, path=os.path.relpath(hits[0], DATA), noise_fields=keys)


def main():
    res = dict(_meta=dict(script='trs_analyses/noise/noise_metadata.py', fastsar=fastsar.__version__, fastsar_src=os.environ['FASTSAR_SRC'],
                          device='CPU (workstation)', date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                          conventions='PN = PNRef / BNRef (FastSAR rgiqe._levels); NESZ_beta0 = PN dA / PTRef; sigma0 = beta0 cos(slope); '
                                      'gamma0 = sigma0 / sin(graze); SICD: NoisePoly x BetaZeroSF (RCSSF / IPR area when only RCSSFPoly is given)'),
               collections={})

    def read_info(s):
        txt = open(f'{REPO}/results/fastsar/{s}.info').read()
        return json.loads(txt[txt.index('{'):])

    # --- the three Umbra collections
    for s in ('panama', 'melbourne', 'iowa'):
        h = cached_cphd(s)
        inf = read_info(s)
        slope = slope_from_plane(inf['e1'], inf['e2'])
        dA_i, fc = dA_info(inf)
        c = dict(vendor='Umbra', cphd=h, info=dict(vectors=inf['vectors'], samples=inf['samples'], aperture_deg=inf['aperture_deg'],
                                                    graze_deg=inf['graze_deg'], slope_deg_from_plane=slope, fc_hz=fc))
        c['nesz_from_cphd_info_aperture'] = nesz_cphd(h, dA_i, slope, inf['graze_deg'])
        if s == 'panama':
            dA_e, fc_e = dA_exact(f'{DATA}/panama.npz')
            c['nesz_from_cphd'] = nesz_cphd(h, dA_e, slope, inf['graze_deg'])
            c['dA_exact_over_info'] = dA_e / dA_i
            sm = _sicdxml.read(f'{REPO}/results/fastsar/panama_sicd.xml')
            c['sicd'] = dict(source='results/fastsar/panama_sicd.xml (metadata only; the SICD image is not local)',
                             image_formation=str(sm.ImageFormation.ImageFormAlgo), **sicd_nesz(sm))
            c['slope_deg_sicd'] = float(sm.SCPCOA.SlopeAng)
            umeta = glob.glob(f'{DATA}/trs_analyses/insar/meta_untrusted/2023-07-18-02-30-32_UMBRA-04_METADATA.json')
            if umeta:
                txt = open(umeta[0]).read().lower()
                c['umbra_metadata_json'] = dict(path=os.path.relpath(umeta[0], DATA),
                                                noise_fields=[w for w in ('nesz', 'noise') if w in txt])
        else:
            c['nesz_from_cphd'] = c.pop('nesz_from_cphd_info_aperture')
            c['sicd'] = dict(available=False, note='the SICD of this collection is not on this machine')
        if c['nesz_from_cphd'] is None:
            c['note'] = 'the CPHD XML block states neither NoiseLevel nor TgtRefLevel; no SICD is local: no noise level from metadata'
        res['collections'][s] = c

    # --- Capella: the two spotlights (cached headers), the 2022 sliding spotlight (local CPHD and SICD), the stripmaps
    for s in ('sp2024', 'sp2025'):
        h = cached_cphd(s)
        res['collections'][s] = dict(vendor='Capella', cphd=h, stac=stac_noise_fields(STAC[s]),
                                     sicd=dict(available=False, note='the SICD of this collection is not on this machine'),
                                     note='the CPHD XML block states neither NoiseLevel nor TgtRefLevel; the STAC item has no noise field')
    r = fastsar.io._open_cphd(SS2022_CPHD)
    lv = cphd_levels(r.cphd_meta)
    sm = _sicdxml.read(SS2022_SICD)
    rows, cols = int(sm.ImageData.NumRows), int(sm.ImageData.NumCols)
    # the paper's three regions of this collection: 512 x 512 around (rows // 2, f cols), f = 0.25, 0.5, 0.75
    # (oss/modes_common.regions; the records' region centres, results/release_0_4_1/comparison/modes/all/*ss2022v041)
    boxes = {f'r{i}': (rows // 2 - 256, rows // 2 + 256, int(f * cols) - 256, int(f * cols) + 256) for i, f in enumerate((0.25, 0.5, 0.75))}
    c = dict(vendor='Capella', cphd=dict(source=os.path.relpath(SS2022_CPHD, DATA), domain=str(r.cphd_meta.Global.DomainType),
                                         signal_format=str(r.cphd_meta.Data.SignalArrayFormat), **lv),
             sicd=dict(source=os.path.relpath(SS2022_SICD, DATA), image_formation=str(sm.ImageFormation.ImageFormAlgo),
                       plane=str(sm.Grid.ImagePlane), rows=rows, cols=cols, pixel_type=str(sm.ImageData.PixelType), **sicd_nesz(sm)),
             stac=stac_noise_fields(STAC['ss2022']))
    c['sicd']['image_power'] = sicd_image_power(SS2022_SICD, sm, boxes)
    regs = {}
    for dev in ('css2022v041', 'gss2022v041', 'ass2022v041', 'hss2022v041', 'ss2022v041'):
        for f in glob.glob(f'{REPO}/results/release_0_4_1/comparison/modes/all/{dev}/fastsar_*.json'):
            d = json.load(open(f))
            regs[f'{dev}/{os.path.basename(f)}'] = {k: dict(error_db=v['error_db'], center=[v['center']['row'], v['center']['col']])
                                                     for k, v in d.get('regions', {}).items()}
    c['region_errors_float32_class'] = regs
    res['collections']['ss2022'] = c
    for s in ('sm2021', 'sm2025'):
        res['collections'][s] = dict(vendor='Capella', stac=stac_noise_fields(STAC[s]),
                                     note='neither the CPHD nor the SICD of this collection is on this machine; the STAC item has no noise field')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    for k, v in res['collections'].items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if kk in ('nesz_from_cphd', 'note')})[:400])
        if isinstance(v.get('sicd'), dict) and v['sicd'].get('available'):
            print('   sicd', {kk: v['sicd'][kk] for kk in ('beta0_db', 'sigma0_db', 'gamma0_db')})
            if 'image_power' in v['sicd']:
                ip = v['sicd']['image_power']
                print('   noise rel mean', ip['noise_rel_mean_db'], {kk: vv['noise_rel_mean_db'] for kk, vv in ip['boxes'].items()})
    print('wrote', OUT)


if __name__ == '__main__':
    main()
