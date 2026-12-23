"""Shared code of the pfacorr analysis: subimage polar format with FastSAR 0.4.1's released polar format, and the
paper's scoring of a Panama image against the float64 reference.

Subimage polar format (Doerry, SAND2007-0046, Sec. on subimage processing): the scene is split into K x K tiles;
each tile, widened by a margin, is formed by FastSAR's own polar format about the tile's center (the history is
re-referenced, motion compensated, to that center and the antenna positions are taken relative to it, so the
planar-wavefront approximation, the raster and the displacement correction are all about that center); the tiles'
central parts are mosaicked. The residual wavefront-curvature defocus of a scatterer grows as the square of its
distance from the point the image is formed about, so it falls roughly as the square of the tile size.

The polar format called per tile is fastsar.quick._pfa, the function form_image(algorithm='pfa') calls
(api._pfa_staged), with the same arguments except two: phase=, the per-pulse reference phase that the released
function applies itself (on a GPU inside its weighting kernel, so the re-referencing costs no extra pass), and a
scale fixed to the full picture's (form_image's scale depends on the picture's width through the 0.3.0 program's
transform length; a tile must keep the whole image's). check_public_api() compares one tile with the public
form_image(..., ref=...) path.

Nothing in FastSAR is edited. Runtime overrides used only by the floor diagnosis are in diag_floor.py.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.environ.get('FASTSAR_SRC', os.path.expandvars('$FASTSAR_SRC')))
import numpy as np                                    # noqa: E402
import fastsar                                        # noqa: E402
from fastsar import quick, pfa2, api                  # noqa: E402

C = 299792458.0
DATA = os.path.expandvars('$DATA/panama.npz')
REF = os.path.expandvars('$DATA/bp_numba_fp64.npy')
WORK = os.path.expandvars('$DATA/trs_analyses/pfacorr')
RESULTS = os.path.expandvars('$STUDY/results/trs_analyses/pfacorr')
REGIONS = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650), corner=(11400, 8000))   # post_v041.sh
SCORED = ('locks', 'port', 'ships')
RH = 512
BLOCK = 64
GRADE_PHASE_DEG, GRADE_AMP_DB = 2.3, 0.1


def load(data=DATA):
    z = np.load(data)
    d = dict(S=np.ascontiguousarray(z['S'], np.complex64), ant=np.asarray(z['ant'], np.float64), fmin=float(z['fmin']),
             df=float(z['df']), nx=int(z['nx']), ny=int(z['ny']), spx=float(z['spx']), spy=float(z['spy']),
             e1=np.asarray(z['e1'], np.float64), e2=np.asarray(z['e2'], np.float64))
    return d


_GEOMETRY = quick._geometry


def apply_overrides(lanczos=None, ov=None, pass_=None):
    """Runtime overrides of the released polar format's constants, for the floor diagnosis only (no file of FastSAR
    is changed): lanczos, the taps of the final read (quick.LANCZOS, 6; the host kernel takes up to 8); ov, the
    padding of the image transforms the final read samples (quick.OVERSAMPLE, 2, bound as _geometry's default);
    pass_, the part of a gated transform's period the stage kernels read (quick.PASS, 0.65). Host backend only:
    the CUDA kernels compile the tap counts in."""
    out = {}
    if lanczos is not None:
        quick.LANCZOS = int(lanczos)
        out['LANCZOS'] = int(lanczos)
    if ov is not None:
        quick._geometry = lambda *a, **k: _GEOMETRY(*a, **{**k, 'ov': int(ov)})
        out['OVERSAMPLE'] = int(ov)
    if pass_ is not None:
        quick.PASS = float(pass_)
        out['PASS'] = float(pass_)
    return out


def full_scale(d, guard=300.0):
    """form_image's scale factor for the full picture (api._pfa_staged: k |dts|), with dts of the full geometry
    (quick._geometry's definition)."""
    ant, e1, e2 = d['ant'], d['e1'], d['e2']
    P, K = d['S'].shape
    ur = float(-(ant[P // 2] / np.linalg.norm(ant[P // 2])) @ e2)
    nfx = pfa2._fft_size(d['nx'] + int(2 * guard / d['spx']))
    k = 4.0 * (d['fmin'] + (K // 2) * d['df']) * d['df'] * ur * ur * d['spx'] * d['spy'] * nfx / C ** 2
    r0 = np.linalg.norm(ant, axis=1)
    u = ant / r0[:, None]
    urp = -(u @ e2)
    t = (u @ e1) / urp
    place = quick._places(t)
    dts = (t[-1] - t[0]) / (int(place[-1]))
    return float(k * abs(dts))


def tiles(n, K, margin, clip=True):
    """K tiles along an axis of n pixels: (kept lo, kept hi, formed lo, formed hi)."""
    e = np.round(np.linspace(0, n, K + 1)).astype(int)
    out = []
    for a, b in zip(e[:-1], e[1:]):
        lo, hi = a - margin, b + margin
        if clip:
            lo, hi = max(0, lo), min(n, hi)
        out.append((int(a), int(b), int(lo), int(hi)))
    return out


def tile_center(d, lo_x, hi_x, lo_y, hi_y):
    """The point the formed window [lo, hi) is centered on, relative to the scene reference point (form_image puts
    pixel i at (i - n / 2) sp)."""
    cx = ((lo_x + hi_x) / 2.0 - d['nx'] / 2.0) * d['spx']
    cy = ((lo_y + hi_y) / 2.0 - d['ny'] / 2.0) * d['spy']
    return cx * d['e1'] + cy * d['e2']


def ref_phase(d, c):
    """(ph0, ph1) in cycles: io.rereference's phase exp(-4 pi j f_k dref / c) for dref = |ant| - |ant - c| (samples
    compensated to the scene reference point moved to c), as quick._pfa's phase= takes it."""
    ant = d['ant']
    dref = np.linalg.norm(ant, axis=1) - np.linalg.norm(ant - c, axis=1)
    return -2.0 * d['fmin'] * dref / C, -2.0 * d['df'] * dref / C


def pfa_tile(d, S, lo_x, hi_x, lo_y, hi_y, scale, backend='cpu', timing=None, info=None):
    """FastSAR's polar format of the window [lo_x, hi_x) x [lo_y, hi_y) of the scene grid, formed about the window's
    center -> complex64 [hi_x - lo_x, hi_y - lo_y] (a CuPy array on 'cuda'). S: the history referenced to the scene
    reference point (on 'cpu' a copy is handed over, since the released host path applies the phase in place)."""
    c = tile_center(d, lo_x, hi_x, lo_y, hi_y)
    ph = None if not np.any(c) else ref_phase(d, c)
    src = [S.copy()] if (backend == 'cpu' and ph is not None) else S
    return quick._pfa(src, d['ant'] - c, d['fmin'], d['df'], hi_x - lo_x, hi_y - lo_y, d['spx'], d['spy'], d['e1'], d['e2'],
                      correct=True, window=True, backend=backend, complex_image=True, timing=timing, info=info, warn=True,
                      support='union', scale=scale, layout='azimuth', phase=ph)


def subimage_pfa(d, K, margin=64, backend='cpu', clip=True, Kx=None, Ky=None, log=None):
    """The K x K subimage polar format of the scene -> (complex64 [nx, ny] host image, per-tile records)."""
    Kx, Ky = Kx or K, Ky or K
    scale = full_scale(d)
    out = np.empty((d['nx'], d['ny']), np.complex64)
    recs = []
    for (ax, bx, lx, hx) in tiles(d['nx'], Kx, margin, clip):
        for (ay, by, ly, hy) in tiles(d['ny'], Ky, margin, clip):
            timing, info = {}, {}
            img = pfa_tile(d, d['S'], lx, hx, ly, hy, scale, backend, timing, info)
            if type(img).__module__.startswith('cupy'):
                img = img.get()
            # a formed window may reach beyond the scene (clip=False): the kept part is inside it
            out[ax:bx, ay:by] = img[ax - lx:bx - lx, ay - ly:by - ly]
            recs.append(dict(kept=[ax, bx, ay, by], formed=[lx, hx, ly, hy], shift_px=info.get('shift_px'),
                             raster=info.get('raster'), fft=info.get('fft'),
                             seconds={k: round(v, 4) for k, v in timing.items() if isinstance(v, float)}))
            if log:
                log(f'tile x {ax}:{bx} y {ay}:{by} formed {hx - lx}x{hy - ly} shift {info.get("shift_px")} '
                    f'{sum(v for v in timing.values() if isinstance(v, float)):.2f} s')
            del img
    return out, recs


# ------------------------------------------------------------------------------------------------- scoring

_REFSTATS = os.path.join(WORK, 'ref_stats.npz')


def ref_stats():
    """Energy, median pixel power and 64-pixel block energies of the reference (cached)."""
    if os.path.exists(_REFSTATS):
        z = np.load(_REFSTATS)
        return float(z['E']), float(z['med']), z['Eb']
    ref = np.load(REF, mmap_mode='r')
    nx, ny = ref.shape
    mx, my = nx // BLOCK, ny // BLOCK
    E = 0.0
    pw = np.empty((nx, ny), np.float64)
    for i in range(0, nx, 1024):
        r = np.asarray(ref[i:i + 1024])
        pw[i:i + 1024] = r.real ** 2 + r.imag ** 2
    E = float(pw.sum())
    Eb = pw[:mx * BLOCK, :my * BLOCK].reshape(mx, BLOCK, my, BLOCK).sum((1, 3))
    med = float(np.median(pw))
    del pw
    os.makedirs(WORK, exist_ok=True)
    np.savez(_REFSTATS, E=E, med=med, Eb=Eb)
    return E, med, Eb


def _rings(eb, Eb, nx, ny):
    mx, my = Eb.shape
    rr = np.maximum(np.abs((np.arange(mx) * BLOCK + BLOCK / 2.0 - nx / 2.0) / (nx / 2.0))[:, None],
                    np.abs((np.arange(my) * BLOCK + BLOCK / 2.0 - ny / 2.0) / (ny / 2.0))[None, :])
    return [float(10 * np.log10(eb[(rr >= lo) & (rr < hi)].sum() / Eb[(rr >= lo) & (rr < hi)].sum()))
            for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01))]


def score(img, full=True, blockmap=None):
    """The paper's statistics of a Panama image [nx, ny] against the reference (metrics.py, oss/region_errors.py,
    oss/pfa031_crops.py): whole-image error with polar format's real energy-matching gain (the paper's) and with a
    complex least-squares gain; ring errors (four rectangular rings of 64-pixel blocks) with each gain and with each
    ring's own complex gain; region errors (one complex gain per region) and their pooled value over the three scored
    regions; the amplitude statistic (99th percentile over the brighter half of the reference's pixels, real gain);
    the phase statistic (99th percentile over the brightest 1% of each region's reference pixels, pooled over the
    four regions, real gain per region after the whole-image real gain); and the grade."""
    ref = np.load(REF, mmap_mode='r')
    nx, ny = ref.shape
    E, med, Eb = ref_stats()
    mx, my = Eb.shape
    CH = 1024
    # pass 1: the gains
    et, cr = 0.0, 0.0 + 0.0j
    for i in range(0, nx, CH):
        r = np.asarray(ref[i:i + CH])
        t = img[i:i + CH].astype(np.complex128)
        et += float(np.vdot(t, t).real)
        cr += complex(np.vdot(t, r))
    g_real = math.sqrt(E / et)
    g_cplx = cr / et
    out = dict(gain_real=g_real, gain_complex=[g_cplx.real, g_cplx.imag],
               gain_complex_over_real_db=float(20 * np.log10(abs(g_cplx) / g_real)), gain_complex_phase_deg=float(np.degrees(np.angle(g_cplx))))
    if full:
        # pass 2: differences, blocks, amplitude and phase over the brighter half
        ebr = np.zeros((mx, my))
        ebc = np.zeros((mx, my))
        crb = np.zeros((mx, my), np.complex128)          # per-block cross products for each ring's own gain
        etb = np.zeros((mx, my))
        dr = dc = 0.0
        amps, phs = [], []
        for i in range(0, nx, CH):
            r = np.asarray(ref[i:i + CH])
            t = img[i:i + CH].astype(np.complex128)
            tr = t * g_real
            d1 = np.abs(tr - r) ** 2
            d2 = np.abs(t * g_cplx - r) ** 2
            dr += float(d1.sum())
            dc += float(d2.sum())
            n = r.shape[0]
            mb = min(n, mx * BLOCK - i) // BLOCK if i < mx * BLOCK else 0
            if mb > 0:
                sl = slice(0, mb * BLOCK)
                b0 = i // BLOCK
                ebr[b0:b0 + mb] = d1[sl, :my * BLOCK].reshape(mb, BLOCK, my, BLOCK).sum((1, 3))
                ebc[b0:b0 + mb] = d2[sl, :my * BLOCK].reshape(mb, BLOCK, my, BLOCK).sum((1, 3))
                crb[b0:b0 + mb] = (np.conj(t[sl, :my * BLOCK]) * r[sl, :my * BLOCK]).reshape(mb, BLOCK, my, BLOCK).sum((1, 3))
                etb[b0:b0 + mb] = (np.abs(t[sl, :my * BLOCK]) ** 2).reshape(mb, BLOCK, my, BLOCK).sum((1, 3))
            pw = r.real ** 2 + r.imag ** 2
            m = pw >= med
            amps.append(np.abs(20 * np.log10(np.maximum(np.abs(tr[m]), 1e-300) / np.sqrt(pw[m]))).astype(np.float32))
            phs.append(np.abs(np.degrees(np.angle(tr[m] * np.conj(r[m])))).astype(np.float32))
            del r, t, tr, d1, d2, pw, m
        amps = np.concatenate(amps)
        phs = np.concatenate(phs)
        out['err_db'] = float(10 * np.log10(dr / E))
        out['err_complex_gain_db'] = float(10 * np.log10(dc / E))
        out['rings'] = _rings(ebr, Eb, nx, ny)
        out['rings_complex_gain'] = _rings(ebc, Eb, nx, ny)
        # each ring with its own complex gain: sum |g t - r|^2 = Er - |cr|^2 / et over the ring
        rr = np.maximum(np.abs((np.arange(mx) * BLOCK + BLOCK / 2.0 - nx / 2.0) / (nx / 2.0))[:, None],
                        np.abs((np.arange(my) * BLOCK + BLOCK / 2.0 - ny / 2.0) / (ny / 2.0))[None, :])
        own = []
        for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
            m = (rr >= lo) & (rr < hi)
            er_, c_, t_ = Eb[m].sum(), crb[m].sum(), etb[m].sum()
            own.append(float(10 * np.log10(max(er_ - abs(c_) ** 2 / t_, 1e-300) / er_)))
        out['rings_own_complex_gain'] = own
        if blockmap:                                     # 64-pixel block maps: difference energy (real gain), reference energy
            os.makedirs(os.path.dirname(blockmap), exist_ok=True)
            np.savez_compressed(blockmap, diff=ebr.astype(np.float32), ref=Eb.astype(np.float32))
        out['amp_db'] = {k: float(v) for k, v in zip(('p50', 'p99', 'p999', 'max'), np.percentile(amps, [50, 99, 99.9, 100]))}
        out['phase_bright_half_deg'] = {k: float(v) for k, v in zip(('p50', 'p99', 'p999', 'max'), np.percentile(phs, [50, 99, 99.9, 100]))}
        del amps, phs
    # regions: one complex gain per region; the phase statistic as oss/pfa031_crops.py computes it
    reg, ph, am, phc = {}, [], [], []
    Ereg = {}
    for name, (i0, j0) in REGIONS.items():
        r = np.asarray(ref[i0:i0 + RH, j0:j0 + RH]).astype(np.complex64).astype(np.complex128)
        rraw = np.asarray(ref[i0:i0 + RH, j0:j0 + RH])
        x = img[i0:i0 + RH, j0:j0 + RH].astype(np.complex128)
        g = np.vdot(x, rraw) / np.vdot(x, x)
        Ereg[name] = float(np.sum(np.abs(rraw) ** 2))
        reg[name] = float(10 * np.log10(np.sum(np.abs(g * x - rraw) ** 2) / Ereg[name]))
        xc = (x * g_real).astype(np.complex64).astype(np.complex128)
        gg = np.real(np.vdot(xc, r)) / np.real(np.vdot(xc, xc))
        y, a = gg * xc, np.abs(r)
        m = a >= np.percentile(a, 99)
        ph.append(np.degrees(np.abs(np.angle(y[m] * np.conj(r[m])))))
        am.append(np.abs(20 * np.log10(np.abs(y[m]) / a[m])))
        gc = np.vdot(xc, r) / np.vdot(xc, xc)
        phc.append(np.degrees(np.abs(np.angle((gc * xc)[m] * np.conj(r[m])))))
    ph, am, phc = np.concatenate(ph), np.concatenate(am), np.concatenate(phc)
    out['regions'] = reg
    out['regions_pooled_scored_db'] = float(10 * np.log10(sum(10 ** (reg[n] / 10) * Ereg[n] for n in SCORED) / sum(Ereg[n] for n in SCORED)))
    out['phase_stat'] = dict(p99_deg=float(np.percentile(ph, 99)), max_deg=float(ph.max()), amp_p99_db=float(np.percentile(am, 99)),
                             p99_deg_complex_region_gain=float(np.percentile(phc, 99)), n=int(ph.size))
    if full:
        p99a = out['amp_db']['p99']
        p99p = out['phase_stat']['p99_deg']
        out['grade'] = 1 if (p99p < GRADE_PHASE_DEG and p99a <= GRADE_AMP_DB) else (2 if p99p < GRADE_PHASE_DEG else 3)
        out['passes'] = dict(phase=bool(p99p < GRADE_PHASE_DEG), amplitude=bool(p99a <= GRADE_AMP_DB))
    return out


def meta(**kw):
    import datetime
    import platform
    m = dict(fastsar_version=fastsar.__version__, fastsar_src=os.environ.get('FASTSAR_SRC'), host=platform.node(),
             date_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
             reference='data_local/bp_numba_fp64.npy (float64 exact backprojection, 16x linear)', data='data_local/panama.npz')
    m.update(kw)
    return m


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=1)
