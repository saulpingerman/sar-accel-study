#!/usr/bin/env python3
"""Tables and numbers of both papers from the records: writes paper/gen/*.tex and paper/numbers.json, which
the build of the paper for IEEE Transactions on Radar Systems (paper/trs) reads, then splices them into paper.src.tex (the
arXiv version, arXiv:2610.33932v2) and runs pdflatex.

  python3 paper/build.py                          (from the repository root) FastSAR 0.4.1, the T-RS paper's records
  PAPER_RECORDS=0.1.7 python3 paper/build.py      FastSAR 0.1.7, the arXiv version's records
"""
import math
import glob
import json
import os
import re
import subprocess
import sys

R = 'results/fastsar'
OUT = 'paper'
# results/fastsar holds the FastSAR 0.1.7 records of the arXiv version and the files that do not depend on the release
# (the reference, geometry, profiles, truth64); a newer release's records are read in place of a file of the same name
# there:
# - PAPER_RECORDS=0.4.1 (the default): results/release_0_4_1 for the Umbra collections (timing, metrics, region scores,
#   bright-scatterer statistics) and the Capella collections (tags *v041), with results/release_0_3_1 for the
#   polar-format statistics and region scores, whose images 0.4.1 left bit for bit unchanged;
# - PAPER_RECORDS=0.1.7: the 0.1.7 records alone. The prices below are those of December 2026, so the dollar figures
#   differ slightly from the arXiv version's, which used October's.
RECORDS = os.environ.get('PAPER_RECORDS', '0.4.1')
if RECORDS not in ('0.4.1', '0.1.7'):
    raise SystemExit(f'PAPER_RECORDS={RECORDS}: 0.4.1 or 0.1.7')
RELEASES = {'0.4.1': ['results/release_0_4_1', 'results/release_0_3_1'], '0.1.7': []}[RECORDS]   # newest first
OVER = [f'{d}/fastsar' for d in RELEASES]
QUALITY_OVER = [f'{d}/quality' for d in RELEASES]
# region errors against exact backprojection laid over truth64/score_truth64.json for the images a release changed
# (score_truth64), oldest first
TRUTH_PROXIES = {'0.4.1': ['results/release_0_3_1/pfa_truth_proxy_v031.json', 'results/release_0_4_1/fastsar/truth_proxy_v041.json'],
                 '0.1.7': []}[RECORDS]


def rp(rel):
    """Path of a record under results/fastsar, taken from the newest release that has it."""
    for d in OVER:
        if os.path.exists(f'{d}/{rel}'):
            return f'{d}/{rel}'
    return f'{R}/{rel}'


def rglob(pat):
    """Records matching pat (relative to results/fastsar), each name from the newest release that has it."""
    found = {}
    for d in [R] + OVER[::-1]:
        for f in glob.glob(f'{d}/{pat}'):
            found[os.path.relpath(f, d)] = f
    return [found[k] for k in sorted(found)]


def bright_scatterers():
    """Bright-scatterer statistics (oss/bright_scatterer_errors.py) with the entries of the newer releases, oldest
    first: the polar-format entries of 0.3.1 replace every older polar-format entry (a device whose newer image was
    not scored, the A100 and H100, has none), and those of 0.4.1 (oss/v041_crops.py) replace the entries of the
    images 0.4.0 changed (the TPUs' factorized images and the CPU's)."""
    p = os.path.join(os.path.dirname(R), 'quality', 'bright_scatterers.json')
    b = json.load(open(p)) if os.path.exists(p) else {}
    for d in QUALITY_OVER[::-1]:
        q = f'{d}/bright_scatterers_pfa.json'
        if os.path.exists(q):
            new = {k: v for k, v in json.load(open(q)).items() if not k.startswith('_')}
            b = {k: v for k, v in b.items() if 'pfa' not in k}
            b.update(new)
        q = f'{d}/bright_scatterers_v041.json'
        if os.path.exists(q):
            b.update({k: v for k, v in json.load(open(q)).items() if not k.startswith('_')})
    return b
PRICE = {'tpu-v5e': 1.200, 'tpu-v6e': 2.700, 'gpu-l4': 0.707, 'cpu-c4d16': 0.996, 'gpu-a100': 5.069, 'gpu-h100': 11.061}   # on demand, us-central1, Cloud Billing Catalog in force 2026-12-14 (results/trs_analyses/cloud/prices_of_record.json): machine-type components and bundled local SSD
DEV = {'tpu-v5e': 'TPU v5e', 'tpu-v6e': 'TPU v6e', 'gpu-l4': 'L4', 'cpu-c4d16': 'CPU', 'gpu-a100': 'A100', 'gpu-h100': 'H100'}
SCENE = {'panama': 'Panama Canal', 'melbourne': 'Melbourne', 'iowa': 'Iowa farmland'}
num = {}
gen = {}



def order_bibliography(tex):
    """The bibliography in order of first citation over the whole document (appendices included), as IEEE style
    numbers it; an entry never cited is an error."""
    a, rest = tex.split(r'\begin{thebibliography}', 1)
    head, rest = rest.split('\n', 1)
    bib, b = rest.split(r'\end{thebibliography}', 1)
    order = []
    for part in (a, b):
        for m in re.finditer(r'\\cite\{([^}]*)\}', part):
            for k in m.group(1).split(','):
                if k.strip() not in order:
                    order.append(k.strip())
    items = {m.group(1): m.group(0).rstrip() for m in re.finditer(r'\\bibitem\{([^}]*)\}.*?(?=\\bibitem\{|\Z)', bib, re.S)}
    unused, unknown = [k for k in items if k not in order], [k for k in order if k not in items]
    if unused or unknown:
        raise SystemExit(f'bibliography: uncited {unused}, undefined {unknown}')
    return a + r'\begin{thebibliography}' + head + '\n' + '\n'.join(items[k] for k in order) + '\n' + r'\end{thebibliography}' + b

def fmt(v, d=1):
    return '--' if v is None else f'{v:.{d}f}'


def db(v, d=1):
    """A signed decibel value for a table cell, with a true minus sign."""
    return f'${v:.{d}f}$'


def load_metrics():
    """One record per scene; per-device files (<scene>_<label>_metrics.json) are merged."""
    m = {}
    for f in rglob('*_metrics.json'):
        s = os.path.basename(f).split('_')[0]
        d = json.load(open(f))
        if s in m:
            m[s]['rows'] += d['rows']
        else:
            m[s] = d
    return m


STALE = {('tpu-v5e', 'pfa/fp32'), ('tpu-v5e', 'pfa/fp32_fast'), ('tpu-v5e', 'pfa/fp32_corr')}


def rows_of(m, scene):
    """Metrics rows by (label, tag); rows from images of superseded runs are dropped."""
    out = {}
    for r in m.get(scene, {}).get('rows', []):
        if r.get('bad') or (r['label'], r['tag']) in STALE:
            continue
        out[(r['label'], r['tag'])] = r
    return out


def config_name(tag, lab=''):
    """Human name of a timed configuration: (algorithm, arithmetic). The JAX precision policies mean different
    things per device: the default precision of float32 operands is a single bfloat16 pass on a TPU and full
    float32 on the L4 (TF32 disabled)."""
    alg, rest = tag.split('/', 1)
    parts = rest.split('_')
    a = {'bp': 'Exact BP', 'ffbp': 'Factorized BP', 'pfa': 'Polar format'}[alg]
    if alg == 'bp':
        return a, {'cubic': r'cubic interpolation, $8\times$ oversampled', 'linear': r'linear interpolation, $8\times$ oversampled',
                   'linear_ov16': r'linear interpolation, $16\times$ oversampled'}[rest]
    pol = parts[0] + ('_' + parts[1] if len(parts) > 1 and parts[1] in ('fast', 'high', 'mm') else '')
    tpu = lab.startswith('tpu')
    # the TPU kernels are named in parallel with 'float32, CUDA kernels': '<passes> bfloat16, TPU kernels'
    words = {'conv': 'conv. filters', 'taps': 'tap sums' if alg == 'ffbp' else 'gather', 'direct': 'direct ramps', 'pad256': 'padded',
             'pallas': 'fused level kernel (v1)', 'pallas2': 'TPU kernels' if tpu else 'fused kernels', 'xlafinal': 'XLA final stage', 'final1': 'direct-trig final', 'cuda': 'CUDA kernels', 'cpp': 'C++ kernels'}
    extra = [words[x] for x in parts if x in words and not (x == 'direct' and 'pallas2' in parts)]   # the kernels build their own ramps
    if alg == 'pfa' and RECORDS == '0.4.1':
        # since 0.3.1 polar format runs the stages of the quick look on every backend (C++ on the CPU, CUDA kernels on
        # the GPUs, compiled float32 programs on the TPUs; FastSAR docs/algorithms.md); with backend='auto' a TPU VM
        # forms it on the host's cores (tag suffix _auto)
        return a, 'float32 stages' + (', host CPU' if 'auto' in parts else '')
    if alg == 'pfa':
        base = {'fp32': 'float32', 'fp32_fast': 'single-pass product' if tpu else 'TF32 product', 'f16': 'float16 product'}.get(pol, pol)
    else:
        base = {'fp64': 'float64', 'fp32': 'six-pass bfloat16' if tpu else 'float32', 'fp32_high': 'three-pass bfloat16',
                'fp32_fast': 'single-pass bfloat16' if tpu else 'TF32 products',
                'bf16_mm': 'single-pass, bfloat16 storage', 'f16': ('float16 throughout' if 'cuda' in parts else 'float16 products'), 'f16tc': 'float32, float16 final stage'}.get(pol, pol)
    if alg == 'ffbp' and not ({'cuda', 'cpp', 'pallas', 'pallas2'} & set(parts)):
        extra.append('JAX program')
    return a, base + (', ' + ', '.join(extra) if extra else '')


def gen_power(num):
    """Energy per Panama image: measured on the L4, bounded from design power on the TPUs, estimated on the CPU."""
    def need(k):
        if k not in num:
            raise SystemExit(f'power table: number {k} missing')
        return num[k]
    rows = [('L4', r'Exact BP, cubic interpolation, $8\times$ oversampled', 'measured', need('pw.l4.bp.w'), need('t.panama.gpu-l4.bp.cubic.s'), need('pw.l4.bp.kj')),
            ('L4', 'Factorized BP, float16 throughout, CUDA kernels', 'measured', need('pw.l4.ffbp.w'), need('t.panama.gpu-l4.ffbp.f16_cuda.s'), need('pw.l4.ffbp.kj')),
            ('L4', 'Factorized BP, float32, CUDA kernels', 'measured', need('pw.l4.ffbp32.w'), need('t.panama.gpu-l4.ffbp.fp32_cuda.s'), need('pw.l4.ffbp32.kj')),
            ('TPU v5e', 'Factorized BP, single-pass bfloat16, TPU kernels', 'third-party design power', '120 to 200', need('t.panama.tpu-v5e.ffbp.fp32_fast_pallas2_direct.s'), f"{need('pw.v5e.lo')} to {need('pw.v5e.hi')}"),
            ('TPU v5e', 'Factorized BP, three-pass bfloat16, TPU kernels', 'third-party design power', '120 to 200', need('t.panama.tpu-v5e.ffbp.fp32_high_pallas2_direct.s'), f"{need('pw.v5e.3.lo')} to {need('pw.v5e.3.hi')}"),
            ('TPU v6e', 'Factorized BP, single-pass bfloat16, TPU kernels', 'third-party design power', '200 to 350', need('t.panama.tpu-v6e.ffbp.fp32_fast_pallas2_direct.s'), f"{need('pw.v6e.lo')} to {need('pw.v6e.hi')}"),
            ('TPU v6e', 'Factorized BP, three-pass bfloat16, TPU kernels', 'third-party design power', '200 to 350', need('t.panama.tpu-v6e.ffbp.fp32_high_pallas2_direct.s'), f"{need('pw.v6e.3.lo')} to {need('pw.v6e.3.hi')}"),
            ('CPU', 'Factorized BP, float32, C++ kernels', 'pro-rata estimate', f"25 at {need('pw.cpu.occ')}\\%", need('t.panama.cpu-c4d16.ffbp.fp32_cpp.s'), need('pw.cpu.kj'))]
    out = [r'\begin{table}[tbp]', r'\centering',
           r'\caption{The L4\textquoteright s factorized configurations use the least energy per image in the table, %s to %s~kJ against at least %s~kJ on the other devices; the TPU figures are estimates from design-power bands that span a factor of 1.7 to 1.8. '
           r'Energy per Panama image for the processor alone over the single-image time: the power basis of each device and the energy of its configurations in Table~\ref{tab:cost}. Derivation in Appendix~\ref{app:protocol}.}' % (need('pw.l4.ffbp.kj'), need('pw.l4.ffbp32.kj'), min(need('pw.cpu.kj'), need('pw.v5e.lo'), key=float)),
           r'\label{tab:power}', r'\small', r'\setlength{\tabcolsep}{4pt}', r'\resizebox{\textwidth}{!}{\begin{tabular}{lllrrr}', r'\toprule',
           r'Device & Configuration & Basis & Power (W) & Time (s) & Energy (kJ) \\', r'\midrule']
    out += [' & '.join(r) + r' \\' for r in rows]
    out += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    return out


def gen_kernels():
    """The JAX program, the profiled kernels and the released library on the Panama image, per device: device time of
    the JAX program and of the kernels (results/fastsar/kernels.json; the transfers to and from the device are the same
    for both and cancel), and the released library's host-memory-to-host-memory time from the timing files. The
    build-by-build ladder behind these rows is in the repository (results/fastsar/kernels.json)."""
    p = f'{R}/kernels.json'
    if not os.path.exists(p):
        return []
    k = json.load(open(p))
    base = {}
    for f in rglob('timing/panama_*.json'):
        lab = os.path.basename(f)[7:-5]
        base[lab] = json.load(open(f))

    def dev(lab, sess, tag):               # device time of one configuration in one development session
        return ((k.get(lab, {}).get(sess, {}).get(tag) or {}).get('run_s')) if tag else None

    def host(lab, tag):                    # the released library, host memory to host memory
        return ((base.get(lab, {}).get(tag) or {}).get('run_s')) if tag else None
    # per device: (JAX program 16-bit, JAX program float32-class), (kernels 16-bit, kernels float32-class), (released 16-bit, released float32-class).
    # The JAX program is timed on the accelerators in the session of the first kernel build; on the CPU it is the released
    # library's own JAX program (no transfers there). The kernels are the profiled build of Table S4 (bounds.json): the
    # last TPU build, the last float32 CUDA build (its float16 build was timed in a later session) and the released C++ build.
    SRC = {'tpu-v6e': ((dev('tpu-v6e', 'pallas', 'ffbp/fp32_fast_direct'), dev('tpu-v6e', 'pallas', 'ffbp/fp32_high_direct')),
                       (dev('tpu-v6e', 'pallas8', 'ffbp/fp32_fast_pallas2_direct'), dev('tpu-v6e', 'pallas8', 'ffbp/fp32_high_pallas2_direct')),
                       (host('tpu-v6e', 'ffbp/fp32_fast_pallas2_direct'), host('tpu-v6e', 'ffbp/fp32_high_pallas2_direct'))),
           'tpu-v5e': ((dev('tpu-v5e', 'pallas', 'ffbp/fp32_fast_direct'), dev('tpu-v5e', 'pallas', 'ffbp/fp32_high_direct')),
                       (dev('tpu-v5e', 'pallas8', 'ffbp/fp32_fast_pallas2_direct'), dev('tpu-v5e', 'pallas8', 'ffbp/fp32_high_pallas2_direct')),
                       (host('tpu-v5e', 'ffbp/fp32_fast_pallas2_direct'), host('tpu-v5e', 'ffbp/fp32_high_pallas2_direct'))),
           'gpu-l4': ((dev('gpu-l4', 'cuda5', 'ffbp/f16_conv'), dev('gpu-l4', 'cuda5', 'ffbp/fp32_conv')),
                      (dev('gpu-l4', 'cuda7', 'ffbp/f16_cuda'), dev('gpu-l4', 'cuda6', 'ffbp/fp32_cuda')),
                      (host('gpu-l4', 'ffbp/f16_cuda'), host('gpu-l4', 'ffbp/fp32_cuda'))),
           'cpu-c4d16': ((None, host('cpu-c4d16', 'ffbp/fp32')),
                         (None, dev('cpu-c4d16', 'cpp4', 'ffbp/fp32_cpp')),
                         (None, host('cpu-c4d16', 'ffbp/fp32_cpp')))}
    KEY = {'tpu-v6e': 'v6e', 'tpu-v5e': 'v5e', 'gpu-l4': 'l4', 'cpu-c4d16': 'cpu'}
    ROWS = ('JAX program', 'Profiled kernels', 'Released library, host memory to host memory')

    def cell(v):
        return fmt(v, 2) if v is not None else '--'
    out = [r'\begin{table}[tbp]', r'\centering',
           '',                                   # the caption, written once the gains are known (below)
           r'\label{tab:kernels}', r'\small', r'\resizebox{\textwidth}{!}{\begin{tabular}{llrr}', r'\toprule', r'Device & Build & 16-bit (s) & float32-class (s) \\', r'\midrule']
    gains = []                                   # float32-class device time of the JAX program over that of the profiled kernels
    for lab in ('tpu-v6e', 'tpu-v5e', 'gpu-l4', 'cpu-c4d16'):
        rows = SRC[lab]
        if all(v is None for r in rows for v in r):
            continue
        for i, (name, (v16, v32)) in enumerate(zip(ROWS, rows)):
            out.append(f"{DEV[lab] if i == 0 else ''} & {name} & {cell(v16)} & {cell(v32)} \\\\")
        out.append(r'\midrule')
        jax32, kern32 = rows[0][1], rows[1][1]
        if jax32 and kern32:
            g = jax32 / kern32
            gains.append(g)
            key = KEY[lab]
            num[f'kt.{key}.gain'] = f'{g:.0f}' if g >= 10 else f'{g:.1f}'
            num[f'kt.{key}.jax.32.s'] = fmt(jax32, 2)
            num[f'kt.{key}.kern.32.s'] = fmt(kern32, 2)
    out[-1] = r'\bottomrule'
    lo, hi = (min(gains), max(gains)) if gains else (float('nan'), float('nan'))
    num['kt.gain.lo'], num['kt.gain.hi'] = f'{lo:.1f}', f'{hi:.0f}'
    out[2] = (r'\caption{Fusing the stages and removing per-sample sines account for most of the %.1f to %.0f times gain over the JAX program. '
              r'Device time per Panama image of the JAX program and of the profiled kernels (the build of Table~\ref{tab:bounds}; host time on the CPU, which has no transfers), and the released '
              r'library\textquoteright s time from host memory to host memory (Table~\ref{tab:cost}).}' % (lo, hi))
    out += [r'\end{tabular}}',
            r'\par\vspace{3pt}\parbox{\textwidth}{\footnotesize 16-bit means single-pass bfloat16 on the TPUs and float16 throughout on the L4; float32-class as defined in Section~\ref{sec:fastsar}. '
            r'Device times were recorded in the development sessions and exclude the transfers and the per-collection host work, which the released library\textquoteright s time includes; the last row of each device is therefore not directly comparable with the two above it. '
            r'The L4\textquoteright s float16 kernels were timed in a separate session from its profiled float32 kernels. '
            r'The build-by-build record behind these rows, with the profiles, is in the repository (\texttt{results/fastsar/kernels.json}).}',
            r'\end{table}']
    return out



# Other collections and modes (Section 5.4): the run of record per collection and device, host memory to host
# memory; a MemoryWarning fallback is shown with an asterisk; results/comparison/modes/all/<tag>/ (synced from the bucket)
MODES = [('sp2024', 'Spotlight, 2024'), ('sp2025', 'Spotlight, 2025'), ('ss2022', 'Sliding spotlight, 2022'),
         ('sm2021', 'Stripmap, 2021'), ('sm2025', 'Stripmap, 2025')]
MODES_SFX = {'0.4.1': 'v041', '0.1.7': 'V'}[RECORDS]
MODES_RECORD = {          # collection -> device -> (tag, hourly price of the instance used): c4d-highmem-16, g2-standard-32,
    # a2-ultragpu-1g, a3-highgpu-1g, v6e-1; every record at release 0.4.1 (tags ending in v041; cloud/r041/queue_*_v041.sh;
    # the first record of each tag), or at 0.1.7 with PAPER_RECORDS=0.1.7 (tags ending in V); the spotlights timed as the
    # shorter of two warm calls, the mosaics on their second call
    k: {'cpu': (f'c{k}{MODES_SFX}', 0.996), 'cuda': ((f'g16{k}', 1.147) if RECORDS == '0.4.1' else (f'g{k}{MODES_SFX}', 1.734)), 'a100': (f'a{k}{MODES_SFX}', 5.069), 'h100': (f'h{k}{MODES_SFX}', 11.061), 'tpu': (f'{k}{MODES_SFX}', 2.70)}
    for k in ('sp2024', 'sp2025', 'ss2022', 'sm2021', 'sm2025')}
MODES_ISCE3 = {'sp2024': 'sp2024e', 'sp2025': 'sp2025e', 'ss2022': 'ss2022ib', 'sm2021': 'sm2021e', 'sm2025': 'sm2025e'}
MODES_GRDL = {'sp2024': ('sp2024', 'pfa'), 'sp2025': ('sp2025', 'pfa'), 'sm2021': ('sm2021g', 'rda'), 'sm2025': ('sm2025', 'smpfa')}
MODES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'comparison', 'modes', 'all')
MODES_DIRS = ([os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'release_0_4_1', 'comparison', 'modes', 'all')]
              if RECORDS != '0.1.7' else []) + [MODES_DIR]
# the L4's Capella records on a g2-standard-16 host (cloud/trs, 2026-12-16): the same FastSAR 0.4.1 images, timed on the smallest
# G2 shape that holds the 2025 stripmap (51.2 GiB peak); results/trs_analyses/cloud/capella_g2s16_summary.json
if RECORDS == '0.4.1':
    MODES_DIRS = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'trs_analyses', 'cloud', 'modes')] + MODES_DIRS      # the release's FastSAR records there; ISCE3, GRDL and the vendor checks here


def _hms(s):
    if s >= 5400:
        return f'{s / 3600:.1f}~h'
    if s >= 600:
        return f'{s / 60:.1f}~min'
    return f'{s:.1f}~s' if s < 100 else f'{s:.0f}~s'


def gen_modes(num):
    """Table of the other Capella collections: FastSAR's time and cost per thousand images on each device, its
    error, and ISCE3's and GRDL's."""
    def load(tag, name):
        for d in MODES_DIRS:
            f = os.path.join(d, tag, name)
            if os.path.exists(f):
                return json.load(open(f))
        return None
    out = [r'\begin{table}[htbp]', r'\centering',
           r'\caption{The H100 is fastest on every Capella collection and the L4 cheapest on every one, also on the two spotlights, whose first-level groups exceed the L4\textquoteright s memory. '
           r'Top: pulses, megapixels (Mpx), and FastSAR\textquoteright s time per image and cost per thousand images at float32-class accuracy on five devices. '
           r'Bottom: FastSAR\textquoteright s worst region error over the devices, the estimated time of ISCE3 on the CPU instance with its worst-region error under its own receive model and under the CPHD positions, and the algorithm and time of GRDL on the CPU instance (conventions in the note).}',
           r'\label{tab:modes}', r'\footnotesize', r'\setlength{\tabcolsep}{3.5pt}', r'\fitwidth{\begin{tabular}{lrrrrrrrrrrrr}', r'\toprule',
           r' & & & \multicolumn{5}{c}{FastSAR time (s)} & \multicolumn{5}{c}{FastSAR cost (\$/1000)} \\',
           r'\cmidrule(lr){4-8}\cmidrule(lr){9-13}',
           r'Collection & Pulses & Mpx & CPU & L4 & A100 & H100 & v6e & CPU & L4 & A100 & H100 & v6e \\', r'\midrule']
    out2 = [r'\fitwidth{\begin{tabular}{lrrrrlr}', r'\toprule',
            r' & FastSAR & \multicolumn{3}{c}{ISCE3} & \multicolumn{2}{c}{GRDL} \\', r'\cmidrule(lr){3-5}\cmidrule(lr){6-7}',
            r'Collection & error (dB) & time (h) & own model (dB) & CPHD (dB) & alg. & time (s) \\', r'\midrule']
    ratios, ferrs, ierrs, cphd_margins, ief_all, own_better, own_worse = [], [], [], [], [], [], []
    for key, label in MODES:
        rec = MODES_RECORD.get(key, {})
        cells, costs, errs, meta, cpu_s = [], [], [], None, None
        for dev, fname in (('cpu', 'fastsar_cpu.json'), ('cuda', 'fastsar_cuda.json'), ('a100', 'fastsar_cuda.json'), ('h100', 'fastsar_cuda.json'), ('tpu', 'fastsar_tpu.json')):
            if dev not in rec:
                cells.append('--'); costs.append('--'); continue
            tag, price = rec[dev]
            d = load(tag, fname)
            if d is None:
                cells.append('--'); costs.append('--'); continue
            star = '' if d.get('full_speed', False) and not d.get('memory_fallbacks') else '*'
            meta = meta or d
            t = d['seconds']
            usd = price * t / 3.6
            cells.append(f'{t:.0f}{star}' if t >= 100 else f'{t:.1f}{star}')
            costs.append(f'{usd:.0f}{star}' if usd >= 10 else f'{usd:.1f}{star}')
            errs += [r['error_db'] for r in d.get('regions', {}).values()]
            if dev == 'cpu':
                cpu_s = t
            num[f'modes.{key}.{dev}.s'] = f'{t:.0f}' if t >= 100 else f'{t:.1f}'          # rounded as in the table
            num[f'modes.{key}.{dev}.usd'] = f'{usd:.0f}' if usd >= 10 else f'{usd:.1f}'
        isc = load(MODES_ISCE3.get(key, '-'), 'isce3_cpu.json')
        isc_cell = '-- & -- & --'
        if isc:
            ie = max(r['error_db'] for r in isc['regions'].values())
            ief = max(r['error_fixed_receiver_db'] for r in isc['regions'].values())
            isc_cell = f"{isc['full_image_estimate_seconds'] / 3600:.1f} & ${ie:.1f}$ & ${ief:.1f}$"
            if errs:
                cphd_margins.append(ief - max(errs))
            ief_all.append(ief)
            if f'modes.{key}.cpu.s' in num:
                ratios.append(isc['full_image_estimate_seconds'] / cpu_s)
            ierrs.append(ie)
            if errs and ie < max(errs):
                own_better.append((label, max(errs) - ie))
            elif errs:
                own_worse.append((label, ie - max(errs)))
        g = MODES_GRDL.get(key)
        gd = load(g[0], f'grdl_{g[1]}.json') if g else None
        g_cell = f"{gd['algorithm'].upper()} & {gd['seconds']:.0f}" if gd else '-- & --'
        P = meta['pulses'] if meta else (isc or {}).get('pulses')
        mpx = f"{meta['grid']['nx'] * meta['grid']['ny'] / 1e6:,.0f}".replace(',', '{,}') if meta else '--'
        err = f'${max(errs):.1f}$' if errs else '--'
        pc = f'{P:,}'.replace(',', '{,}') if P else '--'
        out.append(f"{label} & {pc} & {mpx} & {' & '.join(cells)} & {' & '.join(costs)} \\\\")
        out2.append(f"{label} & {err} & {isc_cell} & {g_cell} \\\\")
        if errs:
            ferrs.append(max(errs))
        if gd:
            num[f'modes.{key}.grdl.s'] = f"{gd['seconds']:.1f}"
    out += [r'\bottomrule', r'\end{tabular}}', r'\\[1.5ex]'] + out2 + [r'\bottomrule', r'\end{tabular}}',
            r'\par\vspace{3pt}\parbox{\textwidth}{\footnotesize FastSAR\textquoteright s time per image is host memory to host memory (Section~\ref{sec:protocol}) and its cost the hourly price times the single-image time. '
            r'The spotlights are timed as the shorter of two warm calls, which agree within 2\%, the mosaics as a single mosaic after a first one. '
            r'The L4 ran on a g2-standard-16 instance (64~GB of host memory, the smallest G2 shape that holds the 2025 stripmap) at \$1.147 per hour, the A100 (80~GB) on an a2-ultragpu-1g at \$5.069 and the H100 (80~GB) on an a3-highgpu-1g at \$11.061. '
            r'Rows marked with an asterisk ran with smaller first-level groups (with a \texttt{MemoryWarning}), because full speed needs more than the 23.0~GB (21.4~GiB) free on the L4: '
            r'@@NEED_SP2024@@~GB for the 2024 spotlight and @@NEED_SP2025@@~GB for the 2025 one. '
            r'FastSAR\textquoteright s error is the worst of three 512 by 512~pixel regions against the float64 reference over the five devices; ISCE3\textquoteright s whole-image time is estimated from the three regions on the CPU instance. '
            r'GRDL\textquoteright s slant-plane images are not scored against the reference.}',
            r'\end{table}']
    # the L4's full-speed memory need on the two spotlights, from the MemoryWarning of its record
    for key in ('sp2024', 'sp2025'):
        d = load(MODES_RECORD[key]['cuda'][0], 'fastsar_cuda.json')
        need = re.search(r'needs about ([0-9.]+) GB', ' '.join(d.get('memory_fallbacks') or [])) if d else None
        out[2] = out[2].replace(f'@@NEED_{key.upper()}@@', need.group(1) if need else '--')
        num[f'NEED_{key.upper()}'] = need.group(1) if need else '--'        # the figures also appear in the appendix text
    # the cheapest device on each collection and its margin over the next (cost from the same records)
    names = {'cpu': 'CPU', 'cuda': 'L4', 'a100': 'A100', 'h100': 'H100', 'tpu': 'v6e'}
    cheapest, fastest = {}, {}
    for key, _ in MODES:
        rec = MODES_RECORD.get(key, {})
        cost, secs = {}, {}
        for dev in rec:
            d = load(rec[dev][0], 'fastsar_cuda.json' if dev in ('cuda', 'a100', 'h100') else f'fastsar_{dev}.json')
            if d:
                cost[dev] = rec[dev][1] * d['seconds']
                secs[dev] = d['seconds']
        if len(cost) == len(rec):
            (c1, d1), (c2, d2) = sorted((v, k) for k, v in cost.items())[:2]
            num[f'modes.{key}.cheapest'], num[f'modes.{key}.second'] = names[d1], names[d2]
            num[f'modes.{key}.cheapest.margin.pct'] = f'{100 * (1 - c1 / c2):.0f}'
            cheapest[key], fastest[key] = d1, min(secs, key=secs.get)
    if RECORDS == '0.4.1':
        # the caption's takeaway, checked against the 0.4.1 records with the L4 on its g2-standard-16 host (on the
        # g2-standard-32 host of the release records the A100 was the cheaper on both spotlights; at 0.3.0 on the 2025
        # spotlight alone and the v6e on the sliding spotlight, by 1%)
        if not (set(fastest.values()) == {'h100'} and set(cheapest.values()) == {'cuda'} and len(cheapest) == 5):   # the L4 on a g2-standard-16 host
            raise SystemExit(f'modes table: the caption no longer matches the records (cheapest {cheapest}, fastest {fastest})')
        out[2] = out[2].replace('the L4 is cheapest on both stripmaps and the A100 on the 2025 spotlight, whose first-level groups exceed',
                                'the L4 is cheapest on both stripmaps and the sliding spotlight, and the A100 on both spotlights, whose first-level groups exceed')
    # the two 80 GB GPUs against the v6e and the L4, over the five collections (times from the same records)
    ratios_h, ratios_a, cost_h, cost_a = [], [], [], []
    for key, _ in MODES:
        rec = MODES_RECORD.get(key, {})
        tt = {dev: load(rec[dev][0], 'fastsar_cuda.json' if dev in ('cuda', 'a100', 'h100') else f'fastsar_{dev}.json') for dev in rec}
        if all(tt.get(d) for d in ('tpu', 'cuda', 'a100', 'h100')):
            ratios_h.append(tt['tpu']['seconds'] / tt['h100']['seconds'])
            ratios_a.append(tt['cuda']['seconds'] / tt['a100']['seconds'])
            cost_h.append(rec['h100'][1] * tt['h100']['seconds'] / (rec['cuda'][1] * tt['cuda']['seconds']))
            cost_a.append(rec['a100'][1] * tt['a100']['seconds'] / (rec['cuda'][1] * tt['cuda']['seconds']))
    # the L4 against the A100 and H100, spotlights (single patches) and mosaics apart; no TPU record needed
    split = {}
    for key, _ in MODES:
        rec = MODES_RECORD.get(key, {})
        tt = {dev: load(rec[dev][0], 'fastsar_cuda.json') for dev in ('cuda', 'a100', 'h100')}
        if all(tt.values()):
            grp = 'spot' if key.startswith('sp') else 'mosaic'
            cu = rec['cuda'][1] * tt['cuda']['seconds']
            for k_, v_ in (('a100.vs.l4', tt['cuda']['seconds'] / tt['a100']['seconds']), ('a100.cost.vs.l4', rec['a100'][1] * tt['a100']['seconds'] / cu),
                           ('h100.cost.vs.l4', rec['h100'][1] * tt['h100']['seconds'] / cu)):
                split.setdefault(f'modes.{k_}.{grp}', []).append(v_)
    for k_, vs in split.items():
        num[k_ + '.lo'], num[k_ + '.hi'] = f'{min(vs):.1f}', f'{max(vs):.1f}'
    if ratios_h:
        num['modes.h100.vs.v6e.min'], num['modes.h100.vs.v6e.max'] = f'{min(ratios_h):.1f}', f'{max(ratios_h):.1f}'
        num['modes.a100.vs.l4.min'], num['modes.a100.vs.l4.max'] = f'{min(ratios_a):.1f}', f'{max(ratios_a):.1f}'
        num['modes.h100.cost.vs.l4.min'], num['modes.h100.cost.vs.l4.max'] = f'{min(cost_h):.1f}', f'{max(cost_h):.1f}'
        num['modes.a100.cost.vs.l4.min'], num['modes.a100.cost.vs.l4.max'] = f'{min(cost_a):.1f}', f'{max(cost_a):.1f}'
    # the vendor checks of the release (capXsm: stripmap mosaic; capXsp: spotlight, exact backprojection, center window)
    for key, tag, pat in (('sm2021', 'capXsm', r'amplitude correlation with the vendor SICD ([0-9.]+)'),
                          ('sp2024', 'capXsp', r'center, SGN -1 .*?amplitude correlation with vendor ([0-9.]+)')):
        for f in glob.glob(os.path.join(MODES_DIR, tag, '*.log')):
            mm = re.search(pat, open(f).read())
            if mm:
                num[f'modes.vendor.{key}'] = f'{float(mm.group(1)):.2f}' if key == 'sp2024' else f'{float(mm.group(1)):.3f}'
    if ratios:
        sig = lambda x: f'{int(round(x, -max(0, int(math.floor(math.log10(x))) - 1))):,}'.replace(',', '{,}')
        num['modes.isce3.ratio.min'], num['modes.isce3.ratio.max'] = sig(min(ratios)), sig(max(ratios))
    if ferrs and ierrs:
        num['modes.err.best'], num['modes.err.worst'] = f'{min(ferrs):.1f}', f'{max(ferrs):.1f}'
        num['modes.isce3.err.best'], num['modes.isce3.err.worst'] = f'{min(ierrs):.1f}', f'{max(ierrs):.1f}'
    if own_better:
        num['modes.isce3.own.n'] = str(len(own_better))
        num['modes.isce3.own.lo'], num['modes.isce3.own.hi'] = f'{min(v for _, v in own_better):.1f}', f'{max(v for _, v in own_better):.1f}'
        names = [f"the {l.split(', ')[1]} {l.split(', ')[0].lower()}" for l, _ in own_better]       # 'Spotlight, 2024' -> 'the 2024 spotlight'
        num['modes.isce3.own.which'] = names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1]
        num['modes.isce3.own.n'] = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}[len(own_better)]
    if own_worse:          # where ISCE3's error against its own model's reference is still above FastSAR's worst
        num['modes.isce3.ownworse.list'] = ' and '.join(f'{v:.1f}' for _, v in own_worse)
        names = [f"the {l.split(', ')[1]} {l.split(', ')[0].lower()}" for l, _ in own_worse]
        num['modes.isce3.ownworse.which'] = names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1]
    if cphd_margins:       # ISCE3's worst region against the CPHD-receiver reference, and its margin over FastSAR's worst
        num['modes.isce3.cphd.best'], num['modes.isce3.cphd.worst'] = f'{min(ief_all):.1f}', f'{max(ief_all):.1f}'
        num['modes.isce3.cphd.margin.min'], num['modes.isce3.cphd.margin.max'] = f'{min(cphd_margins):.0f}', f'{max(cphd_margins):.0f}'
    return out

def gen_bounds():
    """Measured stage time against the bound from the measured unit rates (results/fastsar/bounds.json)."""
    p = f'{R}/bounds.json'
    if not os.path.exists(p):
        return []
    b = json.load(open(p))
    ratios = [r['measured'] / r['bound'] for rows in b.values() for r in rows if r.get('bound')]
    lo, hi = (min(ratios), max(ratios)) if ratios else (float('nan'), float('nan'))
    num['bounds.ratio.lo'], num['bounds.ratio.hi'] = f'{lo:.1f}', f'{hi:.1f}'
    out = [r'\begin{table}[tbp]', r'\centering',
           r'\caption{Every stage runs within %.1f to %.1f times the bound of the unit that binds it. Each stage of the profiled kernels '
           r'(the kernels row of Table~\ref{tab:kernels}; profiles in the repository) on the Panama image, single-pass bfloat16 on the TPUs and float32 elsewhere: '
           r'the binding unit, its bound, the measured stage time, their ratio, and the measured time over the sum of all the bounds of the stage.}' % (lo, hi),
           r'\label{tab:bounds}', r'\small', r'\resizebox{\textwidth}{!}{\begin{tabular}{llrrrrr}', r'\toprule',
           r'Device & Stage & Binding unit & Bound (s) & Measured (s) & Ratio & To the sum \\', r'\midrule']
    for lab in ('tpu-v6e', 'tpu-v5e', 'gpu-l4', 'cpu-c4d16'):
        rows = b.get(lab)
        if not rows:
            continue
        first = True
        for r in rows:
            if lab.startswith('tpu'):
                units = {'bound_vpu': 'vector unit', 'bound_hbm': 'memory', 'bound_trig': 'sines (XLA)', 'bound_mxu': 'matrix units'}
            else:
                units = {'bound_comp': 'arithmetic', 'bound_mem': 'memory'}
            k = max(units, key=lambda kk: r.get(kk, 0))
            ratio = r['measured'] / r['bound'] if r['bound'] else float('nan')
            tosum = f"{r['measured'] / r['bound_sum']:.2f}" if r.get('bound_sum') else '--'
            out.append(f"{DEV[lab] if first else ''} & {r['stage']} & {units[k]} & {r['bound']:.2f} & {r['measured']:.2f} & {ratio:.1f} & {tosum} \\\\")
            first = False
        out.append(r'\midrule')
    out[-1] = r'\bottomrule'
    out += [r'\end{tabular}}',
            r'\par\vspace{3pt}\parbox{\textwidth}{\footnotesize A bound divides the inherent work of a stage by a rate measured on the same device with microbenchmarks '
            r'in the same framework (\texttt{ubench\_tpu.py} and \texttt{ubench\_gpu.py} in the repository): on the TPUs the vector unit on the rotation mix of the kernel '
            r'with data resident on chip, the high-bandwidth memory copy, the matrix units at the product shapes of the kernel and sines in XLA; on the L4 and the CPU the '
            r'inner mixes of the kernels on resident shared memory or cache and the memory copy rate. The sum of the bounds is the time the stage would take if none of its '
            r'units overlapped; a dash marks a stage with one bound. Stage times are measured on the device, transfers excluded.}',
            r'\end{table}']
    return out


def gen_sicd(num):
    """The float64 reference against the vendor's SICD image, per collection (results/fastsar/sicd/sicd4_<scene>.json)."""
    rows = []
    resid_max = 0.0
    for s_ in SCENE:
        f = f'{R}/sicd/sicd4_{s_}.json'
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        w = [x for x in r['windows'] if x.get('valid') and 'model' in x]
        if not w:
            continue
        import numpy as _np
        meas = _np.array([x['measured'] for x in w]); mod = _np.array([x['model'] for x in w])
        rms = _np.sqrt(((meas - mod) ** 2).mean(0))
        ww = [x for x in r.get('windows_warped', []) if x.get('valid')]
        resid = _np.sqrt((_np.array([x['measured'] for x in ww]) ** 2).mean(0)) if ww else [float('nan')] * 2
        if ww:
            resid_max = max(resid_max, float(max(resid)))
        wa = r.get('warped', {})
        wcoh = float(_np.median([x['coh_mean'] for x in ww])) if ww else float('nan')
        wlog = float(_np.median([x['logamp_corr'] for x in ww])) if ww else float('nan')
        key = s_
        num[f'sicd.{key}.n'] = str(len(w))
        num[f'sicd.{key}.meas.az'], num[f'sicd.{key}.meas.rg'] = f"{_np.abs(meas[:, 0]).max():.1f}", f"{_np.abs(meas[:, 1]).max():.1f}"
        num[f'sicd.{key}.model.az'], num[f'sicd.{key}.model.rg'] = f"{_np.abs(mod[:, 0]).max():.1f}", f"{_np.abs(mod[:, 1]).max():.1f}"
        num[f'sicd.{key}.rms.az'], num[f'sicd.{key}.rms.rg'] = f"{rms[0]:.2f}", f"{rms[1]:.2f}"
        num[f'sicd.{key}.resid.az'], num[f'sicd.{key}.resid.rg'] = f"{resid[0]:.2f}", f"{resid[1]:.2f}"
        num[f'sicd.{key}.coh'] = f"{wa.get('coh_mean', float('nan')):.2f}"
        num[f'sicd.{key}.cohmed'] = f"{wa.get('coh_median', float('nan')):.3f}"
        num[f'sicd.{key}.wcoh'] = f"{wcoh:.2f}"
        num[f'sicd.{key}.wlog'] = f"{wlog:.2f}"
        num[f'sicd.{key}.logamp'] = f"{wa.get('log_amplitude_correlation', float('nan')):.2f}"
        num[f'sicd.{key}.ramp.az'], num[f'sicd.{key}.ramp.rg'] = f"{r['phase_ramp_cycles_per_px'][0]:.3f}", f"{r['phase_ramp_cycles_per_px'][1]:.3f}"
        num[f'sicd.{key}.shift.az'], num[f'sicd.{key}.shift.rg'] = f"{r['shift_pixels'][0]:.1f}", f"{r['shift_pixels'][1]:.1f}"
        rows.append(f"{SCENE[s_]} & {len(w)} & {_np.abs(meas[:, 0]).max():.1f} / {_np.abs(meas[:, 1]).max():.1f} & {_np.abs(mod[:, 0]).max():.1f} / {_np.abs(mod[:, 1]).max():.1f} & {rms[0]:.2f} / {rms[1]:.2f} & {resid[0]:.2f} / {resid[1]:.2f} & {wa.get('coh_mean', float('nan')):.2f} & {wcoh:.2f} & {wlog:.2f} \\\\")
    if not rows:
        return []
    num['sicd.resid.max'] = f'{resid_max:.2f}'
    return [r'\begin{table}[tbp]', r'\centering',
            r'\caption{The vendor\textquoteright s image sits where the planar-wavefront model predicts, to %.2f pixel RMS. The reference (float64 exact backprojection) against the vendor\textquoteright s complex image (SICD) of the same collection, which Umbra forms by polar format: the windows compared, the measured and the predicted displacement of the vendor image, the residual after resampling through the model, and the coherence and log-amplitude correlation after it (columns defined in the note).}' % resid_max,
            r'\label{tab:sicd}', r'\small', r'\setlength{\tabcolsep}{4pt}', r'\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrrr}', r'\toprule',
            r'Collection & Windows & Measured (px) & Model (px) & RMS difference (px) & Residual after resampling (px) & Coherence, scene mean & window median & Log-amplitude correlation \\', r'\midrule'] + rows + [r'\bottomrule', r'\end{tabular}}',
            r'\par\vspace{3pt}\parbox{\textwidth}{\footnotesize Windows: 512 by 512~pixel windows centered on a grid with 1024-pixel spacing that have enough contrast for an amplitude cross-correlation. '
            r'Measured: the largest displacement of the vendor image relative to the reference over the windows (azimuth / range, pixels); Model: the largest displacement the planar-wavefront model of Appendix~\ref{app:pfa} predicts at the same windows. '
            r'RMS difference: the root-mean-square difference between measured and predicted displacement; Residual: the root-mean-square displacement left after the vendor image is resampled through the model. '
            r'Coherence: after that resampling and a local realignment and phase-ramp removal in each window, the 5 by 5 coherence of the two images as the mean over all pixels and as the median of the window means; '
            r'Log-amplitude correlation: the median over the windows of the correlation of their log amplitudes.}',
            r'\end{table}']


def gen_pfaedge():
    names = {'pfa/fp32_taps_corr': '6-tap kernel, 2 times oversampled (selected)', 'pfa/fp32_taps_corr_t4': '4-tap kernel',
             'pfa/fp32_taps_corr_t8': '8-tap kernel', 'pfa/fp32_taps_corr_ov3': '3 times oversampled',
             'pfa/fp32_taps_corr_p32': '32-tap pulse interpolator, Kaiser 12', 'pfa/fp32_taps_corr_p48': '48-tap pulse interpolator, Kaiser 12'}
    rows = {}
    for f in (f'{R}/edge_panama.json', f'{R}/ptaps_panama.json'):
        if os.path.exists(f):
            for r in json.load(open(f))['rows']:
                if not r.get('bad'):
                    rows[r['tag']] = r
    out = []
    for tag, name in names.items():
        r = rows.get(tag)
        if r:
            out.append(f"{name} & {db(r['err_db'])} & " + ' & '.join(db(v) for v in r['rings']) + r' \\')
    # the largest change a variation makes to the whole-image error and to the outermost ring, final-resampling
    # variations (kernel length, raster oversampling) and pulse-interpolator variations apart
    sel = rows.get('pfa/fp32_taps_corr')
    if sel:
        fin = [rows[t] for t in ('pfa/fp32_taps_corr_t4', 'pfa/fp32_taps_corr_t8', 'pfa/fp32_taps_corr_ov3') if t in rows]
        pul = [rows[t] for t in ('pfa/fp32_taps_corr_p32', 'pfa/fp32_taps_corr_p48') if t in rows]
        if fin:
            num['pfaedge.final.maxdelta'] = f"{max(abs(r['err_db'] - sel['err_db']) for r in fin):.1f}"
            num['pfaedge.final.ring4delta'] = f"{max(abs(r['rings'][-1] - sel['rings'][-1]) for r in fin):.1f}"
        if pul:
            num['pfaedge.pulse.maxdelta'] = f"{max(r['err_db'] - sel['err_db'] for r in pul):.1f}"
    return out



def release_numbers(m, timing, t_raw, usd_of):
    """Numbers of the text that combine the release records (results/fastsar): region errors of the three Panama regions
    (pareto_regions_v3.json), exact backprojection on the regions (exact_regions.json), polar-format region scores,
    the plan and polar-format geometry of the released code (geometry_facts.json), and ratios of the timing records."""
    def J(f):
        p = rp(f)
        return json.load(open(p)) if os.path.exists(p) else None

    def rng(vals, d=1):             # worst to best, with true minus signs
        lo, hi = max(vals), min(vals)
        return f'${lo:.{d}f}$ to ${hi:.{d}f}$'
    reg = J('pareto_regions_v3.json')
    if reg:
        c = reg['configurations']
        names = {'cpu32': 'CPU float32', 'l432': 'L4 float32', 'l416': 'L4 float16', 'v6e3': 'v6e three-pass', 'v5e3': 'v5e three-pass',
                 'v6e1': 'v6e single-pass', 'v5e1': 'v5e single-pass', 'l4pfa': 'L4 polar format', 'cpupfa': 'CPU polar format',
                 'cpuexact': 'FastSAR exact, CPU', 'l4exact': 'FastSAR exact, L4', 'l4exactlin': 'FastSAR exact linear, L4'}
        for k, n in names.items():
            if n in c:
                v = list(c[n]['regions'].values())
                num[f'reg.{k}.range'] = rng(v)
                num[f'reg.{k}.worst'], num[f'reg.{k}.best'] = f'{max(v):.1f}', f'{min(v):.1f}'
                num[f'reg.{k}.pooled'] = f"{c[n]['pooled_db']:.1f}"
        three = [x for n in ('CPU float32', 'L4 float32', 'v6e three-pass') if n in c for x in c[n]['regions'].values()]
        if three:
            num['reg.abs.worst'], num['reg.abs.best'] = f'{max(three):.0f}', f'{min(three):.0f}'
        if 'bpBasic, 2^18' in c and 'CPU float32' in c:
            for r_ in ('locks', 'port', 'ships'):
                num[f'oss.bpb18.margin.{r_}'] = f"{c['bpBasic, 2^18']['regions'][r_] - c['CPU float32']['regions'][r_]:.1f}"
        if 'bpBasic, 2^17' in c and 'FastSAR exact linear, L4' in c:
            d_ = [c['bpBasic, 2^17']['regions'][r_] - c['FastSAR exact linear, L4']['regions'][r_] for r_ in ('locks', 'port', 'ships')]
            num['oss.bpb17.vs.lin.lo'], num['oss.bpb17.vs.lin.hi'] = f'{min(d_):.0f}', f'{max(d_):.0f}'
        if 'FastSAR exact, L4' in c and 'L4 float32' in c:
            d_ = [c['L4 float32']['regions'][r_] - c['FastSAR exact, L4']['regions'][r_] for r_ in ('locks', 'port', 'ships')]
            num['reg.exact.gain.lo'], num['reg.exact.gain.hi'] = f'{min(d_):.1f}', f'{max(d_):.1f}'
    # exact backprojection: the open-source estimates' method applied to it, and its ratios
    ex = J('exact_regions.json')
    tcpu = t_raw('panama', 'cpu-c4d16', 'bp/cubic')
    tl4 = t_raw('panama', 'gpu-l4', 'bp/cubic')

    def dur(x):
        return f'{x / 3600:.1f}~h' if x >= 5400 else (f'{x / 60:.0f}~min' if x >= 600 else f'{x:.0f}~s')
    if tcpu:
        num['exact.cpu.dur'] = dur(tcpu)
    if tl4:
        num['exact.l4.dur'] = dur(tl4)
    if ex and tcpu:
        e = ex['full_image_estimate_s_from_lock']
        num['exact.cpu.est.dur'] = dur(e)
        num['exact.cpu.est.factor'] = f'{e / tcpu:.1f}'
    oss = J('oss_times.json') or []
    isc = {r[1]: r[3] for r in oss if r[0].startswith('ISCE3')}
    if tcpu and 'cpu-c4d16' in isc:
        num['exact.isce3.cpu.ratio'] = f"{isc['cpu-c4d16'] / tcpu:.0f}"
    if tl4 and 'gpu-l4' in isc:
        num['exact.isce3.l4.ratio'] = f"{isc['gpu-l4'] / tl4:.0f}"
    f32 = t_raw('panama', 'cpu-c4d16', 'ffbp/fp32_cpp')
    if tcpu and f32:
        num['exact.vs.ffbp.cpu'] = f'{tcpu / f32:.0f}'
    # exact against factorized float32 on the L4: time and whole-image error, per collection
    tr, gains = [], []
    for s_ in SCENE:
        a_, b_ = t_raw(s_, 'gpu-l4', 'bp/cubic'), t_raw(s_, 'gpu-l4', 'ffbp/fp32_cuda')
        rows = rows_of(m, s_)
        if a_ and b_:
            tr.append(a_ / b_)
        for lab, ftag in (('gpu-l4', 'ffbp/fp32_cuda'), ('cpu-c4d16', 'ffbp/fp32_cpp')):      # exact against factorized float32, same device
            if (lab, 'bp/cubic') in rows and (lab, ftag) in rows:
                gains.append(rows[(lab, ftag)]['err_db'] - rows[(lab, 'bp/cubic')]['err_db'])
    if tr:
        num['exact.time.l4.lo'], num['exact.time.l4.hi'] = f'{min(tr):.1f}', f'{max(tr):.1f}'
    if t_raw('panama', 'gpu-l4', 'bp/cubic') and t_raw('panama', 'gpu-l4', 'ffbp/fp32_cuda'):
        num['exact.time.l4.panama'] = f"{t_raw('panama', 'gpu-l4', 'bp/cubic') / t_raw('panama', 'gpu-l4', 'ffbp/fp32_cuda'):.1f}"
        num['exact.time.cpu.panama'] = f"{t_raw('panama', 'cpu-c4d16', 'bp/cubic') / t_raw('panama', 'cpu-c4d16', 'ffbp/fp32_cpp'):.0f}"
    f32c = [t_raw('panama', lab, tag) for lab, tag in (('cpu-c4d16', 'ffbp/fp32_cpp'), ('gpu-l4', 'ffbp/fp32_cuda'), ('tpu-v6e', 'ffbp/fp32_high_pallas2_direct'), ('tpu-v5e', 'ffbp/fp32_high_pallas2_direct'))]
    if all(f32c):
        num['concl.f32.lo'], num['concl.f32.hi'] = f'{min(f32c):.1f}', f'{max(f32c):.1f}'
    if tl4:
        info = json.loads(open(rp('panama.info')).read()[open(rp('panama.info')).read().index('{'):])
        num['exact.l4.rate'] = f"{info['nx'] * info['ny'] * info['vectors'] / tl4 / 1e9:.0f}"
    if gains:
        num['exact.gain.lo'], num['exact.gain.hi'] = f'{min(gains):.1f}', f'{max(gains):.1f}'
        num['exact.gain.floor'] = f'{math.floor(min(gains)):.0f}'
    u1, u2 = usd_of('panama', 'gpu-l4', 'bp/cubic'), usd_of('panama', 'gpu-l4', 'ffbp/fp32_cuda')
    if u1 and u2:
        num['exact.cost.l4.ratio'] = f'{u1 / u2:.1f}'
        num['exact.l4.usd'] = f'{u1:.2f}'
    u1 = usd_of('panama', 'gpu-l4', 'bp/linear_ov16')
    if u1:
        num['c16.usd'] = f'{u1:.2f}'
    # polar format: region scores, rings, time against factorized on the accelerators
    ps = J('fastsar_pfa_scores_v3.json')
    if ps:
        la = [v['log_amp_corr'] for v in ps.values()]
        co = [v['coherence_5x5_mean'] for v in ps.values()]
        num['osspfa.fastsar.logamp'] = f'{min(la):.3f} to {max(la):.3f}'
        num['osspfa.fastsar.coh'] = f'{min(co):.3f}' if f'{min(co):.3f}' == f'{max(co):.3f}' else f'{min(co):.3f} to {max(co):.3f}'
    gr = [rows_of(m, s_)[('gpu-l4', 'pfa/fp32_taps_corr')]['rings'] for s_ in SCENE if ('gpu-l4', 'pfa/fp32_taps_corr') in rows_of(m, s_)]
    if gr:
        num['pfa.ring.growth.lo'], num['pfa.ring.growth.hi'] = f'{min(g[-1] - g[0] for g in gr):.0f}', f'{max(g[-1] - g[0] for g in gr):.0f}'
    r = rows_of(m, 'panama').get(('gpu-l4', 'pfa/fp32_taps_corr'))
    if r and r.get('rings'):
        num['pfa.ring.inner'], num['pfa.ring.outer'] = f"{r['rings'][0]:.0f}", f"{r['rings'][-1]:.0f}"
    for s_ in ('melbourne', 'iowa'):
        r = rows_of(m, s_).get(('gpu-l4', 'pfa/fp32_taps_corr'))
        if r:
            num[f'p.{s_}.pfacorr.err'] = f"{r['err_db']:.1f}"
    v = [t_raw('panama', lab, 'pfa/fp32_taps_corr') / t_raw('panama', lab, 'ffbp/fp32_high_pallas2_direct')
         for lab in ('tpu-v5e', 'tpu-v6e') if t_raw('panama', lab, 'pfa/fp32_taps_corr') and t_raw('panama', lab, 'ffbp/fp32_high_pallas2_direct')]
    if v:          # whole numbers while polar format was the slower (0.1.7: 21 to 38); two decimals once it is the faster (0.3.1)
        num['pfa.tpu.vs.ffbp.lo'], num['pfa.tpu.vs.ffbp.hi'] = (f'{min(v):.0f}', f'{max(v):.0f}') if min(v) >= 1 else (f'{min(v):.2f}', f'{max(v):.2f}')
    # plan and polar-format geometry of the released code
    g = J('geometry_facts.json')
    if g:
        pg = g['panama']['pfa']
        num['pfa.nfx'], num['pfa.nfy'] = f"{pg['nfx']:,}", f"{pg['nfy']:,}"
        for s_ in SCENE:
            if s_ in g:
                q = g[s_]['pfa']
                num[f'pfa.shift.{s_}.az'], num[f'pfa.shift.{s_}.rg'] = f"{q['max_shift_px'][0]:.0f}", f"{q['max_shift_px'][1]:.0f}"
                num[f'pfa.shift.{s_}.azm'], num[f'pfa.shift.{s_}.rgm'] = f"{q['max_shift_m'][0]:.1f}", f"{q['max_shift_m'][1]:.1f}"
    # the protocol: spread of the two warm calls, and image errors of the other collections against Panama's
    spread = []
    for (s_, lab), d in timing.items():
        for tag, t in d.items():
            if tag != '_meta' and len(t.get('runs') or []) == 2:
                a_, b_ = t['runs']
                spread.append(abs(a_ - b_) / min(a_, b_))
    agree = [abs(t['run_s'] - t['stream']['s_per_image']) / t['stream']['s_per_image'] for (s_, lab), d in timing.items()
             if lab in ('gpu-l4', 'cpu-c4d16') for tag, t in d.items() if tag != '_meta' and t.get('stream')]
    if agree:
        num['proto.loop.agree'] = f'{math.ceil(100 * max(agree)):.0f}'
    if spread:
        spread.sort()
        num['proto.spread.max'] = f'{100 * spread[-1]:.0f}'
        num['proto.spread.p90'] = f'{100 * spread[int(0.9 * (len(spread) - 1))]:.0f}'
    pan = rows_of(m, 'panama')
    diffs = []
    for s_ in ('melbourne', 'iowa'):
        for k, r in rows_of(m, s_).items():
            if k[1].startswith('ffbp/') and k in pan:
                diffs.append(abs(r['err_db'] - pan[k]['err_db']))
    if diffs:
        num['other.ffbp.maxdiff'] = f'{math.ceil(max(diffs) * 10) / 10:.1f}'          # an upper bound: rounded up
    e3 = [pan[(lab, 'ffbp/fp32_high_pallas2_direct')]['err_db'] for lab in ('tpu-v6e', 'tpu-v5e') if (lab, 'ffbp/fp32_high_pallas2_direct') in pan]
    e32 = [pan[k]['err_db'] for k in (('gpu-l4', 'ffbp/fp32_cuda'), ('cpu-c4d16', 'ffbp/fp32_cpp')) if k in pan]
    if e3 and e32:
        num['q.tpu.vs.f64geo.db'] = f'{max(e3) - min(e32):.1f}'      # the TPU three-pass images against the float64-geometry kernels


TRUTH_KEYS = {'cpu32': 'cpu-c4d16_ffbp_fp32_cpp', 'l432': 'gpu-l4_ffbp_fp32_cuda', 'l416': 'gpu-l4_ffbp_f16_cuda',
              'v6e3': 'tpu-v6e_ffbp_fp32_high_pallas2_direct', 'v5e3': 'tpu-v5e_ffbp_fp32_high_pallas2_direct',
              'v6e1': 'tpu-v6e_ffbp_fp32_fast_pallas2_direct', 'v5e1': 'tpu-v5e_ffbp_fp32_fast_pallas2_direct',
              'l4pfa': 'gpu-l4_pfa_fp32_taps_corr', 'l4exact': 'gpu-l4_bp_cubic8', 'cpuexact': 'cpu-c4d16_bp_cubic8',
              'l4exactlin': 'gpu-l4_bp_linear', 'l4exact4': 'gpu-l4_bp_cubic'}


def score_truth64():
    """Region errors of the release images against the 64-times computation (truth64/score_truth64.json). The
    computation was not kept as images, so a release whose polar format changed scores its polar-format images against
    FastSAR's exact backprojection of the regions instead (results/release_0_3_1/pfa_truth_proxy_v031.json,
    oss/pfa_truth_proxy.py: CPU, L4, v5e, v6e), as the FastSAR 0.3.1 documentation does; on 0.3.0's polar-format image
    the two scorings agree to 0.03 dB per region (pooled -39.62 dB both). At 0.4.1 the factorized images 0.4.0 changed
    (the TPUs' and the CPU's C++ image) are scored the same way (results/release_0_4_1/fastsar/truth_proxy_v041.json,
    cloud/r041/truth_proxy_v041.py)."""
    p = f'{R}/truth64/score_truth64.json'
    sc = json.load(open(p)) if os.path.exists(p) else None
    for q in TRUTH_PROXIES:
        if sc and os.path.exists(q):
            sc = dict(sc)
            sc.update({k: v for k, v in json.load(open(q)).items() if not k.startswith('_')})
    return sc


def truth_numbers():
    """Region errors against the independent float64 backprojection with profiles oversampled 64 times
    (results/fastsar/truth64: truth64.json with the reference's own error and ExactFormer's, score_truth64.json with the
    release images), and the TPU exact-backprojection timings (results/fastsar/tpu_exact/rc6)."""
    def J(f):
        p = f'{R}/{f}'
        return json.load(open(p)) if os.path.exists(p) else None
    t = J('truth64/truth64.json')
    if t:
        v = [r['paper reference (float64, linear 16x)'] for r in t['regions'].values()]
        num['truth.ref.worst'], num['truth.ref.best'] = f'{max(v):.1f}', f'{min(v):.1f}'
        v = [r['ExactFormer cubic 4x'] for r in t['regions'].values()]
        num['truth.cubic4.worst'], num['truth.cubic4.best'] = f'{max(v):.1f}', f'{min(v):.1f}'
    sc = score_truth64()
    if sc:
        E = sc['_energy']
        for k, key in TRUTH_KEYS.items():
            if key in sc:
                v = sc[key]
                num[f'truth.{k}.range'] = f'${max(v.values()):.1f}$ to ${min(v.values()):.1f}$'
                num[f'truth.{k}.worst'], num[f'truth.{k}.best'] = f'{max(v.values()):.1f}', f'{min(v.values()):.1f}'
                num[f'truth.{k}.pooled'] = f"{10 * math.log10(sum(10 ** (v[r] / 10) * E[r] for r in E) / sum(E.values())):.1f}"
        three = [x for k in ('cpu32', 'l432', 'v6e3', 'v5e3') if TRUTH_KEYS[k] in sc for x in sc[TRUTH_KEYS[k]].values()]
        if three:
            num['truth.abs.worst'], num['truth.abs.best'] = f'{max(three):.0f}', f'{min(three):.0f}'
        a, b = sc.get(TRUTH_KEYS['l432']), sc.get(TRUTH_KEYS['l4exact'])
        if a and b:
            d = [a[r] - b[r] for r in a]
            num['truth.margin.lo'], num['truth.margin.hi'] = f'{min(d):.0f}', f'{max(d):.0f}'
    for lab, key in (('tpu-v5e', 'v5e'), ('tpu-v6e', 'v6e')):
        d = J(f'tpu_exact/rc6/tpu_exact_{lab}.json')
        if d:
            g = d['grids'][max(d['grids'], key=int)]          # the largest grid measured
            num[f'tpuex.{key}.n'] = str(max(int(k) for k in d['grids']))
            num[f'tpuex.{key}.rate'] = f"{g['rate']:.1e}".replace('e+0', r' \times 10^{') + '}'
            num[f'tpuex.{key}.h'] = f"{g['full_image_s'] / 3600:.0f}"
            num[f'tpuex.{key}.usd'] = f"{PRICE[lab] * g['full_image_s'] / 3600:.0f}"
            num[f'tpuex.{key}.err'] = f"{g['error_db']:.1f}"

def numbers_041(m, timing, tim, usd_of):
    """Numbers added with the 0.4.1 records (written only with PAPER_RECORDS=0.4.1, so that the 0.1.7 build
    stay as they were): polar format with backend='auto' on the TPU VMs, the float16 saving on the GPUs, the error
    range of the float32-class images, the TPUs' three-pass error, the cheapest device over the eight collections, the
    A100 against the L4 on the Capella spotlights, and the software of the records."""
    # polar format with backend='auto' on a TPU VM, which forms it on the host's cores (record pfa/fp32_taps_corr_auto)
    for lab, key in (('tpu-v6e', 'v6e'), ('tpu-v5e', 'v5e')):
        t = (timing.get(('panama', lab), {}).get('pfa/fp32_taps_corr_auto') or {})
        if t.get('run_s'):
            num[f'pfa.tpuhost.{key}.s'] = fmt(t['run_s'], 1)
            num[f'pfa.tpuhost.{key}.usd'] = f"{usd_of('panama', lab, 'pfa/fp32_taps_corr_auto'):.2f}"
    # the cost saving of float16 throughout against float32 on the three GPUs (timed loop; 1 - 1 / prec.gpu.speedup)
    sv = [100 * (1 - usd_of('panama', lab, 'ffbp/f16_cuda') / usd_of('panama', lab, 'ffbp/fp32_cuda')) for lab in ('gpu-l4', 'gpu-a100', 'gpu-h100')
          if usd_of('panama', lab, 'ffbp/f16_cuda') and usd_of('panama', lab, 'ffbp/fp32_cuda')]
    if len(sv) == 3:
        num['f16.saving.gpu.lo'], num['f16.saving.gpu.hi'] = f'{min(sv):.0f}', f'{max(sv):.0f}'
    # whole-image error of the float32-class factorized images on the six processors, Panama
    F32 = (('gpu-l4', 'ffbp/fp32_cuda'), ('gpu-a100', 'ffbp/fp32_cuda'), ('gpu-h100', 'ffbp/fp32_cuda'), ('tpu-v6e', 'ffbp/fp32_high_pallas2_direct'),
           ('tpu-v5e', 'ffbp/fp32_high_pallas2_direct'), ('cpu-c4d16', 'ffbp/fp32_cpp'))
    pan = rows_of(m, 'panama')
    e = [pan[k]['err_db'] for k in F32 if k in pan]
    if len(e) == 6:
        num['f32class.err.best'], num['f32class.err.worst'] = f'{min(e):.1f}', f'{max(e):.1f}'
    e3 = [f"{pan[(lab, 'ffbp/fp32_high_pallas2_direct')]['err_db']:.1f}" for lab in ('tpu-v6e', 'tpu-v5e') if (lab, 'ffbp/fp32_high_pallas2_direct') in pan]
    if len(e3) == 2:
        num['tpu3.err.panama'] = e3[0] if e3[0] == e3[1] else f'${e3[0]}$ and ${e3[1]}$'      # v6e, then v5e
    # on how many of the eight collections the L4 has the lowest float32-class factorized cost: the three Umbra
    # collections over the six processors (cost from the timed loop, Table IV and S10), the five Capella collections
    # over the five of Table S11 (price times the single-image time)
    n_l4 = 0
    for s_ in SCENE:
        c = {lab: usd_of(s_, lab, tag) for lab, tag in F32}
        if all(c.values()) and min(c, key=c.get) == 'gpu-l4':
            n_l4 += 1

    def mload(tag, name):
        for d in MODES_DIRS:
            f = os.path.join(d, tag, name)
            if os.path.exists(f):
                return json.load(open(f))
        return None
    mc = {}
    for key, _ in MODES:
        rec = MODES_RECORD[key]
        c = {}
        for dev, (tag, price) in rec.items():
            d = mload(tag, 'fastsar_cuda.json' if dev in ('cuda', 'a100', 'h100') else f'fastsar_{dev}.json')
            if d:
                c[dev] = price * d['seconds']
        mc[key] = c
        if len(c) == len(rec) and min(c, key=c.get) == 'cuda':
            n_l4 += 1
    num['modes.l4.cheapest.count'] = str(n_l4)
    # how much cheaper the A100 is than the L4 on the two Capella spotlights (positive: the A100 is the cheaper)
    for key in ('sp2024', 'sp2025'):
        c = mc.get(key, {})
        if c.get('cuda') and c.get('a100'):
            num[f'modes.a100.vs.l4.{key}.pct'] = f"{100 * (1 - c['a100'] / c['cuda']):.0f}"
    # the software of the records: FastSAR from every Umbra timing file (one commit), JAX and CuPy from the record logs
    dev = [d for (s_, lab), d in timing.items() if lab in PRICE]          # the six devices' records (not the reference's)
    metas = {d.get('_meta', {}).get('fastsar') for d in dev}
    vers = {d.get('_meta', {}).get('fastsar_version') for d in dev}
    if len(metas) == 1 and len(vers) == 1:
        num['sw.fastsar.version'] = vers.pop()
        num['sw.fastsar.tag'] = 'v' + num['sw.fastsar.version']
        num['sw.fastsar.commit'] = metas.pop()[:7]
    logs = ' '.join(open(f).read() for f in glob.glob(f'{OVER[0]}/logs/rec_*.log'))
    for k, pat in (('sw.jax', r'\bjax (\d+\.\d+\.\d+)'), ('sw.cupy', r'\bcupy (\d+\.\d+\.\d+)')):
        found = set(re.findall(pat, logs))
        if len(found) == 1:
            num[k] = found.pop()


def main():
    os.makedirs(f'{OUT}/gen', exist_ok=True)
    m = load_metrics()
    # ---- scenes table
    info = {}
    for s in SCENE:
        p = f'{R}/{s}.info'
        if os.path.exists(p):
            t = open(p).read()
            info[s] = json.loads(t[t.index('{'):])
    lines = [r'\begin{table}[tbp]', r'\centering', r'\caption{Panama is the largest image and the only strongly squinted one. Spacings are azimuth by range in the slant plane; squint is the Doppler cone angle less $90^\circ$ at the aperture center; range is the slant range to the scene center at the start of the aperture.}',
             r'\label{tab:scenes}', r'\small', r'\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrr}', r'\toprule',
             r'Scene & Image (az $\times$ rg) & Spacing (m) & Pulses $\times$ samples & Bandwidth (MHz) & Grazing angle ($^\circ$) & Squint ($^\circ$) & Range (km) \\', r'\midrule']
    for s, d in info.items():
        lines.append(f"{SCENE[s]} & {d['nx']:,} $\\times$ {d['ny']:,} & {d['spx']:.3f} $\\times$ {d['spy']:.3f} & {d['vectors']:,} $\\times$ {d['samples']:,} & {d['bandwidth_hz'] / 1e6:.0f} & {d['graze_deg']:.1f} & {'$' + f"{d['squint_deg']:.1f}" + '$' if d['squint_deg'] < 0 else f"{d['squint_deg']:.1f}"} & {d['range_km'][0]:.0f} \\\\")
        num[f'sc.{s}.nx'] = f"{d['nx']:,}"
        num[f'sc.{s}.ny'] = f"{d['ny']:,}"
        num[f'sc.{s}.lookups'] = f"{d['nx'] * d['ny'] * d['vectors'] / 1e12:.1f}"
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    gen['scenes'] = '\n'.join(lines)
    # ---- platforms
    gen['platforms'] = '\n'.join([r'\begin{table}[tbp]', r'\centering', r'\caption{Hourly prices span a 16-fold range, from US\$0.71 for the L4 to US\$11.06 for the H100. Instances and on-demand prices (US dollars per hour, us-central1); the arithmetic timed on each is listed in Appendix~\ref{app:formats}.}', r'\label{tab:platforms}',
                                  r'\footnotesize', r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{llr}', r'\toprule', r'Device & Instance & Price (\$/h) \\', r'\midrule',
                                  r'TPU v5e & v5litepod-1, 1 chip, 24-vCPU host & 1.200 \\',
                                  r'TPU v6e & v6e-1, 1 chip, 44-vCPU host & 2.700 \\',
                                  r'L4 & g2-standard-4, 1 L4 (24 GB), 4 vCPUs & 0.707 \\',
                                  r'A100 & a2-ultragpu-1g, 1 A100 (80 GB), 12 vCPUs & 5.069 \\',
                                  r'H100 & a3-highgpu-1g, 1 H100 (80 GB), 26 vCPUs & 11.061 \\',
                                  r'CPU & c4d-highmem-16, 8 cores, 16 vCPUs & 0.996 \\',
                                  r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    # ---- arithmetic table (static text). At 0.4.1 (FastSAR CHANGELOG 0.4.0, Fixed): the TPU kernels and the JAX program
    # take level 2's rotation phases from the host as float64 half-steps of the child grid modulo one cycle and compute
    # only the small remainder in float32 (ffbp2.device_phases); the final stage's directions stay float32. Polar format
    # runs the quick look's stages on every backend (docs/algorithms.md, quick.py, quick_jax.py): C++ kernels on the CPU
    # and CUDA kernels on the GPUs with float64 positions, float32 16-tap sums and float32 FFTs; on the TPUs compiled
    # float32 programs, with positions sent as an integer and a float32 remainder of float64 values, the final read's
    # displacement polynomial evaluated in float32, phases in 32-bit integer arithmetic, every read a float32 matrix
    # product at the highest precision (six bfloat16 passes on a TPU), and float32 FFTs.
    if RECORDS == '0.4.1':
        gen['arith'] = '\n'.join([r'\begin{table}[tbp]', r'\centering', r'\caption{Only the products and, on the GPUs, the data in memory change type between the precisions; the ramps are float32 on every device, and the geometry is float64 except for float32 remainders of float64 values and the final stage\textquoteright s directions on the TPUs and in the JAX program, and within the tiles of exact backprojection. Floating-point type of each step in the timed configurations. Geometry means tile centers, ranges and phase-ramp coefficients (resampling positions in polar format); ramps means the sines and cosines themselves; products means the operands of the matrix products, filters or sums, always accumulated in float32 or better.}',
                                  r'\label{tab:arith}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{>{\raggedright\arraybackslash}p{0.06\textwidth}>{\raggedright\arraybackslash}p{0.19\textwidth}>{\raggedright\arraybackslash}p{0.09\textwidth}>{\raggedright\arraybackslash}p{0.15\textwidth}>{\raggedright\arraybackslash}p{0.07\textwidth}>{\raggedright\arraybackslash}p{0.35\textwidth}}', r'\toprule',
                                  r'Device & Algorithm, label & Data in memory & Geometry & Ramps & Products \\', r'\midrule',
                                  r'GPUs, CPU & Exact BP, cubic or linear interpolation & float32 profiles & float64 per tile, float32 within the tile & float32 & float32 sums \\',
                                  r'GPUs & Factorized BP, float32, CUDA kernels & float32 & float64 & float32 & float32 fused multiply-adds in the levels; 3 bfloat16 products on the tensor cores in the final stage (float32 fused multiply-adds where its tables do not fit in shared memory) \\',
                                  r'GPUs & Factorized BP, float16 throughout, CUDA kernels & float16 & float64 & float32 & float16 data into float32 fused multiply-adds in the levels; float16 operands on the tensor cores in the final stage \\',
                                  r'TPU & Factorized BP, three-pass bfloat16, TPU kernels & float32 & float64; level 2 from float64 half-steps, remainder in float32; final stage float32 & float32 & 3 bfloat16 passes (levels and final) \\',
                                  r'TPU & Factorized BP, single-pass bfloat16, TPU kernels & float32 & float64; level 2 from float64 half-steps, remainder in float32; final stage float32 & float32 & bfloat16 operands, 1 pass (levels and final) \\',
                                  r'CPU & Factorized BP, float32, C++ kernels & float32 & float64 & float32 & float32 fused multiply-adds (levels and final) \\',
                                  r'CPU & Factorized BP, float32, JAX program & float32 & float64; level 2 from float64 half-steps, remainder in float32; final stage float32 & float32 & float32 \\',
                                  r'GPUs, CPU & Polar format, float32 stages (CUDA kernels, C++ kernels) & float32 & float64 & float32 & float32 sums over 16 taps (6 by 6 in the final resampling); float32 FFTs \\',
                                  r'TPU & Polar format, float32 stages (compiled programs) & float32 & float64 positions sent as an integer and a float32 remainder; displacement float32 & float32 & float32 matrix products (6 bfloat16 passes); float32 FFTs \\',
                                  r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    else:
        gen['arith'] = '\n'.join([r'\begin{table}[tbp]', r'\centering', r'\caption{Only the products and, on the GPUs, the data in memory change type between the precisions; the ramps are float32 on every device, and the geometry is float64 except at the last level on the TPUs and in the JAX program and within the tiles of exact backprojection. Floating-point type of each step in the timed configurations. Geometry means tile centers, ranges and phase-ramp coefficients; ramps means the sines and cosines themselves; products means the operands of the matrix products, filters or sums, always accumulated in float32 or better.}',
                              r'\label{tab:arith}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{>{\raggedright\arraybackslash}p{0.06\textwidth}>{\raggedright\arraybackslash}p{0.19\textwidth}>{\raggedright\arraybackslash}p{0.09\textwidth}>{\raggedright\arraybackslash}p{0.15\textwidth}>{\raggedright\arraybackslash}p{0.07\textwidth}>{\raggedright\arraybackslash}p{0.35\textwidth}}', r'\toprule',
                              r'Device & Algorithm, label & Data in memory & Geometry & Ramps & Products \\', r'\midrule',
                              r'GPUs, CPU & Exact BP, cubic or linear interpolation & float32 profiles & float64 per tile, float32 within the tile & float32 & float32 sums \\',
                              r'GPUs & Factorized BP, float32, CUDA kernels & float32 & float64 & float32 & float32 fused multiply-adds in the levels; 3 bfloat16 products on the tensor cores in the final stage (float32 fused multiply-adds where its tables do not fit in shared memory) \\',
                              r'GPUs & Factorized BP, float16 throughout, CUDA kernels & float16 & float64 & float32 & float16 data into float32 fused multiply-adds in the levels; float16 operands on the tensor cores in the final stage \\',
                              r'TPU & Factorized BP, three-pass bfloat16, TPU kernels & float32 & float64 (2 levels), float32 & float32 & 3 bfloat16 passes (levels and final) \\',
                              r'TPU & Factorized BP, single-pass bfloat16, TPU kernels & float32 & float64 (2 levels), float32 & float32 & bfloat16 operands, 1 pass (levels and final) \\',
                              r'CPU & Factorized BP, float32, C++ kernels & float32 & float64 & float32 & float32 fused multiply-adds (levels and final) \\',
                              r'CPU & Factorized BP, float32, JAX program & float32 & float64 (2 levels), float32 & float32 & float32 \\',
                              r'all & Polar format, float32 & float32 & float64 & float32 & float32 sums over gathered samples; float32 FFTs \\',
                              r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    # ---- cost table from the timing files: per scene, per device, the configurations of record
    timing = {}
    for f in rglob('timing/*.json'):
        s_, lab = os.path.basename(f)[:-5].split('_', 1)
        timing[s_, lab] = json.load(open(f))

    def t_of(s_, lab, tag, key='run_s'):
        t = timing.get((s_, lab), {}).get(tag) or {}
        return t.get(key)

    def tim(s_, lab, tag):
        t = timing.get((s_, lab), {}).get(tag)
        if not t:
            return None, None, None
        st = t.get('stream') or {}
        mon = dict(st.get('monitor') or {})                      # the pipelined loop's monitor, matching the time the cost uses
        for k, v in (t.get('monitor') or {}).items():           # the single run's monitor where the loop had none
            mon.setdefault(k, v)
        return t.get('run_s'), st.get('s_per_image'), mon

    TPU_W = {'tpu-v5e': (120, 200), 'tpu-v6e': (200, 350)}                 # published third-party design-power figures, a band

    def occupancy(mon, util, threads):
        """Fraction of the 8 cores busy: the monitor counts hardware threads (16), so a run pinned to one thread per
        core reports at most one half."""
        u = util if util is not None else ((mon or {}).get('cpu_util') or 1.0)
        n = (mon or {}).get('ncpu') or 16
        return min(1.0, u * n / 8.0)

    def kwh(lab, per, mon, util=None, threads=None):
        """kWh per 1000 images of the processor alone: measured board power on the L4, the design-power band on the TPUs,
        a pro-rata share of the package at the measured utilization on the CPU (util overrides the monitor's, for the
        multi-process loop). Returns a string."""
        if per is None:
            return ''
        if lab.startswith('gpu-'):
            w = (mon or {}).get('gpu_watts_mean')
            return f'{w * per * 1000 / 3.6e6:.2f}' if w else ''
        if lab in TPU_W:
            lo, hi = TPU_W[lab]                        # one number: the midpoint of the band (the caption says so)
            return f'{0.5 * (lo + hi) * per * 1000 / 3.6e6:.2f}'
        if lab == 'cpu-c4d16':
            w = 400 * 8 / 128 * occupancy(mon, util, threads)
            return f'{w * per * 1000 / 3.6e6:.2f}'
        return ''

    BEST = {('gpu-l4', 'ffbp/fp32_cuda'), ('gpu-l4', 'ffbp/f16_cuda'), ('tpu-v5e', 'ffbp/fp32_high_pallas2_direct'), ('tpu-v5e', 'ffbp/fp32_fast_pallas2_direct'),
            ('tpu-v6e', 'ffbp/fp32_high_pallas2_direct'), ('tpu-v6e', 'ffbp/fp32_fast_pallas2_direct'), ('cpu-c4d16', 'ffbp/fp32_cpp')}

    def bold(c):
        c = c.strip()
        if not c:
            return ''
        if c.startswith('$') and c.endswith('$'):
            return '$\\mathbf{' + c[1:-1] + '}$'
        return '\\textbf{' + c + '}'

    def num_of(c):
        """The number a cell compares by: first number in the cell (the lower end of a range), None when blank."""
        m_ = re.search(r'-?\d+(?:\.\d+)?', c.replace(',', '').replace('$', '').replace('\\mathbf', ''))
        return float(m_.group(0)) if m_ else None

    def bold_best(rows, cols, tol=1e-9):
        """rows: list of cell lists; cols: {index: 'min' | 'max'}; bolds the best cell(s) of each column in place (ties within tol share)."""
        for j, sense in cols.items():
            vals = [num_of(r[j]) for r in rows]
            cand = [v for v in vals if v is not None]
            if not cand:
                continue
            best = min(cand) if sense == 'min' else max(cand)
            for r, v in zip(rows, vals):
                if v is not None and abs(v - best) <= tol:
                    r[j] = bold(r[j])

    def bold_fastest(rows, col=3):
        """Bold the whole row with the smallest time (ties share)."""
        vals = [num_of(r[col]) for r in rows]
        best = min(v for v in vals if v is not None)
        for r, v in zip(rows, vals):
            if v is not None and abs(v - best) <= 1e-9:
                r[:] = [bold(c) if c.strip() and 'bullet' not in c else c for c in r]

    def cost_header(label, caption):
        return [r'\begin{table}[tbp]', r'\centering', caption, label, r'\small', r'\setlength{\tabcolsep}{4pt}', r'\resizebox{\textwidth}{!}{\begin{tabular}{lllrrrrr}', r'\toprule',
                r'Device & Algorithm & Arithmetic & Time (s) & Images/h & \$ per 1000 & kWh per 1000 & Error (dB) \\', r'\midrule']

    def err_of(s_, lab, tag):
        """Whole-image error of the saved image of the same arithmetic on scene s_ (filter and ramp forms do not change it)."""
        rows_ = rows_of(m, s_)
        cands = [tag]
        for suf in ('_direct', '_conv', '_taps'):
            cands += [c.replace(suf, '') for c in list(cands) if suf in c]
        for c in cands:
            if (lab, c) in rows_:
                return rows_[(lab, c)]['err_db']
        return None

    lines = [r'\begin{table}[tbp]', r'\centering',
             r'\caption{The L4 has the lowest cost for every algorithm, and the H100 the shortest time. Every Panama configuration, cheapest first; bold rows form the cost-error Pareto front (whole-image error, ties within 0.05~dB). Time is the single-image time, cost comes from the throughput of the timed loop, and energy is that of the processor alone (Table~\ref{tab:power}); Table~\ref{tab:costother} gives Melbourne and Iowa.}',
             r'\label{tab:cost}', r'\small', r'\setlength{\tabcolsep}{4pt}', r'\resizebox{\textwidth}{!}{\begin{tabular}{lllrrrr}', r'\toprule',
             r'Device & Algorithm & Arithmetic & Time (s) & \$ per 1000 & kWh per 1000 & Error (dB) \\', r'\midrule']
    panama_rows = []
    lines_other = cost_header(r'\label{tab:costother}', r'\caption{On Melbourne and Iowa every factorized error is within @@other.ffbp.maxdiff@@~dB of Panama\textquoteright s and the L4 is again the cheapest device for every algorithm. Time, throughput, cost, energy and whole-image error of the configurations of Table~\ref{tab:cost} except exact backprojection on the CPU, with the arithmetic labels of that table shortened (the kernels are those of Table~\ref{tab:arith}); bold marks the fastest configuration on each collection.}')
    # candidates per selected row; the fastest timed form is used (ties broken toward a pipelined record)
    record_c = [('gpu-l4', ['ffbp/f16_cuda']), ('gpu-l4', ['ffbp/fp32_cuda']), ('gpu-l4', ['pfa/fp32_taps_corr']),
                ('gpu-l4', ['bp/cubic']), ('gpu-l4', ['bp/linear']),
                ('gpu-a100', ['ffbp/f16_cuda']), ('gpu-a100', ['ffbp/fp32_cuda']), ('gpu-a100', ['pfa/fp32_taps_corr']), ('gpu-a100', ['bp/cubic']),
                ('gpu-h100', ['ffbp/f16_cuda']), ('gpu-h100', ['ffbp/fp32_cuda']), ('gpu-h100', ['pfa/fp32_taps_corr']), ('gpu-h100', ['bp/cubic']),
                ('tpu-v5e', ['ffbp/fp32_fast_pallas2_direct']), ('tpu-v5e', ['ffbp/fp32_high_pallas2_direct']), ('tpu-v5e', ['pfa/fp32_taps_corr']),
                ('tpu-v6e', ['ffbp/fp32_fast_pallas2_direct']), ('tpu-v6e', ['ffbp/fp32_high_pallas2_direct']), ('tpu-v6e', ['pfa/fp32_taps_corr']),
                ('cpu-c4d16', ['ffbp/fp32_cpp']), ('cpu-c4d16', ['pfa/fp32_taps_corr']), ('cpu-c4d16', ['bp/cubic'])]

    def pick(s_, lab, cands):
        best = None
        for tag in cands:
            run = t_of(s_, lab, tag)
            if run is None:
                continue
            piped = bool((timing.get((s_, lab), {}).get(tag) or {}).get('stream'))
            if best is None or (piped, -run) > (best[1], -best[2]):
                best = (tag, piped, run)
        return best and best[0]

    record = record_c
    cpu_stream = {}
    for f in glob.glob(f'{R}/timing/*_cpu_stream.jsonl'):
        s_ = os.path.basename(f).split('_')[0]
        recs = [json.loads(l) for l in open(f) if l.strip()]
        if recs:
            best = min(recs, key=lambda r: r['s_per_image'])
            cpu_stream[s_] = best
            num[f'cs.{s_}.workers'] = str(best['workers'])
            num[f'cs.{s_}.s'] = f"{best['s_per_image']:.0f}"
            num[f'cs.{s_}.gain'] = f"{recs[0]['s_per_image'] / best['s_per_image']:.2f}"
            num[f'cs.{s_}.util1'] = f"{100 * recs[0]['cpu_util']:.0f}"
            num[f'cs.{s_}.utilbest'] = f"{100 * best['cpu_util']:.0f}"
    for s_ in SCENE:
        if not any(k[0] == s_ for k in timing):
            continue
        first = True
        out_lines = lines if s_ == 'panama' else lines_other
        for lab, cands in record:
            tag = pick(s_, lab, cands)
            if tag is None:
                continue
            run, sp, mon = tim(s_, lab, tag)
            thr = (timing.get((s_, lab), {}).get(tag) or {}).get('threads')
            util = None
            if lab == 'cpu-c4d16' and tag.startswith('ffbp/fp32') and 'cpp' not in tag and s_ in cpu_stream:
                sp = cpu_stream[s_]['s_per_image']
                util = cpu_stream[s_]['cpu_util']
            per = sp if sp else run
            star = '' if sp else '*'
            usd = PRICE[lab] / 3600.0 * per * 1000
            a, arith = config_name(tag, lab)
            if s_ == 'panama':
                panama_rows.append(dict(lab=lab, tag=tag, a=a, arith=arith, run=run, per=per, star=star, usd=usd, kwh=kwh(lab, per, mon, util, thr)))
            else:
                if first:
                    out_lines.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{SCENE[s_]}}}}} \\\\")
                e_ = err_of(s_, lab, tag)
                cells = [DEV[lab], a, arith, fmt(run, 1), f'{3600.0 / per:,.0f}{star}', f'{usd:.2f}', kwh(lab, per, mon, util, thr), db(e_) if e_ is not None else '']
                out_lines.append(cells)
            key = f"c.{s_}.{lab}.{tag.replace('/', '.')}"
            for key in [key] + [f"c.{s_}.{lab}.{c_.replace('/', '.')}" for c_ in cands]:
                num[key + '.s'] = fmt(run, 1)
                num[key + '.usd'] = f'{usd:.2f}'
                num[key + '.iph'] = f'{3600.0 / per:,.0f}'
                num[key + '.sps'] = fmt(per, 1)
                num[key + '.form'] = config_name(tag, lab)[1]
            for key in [f"c.{s_}.{lab}.{tag.replace('/', '.')}"] + [f"c.{s_}.{lab}.{c_.replace('/', '.')}" for c_ in cands]:
                if mon and mon.get('gpu_watts_mean'):
                    num[key + '.w'] = f"{mon['gpu_watts_mean']:.0f}"
                if mon and mon.get('cpu_util') is not None:
                    num[key + '.util'] = f"{100 * mon['cpu_util']:.0f}"
            first = False
        # bold the best value in each numeric column of this collection (the Panama rows are handled per group below)
        scene_cells = [c for c in out_lines if isinstance(c, list)]
        if scene_cells:
            bold_fastest(scene_cells)
        out_lines[:] = [' & '.join(c) + ' \\\\' if isinstance(c, list) else c for c in out_lines]
        out_lines.append(r'\midrule')
    # metrics for each timed Panama row: the saved image of the same arithmetic (filter and ramp forms do not change it)
    prow = rows_of(m, 'panama')

    def met(lab, tag):
        cands = [tag]
        for suf in ('_direct', '_conv', '_taps'):
            cands += [c.replace(suf, '') for c in list(cands) if suf in c]
        for c in cands:
            if (lab, c) in prow:
                return prow[(lab, c)]
        return None

    TIERS = [('A', 'No visible change: amplitude and coherence maps match the reference'),
             ('B', 'Amplitude unchanged; coherence loss beside bright returns'),
             ('C', 'Amplitude unchanged; striped coherence loss'),
             ('D', 'Visibly displaced')]

    def tier(r):
        if r['amp_db']['p99'] > 3.0:
            return 'D'
        if r['coh_p001'] < 0.99:
            return 'C'
        if r['coh_p001'] < 0.999:
            return 'B'
        return 'A'

    for d_ in panama_rows:
        r = met(d_['lab'], d_['tag'])
        d_['err'] = r['err_db'] if r else None
        d_['tier'] = tier(r) if r else '?'
        d_['pareto'] = False
    pts = [d_ for d_ in panama_rows if d_['err'] is not None]
    for d_ in pts:
        d_['pareto'] = not any(o is not d_ and o['usd'] <= d_['usd'] and o['err'] <= d_['err'] + 0.05 and (o['usd'] < d_['usd'] or o['err'] < d_['err'] - 0.05) for o in pts)
    num['pareto.n'] = str(sum(d_['pareto'] for d_ in pts))
    for d_ in panama_rows:                                                   # energy per thousand images, by role
        num[f"kwh.{d_['lab']}.{d_['tag'].replace('/', '.')}"] = d_['kwh']
    for role, lab, tag in (('l4.fp32', 'gpu-l4', 'ffbp/fp32_cuda'), ('l4.f16', 'gpu-l4', 'ffbp/f16_cuda'), ('v6e.high', 'tpu-v6e', 'ffbp/fp32_high_pallas2_direct'),
                           ('v5e.high', 'tpu-v5e', 'ffbp/fp32_high_pallas2_direct'), ('v6e.fast', 'tpu-v6e', 'ffbp/fp32_fast_pallas2_direct'), ('v5e.fast', 'tpu-v5e', 'ffbp/fp32_fast_pallas2_direct'),
                           ('cpu.fp32', 'cpu-c4d16', 'ffbp/fp32_cpp'), ('l4.pfa', 'gpu-l4', 'pfa/fp32_taps_corr')):
        for d_ in panama_rows:
            if d_['lab'] == lab and d_['tag'] == tag:
                num[f'kwh.{role}'] = d_['kwh']
    num['pareto.list'] = '; '.join(f"{DEV[d_['lab']]} {d_['a'].lower()}, {d_['arith']}" for d_ in sorted((d_ for d_ in pts if d_['pareto']), key=lambda d_: d_['usd']))
    for code, name in TIERS:                                             # the regimes of visible change, used by the text
        grp = sorted((d_ for d_ in panama_rows if d_['tier'] == code), key=lambda d_: d_['usd'])
        if grp:
            num[f'tier.{code}.cheapest'] = f"{DEV[grp[0]['lab']]} {grp[0]['a'].lower()}, {grp[0]['arith']}"
            num[f'tier.{code}.cheapest.usd'] = f"{grp[0]['usd']:.2f}"
    # one flat table, cheapest first; the Pareto front in bold
    for d_ in sorted(panama_rows, key=lambda d_: d_['usd']):
        e = db(d_['err']) if d_['err'] is not None else ''
        cells = [DEV[d_['lab']], d_['a'], d_['arith'], fmt(d_['run'], 1), f"{d_['usd']:.2f}{d_['star']}", d_['kwh'], e]
        if d_['pareto']:
            cells = [bold(c) if c.strip() else c for c in cells]
        lines.append(' & '.join(cells) + ' \\\\')
    lines += [r'\midrule', r'\multicolumn{7}{l}{Bold rows: the cost-error Pareto front. Asterisk (*): timed without a loop; cost from the single-image time. TPU energy: midpoint of the design-power band.} \\\\']
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']                   # the Panama table is in a resizebox
    lines_other[-1] = r'\bottomrule'
    lines_other += [r'\end{tabular}}', r'\end{table}']
    for L in (lines, lines_other):
        L[:] = [x for i_, x in enumerate(L) if not (x == r'\midrule' and i_ + 1 < len(L) and L[i_ + 1] in (r'\midrule', r'\bottomrule'))]
    gen['cost'] = '\n'.join(lines)
    # the other-collections table keeps its natural size at 9 pt with the arithmetic labels of Table IV shortened
    for _a, _b in ((', CUDA kernels', ''), (', TPU kernels', ''), (', C++ kernels', ''), (', gather', ''),
                   (r'cubic interpolation, $8\times$ oversampled', r'cubic, $8\times$'), (r'linear interpolation, $8\times$ oversampled', r'linear, $8\times$'),
                   (r'\$ per 1000 & kWh per 1000', r'\$/1000 & kWh/1000'), (r'\setlength{\tabcolsep}{4pt}', r'\setlength{\tabcolsep}{3pt}'),
                   (r'\resizebox{\textwidth}{!}{\begin{tabular}', r'\fitwidth{\begin{tabular}')):
        lines_other = [x.replace(_a, _b) for x in lines_other]
    gen['costother'] = '\n'.join(lines_other)
    gen['pfaedge'] = '\n'.join(gen_pfaedge())
    gen['sicd'] = '\n'.join(gen_sicd(num))
    gen['kernels'] = '\n'.join(gen_kernels())
    gen['modes'] = '\n'.join(gen_modes(num))
    gen['bounds'] = '\n'.join(gen_bounds())
    # every timed configuration, for the appendix and the numbers
    for (s_, lab), d in timing.items():
        for tag, t in d.items():
            if tag == '_meta':
                continue
            key = f"t.{s_}.{lab}.{tag.replace('/', '.')}"
            num[key + '.s'] = fmt(t.get('run_s'), 1)
            st = t.get('stream') or {}
            if st:
                num[key + '.sps'] = fmt(st.get('s_per_image'), 2)
            mon = t.get('monitor') or {}
            if mon.get('gpu_watts_mean'):
                num[key + '.w'] = f"{mon['gpu_watts_mean']:.0f}"
    # ---- precision table (Panama, all configurations of record + variants)
    lines = [r'\begin{table}[htbp]', r'\centering',
             r'\caption{@@PRECLEAD@@ Image-quality statistics of the Panama images against the reference (definitions in Appendix~\ref{app:protocol}): error, largest pixel difference relative to the brightest pixel (dB), 0.1 percentile and minimum of the 5 by 5 coherence, the amplitude ratio at the 99th percentile over the brighter half of the pixels (dB), the phase error at the 99th percentile and its maximum over the brightest 1\% of the reference pixels of each region (degrees), and the resulting grade; the 16-times oversampled exact row uses the reference\textquoteright s interpolation.}',
             r'\label{tab:prec}', r'\small', r'\setlength{\tabcolsep}{4pt}', r'\resizebox{\textwidth}{!}{\begin{tabular}{llrrrrrrrr}', r'\toprule',
             r'Device & Configuration & Error (dB) & Max (dB) & Coh. p0.1 & Coh. min & Amp. p99 (dB) & Phase p99 ($^\circ$) & Phase max ($^\circ$) & Grade \\', r'\midrule']
    rows = rows_of(m, 'panama')
    # the grade-defining statistics (Section V-B of the main text): phase over the brightest 1% of the reference pixels of
    # each region (oss/bright_scatterer_errors.py), amplitude at the 99th percentile over the brighter half of the pixels
    bright = bright_scatterers()
    GRADE_PHASE_DEG, GRADE_AMP_DB = 2.3, 0.1

    def grade(amp99, ph99):
        if ph99 is None or ph99 >= GRADE_PHASE_DEG:
            return '3'
        return '1' if amp99 <= GRADE_AMP_DB else '2'
    prec_order = [('gpu-l4', 'bp/cubic'), ('cpu-c4d16', 'bp/cubic'), ('gpu-l4', 'bp/linear'), ('cpu-c4d16', 'bp/linear'), ('gpu-l4', 'bp/linear_ov16'),
                  ('gpu-l4', 'ffbp/fp32_cuda'), ('gpu-l4', 'ffbp/f16_cuda'), ('cpu-c4d16', 'ffbp/fp32_cpp'), ('cpu-c4d16', 'ffbp/fp32'),
                  ('tpu-v6e', 'ffbp/fp32_high_pallas2_direct'), ('tpu-v6e', 'ffbp/fp32_fast_pallas2_direct'), ('tpu-v5e', 'ffbp/fp32_high_pallas2_direct'), ('tpu-v5e', 'ffbp/fp32_fast_pallas2_direct'),
                  ('gpu-l4', 'pfa/fp32_taps_corr'), ('tpu-v6e', 'pfa/fp32_taps_corr'), ('tpu-v5e', 'pfa/fp32_taps_corr'), ('cpu-c4d16', 'pfa/fp32_taps_corr')]
    prec_grades = []
    for lab, tag in prec_order:
        r = rows.get((lab, tag))
        if r is None:
            continue
        a, arith = config_name(tag, lab)
        bs = bright.get(f"{lab}/{tag.replace('/', '_')}")
        ph99, phmax = (bs['phase_p99_deg'], bs['phase_max_deg']) if bs else (None, None)
        lines.append(f"{DEV[lab]} & {a}, {arith} & {db(r['err_db'])} & {db(r['max_diff_db'])} & {r['coh_p001']:.4f} & {r['coh_min']:.3f} & {r['amp_db']['p99']:.2f} & "
                     f"{fmt(ph99, 1)} & {fmt(phmax, 1)} & {grade(r['amp_db']['p99'], ph99)} \\\\")
        prec_grades.append((tag, r['amp_db']['p99'], ph99, grade(r['amp_db']['p99'], ph99)))
    for (lab, tag), r in sorted(rows.items()):
        if True:
            key = f"p.{lab}.{tag.replace('/', '.')}"
            num[key + '.err'] = f"{r['err_db']:.1f}"
            num[key + '.max'] = f"{r['max_diff_db']:.1f}"
            num[key + '.coh'] = f"{r['coh_mean']:.4f}"
            num[key + '.cohmin'] = f"{r['coh_min']:.3f}"
            num[key + '.amp99'] = f"{r['amp_db']['p99']:.2f}"
            num[key + '.ampmax'] = f"{r['amp_db']['max']:.1f}"
            num[key + '.ph99'] = f"{r['phase_deg']['p99']:.1f}"
            num[key + '.phmax'] = f"{r['phase_deg']['max']:.0f}"
            if r.get('rings'):
                num[key + '.rings'] = ', '.join(f'{v:.1f}' for v in r['rings'])
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    # the caption's takeaway is checked against the grades it states: every float32-class, float16-throughout and exact
    # image grade 1, single-pass bfloat16 grade 2 on amplitude alone, polar format grade 3
    _sp = [g for g in prec_grades if 'fast_pallas' in g[0]]
    _pf = [g for g in prec_grades if g[0].startswith('pfa')]
    _ok = [g for g in prec_grades if g not in _sp and g not in _pf]
    if not (_sp and _pf and _ok and all(g[3] == '1' for g in _ok) and all(g[3] == '2' and g[2] < GRADE_PHASE_DEG for g in _sp) and all(g[3] == '3' and g[1] > GRADE_AMP_DB for g in _pf)):
        raise SystemExit('precision table: the grades no longer match the caption of Table S9')
    num['prec.sp.amp99'] = f"{max(g[1] for g in _sp):.2f}"
    lines[2] = lines[2].replace('@@PRECLEAD@@', 'Every float32-class, float16-throughout and exact image is grade~1; single-pass bfloat16 fails only the amplitude requirement (%s~dB at the 99th percentile) and polar format fails both.' % num['prec.sp.amp99'])
    gen['prec'] = '\n'.join(lines)
    # ---- full statistics appendix: every scene; rows are the union of timed and measured configurations
    lines = []
    for s in SCENE:
        rows = rows_of(m, s)
        tags = set(rows)
        for (s_, lab), d in timing.items():
            if s_ == s:
                tags |= {(lab, t) for t in d if t != '_meta' and (lab, t) not in STALE}
        tags = {(lab, t) for lab, t in tags if not (t.startswith('pfa') and 'corr' not in t)}   # polar format before its final resampling is an intermediate, not a configuration
        if not tags:
            continue
        lines += [r'\begin{landscape}', r'\begin{table}[p]', r'\centering', f'\\caption{{Every configuration of the release records, {SCENE[s]}: time in seconds (host memory to host memory), with the seconds per image of the loop in parentheses where a loop was run; error and largest pixel difference (dB), 5 by 5 coherence statistics, amplitude and phase statistics over the brighter half of the pixels, and the error in four rings by distance from the scene center (quarters of the half-width, dB). A dash in the time column marks a configuration whose image was measured but which was not timed from host memory to host memory; a dash in the other columns, one timed without saving its image.}}',
                  f'\\label{{tab:full{s}}}', r'\tiny', r'\setlength{\tabcolsep}{2.5pt}', r'\resizebox{\linewidth}{!}{\begin{tabular}{llrrrrrrrrrrl}', r'\toprule',
                  r'Device & Configuration & Time & Error & Max & Coh mean & Coh p0.1 & Coh min & Amp p99 & Amp max & Ph p99 & Ph max & Rings \\\\', r'\midrule']
        for lab in ('gpu-l4', 'tpu-v5e', 'tpu-v6e', 'cpu-c4d16'):
            for (l, tag) in sorted(tags):
                if l != lab:
                    continue
                a, arith = config_name(tag, lab)
                t = timing.get((s, lab), {}).get(tag) or {}
                run = t.get('run_s')
                st = t.get('stream') or {}
                tcell = fmt(run, 1) + (f" ({st['s_per_image']:.1f})" if st.get('s_per_image') else '')
                r = rows.get((l, tag))
                if r is None:
                    lines.append(f"{DEV[lab]} & {a}, {arith} & {tcell} & -- & -- & -- & -- & -- & -- & -- & -- & -- & \\\\")
                    continue
                rings = ', '.join(f'${v:.0f}$' for v in r['rings']) if r.get('rings') else ''
                lines.append(f"{DEV[lab]} & {a}, {arith} & {tcell} & {db(r['err_db'])} & {db(r['max_diff_db'])} & {r['coh_mean']:.4f} & {r['coh_p001']:.3f} & {r['coh_min']:.3f} & {r['amp_db']['p99']:.3f} & {r['amp_db']['max']:.1f} & {r['phase_deg']['p99']:.1f} & {r['phase_deg']['max']:.0f} & {rings} \\\\")
        lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}', r'\end{landscape}', '']
    gen['fullstats'] = '\n'.join(lines)
    # ---- derived numbers
    KTAG = {('tpu-v6e', 'ffbp/fp32_high_direct'): 'ffbp/fp32_high_pallas2_direct', ('tpu-v6e', 'ffbp/fp32_fast_direct'): 'ffbp/fp32_fast_pallas2_direct',
            ('tpu-v5e', 'ffbp/fp32_high_direct'): 'ffbp/fp32_high_pallas2_direct', ('tpu-v5e', 'ffbp/fp32_fast_direct'): 'ffbp/fp32_fast_pallas2_direct',
            ('gpu-l4', 'ffbp/fp32_conv'): 'ffbp/fp32_cuda', ('gpu-l4', 'ffbp/f16_conv'): 'ffbp/f16_cuda', ('cpu-c4d16', 'ffbp/fp32_conv_direct'): 'ffbp/fp32_cpp'}

    def ktag(lab, tag, s_='panama'):
        """The kernel build's tag for a role when it was timed on that scene, else the XLA tag."""
        k = KTAG.get((lab, tag))
        return k if k and timing.get((s_, lab), {}).get(k) else tag

    def t_of(s_, lab, tag, key='run_s'):
        t = timing.get((s_, lab), {}).get(ktag(lab, tag, s_)) or {}
        return t.get(key)

    def ratio(a, b_, d=1):
        return None if (a is None or b_ is None or b_ == 0) else f'{a / b_:.{d}f}'

    # three-pass against single-pass, both with direct ramps
    v = ratio(t_of('panama', 'tpu-v6e', 'ffbp/fp32_high_direct'), t_of('panama', 'tpu-v6e', 'ffbp/fp32_fast_direct'))
    if v: num['f16.ratio.v6e'] = v
    v = ratio(t_of('panama', 'tpu-v5e', 'ffbp/fp32_high_direct'), t_of('panama', 'tpu-v5e', 'ffbp/fp32_fast_direct'))
    if v: num['f16.ratio.v5e'] = v
    def t_raw(s_, lab, tag):
        return (timing.get((s_, lab), {}).get(tag) or {}).get('run_s')

    v = ratio(t_raw('panama', 'gpu-l4', 'ffbp/fp32'), t_raw('panama', 'gpu-l4', 'ffbp/fp32_conv'))
    if v: num['fair.l4.convgain32'] = v
    v = ratio(t_raw('panama', 'cpu-c4d16', 'ffbp/fp64_conv_direct'), t_raw('panama', 'cpu-c4d16', 'ffbp/fp32_conv_direct'))
    if v: num['fair.cpu.speedup'] = v
    v = ratio(t_raw('panama', 'gpu-l4', 'ffbp/f16'), t_raw('panama', 'gpu-l4', 'ffbp/f16_conv'), 2)
    if v: num['fair.l4.convgain'] = v
    # the kernel builds against the XLA program, per device (Panama, float32 class and sixteen-bit)
    kj = json.load(open(f'{R}/kernels.json')) if os.path.exists(f'{R}/kernels.json') else {}
    same = kj.get('gpu-l4', {}).get('cuda5', {})              # the L4's JAX rows timed on the kernel build's own instance (fifth build's session)

    def t_base(lab, tag):                  # host memory to host memory, as every time in the paper
        return t_raw('panama', lab, tag)

    # the kernels against the JAX program: device times of the development sessions (kernels.json) on the
    # accelerators, the released library's own times on the CPU (no transfers there)
    for lab, sess, a_, fin, b_, key in (('tpu-v6e', 'pallas', 'ffbp/fp32_high_direct', 'pallas8', 'ffbp/fp32_high_pallas2_direct', 'v6e.3'),
                                        ('tpu-v5e', 'pallas', 'ffbp/fp32_high_direct', 'pallas8', 'ffbp/fp32_high_pallas2_direct', 'v5e.3'),
                                        ('gpu-l4', 'cuda5', 'ffbp/fp32_conv', 'cuda7', 'ffbp/fp32_cuda', 'l4.32')):
        x = (kj.get(lab, {}).get(sess, {}).get(a_) or {}).get('run_s')
        y = (kj.get(lab, {}).get(fin, {}).get(b_) or {}).get('run_s')
        if x and y:
            num[f'kgain.{key}'], num[f'kbase.{key}.s'], num[f'knew.{key}.s'] = f'{x / y:.1f}', fmt(x, 1), fmt(y, 1)
    x, y = t_raw('panama', 'cpu-c4d16', 'ffbp/fp32'), t_raw('panama', 'cpu-c4d16', 'ffbp/fp32_cpp')
    if x and y:
        num['kgain.cpu.32'], num['kbase.cpu.32.s'], num['knew.cpu.32.s'] = f'{x / y:.0f}', fmt(x, 0), fmt(y, 1)
    for i_, bld in enumerate(('cpp', 'cpp2', 'cpp3', 'cpp4'), 1):
        v_ = (kj.get('cpu-c4d16', {}).get(bld, {}).get('ffbp/fp32_cpp') or {}).get('run_s')
        if v_:
            num[f'kcpu.{i_}.s'] = fmt(v_, 1)
    t32, t16 = t_raw('panama', 'gpu-l4', 'ffbp/fp32_cuda'), t_raw('panama', 'gpu-l4', 'ffbp/f16_cuda')
    if t32 and t16:
        num['l4.f16.gain.s'] = fmt(t32 - t16, 1)
    v = ratio(t_of('panama', 'gpu-l4', 'ffbp/f16_conv'), t_of('panama', 'tpu-v6e', 'ffbp/fp32_fast_direct'))
    if v: num['concl.v6e.vs.l4'] = v
    v = ratio(t_of('panama', 'gpu-l4', 'ffbp/fp32_conv'), t_of('panama', 'tpu-v6e', 'ffbp/fp32_high_direct'))
    if v: num['concl.v6e.vs.l4.fp32'] = v
    num['concl.v6e.price.vs.l4'] = f"{PRICE['tpu-v6e'] / PRICE['gpu-l4']:.1f}"
    num['concl.cpu.price.vs.l4'] = f"{PRICE['cpu-c4d16'] / PRICE['gpu-l4']:.1f}"
    # phase and amplitude error at the brightest 1% of reference pixels (oss/bright_scatterer_errors.py)
    _b = bright_scatterers()
    if _b:
        _good = [v for k, v in _b.items() if 'fast_pallas' not in k and 'pfa' not in k]
        num['bs.good.ph99'] = f"{max(v['phase_p99_deg'] for v in _good):.1f}"
        num['bs.good.phmax'] = f"{max(v['phase_max_deg'] for v in _good):.1f}"
        _sp = [v for k, v in _b.items() if 'fast_pallas' in k]
        num['bs.sp.ph99'] = f"{max(v['phase_p99_deg'] for v in _sp):.1f}"
        num['bs.sp.phmax'] = f"{max(v['phase_max_deg'] for v in _sp):.1f}"
        _pf = [v for k, v in _b.items() if 'pfa' in k]
        num['bs.pfa.ph99'] = f"{max(v['phase_p99_deg'] for v in _pf):.1f}"
        num['bs.pfa.phmax'] = f"{max(v['phase_max_deg'] for v in _pf):.1f}"
    # the measured region times behind the full-image estimates of Table I (results/comparison): RITSAR and bpBasic on
    # the 512 by 512 lock region with all pulses, ISCE3 on 256 by 256 patches; the estimates scale them by pixel count
    _cmp = os.path.join(os.path.dirname(R), 'comparison')
    if 'panama' in info:
        _px = info['panama']['nx'] * info['panama']['ny']
        num['oss.px.ratio.region'] = f'{_px / 512 ** 2:.0f}'
        num['oss.px.ratio.patch'] = f'{_px / 256 ** 2:,.0f}'.replace(',', '{,}')
    _f = os.path.join(_cmp, 'c4d_ritsar.json')
    if os.path.exists(_f):
        num['oss.ritsar.region.s'] = f"{json.load(open(_f))['runs']['as published, 16x']['seconds']:.0f}"
    _f = os.path.join(_cmp, 'c4d_hw.log')
    if os.path.exists(_f):
        _t = open(_f).read()
        for _pat, _k in ((r'panama nfft 0: ([0-9.]+) s', 'oss.bpb17.region.s'), (r'panama nfft 262144: ([0-9.]+) s', 'oss.bpb18.region.s')):
            _mm = re.search(_pat, _t)
            if _mm:
                num[_k] = f'{float(_mm.group(1)):.0f}'
    for _pat, _k in (('c4d_isce3_*.json', 'oss.isce3.patch.s'), ('isce3gpu_*.json', 'oss.isce3cuda.patch.s')):
        _v = []
        for _f in glob.glob(os.path.join(_cmp, _pat)):
            _d = json.load(open(_f))
            if _d.get('patch', {}).get('L') == 256 and _d.get('isce3', {}).get('seconds'):
                _v.append(_d['isce3']['seconds'])
        if _v:
            num[_k] = f'{sum(_v) / len(_v):.1f}'
    # the ISCE3 CUDA patch behind the estimate of Table I is 1024 by 1024 pixels at the scene center (isce3gpu_big.json)
    _f = os.path.join(_cmp, 'isce3gpu_big.json')
    if os.path.exists(_f) and 'panama' in info:
        _d = json.load(open(_f))
        _L = _d.get('patch', {}).get('L')
        if _L and _d.get('isce3', {}).get('seconds'):
            num['oss.isce3cuda.bigpatch.s'] = f"{_d['isce3']['seconds']:.1f}"
            num['oss.isce3cuda.bigpatch.px'] = f'{_L:,}'.replace(',', '{,}')
            num['oss.px.ratio.bigpatch'] = f"{info['panama']['nx'] * info['panama']['ny'] / _L ** 2:.0f}"
    _th, _tl = t_raw('panama', 'gpu-h100', 'ffbp/fp32_cuda'), t_raw('panama', 'gpu-l4', 'ffbp/fp32_cuda')
    if _th and _tl:
        num['concl.h100.speed.vs.l4'] = f'{_tl / _th:.1f}'
    _tc, _tg = t_raw('panama', 'cpu-c4d16', 'ffbp/fp32_cpp'), t_raw('panama', 'gpu-l4', 'ffbp/fp32_cuda')
    if _tc and _tg:
        num['concl.cpu.time.vs.l4'] = f'{_tc / _tg:.1f}'
    try:
        _r = float(num['c.panama.cpu-c4d16.ffbp.fp32_conv_direct.usd']) / float(num['c.panama.gpu-l4.ffbp.fp32.usd'])
        num['concl.cpu.vs.l4'] = f"{_r:.1f}" if _r < 10 else f"{_r:.0f}"
    except KeyError:
        pass
    # power: L4 measured watts times device time; TPU and CPU bounds from design figures
    for lab, key, lo, hi in (('tpu-v5e', 'v5e', 120, 200), ('tpu-v6e', 'v6e', 200, 350)):
        t = t_of('panama', lab, 'ffbp/fp32_high_direct')
        if t:
            num[f'pw.{key}.3.lo'] = f'{lo * t / 1000:.1f}'
            num[f'pw.{key}.3.hi'] = f'{hi * t / 1000:.1f}'
    for tag, key in (('ffbp/f16_conv', 'ffbp'), ('bp/cubic', 'bp'), ('ffbp/fp32_conv', 'ffbp32')):
        _, _, w = tim('panama', 'gpu-l4', ktag('gpu-l4', tag))
        t = t_of('panama', 'gpu-l4', tag)
        if w and w.get('gpu_watts_mean') and t:
            num[f'pw.l4.{key}.kj'] = f"{w['gpu_watts_mean'] * t / 1000:.2f}"
            num[f'pw.l4.{key}.w'] = f"{w['gpu_watts_mean']:.0f}"
    t = t_of('panama', 'tpu-v5e', 'ffbp/fp32_fast_direct')
    if t:
        num['pw.v5e.lo'], num['pw.v5e.hi'] = f'{120 * t / 1000:.1f}', f'{200 * t / 1000:.1f}'
    t = t_of('panama', 'tpu-v6e', 'ffbp/fp32_fast_direct')
    if t:
        num['pw.v6e.lo'], num['pw.v6e.hi'] = f'{200 * t / 1000:.1f}', f'{350 * t / 1000:.1f}'
    t, mon = t_of('panama', 'cpu-c4d16', 'ffbp/fp32_cpp'), (t_of('panama', 'cpu-c4d16', 'ffbp/fp32_cpp', 'stream') or {}).get('monitor')
    if t and mon:
        occ = min(1.0, (mon.get('cpu_util') or 1.0) * (mon.get('ncpu') or 16) / 8.0)
        num['pw.cpu.kj'] = f"{400 * 8 / 128 * occ * t / 1000:.2f}"
        num['pw.cpu.occ'] = f"{100 * occ:.0f}"
    # reference cost: n2-highmem-48 on demand in us-central1, 48 x 0.031611 + 384 x 0.004237 = 3.144 USD/h (billing catalog, 2026-10-07)
    rt = {}
    for f in glob.glob(f'{R}/timing/*_ref.json'):
        s_ = os.path.basename(f).split('_')[0]
        rt[s_] = json.load(open(f)).get('bp/numba_fp64', {}).get('run_s')
    if rt.get('panama'):
        num['ref.panama.s'] = f"{rt['panama']:,.0f}"
        num['ref.panama.usd'] = f"{3.144 / 3600 * rt['panama']:.2f}"
        num['ref.panama.usd1k'] = f"{3.144 / 3.6 * rt['panama']:,.0f}"
    # profile numbers
    for f in glob.glob(f'{R}/logs/profile_*.json'):
        d = json.load(open(f))
        lab = d['label'].replace('tpu-', '').replace('gpu-', '')
        pol = 'fp32_fast' if 'tpu' in d['label'] else 'f16'
        st = {(x['policy'], x['stage']): x['seconds'] for x in d['stages']}
        g = lambda n: st.get((pol, n)) or st.get(('fp32_fast', n)) or st.get(('bf16_mm', n))
        for short, name in (('rot', 'rotate_direct'), ('dk', 'dec_k_dense'), ('dkconv', 'dec_k_conv'), ('dkband', 'dec_k_banded'), ('dp', 'dec_p_dense'), ('dpconv', 'dec_p_conv'), ('dpband', 'dec_p_banded')):
            if g(name):
                num[f'prof.{lab}.{short}'] = f'{1e3 * g(name):.1f}'
        if g('dec_k_dense') and g('dec_p_dense'):
            num[f'prof.{lab}.mm'] = f"{1e3 * (g('dec_k_dense') + g('dec_p_dense')):.1f}"
            flops = 2.0 * 2 * d['P'] * d['K'] * d['Ko'] + 2.0 * 2 * d['Ko'] * d['P'] * d['Po']
            num[f'prof.{lab}.tflops'] = f"{flops / (g('dec_k_dense') + g('dec_p_dense')) / 1e12:.0f}"
        if g('rotate_direct'):
            num[f'prof.{lab}.rotgbs'] = f"{(2 * 4 * d['P'] * d['K'] + 2 * 2 * 4 * d['P'] * d['K']) / g('rotate_direct') / 1e9:.0f}"
    # polar format numbers
    for s_, d in info.items():
        if s_ == 'panama':
            num['pfa.P'] = f"{d['vectors']:,}"
            num['data.griddrift'] = f"{d['grid_drift_hz'] / d['df']:.2f}"
    for (s_, lab), d in timing.items():
        pf = d.get('_meta', {}).get('pfa')
        if s_ == 'panama' and pf:
            num['pfa.nfx'], num['pfa.nfy'] = f"{pf['nfx']:,}", f"{pf['nfy']:,}"
    # cost of the polar-format correction per device
    for lab, base_tag, corr_tag, key in (('gpu-l4', 'pfa/fp32_taps', 'pfa/fp32_taps_corr', 'l4'), ('cpu-c4d16', 'pfa/fp32_taps', 'pfa/fp32_taps_corr', 'cpu'), ('tpu-v6e', 'pfa/fp32', 'pfa/fp32_corr', 'v6e'), ('tpu-v5e', 'pfa/fp32_taps', 'pfa/fp32_taps_corr', 'v5e')):
        a_, b_ = t_of('panama', lab, base_tag), t_of('panama', lab, corr_tag)
        if a_ and b_:
            num[f'pfa.corr.{key}.add'] = f'{b_ - a_:.1f}'
            num[f'pfa.corr.{key}.factor'] = f'{b_ / a_:.0f}'
    num['pfa.corner.shift'] = '10'
    def usd_of(s_, lab, tag):
        run, sp, _ = tim(s_, lab, tag)
        per = sp or run
        return None if per is None else PRICE[lab] / 3600 * per * 1000

    num['concl.h100.price.vs.l4'] = f"{PRICE['gpu-h100'] / PRICE['gpu-l4']:.0f}"
    num['concl.a100.price.vs.l4'] = f"{PRICE['gpu-a100'] / PRICE['gpu-l4']:.1f}"
    # the two 80 GB GPUs on Panama: per-image times of the timed loop (as the cost column), costs at list price
    def per_of(lab, tag):
        run, sp, _ = tim('panama', lab, tag)
        return sp or run
    pv6, ph, pa, pl = per_of('tpu-v6e', 'ffbp/fp32_high_pallas2_direct'), per_of('gpu-h100', 'ffbp/fp32_cuda'), per_of('gpu-a100', 'ffbp/fp32_cuda'), per_of('gpu-l4', 'ffbp/fp32_cuda')
    if ph and pa and pv6 and pl:
        num['h100.vs.v6e.speed'] = f'{pv6 / ph:.1f}'
        num['a100.vs.v6e.speed'] = f'{pv6 / pa:.1f}'
        num['h100.cost.vs.l4'] = f"{usd_of('panama', 'gpu-h100', 'ffbp/fp32_cuda') / usd_of('panama', 'gpu-l4', 'ffbp/fp32_cuda'):.1f}"
        num['a100.cost.vs.l4'] = f"{usd_of('panama', 'gpu-a100', 'ffbp/fp32_cuda') / usd_of('panama', 'gpu-l4', 'ffbp/fp32_cuda'):.1f}"
        num['h100.cost.vs.v6e'] = f"{usd_of('panama', 'gpu-h100', 'ffbp/fp32_cuda') / usd_of('panama', 'tpu-v6e', 'ffbp/fp32_high_pallas2_direct'):.1f}"
        f16h, f16a = per_of('gpu-h100', 'ffbp/f16_cuda'), per_of('gpu-a100', 'ffbp/f16_cuda')
        if f16h and f16a:
            num['h100.f16.saving.pct'] = f'{100 * (1 - f16h / ph):.0f}'
            num['a100.f16.saving.pct'] = f'{100 * (1 - f16a / pa):.0f}'
        # speedup of each device's reduced-precision configuration over its float32-class one (timed-loop times)
        _sp = {}
        for _lab, _hi, _lo in (('gpu-l4', 'ffbp/fp32_cuda', 'ffbp/f16_cuda'), ('gpu-a100', 'ffbp/fp32_cuda', 'ffbp/f16_cuda'), ('gpu-h100', 'ffbp/fp32_cuda', 'ffbp/f16_cuda'),
                                ('tpu-v6e', 'ffbp/fp32_high_pallas2_direct', 'ffbp/fp32_fast_pallas2_direct'), ('tpu-v5e', 'ffbp/fp32_high_pallas2_direct', 'ffbp/fp32_fast_pallas2_direct')):
            _a, _b = per_of(_lab, _hi), per_of(_lab, _lo)
            if _a and _b:
                _sp[_lab] = _a / _b
        if len(_sp) == 5:
            _g = [_sp[k] for k in ('gpu-l4', 'gpu-a100', 'gpu-h100')]
            num['prec.gpu.speedup.lo'], num['prec.gpu.speedup.hi'] = f'{min(_g):.2f}', f'{max(_g):.2f}'
            num['prec.v6e.speedup'], num['prec.v5e.speedup'] = f"{_sp['tpu-v6e']:.2f}", f"{_sp['tpu-v5e']:.2f}"
            num['prec.speedup.lo'], num['prec.speedup.hi'] = f'{min(_sp.values()):.2f}', f'{max(_sp.values()):.1f}'
        # the float32-class cost of every other device over the L4's, Panama
        others = [usd_of('panama', l_, t_) / usd_of('panama', 'gpu-l4', 'ffbp/fp32_cuda') for l_, t_ in
                  (('tpu-v5e', 'ffbp/fp32_high_pallas2_direct'), ('tpu-v6e', 'ffbp/fp32_high_pallas2_direct'), ('gpu-a100', 'ffbp/fp32_cuda'),
                   ('gpu-h100', 'ffbp/fp32_cuda'), ('cpu-c4d16', 'ffbp/fp32_cpp'))]
        num['concl.others.lo'], num['concl.others.hi'] = f'{min(others):.1f}', f'{max(others):.1f}'
        num['concl.cpu.cost.vs.l4'] = f"{usd_of('panama', 'cpu-c4d16', 'ffbp/fp32_cpp') / usd_of('panama', 'gpu-l4', 'ffbp/fp32_cuda'):.1f}"
        num['a100.time.vs.v6e'] = f'{pa / pv6:.1f}'
    eh, el = per_of('gpu-h100', 'bp/cubic'), per_of('gpu-l4', 'bp/cubic')
    if eh and el:
        num['h100.exact.vs.l4.speed'] = f'{el / eh:.1f}'
        num['h100.exact.cost.vs.l4'] = f"{usd_of('panama', 'gpu-h100', 'bp/cubic') / usd_of('panama', 'gpu-l4', 'bp/cubic'):.1f}"

    u = usd_of('panama', 'gpu-l4', 'ffbp/fp32_fast_conv')
    if u:
        num['c.l4.tf32.usd'] = f'{u:.2f}'
    for s_ in ('panama', 'melbourne', 'iowa'):
        for key, lab, tag in (('l4.tf32', 'gpu-l4', 'ffbp/fp32_fast_conv'), ('l4.fp32', 'gpu-l4', 'ffbp/fp32_conv'), ('l4.f16', 'gpu-l4', 'ffbp/f16_conv'),
                              ('v6e.high', 'tpu-v6e', 'ffbp/fp32_high_direct'), ('v5e.high', 'tpu-v5e', 'ffbp/fp32_high_direct'),
                              ('v6e.fast', 'tpu-v6e', 'ffbp/fp32_fast_direct'), ('v5e.fast', 'tpu-v5e', 'ffbp/fp32_fast_direct')):
            u = usd_of(s_, lab, ktag(lab, tag, s_))
            if u:
                num[f'c.{s_}.{key}.usd'] = f'{u:.2f}'
    # exact backprojection's time against the factorized images, and the float16 builds' loss
    for tag, key, ref_ in (('bp/cuda_f16', 'bp.time.vs.ffbp16', 'ffbp/fp32_cuda'), ('bp/cuda_fp32', 'bp.time.vs.ffbp32', 'ffbp/fp32_cuda')):
        v = ratio(t_raw('panama', 'gpu-l4', tag), t_raw('panama', 'gpu-l4', ref_), 0)
        if v: num[key] = v
    # the same over Panama and Melbourne (the two collections where exact backprojection is not more accurate)
    tr, cr = [], []
    for s_ in ('panama', 'melbourne'):
        for tag in ('bp/cuda_f16', 'bp/cuda_fp32'):
            a_, b_ = t_raw(s_, 'gpu-l4', tag), t_raw(s_, 'gpu-l4', 'ffbp/fp32_cuda')
            if a_ and b_:
                tr.append(a_ / b_)
            u1, u2 = usd_of(s_, 'gpu-l4', tag), usd_of(s_, 'gpu-l4', 'ffbp/fp32_cuda')
            if u1 and u2:
                cr.append(u1 / u2)
    if tr:
        num['bp.time.pm.lo'], num['bp.time.pm.hi'] = f'{min(tr):.0f}', f'{max(tr):.0f}'
    if cr:
        num['bp.cost.pm.lo'], num['bp.cost.pm.hi'] = f'{min(cr):.0f}', f'{max(cr):.0f}'
    ri = rows_of(m, 'iowa')
    if ('gpu-l4', 'ffbp/fp32_cuda') in ri and ('gpu-l4', 'bp/cuda_fp32') in ri and ('gpu-l4', 'bp/cuda_f16') in ri:
        d1 = ri[('gpu-l4', 'ffbp/fp32_cuda')]['err_db'] - ri[('gpu-l4', 'bp/cuda_f16')]['err_db']
        d2 = ri[('gpu-l4', 'ffbp/fp32_cuda')]['err_db'] - ri[('gpu-l4', 'bp/cuda_fp32')]['err_db']
        num['bp.iowa.gain.lo'], num['bp.iowa.gain.hi'] = f'{min(d1, d2):.1f}', f'{max(d1, d2):.1f}'
    pr_ = rows_of(m, 'panama')
    if ('gpu-l4', 'ffbp/f16_cuda') in pr_ and ('gpu-l4', 'ffbp/fp32_cuda') in pr_:
        num['l4.f16.loss'] = f"{pr_[('gpu-l4', 'ffbp/f16_cuda')]['err_db'] - pr_[('gpu-l4', 'ffbp/fp32_cuda')]['err_db']:.1f}"
    if ('gpu-l4', 'ffbp/f16tc_cuda') in pr_ and ('gpu-l4', 'ffbp/fp32_cuda') in pr_:
        num['l4.f16tc.loss'] = f"{pr_[('gpu-l4', 'ffbp/f16tc_cuda')]['err_db'] - pr_[('gpu-l4', 'ffbp/fp32_cuda')]['err_db']:.1f}"
    # single-pass penalties, polar-format time ratio, price fraction, TPU correction slowdown
    pr0 = rows_of(m, 'panama')
    def err_(lab, tag):
        r = pr0.get((lab, tag)); return None if r is None else r['err_db']
    e_sp, e_3, e_l4f16 = err_('tpu-v6e', 'ffbp/fp32_fast_pallas2_direct'), err_('tpu-v6e', 'ffbp/fp32_high_pallas2_direct'), err_('gpu-l4', 'ffbp/f16_cuda')
    if e_sp is not None and e_3 is not None:
        num['sp.vs.3pass.db'] = f'{e_sp - e_3:.0f}'
    if e_sp is not None and e_l4f16 is not None:
        num['sp.vs.l4f16.db'] = f'{e_sp - e_l4f16:.1f}'
    v = ratio(t_raw('panama', 'gpu-l4', 'pfa/fp32_taps_corr'), t_raw('panama', 'gpu-l4', 'ffbp/fp32_cuda'), 2)
    if v: num['pfa.over.ffbp.l4'] = v
    v = ratio(t_raw('panama', 'cpu-c4d16', 'pfa/fp32_taps_corr'), t_raw('panama', 'cpu-c4d16', 'ffbp/fp32_cpp'), 2)
    if v: num['pfa.over.ffbp.cpu'] = v
    num['concl.l4.price.frac'] = f"{PRICE['gpu-l4'] / PRICE['tpu-v6e']:.2f}"
    v = ratio(t_raw('panama', 'tpu-v6e', 'pfa/fp32_corr'), t_raw('panama', 'gpu-l4', 'pfa/fp32_taps_corr'), 0)
    if v: num['pfa.tpu.vs.l4'] = v
    v = ratio(t_raw('panama', 'tpu-v5e', 'pfa/fp32_taps_corr'), t_raw('panama', 'gpu-l4', 'pfa/fp32_taps_corr'), 0)
    if v: num['pfa.v5e.vs.l4'] = v
    # polar format against the factorized float32 image on the L4 (now, and with the JAX program) and on the CPU
    up, uf = usd_of('panama', 'gpu-l4', 'pfa/fp32_taps_corr'), usd_of('panama', 'gpu-l4', 'ffbp/fp32_cuda')
    if up and uf:
        num['pfa.vs.ffbp.l4'] = f'{uf / up:.1f}'
    uf0 = usd_of('panama', 'gpu-l4', 'ffbp/fp32_conv')
    if up and uf0:
        num['pfa.vs.ffbp.l4.before'] = f'{uf0 / up:.0f}'
    try:
        num['pfa.vs.ffbp.cpu'] = f"{float(num['c.panama.cpu-c4d16.ffbp.fp32_conv_direct.usd']) / float(num['c.panama.cpu-c4d16.pfa.fp32_taps_corr.usd']):.0f}"
    except (KeyError, ValueError):
        pass
    ub, uf = usd_of('panama', 'gpu-l4', 'bp/cuda_f16'), usd_of('panama', 'gpu-l4', 'ffbp/fp32_cuda')
    if ub and uf:
        num['bp.vs.ffbp32.lo'] = f'{ub / uf:.0f}'
    # exact backprojection against the factorized images of the L4
    for tag, key, ref_ in (('bp/cuda_f16', 'bp.vs.ffbp16', 'ffbp/f16_cuda'), ('bp/cuda_fp32', 'bp.vs.ffbp32', 'ffbp/fp32_cuda')):
        ub, uf = usd_of('panama', 'gpu-l4', tag), usd_of('panama', 'gpu-l4', ref_)
        if ub and uf:
            num[key] = f'{ub / uf:.0f}'
    # the L4's saving from float16, and the XLA-program spread of the three accelerators
    u16, u32 = usd_of('panama', 'gpu-l4', 'ffbp/f16_cuda'), usd_of('panama', 'gpu-l4', 'ffbp/fp32_cuda')
    if u16 and u32:
        num['l4.f16.saving.pct'] = f'{100 * (1 - u16 / u32):.0f}'
    for lab, key in (('tpu-v6e', 'v6e'), ('tpu-v5e', 'v5e')):
        u1, u3 = usd_of('panama', lab, 'ffbp/fp32_fast_pallas2_direct'), usd_of('panama', lab, 'ffbp/fp32_high_pallas2_direct')
        if u1 and u3:
            num[f'sp.saving.{key}.pct'] = f'{100 * (1 - u1 / u3):.0f}'
    us0 = [usd_of('panama', lab, tag) for lab, tag in (('gpu-l4', 'ffbp/fp32_conv'), ('tpu-v5e', 'ffbp/fp32_high_direct'), ('tpu-v6e', 'ffbp/fp32_high_direct'))]
    if all(us0):
        num['spread0.panama.fp32.pct'] = f'{100 * (max(us0) / min(us0) - 1):.0f}'
    # spread of the three accelerators at float32 accuracy, per scene
    for s_ in ('panama', 'melbourne', 'iowa'):
        us = [usd_of(s_, lab, ktag(lab, tag, s_)) for lab, tag in (('gpu-l4', 'ffbp/fp32_conv'), ('tpu-v5e', 'ffbp/fp32_high_direct'), ('tpu-v6e', 'ffbp/fp32_high_direct'))]
        if all(us):
            num[f'spread.{s_}.fp32.pct'] = f'{100 * (max(us) / min(us) - 1):.0f}'
        us = [usd_of(s_, lab, ktag(lab, tag, s_)) for lab, tag in (('gpu-l4', 'ffbp/f16_conv'), ('tpu-v5e', 'ffbp/fp32_fast_direct'), ('tpu-v6e', 'ffbp/fp32_fast_direct'))]
        if all(us):
            num[f'spread.{s_}.16.pct'] = f'{100 * (max(us) / min(us) - 1):.0f}'

    r = rows_of(m, 'panama').get(('gpu-l4', 'pfa/fp32_corr'))
    if r:
        num['pfa.corr.screen.gain'] = f"{r['err_db'] - r['screen']['err_db']:.1f}"

    for (s_, lab), d in timing.items():
        pf = d.get('_meta', {}).get('pfa') or {}
        if pf.get('max_shift_px'):
            num[f'pfa.shift.{s_}.az'] = f"{pf['max_shift_px'][0]:.0f}"
            num[f'pfa.shift.{s_}.rg'] = f"{pf['max_shift_px'][1]:.0f}"
            if s_ in info:
                num[f'pfa.shift.{s_}.azm'] = f"{pf['max_shift_px'][0] * info[s_]['spx']:.1f}"
                num[f'pfa.shift.{s_}.rgm'] = f"{pf['max_shift_px'][1] * info[s_]['spy']:.1f}"
    # cost of the 16x exact rows
    for tag, key in (('bp/cuda_f16_ov16', 'f16'), ('bp/cuda_fp32_ov16', 'fp32')):
        t = t_of('panama', 'gpu-l4', tag)
        if t:
            num[f'c16.{key}.usd'] = f"{PRICE['gpu-l4'] / 3600 * t * 1000:.1f}"
    # matched-accuracy time ratio v6e three-pass vs L4 float16
    v = ratio(t_of('panama', 'gpu-l4', 'ffbp/f16_conv'), t_of('panama', 'tpu-v6e', 'ffbp/fp32_high_direct'))
    if v: num['concl.v6e.vs.l4.matched'] = v
    # worst-case phase extreme of single-pass products over the three scenes
    ph = {s_: rows_of(m, s_)[('tpu-v6e', 'ffbp/fp32_fast_pallas2_direct')]['phase_deg']['max'] for s_ in SCENE if ('tpu-v6e', 'ffbp/fp32_fast_pallas2_direct') in rows_of(m, s_)}
    if ph:
        w_ = max(ph, key=ph.get)
        num['sp.phmax.worst'], num['sp.phmax.worst.scene'] = f'{ph[w_]:.0f}', SCENE[w_]
    # float32 vs float64 on the CPU
    a_, b_ = rows_of(m, 'panama').get(('cpu-c4d16', 'ffbp/fp32_conv_direct')), rows_of(m, 'panama').get(('cpu-c4d16', 'ffbp/fp64_conv_direct'))
    if a_ and b_:
        num['cpu.f32vsf64.db'] = f"{a_['err_db'] - b_['err_db']:.1f}"
    c_ = rows_of(m, 'panama').get(('cpu-c4d16', 'ffbp/fp32_cpp'))
    if c_ and b_:
        num['cpu.cppvsf64.db'] = f"{c_['err_db'] - b_['err_db']:.1f}"
    # corrected polar format on the other scenes
    for s_ in ('melbourne', 'iowa'):
        r = rows_of(m, s_).get(('gpu-l4', 'pfa/fp32_corr'))
        if r:
            num[f'p.{s_}.pfacorr.err'] = f"{r['err_db']:.1f}"
    cc = f'{R}/pfa_center_crop.json'
    if os.path.exists(cc):
        d = json.load(open(cc))
        num['pfa.center.coh'] = f"{d['coh_mean']:.3f}"
        num['pfa.center.quad'] = f"{d['quad_rad']:.0f}"
        num['pfa.center.err'] = f"{d['err_corr_db']:.0f}"
    # FastSAR against the open-source backprojections that form an image (results/comparison/oss_times.json; torchbp's exact
    # backprojection returns no image of this collection): ratios of their times to FastSAR's factorized float32 time
    # on the same instance, host memory to host memory
    oss_t = f'{R}/oss_times.json'
    if os.path.exists(oss_t):
        mine = {'cpu-c4d16': t_raw('panama', 'cpu-c4d16', 'ffbp/fp32_cpp'), 'gpu-l4': t_raw('panama', 'gpu-l4', 'ffbp/fp32_cuda')}
        rows = [r for r in json.load(open(oss_t)) if r[2] == 'bp' and r[1] in mine and mine[r[1]] and not r[0].startswith('torchbp')]
        # MatX (measured on the L4, cloud/matx) is reported on its own: the ratio range below is over the estimated times
        matx = {r[0]: r[3] for r in rows if r[0].startswith('MatX')}
        rows = [r for r in rows if not r[0].startswith('MatX')]
        if matx and mine['gpu-l4']:
            ship, fixed = matx['MatX sar_bp, as shipped'], matx['MatX sar_bp, float64 coordinates']
            num['oss.matx.shipped.s'], num['oss.matx.fixed.s'] = f'{ship:.1f}', f'{fixed:.1f}'
            num['oss.matx.ffbp.ratio'] = f"{fixed / mine['gpu-l4']:.1f}"
            lin = t_raw('panama', 'gpu-l4', 'bp/linear')
            if lin:
                num['exact.linear.l4.s'] = f'{lin:.1f}'
                num['oss.matx.vs.linear.abs.pct'] = f'{abs(100 * (fixed / lin - 1)):.0f}'
        def sig2(x):
            d = 10 ** max(0, int(math.floor(math.log10(x))) - 1)
            return f'{int(round(x / d) * d):,}'.replace(',', '{,}')
        for dev, key in (('cpu-c4d16', 'cpu'), ('gpu-l4', 'l4')):
            isc = [r[3] for r in rows if r[1] == dev and r[0].startswith('ISCE3')]
            if isc:
                num[f'oss.isce3.{key}.ratio'] = sig2(isc[0] / mine[dev])
        ratios = [r[3] / mine[r[1]] for r in rows]
        if ratios:
            num['oss.ratio.min'], num['oss.ratio.max'] = sig2(min(ratios)), sig2(max(ratios))
    release_numbers(m, timing, t_raw, usd_of)
    truth_numbers()
    if RECORDS == '0.4.1':
        numbers_041(m, timing, tim, usd_of)
    ov = f'{R}/historical.json'                  # the reference's convergence (the reference itself is unchanged)
    if os.path.exists(ov):
        num.update(json.load(open(ov)))
    gen['power'] = '\n'.join(gen_power(num))                  # after every token exists
    for k, v in gen.items():
        open(f'{OUT}/gen/{k}.tex', 'w').write(v + '\n')
    json.dump(num, open(f'{OUT}/numbers.json', 'w'), indent=1, sort_keys=True)
    # ---- splice
    tex = open(f'{OUT}/paper.src.tex').read()
    for k, v in gen.items():
        pat = re.compile(r'(% BEGIN GEN ' + re.escape(k) + r'\n).*?(% END GEN ' + re.escape(k) + r'\n)', re.S)
        tex = pat.sub(lambda mm: mm.group(1) + v + '\n' + mm.group(2), tex)
    missing = []

    def sub(mm):
        if mm.group(1) not in num:
            missing.append(mm.group(1))
            return r'\textit{[running]}' if os.environ.get('INTERIM') else '??'
        v = num[mm.group(1)]
        if re.fullmatch(r'-\d+(\.\d+)?', v):                       # a negative number in prose gets a mathematical minus
            return f'${v}$'
        return v

    tex = re.sub(r'@@([^@\s]+)@@', sub, tex)
    tex = order_bibliography(tex)
    tex = tex.replace('\\textquoteright s', "'s")      # possessives in generated captions as plain apostrophes
    open(f'{OUT}/paper.tex', 'w').write(tex)
    print('missing numbers:', sorted(set(missing)))
    for _ in range(2):
        r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'paper.tex'], cwd=OUT, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:])
        sys.exit(1)
    print([l for l in r.stdout.splitlines() if 'Output written' in l][:1])
    # the tables of every configuration, outside the paper
    for _ in range(2):
        r2 = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'supplement_tables.tex'], cwd=OUT, capture_output=True, text=True)
    print([l for l in r2.stdout.splitlines() if 'Output written' in l][:1] or r2.stdout[-500:])


if __name__ == '__main__':
    main()
