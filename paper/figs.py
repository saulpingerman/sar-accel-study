#!/usr/bin/env python3
"""Figures of both papers from the records that build.py reads (build.rp).

  python3 paper/figs.py                          every figure of the arXiv version, from the 0.4.1 records
  TEASER_VARIANT=trs python3 paper/figs.py       the T-RS paper's Figures 1, 4 and 5 (teaser_trs, rings_trs, speed_cost_trs)
                                                 and the figures both papers share
  python3 paper/figs.py sweep_trs                the T-RS supplement's plan-sweep figure
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype'] = 42      # TrueType text: no Type 3 fonts in the PDFs (IEEE PDF check)
plt.rcParams['ps.fonttype'] = 42

sys.path.insert(0, 'paper')
from build import PRICE, DEV, SCENE, config_name, rows_of, load_metrics, rp, score_truth64, bright_scatterers, RECORDS  # noqa: E402

R = 'results/fastsar'
FIG = 'paper/fig'
COL = {'tpu-v5e': '#1b6ca8', 'tpu-v6e': '#0b3d91', 'gpu-l4': '#2e8b57', 'cpu-c4d16': '#b5651d', 'gpu-a100': '#c2185b', 'gpu-h100': '#6a1b9a'}
MARK = {'bp': 'o', 'ffbp': 's', 'pfa': '^'}


def teaser(m):
    """The key figure: cost against error for every selected configuration; only the Pareto front is labeled."""
    rows = rows_of(m, 'panama')
    timing = {lab: json.load(open(rp(f'timing/panama_{lab}.json'))) for lab in ('gpu-l4', 'tpu-v6e', 'tpu-v5e', 'cpu-c4d16', 'gpu-a100', 'gpu-h100')}
    # (label, timing tag, metrics tag, filled, short name = key in pareto_regions_v3.json)
    record = [('gpu-l4', 'ffbp/f16_cuda', 'ffbp/f16_cuda', True, 'L4 float16'), ('gpu-l4', 'ffbp/fp32_cuda', 'ffbp/fp32_cuda', True, 'L4 float32'),
              ('gpu-l4', 'pfa/fp32_taps_corr', 'pfa/fp32_taps_corr', True, 'L4 polar format'), ('gpu-l4', 'bp/cubic', 'bp/cubic', True, 'FastSAR exact, L4'),
              ('tpu-v6e', 'ffbp/fp32_fast_pallas2_direct', 'ffbp/fp32_fast_pallas2_direct', True, 'v6e single-pass'), ('tpu-v6e', 'ffbp/fp32_high_pallas2_direct', 'ffbp/fp32_high_pallas2_direct', True, 'v6e three-pass'),
              ('tpu-v6e', 'pfa/fp32_taps_corr', 'pfa/fp32_taps_corr', True, 'v6e polar format'),
              ('tpu-v5e', 'ffbp/fp32_fast_pallas2_direct', 'ffbp/fp32_fast_pallas2_direct', True, 'v5e single-pass'), ('tpu-v5e', 'ffbp/fp32_high_pallas2_direct', 'ffbp/fp32_high_pallas2_direct', True, 'v5e three-pass'),
              ('tpu-v5e', 'pfa/fp32_taps_corr', 'pfa/fp32_taps_corr', True, 'v5e polar format'),
              ('cpu-c4d16', 'ffbp/fp32_cpp', 'ffbp/fp32_cpp', True, 'CPU float32'), ('cpu-c4d16', 'pfa/fp32_taps_corr', 'pfa/fp32_taps_corr', True, 'CPU polar format'),
              ('cpu-c4d16', 'bp/cubic', 'bp/cubic', True, 'FastSAR exact, CPU'),
              ('gpu-a100', 'ffbp/f16_cuda', 'ffbp/f16_cuda', True, 'A100 float16'), ('gpu-a100', 'ffbp/fp32_cuda', 'ffbp/fp32_cuda', True, 'A100 float32'),
              ('gpu-a100', 'bp/cubic', 'bp/cubic', True, 'FastSAR exact, A100'), ('gpu-a100', 'pfa/fp32_taps_corr', 'pfa/fp32_taps_corr', True, 'A100 polar format'),
              ('gpu-h100', 'ffbp/f16_cuda', 'ffbp/f16_cuda', True, 'H100 float16'), ('gpu-h100', 'ffbp/fp32_cuda', 'ffbp/fp32_cuda', True, 'H100 float32'),
              ('gpu-h100', 'bp/cubic', 'bp/cubic', True, 'FastSAR exact, H100'), ('gpu-h100', 'pfa/fp32_taps_corr', 'pfa/fp32_taps_corr', True, 'H100 polar format')]
    pts = []
    for lab, ttag, mtag, filled, name in record:
        t = timing[lab].get(ttag)
        r = rows.get((lab, mtag))
        if not t or not r:
            continue
        st = t.get('stream') or {}
        per = st.get('s_per_image') or t.get('run_s')
        usd = PRICE[lab] / 3600.0 * per * 1000
        pts.append(dict(lab=lab, alg=ttag.split('/')[0], filled=filled, name=name, x=usd, y=r['err_db'], mtag=mtag))
    # errors over the three Panama regions for every point (the open-source implementations were scored there only)
    # FastSAR: errors over the three regions against the float64 computation at 64 times (truth64); the open-source
    # codes: against the reference (pareto_regions_v3.json), whose own error is far below theirs
    reg = json.load(open(rp('pareto_regions_v3.json')))['configurations']
    tr = score_truth64()
    E = tr['_energy']
    tkey = {'L4 float16': 'gpu-l4_ffbp_f16_cuda', 'L4 float32': 'gpu-l4_ffbp_fp32_cuda', 'L4 polar format': 'gpu-l4_pfa_fp32_taps_corr',
            'FastSAR exact, L4': 'gpu-l4_bp_cubic8', 'FastSAR exact, CPU': 'cpu-c4d16_bp_cubic8',
            'v6e single-pass': 'tpu-v6e_ffbp_fp32_fast_pallas2_direct', 'v6e three-pass': 'tpu-v6e_ffbp_fp32_high_pallas2_direct',
            'v6e polar format': 'tpu-v6e_pfa_fp32_taps_corr', 'v5e single-pass': 'tpu-v5e_ffbp_fp32_fast_pallas2_direct',
            'v5e three-pass': 'tpu-v5e_ffbp_fp32_high_pallas2_direct', 'v5e polar format': 'tpu-v5e_pfa_fp32_taps_corr',
            'CPU float32': 'cpu-c4d16_ffbp_fp32_cpp', 'CPU polar format': 'cpu-c4d16_pfa_fp32_taps_corr',
            # the A100 and H100 run the L4's CUDA code; their whole-image errors agree with the L4's within 0.002 dB
            # (panama_metrics.json), and their region images were not scored against the 64-times computation
            'A100 float16': 'gpu-l4_ffbp_f16_cuda', 'A100 float32': 'gpu-l4_ffbp_fp32_cuda', 'FastSAR exact, A100': 'gpu-l4_bp_cubic8',
            'H100 float16': 'gpu-l4_ffbp_f16_cuda', 'H100 float32': 'gpu-l4_ffbp_fp32_cuda', 'FastSAR exact, H100': 'gpu-l4_bp_cubic8',
            # polar format on the A100 and H100 (from 0.3.1, whose L4, A100 and H100 polar-format images agree within
            # 0.08 dB whole-image error; at 0.1.7 the 0.002 dB of the other CUDA images) carries the L4's region errors too
            'A100 polar format': 'gpu-l4_pfa_fp32_taps_corr', 'H100 polar format': 'gpu-l4_pfa_fp32_taps_corr'}
    pts = [p for p in pts if tkey.get(p['name']) in tr]
    for p in pts:
        v = tr[tkey[p['name']]]
        p['y'] = float(10 * np.log10(sum(10 ** (v[r] / 10) * E[r] for r in E) / sum(E.values())))
    trs = os.environ.get('TEASER_VARIANT') == 'trs'
    if trs:      # T-RS version: every point against the reference, the pooled errors of pareto_regions_v3.json; the A100
        # and H100 carry the L4's (same CUDA code; whole-image errors within 0.002 dB, polar format within 0.1 dB)
        l4 = {'A100 float16': 'L4 float16', 'A100 float32': 'L4 float32', 'FastSAR exact, A100': 'FastSAR exact, L4', 'A100 polar format': 'L4 polar format',
              'H100 float16': 'L4 float16', 'H100 float32': 'L4 float32', 'FastSAR exact, H100': 'FastSAR exact, L4', 'H100 polar format': 'L4 polar format'}
        pts = [p for p in pts if l4.get(p['name'], p['name']) in reg]
        for p in pts:
            p['y'] = float(reg[l4.get(p['name'], p['name'])]['pooled_db'])
    oss = json.load(open(rp('oss_times.json')))
    EST = {'RITSAR', 'bpBasic, FFT $2^{17}$', 'bpBasic, FFT $2^{18}$', 'ISCE3', 'ISCE3 CUDA'}   # full-image times extrapolated from regions
    for name, lab, alg, secs, key, gray in oss:
        pts.append(dict(lab=lab, alg=alg, filled=True, name=name + (' (est.)' if name in EST else ''), x=PRICE[lab] / 3600.0 * secs * 1000, y=reg[key]['pooled_db'], oss=gray))
    for p in pts:
        p['front'] = not any(q is not p and q['x'] <= p['x'] and q['y'] <= p['y'] + 0.05 and (q['x'] < p['x'] or q['y'] < p['y'] - 0.05) for q in pts)
    front = sorted((p for p in pts if p['front']), key=lambda p: p['x'])
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    # dominated region, lightly shaded above and to the right of the front
    fx, fy = [], []
    for k, p in enumerate(front):
        if k:
            fx.append(p['x']); fy.append(front[k - 1]['y'])
        fx.append(p['x']); fy.append(p['y'])
    fx.append(2e5); fy.append(front[-1]['y'])
    ax.fill_between(fx, fy, 10, step=None, color='0.93', zorder=0)
    ax.plot(fx, fy, color='0.4', lw=1.1, zorder=2)
    top = -20.0
    for p in pts:
        if p.get('oss'):
            y = min(p['y'], top)
            ax.scatter(p['x'], y, s=46, marker='X' if p['y'] > top else 'D', c='0.55', edgecolor='0.25', linewidth=0.7, zorder=3)
            if p['y'] > top:
                ax.annotate({'GRDL FFBP': 'GRDL, factorized'}.get(p['name'], p['name']) + '\n(no image)', (p['x'], y), xytext=(0, -7), textcoords='offset points', fontsize=8, color='0.25', ha='center', va='top')
            elif p['name'].startswith('MatX'):
                # beside FastSAR's cluster: short labels to the right
                short = 'MatX, unmodified' if 'shipped' in p['name'] else 'MatX, float64\ncoordinates'
                ax.annotate(short, (p['x'], y), xytext=(6, 5), textcoords='offset points', fontsize=8, color='0.25', ha='left', va='bottom')
            else:      # the bpBasic 2^17 label sits 4 points low, clear of the grade-3 line 1 dB above its point at 0.3.1
                ax.annotate(p['name'], (p['x'], y), xytext=(-7, -4 if '2^{17}' in p['name'] else 0), textcoords='offset points', fontsize=8, color='0.25', ha='right', va='center')
            continue
        kw = dict(marker=MARK[p['alg']], linewidth=0.9, edgecolor=COL[p['lab']], zorder=3)
        if p['front']:
            ax.scatter(p['x'], p['y'], s=70, c=COL[p['lab']] if p['filled'] else 'white', **kw)
        else:
            ax.scatter(p['x'], p['y'], s=36, c=COL[p['lab']] if p['filled'] else 'white', alpha=0.35, **kw)
    # labels for the Pareto front, in the empty margin left of and below the front, with thin leader lines
    place = {'L4 polar format': (0.9, -34.5, 'left'), 'L4 float16': (0.52, -55.5, 'right'), 'L4 float32': (0.52, -64.5, 'right'),
             'FastSAR exact, L4': (9.0, -76.0, 'left')}
    names = {'FastSAR exact, L4': 'L4\nexact BP'}
    if trs:
        place = {'L4 polar format': (0.9, -34.5, 'left'), 'L4 float16': (0.47, -54.0, 'right'), 'L4 float32': (0.47, -65.0, 'right'),
                 'FastSAR exact, L4': (9.0, -66.0, 'left')}
        names = {'FastSAR exact, L4': 'L4 exact BP', 'L4 float16': 'L4 float16\nthroughout'}
    for p in front:
        if p['name'] in place:
            x, y, ha = place[p['name']]
            ax.annotate(names.get(p['name'], p['name']), (p['x'], p['y']), xytext=(x, y), textcoords='data', fontsize=7.5,
                        color=COL[p['lab']], ha=ha, va='center', fontweight='medium',
                        arrowprops=dict(arrowstyle='-', color=COL[p['lab']], lw=0.6, shrinkA=1, shrinkB=4))
    # worst FastSAR configuration of each image-quality grade, on the three-region axis. The grade is that of Section
    # V-B and Table S9 (build.py: bright-scatterer phase at the 99th percentile below 2.3 degrees, amplitude ratio over
    # the brighter half within 0.1 dB); the A100 and H100 take the L4's bright-scatterer statistics where theirs were
    # not computed. At 0.1.7 the 0.1-percentile coherence (below 0.99, below 0.999) drawn before gave the same grade to
    # every configuration; at 0.3.1 it would put polar format (0.9948) in grade 2, against grade 3 in Table S9.
    bright = bright_scatterers()

    def regime(lab, mtag, r):
        k = mtag.replace('/', '_')
        bs = bright.get(f'{lab}/{k}') or (bright.get(f'gpu-l4/{k}') if lab in ('gpu-a100', 'gpu-h100') else None)
        if bs is None or bs['phase_p99_deg'] >= 2.3:
            return 3
        return 1 if r['amp_db']['p99'] <= 0.1 else 2
    worst = {}
    for p in pts:
        if p.get('oss') is None and p.get('mtag'):
            k = regime(p['lab'], p['mtag'], rows[(p['lab'], p['mtag'])])
            worst[k] = max(worst.get(k, -1e9), p['y'])
    lines_ = [(worst[k], t, v) for k, t, v in ((1, 'grade 1: interferometric and radiometric', 'top'), (2, 'grade 2: bright-scatterer phase only', 'bottom'),
                                              (3, 'grade 3: quick-look', 'bottom')) if k in worst]
    if os.environ.get('TEASER_VARIANT') == 'trs':      # T-RS version: grades are phase and amplitude tests, not error levels
        lines_ = []
    for y, txt, va in lines_:
        ax.text(1.8e5, y - 0.6 if va == 'top' else y + 0.4, txt, fontsize=8.5, color='#7b3f9e', ha='right', va=va)
        ax.axhline(y, color='#7b3f9e', lw=0.8, ls='--', alpha=0.7, zorder=1)
    ax.text(0.13, -28.0, 'FastSAR\n(color = processor)' if trs else 'FastSAR\n(color = device)', fontsize=8.5, fontweight='bold', color='#2e5e3e', ha='left', va='center')
    ax.text(1.5e3, -23.5, 'open-source implementations' if trs else 'open-source implementations (gray)', fontsize=8.5, fontweight='bold', color='0.3', ha='center', va='bottom')
    ax.set_xscale('log')
    ax.set_xlim(0.1, 2e5)
    ax.set_ylim(-72 if trs else -86, top + 1)
    ax.set_xlabel('Cost per 1000 Panama images (US dollars, on-demand us-central1)')
    ax.set_ylabel('Error over the three scored regions (dB)' if os.environ.get('TEASER_VARIANT') == 'trs' else 'Error over three regions relative to the float64 image (dB)')
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(facecolor=COL[k], edgecolor=COL[k], label='FastSAR, ' + ('GPU L4' if k == 'gpu-l4' and not trs else DEV[k])) for k in COL]      # color = device (any marker)
    h += [Line2D([], [], marker=MARK[a], color='w', markerfacecolor='#2e8b57', markeredgecolor='#2e8b57', markersize=7, label=f'FastSAR {n}') for a, n in (('bp', 'exact BP'), ('ffbp', 'factorized BP'), ('pfa', 'polar format'))]
    h += [Line2D([], [], marker='D', color='w', markerfacecolor='0.55', markeredgecolor='0.25', markersize=6, label='open source'), Line2D([], [], marker='X', color='w', markerfacecolor='0.55', markeredgecolor='0.25', markersize=7, label='open source, no image')]
    h += [Line2D([], [], color='0.4', lw=1.1, label='Pareto front of FastSAR')]
    ax.legend(handles=h, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=4, framealpha=0.95)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(f'{FIG}/teaser_trs.pdf' if os.environ.get('TEASER_VARIANT') == 'trs' else f'{FIG}/teaser.pdf')
    plt.close(fig)


def speed_cost(m):
    """Factorized backprojection on Panama: time per image against cost per thousand images, one float32-class point
    per device (filled) and the float16 build where the device has one (open); linear axes; the Pareto front over
    the plotted points, the single-pass TPU products included as the TPUs' reduced-precision configuration."""
    sel = [('cpu-c4d16', 'ffbp/fp32_cpp', True), ('gpu-l4', 'ffbp/fp32_cuda', True), ('gpu-l4', 'ffbp/f16_cuda', False),
           ('gpu-a100', 'ffbp/fp32_cuda', True), ('gpu-a100', 'ffbp/f16_cuda', False), ('gpu-h100', 'ffbp/fp32_cuda', True), ('gpu-h100', 'ffbp/f16_cuda', False),
           ('tpu-v5e', 'ffbp/fp32_high_pallas2_direct', True), ('tpu-v5e', 'ffbp/fp32_fast_pallas2_direct', False),
           ('tpu-v6e', 'ffbp/fp32_high_pallas2_direct', True), ('tpu-v6e', 'ffbp/fp32_fast_pallas2_direct', False)]
    pts = []
    for lab, tag, f32 in sel:
        f = rp(f'timing/panama_{lab}.json')
        if not os.path.exists(f):
            continue
        t = json.load(open(f)).get(tag)
        if not t:
            continue
        per = (t.get('stream') or {}).get('s_per_image') or t.get('run_s')
        pts.append(dict(lab=lab, tag=tag, f32=f32, x=PRICE[lab] / 3600.0 * per * 1000, y=per))
    for p in pts:
        p['front'] = not any(q is not p and q['x'] <= p['x'] and q['y'] <= p['y'] and (q['x'] < p['x'] or q['y'] < p['y']) for q in pts)
    front = sorted((p for p in pts if p['front']), key=lambda p: p['x'])
    if os.environ.get('TEASER_VARIANT') == 'trs':
        return speed_cost_trs(pts, front)
    fig, ax = plt.subplots(figsize=(3.5, 2.75))       # drawn at the printed column width, so 8-point text stays 8 points
    xmax = max(p['x'] for p in pts) * 1.2; ymax = max(p['y'] for p in pts) * 1.15
    # dominated region, shaded above and to the right of the front as in the teaser
    fx, fy = [], []
    for k, p in enumerate(front):
        if k:
            fx.append(p['x']); fy.append(front[k - 1]['y'])
        fx.append(p['x']); fy.append(p['y'])
    fx.append(xmax); fy.append(front[-1]['y'])
    ax.fill_between(fx, fy, ymax, color='0.93', zorder=0)
    ax.plot(fx, fy, color='0.4', lw=1.1, zorder=1)
    ax.grid(color='0.85', lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for p in pts:
        name = ('GPU ' if p['lab'].startswith('gpu') else '') + DEV[p['lab']]
        ax.scatter(p['x'], p['y'], s=38, marker='o', c=COL[p['lab']] if p['f32'] else 'white', edgecolor=COL[p['lab']], linewidth=1.2, zorder=3)
        if p['f32']:      # one label per device, on its float32-class point; the open float16 point sits beside it
            off, ha, va = {'gpu-a100': ((-12, -6), 'right', 'top'), 'gpu-h100': ((5, 4), 'left', 'bottom')}.get(p['lab'], ((5, 2), 'left', 'bottom'))
            ax.annotate(name, (p['x'], p['y']), xytext=off, textcoords='offset points', fontsize=7.5, color=COL[p['lab']], ha=ha, va=va)
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax)
    ax.set_xlabel('Cost per 1000 images (US\\$, on demand)', fontsize=8)
    ax.set_ylabel('Time per image (s)', fontsize=8)
    ax.tick_params(labelsize=7.5)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls='', marker='o', ms=5, mfc='0.3', mec='0.3', label='float32-class'),
          Line2D([], [], ls='', marker='o', ms=5, mfc='white', mec='0.3', mew=1.2, label='float16 throughout (GPU),\nsingle-pass bfloat16 (TPU)'),
          Line2D([], [], color='0.4', lw=1.1, label='Pareto front')]
    ax.legend(handles=hs, loc='upper left', fontsize=7.5, frameon=True, framealpha=1, edgecolor='0.8', handletextpad=0.4, borderpad=0.5)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(f'{FIG}/speed_cost.pdf')
    plt.close(fig)
    return front


def speed_cost_trs(pts, front):
    """T-RS version of speed_cost(): the same points, light gridlines and shaded dominated region at the 3.5 in
    column width with text at 7.5 to 8 pt; devices and the front labeled directly, a two-entry key for the filled
    (float32-class) and open (16-bit) markers; writes fig/speed_cost_trs.pdf."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    xmax = max(p['x'] for p in pts) * 1.2; ymax = max(p['y'] for p in pts) * 1.15
    fx, fy = [], []
    for k, p in enumerate(front):
        if k:
            fx.append(p['x']); fy.append(front[k - 1]['y'])
        fx.append(p['x']); fy.append(p['y'])
    fx.append(xmax); fy.append(front[-1]['y'])
    ax.fill_between(fx, fy, ymax, color='0.93', zorder=0)
    ax.plot(fx, fy, color='0.4', lw=1.1, zorder=1)
    ax.text(xmax * 0.97, front[-1]['y'] + 0.25, 'Pareto front', fontsize=7.5, color='0.3', ha='right', va='bottom')
    ax.grid(color='0.85', lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for p in pts:
        name = ('GPU ' if p['lab'].startswith('gpu') else '') + DEV[p['lab']]
        ax.scatter(p['x'], p['y'], s=34, marker='o', c=COL[p['lab']] if p['f32'] else 'white', edgecolor=COL[p['lab']], linewidth=1.2, zorder=3)
        if p['f32']:
            off, ha, va = {'gpu-a100': ((-10, -6), 'right', 'top'), 'gpu-h100': ((4, 5), 'left', 'bottom'),
                           'cpu-c4d16': ((-6, 0), 'right', 'center')}.get(p['lab'], ((5, 2), 'left', 'bottom'))
            ax.annotate(name, (p['x'], p['y']), xytext=off, textcoords='offset points', fontsize=8, color=COL[p['lab']], ha=ha, va=va)
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax)
    ax.set_xlabel('Cost per 1000 images (US\\$)', fontsize=8)
    ax.set_ylabel('Time per image (s)', fontsize=8)
    ax.tick_params(labelsize=7.5)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls='', marker='o', ms=5, mfc='0.3', mec='0.3', label='float32-class'),
          Line2D([], [], ls='', marker='o', ms=5, mfc='white', mec='0.3', mew=1.2, label='16-bit')]
    ax.legend(handles=hs, loc='upper left', fontsize=7.5, frameon=False, handletextpad=0.3, borderaxespad=0.3)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(f'{FIG}/speed_cost_trs.pdf')
    plt.close(fig)
    return front



def launches():
    """SAR satellites launched per year, read from the cumulative curve of D'Errico (2025), Fig. 1."""
    p = 'results/lit/derrico2025_fig1_launches.json'
    if not os.path.exists(p):
        return
    d = json.load(open(p))['launches_per_year']
    yrs = sorted(int(k) for k in d)
    cum = np.cumsum([d[str(y)] for y in yrs])
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.bar(yrs, cum, width=0.8, color='#0072B2', linewidth=0)
    ax.set_xlabel('Year')
    ax.set_ylabel('SAR satellites launched')
    ax.text(0.02, 0.97, 'cumulative', transform=ax.transAxes, fontsize=7.5, color='0.35', ha='left', va='top')
    ax.set_xlim(1977, 2026.5)
    ax.set_xticks([1980, 1990, 2000, 2010, 2020])
    ax.set_ylim(0, 210)
    ax.set_yticks([0, 50, 100, 150, 200])
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=7.5)
    ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
    fig.tight_layout(pad=0.3)
    fig.savefig(f'{FIG}/launches.pdf')
    plt.close(fig)

def db(x):
    return 20 * np.log10(np.abs(x) + 1e-12)


class Crops:
    """The region crops of figs/<scene>_crops.npz (metrics.py), with the crops of the newer releases in place of the
    older ones, the newest first: at 0.4.1 the images 0.4.0 changed (the TPUs' and the CPU's factorized images,
    results/release_0_4_1/fastsar/figs/<scene>_crops_v041.npz, oss/v041_crops.py), then the polar-format images of
    0.3.1, which 0.4.1 left unchanged (results/release_0_3_1/fastsar/figs/<scene>_crops_pfa.npz, oss/pfa031_crops.py)."""
    def __init__(self, scene):
        self.parts = [np.load(f) for f in (rp(f'figs/{scene}_crops_v041.npz'), rp(f'figs/{scene}_crops_pfa.npz'), f'{R}/figs/{scene}_crops.npz') if os.path.exists(f)]

    def __contains__(self, k):
        return any(k in d.files for d in self.parts)

    def __getitem__(self, k):
        return next(d[k] for d in self.parts if k in d.files)


def sicd_fig():
    """Three Panama regions: the reference, the vendor image as delivered, the vendor image resampled through the
    displacement model, and the coherence of the last with the reference."""
    p, q = f'{R}/sicd/sicd4_panama_crops.npz', f'{R}/sicd/sicd_panama_raw_crops.npz'
    if not (os.path.exists(p) and os.path.exists(q)):
        return
    d, e = np.load(p), np.load(q)
    regions = [n for n in ('port', 'locks', 'ships') if f'{n}/ref' in d and f'{n}/raw' in e]
    if not regions:
        return
    fig, axes = plt.subplots(len(regions), 4, figsize=(7.2, 1.95 * len(regions)), squeeze=False)
    titles = ('reference', 'vendor image as delivered', 'vendor image, resampled', 'coherence (0 to 1)')
    for i, n in enumerate(regions):
        a, raw, b, c = d[f'{n}/ref'], e[f'{n}/raw'], d[f'{n}/sicd'], d[f'{n}/coh']
        ref_db = 20 * np.log10(np.abs(a) + 1e-12); top = np.percentile(ref_db, 99.9)
        for j, img in enumerate((a, raw, b)):
            g = 1.0 if j == 0 else float(np.sqrt((np.abs(img) ** 2).mean() / (np.abs(a) ** 2).mean()))
            db = 20 * np.log10(np.abs(img) / g + 1e-12)
            axes[i, j].imshow(np.clip(db.T, top - 45, top), cmap='gray', vmin=top - 45, vmax=top, origin='lower', interpolation='nearest')
        axes[i, 3].imshow(c.T, cmap='viridis', vmin=0, vmax=1, origin='lower', interpolation='nearest')
        axes[i, 3].set_xlabel(f'mean {c.mean():.2f}', fontsize=6.5, labelpad=1)
        axes[i, 0].set_ylabel({'port': 'Port', 'locks': 'Locks', 'ships': 'Ship'}[n], fontsize=8)
        for j, ax in enumerate(axes[i]):
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j], fontsize=7.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(f'{FIG}/sicd_panama.pdf')
    plt.close(fig)


def zoom(scene, picks, names):
    """Zoom crops: rows = regions, columns = reference and chosen test images (amplitude), then coherence maps."""
    if not os.path.exists(f'{R}/figs/{scene}_crops.npz'):
        return
    d = Crops(scene)
    regions = [n for n in names if f'{n}/ref' in d]
    cols = [('ref', 'float64\nexact BP')] + picks
    nr, nc = len(regions), len(cols)
    fig, axes = plt.subplots(nr * 2, nc, figsize=(1.05 * nc, 1.05 * nr * 2 + 1.2))
    axes = np.atleast_2d(axes)
    im_amp = None
    for i, reg in enumerate(regions):
        ref = d[f'{reg}/ref']
        top = np.percentile(db(ref), 99.9)
        for j, (key, title) in enumerate(cols):
            k = f'{reg}/{key}' if key != 'ref' else f'{reg}/ref'
            if k not in d:
                axes[2 * i, j].axis('off'); axes[2 * i + 1, j].axis('off')
                continue
            img = d[k]
            im_amp = axes[2 * i, j].imshow(np.clip(db(img) - top, -45, 0).T, cmap='gray', vmin=-45, vmax=0, origin='lower')
            axes[2 * i, j].set_title(title if i == 0 else '', fontsize=9)
            axes[2 * i, j].set_xticks([]); axes[2 * i, j].set_yticks([])
            if j == 0:
                axes[2 * i, j].set_ylabel({'ships': 'ship', 'corner': 'vegetation'}.get(reg, reg), fontsize=9.5)
                axes[2 * i + 1, j].axis('off')
                bar = 100.0 / 0.4129                                  # 100 m along azimuth (x axis of the display)
                axes[2 * i, j].plot([20, 20 + bar], [20, 20], color='white', lw=2)
                axes[2 * i, j].text(20 + bar / 2, 36, '100 m', color='white', fontsize=7.5, ha='center')
            else:
                coh = d[f'{k}/coh']
                im = axes[2 * i + 1, j].imshow(coh.T, cmap='Reds_r', vmin=0.99, vmax=1.0, origin='lower')
                axes[2 * i + 1, j].set_xticks([]); axes[2 * i + 1, j].set_yticks([])
                axes[2 * i + 1, j].set_xlabel(f'{coh.mean():.4f}', fontsize=8.5, labelpad=1)
    fig.subplots_adjust(wspace=0.04, hspace=0.12, bottom=0.07)
    cax1 = fig.add_axes([0.13, 0.035, 0.32, 0.012])
    cb1 = fig.colorbar(im_amp, cax=cax1, orientation='horizontal', ticks=[-45, -30, -15, 0])
    cb1.set_label('amplitude (dB re brightest 0.1%)', fontsize=9)
    cb1.ax.tick_params(labelsize=8)
    cb1.ax.tick_params(labelsize=5)
    cax2 = fig.add_axes([0.55, 0.035, 0.32, 0.012])
    cb2 = fig.colorbar(im, cax=cax2, orientation='horizontal', extend='min', ticks=[0.99, 0.995, 1.0])
    cb2.set_label('5 x 5 coherence with the reference', fontsize=9)
    cb2.ax.tick_params(labelsize=8)
    cb2.ax.tick_params(labelsize=5)
    fig.savefig(f'{FIG}/zoom_{scene}.pdf', bbox_inches='tight')
    plt.close(fig)


def pixel_zoom(scene, picks, names, win=128, up=4):
    """Pixel-scale windows (win by win pixels, nearest-neighbour, each pixel an up by up block) around the brightest
    feature of each region: amplitude rows and coherence rows as in zoom()."""
    from scipy.ndimage import uniform_filter
    if not os.path.exists(f'{R}/figs/{scene}_crops.npz'):
        return
    d = Crops(scene)
    regions = [n for n in names if f'{n}/ref' in d]
    cols = [('ref', 'float64\nexact BP')] + picks
    nr, nc = len(regions), len(cols)
    fig, axes = plt.subplots(nr * 2, nc, figsize=(1.08 * nc, 1.08 * nr * 2 + 1.1))
    axes = np.atleast_2d(axes)
    im_amp = im = None
    for i, reg in enumerate(regions):
        ref = d[f'{reg}/ref']
        if reg == 'corner':
            ci, cj = ref.shape[0] // 2, ref.shape[1] // 2
        else:
            sm = uniform_filter(np.abs(ref) ** 2, 48)
            ci, cj = np.unravel_index(np.argmax(sm), sm.shape)
        i0 = int(np.clip(ci - win // 2, 0, ref.shape[0] - win))
        j0 = int(np.clip(cj - win // 2, 0, ref.shape[1] - win))
        sl = (slice(i0, i0 + win), slice(j0, j0 + win))
        top = np.percentile(db(ref[sl]), 99.9)
        for j, (key, title) in enumerate(cols):
            k = f'{reg}/{key}' if key != 'ref' else f'{reg}/ref'
            if k not in d:
                axes[2 * i, j].axis('off'); axes[2 * i + 1, j].axis('off')
                continue
            img = np.kron(np.clip(db(d[k][sl]) - top, -45, 0).T, np.ones((up, up)))
            im_amp = axes[2 * i, j].imshow(img, cmap='gray', vmin=-45, vmax=0, origin='lower', interpolation='nearest')
            axes[2 * i, j].set_title(title if i == 0 else '', fontsize=5.5)
            axes[2 * i, j].set_xticks([]); axes[2 * i, j].set_yticks([])
            if j == 0:
                axes[2 * i, j].set_ylabel({'ships': 'ship', 'corner': 'vegetation'}.get(reg, reg), fontsize=7)
                axes[2 * i + 1, j].axis('off')
                bar = up * 10.0 / 0.4129                                  # 10 m along azimuth
                axes[2 * i, j].plot([2 * up, 2 * up + bar], [2 * up, 2 * up], color='white', lw=2)
                axes[2 * i, j].text(2 * up + bar / 2, 5 * up, '10 m', color='white', fontsize=5, ha='center')
            else:
                coh = np.kron(d[f'{k}/coh'][sl].T, np.ones((up, up)))
                im = axes[2 * i + 1, j].imshow(coh, cmap='Reds_r', vmin=0.99, vmax=1.0, origin='lower', interpolation='nearest')
                axes[2 * i + 1, j].set_xticks([]); axes[2 * i + 1, j].set_yticks([])
                axes[2 * i + 1, j].set_xlabel(f'{d[f"{k}/coh"][sl].mean():.4f}', fontsize=5.5, labelpad=1)
    fig.subplots_adjust(wspace=0.04, hspace=0.12, bottom=0.09)
    cax1 = fig.add_axes([0.13, 0.045, 0.32, 0.012])
    cb1 = fig.colorbar(im_amp, cax=cax1, orientation='horizontal', ticks=[-45, -30, -15, 0])
    cb1.set_label('amplitude (dB re brightest 0.1%)', fontsize=6)
    cb1.ax.tick_params(labelsize=5)
    cax2 = fig.add_axes([0.55, 0.045, 0.32, 0.012])
    cb2 = fig.colorbar(im, cax=cax2, orientation='horizontal', extend='min', ticks=[0.99, 0.995, 1.0])
    cb2.set_label('5 x 5 coherence with the reference', fontsize=6)
    cb2.ax.tick_params(labelsize=5)
    fig.savefig(f'{FIG}/pixels_{scene}.pdf', bbox_inches='tight', dpi=300)
    plt.close(fig)


def profile():
    files = sorted(glob.glob(f'{R}/logs/profile_*.json'))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(8, 3.2))
    names = ['ramp_direct', 'ramp_split', 'rotate_direct', 'rotate_split', 'dec_k_dense', 'dec_k_conv', 'dec_k_banded', 'dec_p_dense', 'dec_p_conv', 'dec_p_banded']
    w = 0.8 / max(1, len(files))
    for i, f in enumerate(files):
        d = json.load(open(f))
        st = {(s['policy'], s['stage']): s['seconds'] for s in d['stages']}
        vals = [st.get(('fp32_fast', n)) or st.get(('f16', n)) for n in names]
        ax.bar(np.arange(len(names)) + i * w, [v * 1e3 if v else 0 for v in vals], w, label=DEV.get(d['label'], d['label']), color=COL.get(d['label']))
    ax.set_xticks(np.arange(len(names)) + 0.4 - w / 2)
    ax.set_xticklabels([n.replace('_', ' ') for n in names], rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('ms per first-level tile')
    ax.set_yscale('log')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y', which='both')
    fig.tight_layout()
    fig.savefig(f'{FIG}/profile.pdf')
    plt.close(fig)


def scenes():
    """The three reference images, downsampled, with the Panama zoom regions marked and a 1 km bar."""
    from matplotlib.patches import Rectangle
    specs = [('panama', 'Panama Canal', 8, (0.4129, 0.3556), {'locks': (3400, 6700), 'port': (9500, 1150), 'ships': (6400, 2650), 'corner': (11400, 8000)}),
             ('melbourne', 'Melbourne', 7, (0.4223, 0.2983), {}), ('iowa', 'Iowa farmland', 6, (0.5166, 0.3278), {})]
    fig = plt.figure(figsize=(10, 10.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[6.2, 3.4], hspace=0.08, wspace=0.06)
    axes = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for ax, (s, title, dn, (spx, spy), boxes) in zip(axes, specs):
        p = f'{R}/figs/{s}_overview_db.npy'
        if not os.path.exists(p):
            ax.axis('off'); continue
        ov = np.load(p)
        ax.imshow(np.clip(ov, -45, 0).T, cmap='gray', vmin=-45, vmax=0, origin='lower', aspect=spy / spx)
        for name, (i0, j0) in boxes.items():
            ax.add_patch(Rectangle((i0 / dn, j0 / dn), 512 / dn, 512 / dn, fill=False, color='#ffd400', lw=1.8))
            label = {'ships': 'ship', 'corner': 'vegetation'}.get(name, name)
            # label beside the box, to the left for boxes near the right edge, on a dark pad so it reads on any background
            right = i0 / dn + 512 / dn + 40 + 9 * len(label) < ov.shape[0]
            tx = i0 / dn + 512 / dn + 10 if right else i0 / dn - 10
            ax.text(tx, j0 / dn + 256 / dn, label, color='#ffd400', fontsize=13, fontweight='bold', va='center', ha='left' if right else 'right',
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='black', alpha=0.6, edgecolor='none'))
        bar = 1000.0 / (spx * dn)
        ax.plot([ov.shape[0] * 0.05, ov.shape[0] * 0.05 + bar], [ov.shape[1] * 0.05] * 2, color='white', lw=3)
        ax.text(ov.shape[0] * 0.05 + bar / 2, ov.shape[1] * 0.05 + ov.shape[1] * 0.02, '1 km', color='white', ha='center', fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel('azimuth', fontsize=9); ax.set_ylabel('range', fontsize=9)
    fig.savefig(f'{FIG}/scenes.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)


def rings_trs(m):
    """T-RS version of rings(): drawn at the 3.5 in column width (text at 7.5 to 8 pt in print), the two algorithms
    labeled directly in their colors, the scenes by line style in a frameless key; writes fig/rings_trs.pdf."""
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    x = [0.125, 0.375, 0.625, 0.875]
    style = {'panama': '-', 'melbourne': '--', 'iowa': ':'}
    PFA, FF = '#c0392b', '#2c3e50'
    pfa_end, ff_end = [], []
    for s in SCENE:
        rows = rows_of(m, s)
        r = rows.get(('gpu-l4', 'pfa/fp32_taps_corr'))
        if r and r.get('rings'):
            ax.plot(x, r['rings'], marker='o', ms=3.5, lw=1.2, color=PFA, linestyle=style[s])
            pfa_end.append(r['rings'])
        r = rows.get(('gpu-l4', 'ffbp/fp32_cuda'))
        if r and r.get('rings'):
            ax.plot(x, r['rings'], marker='s', ms=3.5, lw=1.2, color=FF, linestyle=style[s])
            ff_end.append(r['rings'])
    # direct labels for the two algorithms, beside their groups of curves
    ax.text(0.40, max(v[1] for v in pfa_end) + 2.0, 'polar format', color=PFA, fontsize=8, ha='right', va='bottom')
    ax.text(0.875, max(max(v) for v in ff_end) + 1.5, 'factorized, float32', color=FF, fontsize=8, ha='right', va='bottom')
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color='0.25', lw=1.2, ls=style[s], label=SCENE[s]) for s in SCENE]
    ax.legend(handles=hs, fontsize=7.5, frameon=False, loc='center right', bbox_to_anchor=(1.0, 0.43), handlelength=2.2)
    ax.set_xlabel('Distance from the scene center (fraction of half-width)', fontsize=8)
    ax.set_ylabel('Error (dB)', fontsize=8)
    ax.set_xticks(x)
    ax.set_xlim(0.05, 0.95)
    ax.tick_params(labelsize=7.5)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(f'{FIG}/rings_trs.pdf')
    plt.close(fig)


def rings(m):
    """Error by distance from the scene center for polar format and the float32 factorized image, three scenes."""
    if os.environ.get('TEASER_VARIANT') == 'trs':
        return rings_trs(m)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    x = [0.125, 0.375, 0.625, 0.875]
    style = {'panama': '-', 'melbourne': '--', 'iowa': ':'}
    lo_pfa, hi_ffbp = [], []
    for s in SCENE:
        rows = rows_of(m, s)
        for (lab, tag), r in rows.items():
            if tag == 'pfa/fp32_taps_corr' and r.get('rings') and lab == 'gpu-l4':
                ax.plot(x, r['rings'], marker='o', color='#c0392b', linestyle=style[s], label=f'{SCENE[s]}, polar format')
                lo_pfa.append(min(r['rings']))
            if tag == 'ffbp/fp32_cuda' and r.get('rings') and lab == 'gpu-l4':
                ax.plot(x, r['rings'], marker='s', color='#2c3e50', linestyle=style[s], label=f'{SCENE[s]}, factorized, float32')
                hi_ffbp.append(max(r['rings']))
    ax.set_xlabel('Distance from the scene center (fraction of the half-width)')
    ax.set_ylabel('Error relative to float64 (dB)')
    ax.set_xticks(x)
    # the legend in the gap between the polar-format and the factorized curves (0.3.1's polar format reaches down to
    # -49 dB in the inner ring, where the legend of the 0.1.7 figure sat)
    ax.legend(fontsize=6.5, ncol=2, loc='center', bbox_to_anchor=(0.5, 0.5 * (min(lo_pfa) + max(hi_ffbp))), bbox_transform=ax.transData)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(f'{FIG}/rings.pdf')
    plt.close(fig)


def sweep_trs():
    """T-RS supplement figure of the factorized plan sweep, in the style of trs_analyses/sweep/plot_sweep.py with the
    L4 costs in place of the workstation times: (a) pooled region error against FastSAR's exact backprojection
    (results/trs_analyses/sweep/sweep_summary.json rows) against the cost per thousand images of the L4 timed loop
    (results/trs_analyses/cloud/l4leg2/summary.json sweep, usd_per_1000_loop), for the plans timed on the L4; filled
    markers pass both thresholds, triangles are float16 throughout. (b) the two grade statistics over their thresholds
    against the filter attenuation at passbands 0.4 and 0.7 (all scored plans; no times). Writes fig/sweep_trs.pdf.

        uv run --quiet --with matplotlib --with numpy python paper/figs.py sweep_trs
    """
    import matplotlib as mpl
    from matplotlib.text import Text
    S = json.load(open('results/trs_analyses/sweep/sweep_summary.json'))
    L4 = json.load(open('results/trs_analyses/cloud/l4leg2/summary.json'))['sweep']
    rows = S['rows']
    C_ATT, C_PB, C_PB7 = '#0072B2', '#D55E00', '#009E73'
    style = {
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.25, "lines.markersize": 4.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    }

    def pt(n):
        r = rows[n]
        return L4[n]['usd_per_1000_loop'], r['regions_pooled_exact_db'], r['grade'] == 1

    def series(ax, names, color, ann, ann_off):
        xs, ys = zip(*[pt(n)[:2] for n in names])
        ax.plot(xs, ys, color=color, lw=1.0, zorder=2)
        for n, a in zip(names, ann):
            x, y, ok = pt(n)
            ax.plot([x], [y], 'o', color=color, mfc=color if ok else 'white', mew=1.1, zorder=3)
            if a:
                ax.annotate(a, (x, y), xytext=ann_off, textcoords='offset points', fontsize=7, color=color, va='center',
                            ha='left' if ann_off[0] >= 0 else 'right')

    with mpl.rc_context(style):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 3.1), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.36))
        att = [n for n in ('atten60', 'default', 'atten80') if n in L4]
        series(ax, att, C_ATT, [f"{rows[n]['setting']['atten']:.0f}" if n != 'default' else '' for n in att], (-5, 0))
        pb = sorted([n for n in ('default', 'pmax60', 'pmax65', 'pmax70') if n in L4], key=lambda n: rows[n]['setting']['pmax'])
        series(ax, pb, C_PB, ['' for n in pb], (5, 0))
        x, y, _ = pt('pmax65')      # passbands 0.6, 0.65 and 0.7 fall within US$0.005 of each other: one label
        ax.annotate('0.6 to 0.7', (x, y), xytext=(7, 1), textcoords='offset points', fontsize=7, color=C_PB, va='center', ha='left')
        p7 = sorted([n for n in ('pmax70_atten55', 'pmax70_atten60', 'pmax70', 'pmax70_atten80') if n in L4],
                    key=lambda n: rows[n]['setting']['atten'])
        series(ax, p7, C_PB7, [f"{rows[n]['setting']['atten']:.0f}" if n in ('pmax70_atten55', 'pmax70_atten80') else '' for n in p7], (-5, 0))
        for n, c in {'f16_default': C_ATT, 'f16_pmax70': C_PB, 'f16_pmax70_atten60': C_PB7}.items():
            if n in L4:
                x, y, ok = pt(n)
                ax.plot([x], [y], '^', color=c, mfc=c if ok else 'white', ms=5, zorder=3)
        x, y, _ = pt('f16_default')
        ax.annotate('float16', (x, y), xytext=(0, 5), textcoords='offset points', fontsize=7, color=C_ATT, ha='center', va='bottom')
        x, y, _ = pt('default')
        ax.plot([x], [y], 'o', ms=9, mfc='none', mec='black', mew=0.8, zorder=4)
        ax.annotate('default', (x, y), xytext=(6, 7), textcoords='offset points', fontsize=7.5, color='black', va='bottom')
        ax.set_xlim(0.34, 0.74)
        ax.set_xticks([0.4, 0.5, 0.6, 0.7])
        ax.set_xlabel('L4 cost per thousand images (US\\$)')
        ax.set_ylabel('Region error (dB)')
        ax.text(0.58, 0.92, 'attenuation (dB)', transform=ax.transAxes, color=C_ATT, fontsize=7.5)
        ax.text(0.58, 0.84, 'passband fraction', transform=ax.transAxes, color=C_PB, fontsize=7.5)
        ax.text(0.58, 0.76, 'passband 0.7', transform=ax.transAxes, color=C_PB7, fontsize=7.5)
        ax.text(-0.16, 1.02, 'a', transform=ax.transAxes, fontweight='bold', fontsize=10)

        # (b) grade statistics over thresholds against attenuation, every scored plan
        thr_a, thr_p = S['thresholds']['amp_p99_db'], S['thresholds']['phase_p99_deg']
        att_all = [n for n in ('atten30', 'atten40', 'atten50', 'atten55', 'atten60', 'default', 'atten80', 'atten90') if n in rows]
        p7_all = sorted([n for n in ('pmax70_atten50', 'pmax70_atten55', 'pmax70_atten60', 'pmax70', 'pmax70_atten80') if n in rows],
                        key=lambda n: rows[n]['setting']['atten'])
        for names, ls, mk in ((att_all, '-', 'o'), (p7_all, '--', 's')):
            a = [rows[n]['setting']['atten'] for n in names]
            bx.plot(a, [rows[n]['amp_p99_db'] / thr_a for n in names], ls, marker=mk, color='#CC79A7', ms=3.5, mfc='white' if ls == '--' else '#CC79A7')
            bx.plot(a, [rows[n]['phase_p99_deg'] / thr_p for n in names], ls, marker=mk, color='#56B4E9', ms=3.5, mfc='white' if ls == '--' else '#56B4E9')
        bx.axhline(1.0, color='0.5', lw=0.7, ls=':', zorder=1)
        bx.set_yscale('log')
        bx.set_xlabel('Filter attenuation (dB)')
        bx.set_ylabel('Statistic / threshold')
        bx.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        an = rows[att_all[0]]
        bx.annotate('amplitude', (an['setting']['atten'], an['amp_p99_db'] / thr_a), xytext=(4, 2), textcoords='offset points', color='#CC79A7', fontsize=7.5, va='bottom')
        az = rows[att_all[-1]]
        bx.annotate('phase', (az['setting']['atten'], az['phase_p99_deg'] / thr_p), xytext=(0, 5), textcoords='offset points', color='#56B4E9', fontsize=7.5, va='bottom', ha='right')
        bx.text(-0.3, 1.02, 'b', transform=bx.transAxes, fontweight='bold', fontsize=10)
        words = sum(any(c.isalpha() for c in w) for t in fig.findobj(Text) if t.get_visible() for w in t.get_text().split())
        print('sweep_trs: words on canvas:', words)
        fig.savefig(f'{FIG}/sweep_trs.pdf')
        if os.environ.get('SWEEP_PREVIEW'):
            fig.savefig(os.environ['SWEEP_PREVIEW'], dpi=200)
        plt.close(fig)


if __name__ == '__main__':
    os.makedirs(FIG, exist_ok=True)
    if sys.argv[1:] == ['sweep_trs']:      # the T-RS plan-sweep figure alone
        sweep_trs()
        sys.exit()
    m = load_metrics()
    if 'panama' in m:
        teaser(m)
        speed_cost(m)
        rings(m)
    scenes()
    launches()
    profile()
    sicd_fig()
    zoom('panama', [('gpu-l4/bp_cubic', 'L4\nexact BP'), ('gpu-l4/ffbp_f16_cuda', 'L4 factorized,\nfloat16'), ('tpu-v6e/ffbp_fp32_fast_pallas2_direct', 'TPU v6e,\nsingle-pass'), ('tpu-v6e/ffbp_fp32_high_pallas2_direct', 'TPU v6e,\nthree-pass'), ('gpu-l4/pfa_fp32_taps_corr', 'L4\npolar format')],
         ['locks', 'port', 'ships', 'corner'])
    pixel_zoom('panama', [('gpu-l4/ffbp_f16_cuda', 'L4 factorized,\nfloat16 throughout'), ('tpu-v6e/ffbp_fp32_fast_pallas2_direct', 'TPU v6e,\nsingle-pass'), ('tpu-v6e/ffbp_fp32_high_pallas2_direct', 'TPU v6e,\nthree-pass'), ('gpu-l4/pfa_fp32_taps_corr', 'L4\npolar format')],
               ['locks', 'port', 'ships'])
    print('figures written')
