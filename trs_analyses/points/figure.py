"""Figure of the points analysis: (a, b) azimuth and range cuts through the worst-corner point for the float64
ideal, polar format and float16 factorized backprojection; (c, d) the azimuth IRW change and the larger PSLR change
of the two cuts (main lobe fixed to the ideal's, iq.py) against distance from the scene center for every configuration, with the polar-format prediction.

  uv run --with matplotlib --with numpy --with scipy python -I figure.py <quality.json> <pfa_prediction.json>
         <chips dir> <points.json> <out stem>
"""
import json
import os
import sys

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text

mpl.rcParams.update({
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "legend.handlelength": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.25, "lines.markersize": 4, "errorbar.capsize": 0,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
NAMES = {'ref64': 'reference', 'pfa_cpu': 'polar format', 'pfa_pred': 'polar format, predicted',
         'ffbp_cuda16': 'factorized, float16', 'ffbp_cuda32': 'factorized, float32', 'ffbp_tpu1_emu': 'factorized, bfloat16',
         'exact_cpu': 'exact'}
COLORS = {'ref64': '#000000', 'pfa_cpu': '#D55E00', 'pfa_pred': '#D55E00', 'ffbp_cuda16': '#0072B2', 'ffbp_cuda32': '#56B4E9',
          'ffbp_tpu1_emu': '#009E73', 'exact_cpu': '#999999'}


def name(k):
    if k not in NAMES:
        raise KeyError(k)
    return NAMES[k]


qpath, ppath, cdir, ptspath, stem = sys.argv[1:6]
Q = json.load(open(qpath))
PR = {r['name']: r for r in json.load(open(ppath))['points']}
pts = json.load(open(ptspath))
spx, spy = pts['spx'], pts['spy']
dist = {p['name']: np.hypot(p['x_m'], p['y_m']) / 1e3 for p in pts['points']}
worst = max(Q['configs']['pfa_cpu']['points'], key=lambda r: r['patch_err_db'])['name']
iw = [p['name'] for p in pts['points']].index(worst)


def cuts(key, up=16, half=32):
    sys.path.insert(0, os.path.expandvars('$FASTSAR_SRC'))
    from fastsar import quality
    z = np.load(f'{cdir}/{key}.npz')
    c = z['chips'][iw].astype(np.complex128)
    m = c.shape[0] // 2
    w = np.abs(c[m - 10:m + 11, m - 10:m + 11])
    a, b = np.unravel_index(np.argmax(w), w.shape)
    a, b = m - 10 + a, m - 10 + b
    U = quality.upsample(c[a - half:a + half, b - half:b + half], up)
    P = np.abs(U) ** 2
    i, j = np.unravel_index(np.argmax(P), P.shape)
    P = P / P[i, j]
    return ((np.arange(P.shape[0]) - i) * spx / up, 10 * np.log10(P[:, j] + 1e-30),
            (np.arange(P.shape[1]) - j) * spy / up, 10 * np.log10(P[i, :] + 1e-30))


fig, axs = plt.subplots(2, 2, figsize=(5.5, 4.2))
saved = dict(point=worst, cuts={})
for k in ('ref64', 'ffbp_cuda16', 'pfa_cpu'):
    xa, ca, xr, cr = cuts(k)
    m_a, m_r = np.abs(xa) <= 4, np.abs(xr) <= 4
    saved['cuts'][k] = dict(az_m=xa[m_a].round(5).tolist(), az_db=ca[m_a].round(3).tolist(), rg_m=xr[m_r].round(5).tolist(),
                            rg_db=cr[m_r].round(3).tolist())
    for ax, x, c in ((axs[0, 0], xa, ca), (axs[0, 1], xr, cr)):
        ax.plot(x, c, color=COLORS[k], lw=1.0 if k != 'ref64' else 1.5, ls='-' if k != 'ffbp_cuda16' else (0, (3, 2)), label=name(k))
for ax, lab in ((axs[0, 0], 'Azimuth offset (m)'), (axs[0, 1], 'Range offset (m)')):
    ax.set_xlim(-4, 4); ax.set_ylim(-60, 2); ax.set_xlabel(lab)
axs[0, 0].set_ylabel('Power (dB)')
axs[0, 0].legend(loc='upper left', bbox_to_anchor=(0.0, 1.02))
show = [k for k in ('exact_cpu', 'ffbp_cuda32', 'ffbp_cuda16', 'ffbp_tpu1_emu', 'pfa_cpu') if k in Q['configs']]
for k in show + ['pfa_pred']:
    rows = PR.values() if k == 'pfa_pred' else Q['configs'][k]['points']
    d = np.array([dist[r['name']] for r in rows])
    irw = np.array([100 * (r['irw_ratio_az'] - 1) for r in rows])
    ps = np.array([max(r['dpslr_az_f'], r['dpslr_rg_f']) for r in rows])
    kw = dict(color=COLORS[k], ls='none', marker='o', ms=3.5, label=name(k))
    if k == 'pfa_pred':
        kw.update(mfc='none', marker='o', ms=5)
    axs[1, 0].plot(d, irw, **kw)
    axs[1, 1].plot(d, ps, **kw)
for ax in axs[1]:
    ax.axhline(0, color='#bbbbbb', lw=0.5, zorder=0)
    ax.set_xlabel('Distance from scene center (km)')
axs[1, 0].set_ylabel('Azimuth IRW change (%)')
axs[1, 0].set_ylim(-0.45, 2.1)
axs[1, 1].set_ylabel('PSLR change (dB)')
axs[1, 0].legend(loc='upper left', ncol=1, handletextpad=0.3, borderaxespad=0.2)
for ax, l in zip(axs.ravel(), 'abcd'):
    ax.text(-0.3, 1.04, l, transform=ax.transAxes, fontweight='bold', va='bottom')
fig.tight_layout()
nw = sum(any(ch.isalpha() for ch in w) for t in fig.findobj(Text) if t.get_visible() for w in t.get_text().split())
print('words', nw, 'worst corner point', worst)
fig.savefig(stem + '.pdf')
json.dump(saved, open(stem + '_cuts.json', 'w'))
fig.savefig(stem + '.png', dpi=200)
