"""Ring errors of subimage polar format on Panama against the number of tiles per side, with the released final
read (6-tap Lanczos on transforms padded 2x) and with an 8-tap read on transforms padded 4x; the factorized float32
image's rings on the L4 for comparison. Reads the JSONs of run_subimage.py; writes rings_vs_k.pdf and .png.
  uv run --quiet --with matplotlib --with numpy python fig_rings_vs_k.py"""
import json
import os

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402

R = os.path.expandvars('$STUDY/results/trs_analyses/pfacorr')
REL = os.path.expandvars('$STUDY/results/release_0_4_1/fastsar/panama_metrics.json')
mpl.rcParams.update({
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "legend.frameon": False, "legend.handlelength": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.4, "lines.markersize": 3.5, "pdf.fonttype": 42, "ps.fonttype": 42})
NAMES = {0: 'inner ring', 1: 'second ring', 2: 'third ring', 3: 'outer ring', 'all': 'whole image'}
COL = ['#0072B2', '#009E73', '#E69F00', '#D55E00']
KS = (1, 2, 3, 4, 6, 8)
VARIANTS = (('', '6-tap read, 2x'), ('_lanczos8_oversample4', '8-tap read, 4x'))

ffbp = [r for r in json.load(open(REL))['rows'] if r['label'] == 'gpu-l4' and r['tag'] == 'ffbp/fp32_cuda'][0]['rings']
fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.6), sharey=True)
for ax, (suffix, head) in zip(axs, VARIANTS):
    pts = {}
    for k in KS:
        p = os.path.join(R, f'subimage_K{k}_m64{suffix}.json')
        if os.path.exists(p):
            pts[k] = json.load(open(p))['score']
    ks = sorted(pts)
    for i in range(4):
        ax.plot(ks, [pts[k]['rings'][i] for k in ks], 'o-', color=COL[i], label=NAMES[i])
    ax.plot(ks, [pts[k]['err_db'] for k in ks], 's--', color='black', lw=1.0, ms=3, label=NAMES['all'])
    ax.axhspan(min(ffbp), max(ffbp), color='#999999', alpha=0.25, lw=0)
    ax.set_xscale('log')
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.minorticks_off()
    ax.set_xlabel('Tiles per side')
    ax.text(0.03, 0.97, head, transform=ax.transAxes, va='top', fontsize=8)
axs[0].set_ylabel('Error (dB)')
axs[0].set_ylim(-63, -28)
axs[1].text(1.0, max(ffbp) + 0.7, 'factorized backprojection', va='bottom', fontsize=7.5, color='#666666')
axs[0].legend(loc='upper right', ncol=1)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(R, f'rings_vs_k.{ext}'))
from matplotlib.text import Text      # noqa: E402
words = sum(any(c.isalpha() for c in w) for t in fig.findobj(Text) if t.get_visible() for w in t.get_text().split())
print('words on canvas', words)
