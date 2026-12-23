#!/usr/bin/env python3
"""Figure: mean error power relative to the thermal noise, per pixel class, on the four Panama regions pooled
(noise_summary.json, regions_pooled), for one image per configuration of the paper's grades table.

    uv run --quiet --with matplotlib --with numpy python trs_analyses/noise/noise_figure.py
"""
import json
import os

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text

mpl.rcParams.update({
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "legend.handlelength": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.markersize": 5, "pdf.fonttype": 42, "ps.fonttype": 42,
})
REPO = os.path.expandvars('$STUDY')
OUTD = f'{REPO}/results/trs_analyses/noise'
S = json.load(open(f'{OUTD}/noise_summary.json'))['regions_pooled']
ROWS = [('gpu-l4/bp_cubic', 'Exact BP'), ('gpu-l4/ffbp_fp32_cuda', 'Float32'), ('tpu-v6e/ffbp_fp32_high_pallas2_direct', 'Three-pass bfloat16'),
        ('gpu-l4/ffbp_f16_cuda', 'Float16 throughout'), ('tpu-v6e/ffbp_fp32_fast_pallas2_direct', 'Single-pass bfloat16'),
        ('gpu-l4/pfa_fp32_taps_corr', 'Polar format')]
CLASSES = [('dark_half', 'Darker half', '#56B4E9', 'o'), ('all', 'All pixels', '#000000', 's'),
           ('beside_top1', 'Beside bright', '#E69F00', 'D'), ('top1', 'Brightest 1%', '#D55E00', '^')]


def main():
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.axvline(0, color='#999999', lw=0.8, zorder=1)
    n = len(ROWS)
    for i, (key, _) in enumerate(ROWS):
        y = n - 1 - i
        xs = [S[key][c] for c, *_ in CLASSES]
        ax.plot([min(xs), max(xs)], [y, y], color='#cccccc', lw=0.8, zorder=1)
    for c, lab, col, m in CLASSES:
        ax.plot([S[k][c] for k, _ in ROWS], [n - 1 - i for i in range(n)], ls='none', marker=m, color=col, label=lab, zorder=3,
                markeredgewidth=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for _, lab in ROWS][::-1])
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlim(-62, 5)
    ax.set_xticks([-60, -45, -30, -15, 0])
    ax.set_xlabel('Error over thermal noise (dB)')
    ax.legend(loc='lower left', borderaxespad=0.1, handletextpad=0.3, labelspacing=0.25)
    words = sum(any(ch.isalpha() for ch in w) for t in fig.findobj(Text) if t.get_visible() for w in t.get_text().split())
    print('words', words)
    fig.savefig(f'{OUTD}/noise_error_vs_thermal.pdf')
    fig.savefig(f'{OUTD}/noise_error_vs_thermal.png')


if __name__ == '__main__':
    main()
