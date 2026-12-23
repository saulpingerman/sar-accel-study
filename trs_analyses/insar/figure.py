#!/usr/bin/env python3
"""Figure: interferometric phase change of each configuration against the reference pair, beside the pair's own
phase noise, over the four blocks. (a) coherent bright scatterers (the brightest 1% of both passes with reference 5 x 5 coherence at least 0.8; single look), (b) coherent distributed areas (no bright pixel within 4 pixels, reference 9 x 9 coherence at least 0.5; 5 x 5 looks). The pair's
noise: from the reference pair's 5 x 5 coherence (both panels) and, for the bright scatterers, from each pass's
signal-to-clutter ratio (SCR). The
fraction of pixels above each value, log axes, the 2.3-degree threshold dashed.

  uv run --with matplotlib --with numpy python -I figure.py <insar_metrics.json> <out.pdf>
"""
import json
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

mpl.rcParams.update({
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "legend.frameon": False, "legend.handlelength": 1.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
NAMES = {'cuda32': 'float32 class', 'cuda16': 'float16 throughout', 'jaxbf16': 'single-pass bfloat16',
         'pfa': 'polar format', 'pair_noise': 'pair noise, coherence', 'pair_noise_scr': 'pair noise, SCR'}
STYLE = {'cuda32': dict(color='#009E73'), 'cuda16': dict(color='#56B4E9', ls=(0, (4, 1.5))), 'jaxbf16': dict(color='#0072B2'),
         'pfa': dict(color='#D55E00'), 'pair_noise': dict(color='black', lw=1.8), 'pair_noise_scr': dict(color='0.55', lw=1.8)}


def name(k):
    if k not in NAMES:
        raise KeyError(k)
    return NAMES[k]


def plain(v, _=None):
    return f'{v:,.0f}' if v >= 1000 else f'{v:g}'


def word_count(fig):
    return sum(any(c.isalpha() for c in w) for t in fig.findobj(Text) if t.get_visible() for w in t.get_text().split())


def main():
    d = json.load(open(sys.argv[1]))
    c = d['ccdf']
    frac = np.array(c['fraction'])
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5), sharey=True)
    for ax, (sname, look, letter, head) in zip(axes, (('bright_coherent', 'single_look', 'a', 'Coherent bright'), ('distributed_coherent', '5x5', 'b', 'Coherent distributed'))):
        for k in ('pair_noise', 'pair_noise_scr', 'pfa', 'jaxbf16', 'cuda16', 'cuda32'):
            key = f'{k}/{sname}/{look}'
            if key not in c:
                continue
            v = np.maximum(np.array(c[key]), 1e-4)
            ax.plot(v, frac, label=name(k), **STYLE[k])
        ax.axvline(2.3, color='0.45', lw=0.8, ls='--', zorder=0)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(1e-3, 180)
        ax.set_ylim(1e-4, 1.05)
        ax.xaxis.set_major_formatter(FuncFormatter(plain))
        ax.yaxis.set_major_formatter(FuncFormatter(plain))
        ax.set_xlabel('Phase (degrees)')
        ax.text(0.02, 1.0, f'{letter}  {head}', transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')
    axes[0].set_ylabel('Fraction of pixels above')
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.2, rect=(0, 0.13, 1, 1))
    fig.legend(h, lab, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.4)
    print('words', word_count(fig))
    fig.savefig(sys.argv[2])
    fig.savefig(sys.argv[2].replace('.pdf', '.png'), dpi=200)


if __name__ == '__main__':
    main()
