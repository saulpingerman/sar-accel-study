"""Figure of the plan sweep (sweep_summary.json): (a) error of the three scored regions against FastSAR's exact
backprojection of the regions (pooled) against the local time per image relative to the default plan, for the
attenuation series (passband fraction 0.4), the passband series (70 dB) and the attenuation series at passband 0.7,
with 16-pixel tiles, four levels and float16 throughout; filled markers pass both thresholds. (b) the two grade
statistics over their thresholds against the filter attenuation, at passband fractions 0.4 and 0.7.

    uv run --quiet --with matplotlib --with numpy python plot_sweep.py <results dir>
"""
import json
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text

mpl.rcParams.update({
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.25, "lines.markersize": 4.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})
R = sys.argv[1]
S = json.load(open(f'{R}/sweep_summary.json'))
rows = S['rows']
C_ATT, C_PB, C_PB7, C_OTHER = '#0072B2', '#D55E00', '#009E73', '#666666'


def pt(n):
    r = rows[n]
    return r['time_vs_default'], r['regions_pooled_exact_db'], r['grade'] == 1


def series(ax, names, color, ann, ann_off):
    xs, ys = zip(*[pt(n)[:2] for n in names])
    ax.plot(xs, ys, color=color, lw=1.0, zorder=2)
    for n, a in zip(names, ann):
        x, y, ok = pt(n)
        ax.plot([x], [y], 'o', color=color, mfc=color if ok else 'white', mew=1.1, zorder=3)
        if a:
            ax.annotate(a, (x, y), xytext=ann_off, textcoords='offset points', fontsize=7, color=color, va='center',
                        ha='left' if ann_off[0] >= 0 else 'right')


fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 3.1), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.36))
att = [n for n in ('atten30', 'atten40', 'atten50', 'atten55', 'atten60', 'default', 'atten80', 'atten90') if n in rows]
series(ax, att, C_ATT, [f"{rows[n]['setting']['atten']:.0f}" if n != 'default' else '' for n in att], (-5, 0))
pb = [n for n in ('pmax30', 'default', 'pmax50', 'pmax60', 'pmax65', 'pmax70', 'pmax75', 'pmax80') if n in rows]
pb = sorted(pb, key=lambda n: rows[n]['setting']['pmax'])
series(ax, pb, C_PB, [f"{rows[n]['setting']['pmax']:g}" if n in ('pmax30', 'pmax50', 'pmax70', 'pmax80') else '' for n in pb], (0, -8))
p7 = [n for n in ('pmax70_atten50', 'pmax70_atten55', 'pmax70_atten60', 'pmax70', 'pmax70_atten80') if n in rows]
p7 = sorted(p7, key=lambda n: rows[n]['setting']['atten'])
if len(p7) > 1:
    series(ax, p7, C_PB7, [f"{rows[n]['setting']['atten']:.0f}" if n in ('pmax70_atten50', 'pmax70_atten80') else '' for n in p7], (-5, 0))
for n, lab, off, va in (('T16', '16-pixel tiles', (2, 5), 'bottom'), ('levels4', 'four levels', (2, -5), 'top')):
    if n in rows:
        x, y, ok = pt(n)
        ax.plot([x], [y], 's', color=C_OTHER, mfc=C_OTHER if ok else 'white', zorder=3)
        ax.annotate(lab, (x, y), xytext=off, textcoords='offset points', fontsize=7, color=C_OTHER, va=va, ha='left')
f16 = {'f16_default': C_ATT, 'f16_pmax70': C_PB, 'f16_pmax70_atten60': C_PB7}
for n, c in f16.items():
    if n in rows:
        x, y, ok = pt(n)
        ax.plot([x], [y], '^', color=c, mfc=c if ok else 'white', ms=5, zorder=3)
if 'f16_default' in rows:
    x, y, _ = pt('f16_default')
    ax.annotate('float16', (x, y), xytext=(0, 5), textcoords='offset points', fontsize=7, color=C_ATT, ha='center', va='bottom')
x, y, _ = pt('default')
ax.plot([x], [y], 'o', ms=9, mfc='none', mec='black', mew=0.8, zorder=4)
ax.annotate('default', (x, y), xytext=(6, 7), textcoords='offset points', fontsize=7.5, color='black', va='bottom')
ax.set_xscale('log')
ax.set_xticks([0.6, 0.8, 1, 1.5, 2])
ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlabel('Time per image (default = 1)')
ax.set_ylabel('Region error (dB)')
ax.text(0.5, 0.92, 'attenuation (dB)', transform=ax.transAxes, color=C_ATT, fontsize=7.5)
ax.text(0.5, 0.84, 'passband fraction', transform=ax.transAxes, color=C_PB, fontsize=7.5)
if len(p7) > 1:
    ax.text(0.5, 0.76, 'passband 0.7', transform=ax.transAxes, color=C_PB7, fontsize=7.5)
ax.text(-0.16, 1.02, 'a', transform=ax.transAxes, fontweight='bold', fontsize=10)

# (b) grade statistics over thresholds against attenuation
thr_a, thr_p = S['thresholds']['amp_p99_db'], S['thresholds']['phase_p99_deg']
for names, ls, mk in ((att, '-', 'o'), (p7, '--', 's')):
    if len(names) < 2:
        continue
    a = [rows[n]['setting']['atten'] for n in names]
    bx.plot(a, [rows[n]['amp_p99_db'] / thr_a for n in names], ls, marker=mk, color='#CC79A7', ms=3.5, mfc='white' if ls == '--' else '#CC79A7')
    bx.plot(a, [rows[n]['phase_p99_deg'] / thr_p for n in names], ls, marker=mk, color='#56B4E9', ms=3.5, mfc='white' if ls == '--' else '#56B4E9')
bx.axhline(1.0, color='0.5', lw=0.7, ls=':', zorder=1)
bx.set_yscale('log')
bx.set_xlabel('Filter attenuation (dB)')
bx.set_ylabel('Statistic / threshold')
bx.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
an = rows[att[0]]
bx.annotate('amplitude', (an['setting']['atten'], an['amp_p99_db'] / thr_a), xytext=(4, 2), textcoords='offset points', color='#CC79A7', fontsize=7.5, va='bottom')
az = rows[att[-1]]
bx.annotate('phase', (az['setting']['atten'], az['phase_p99_deg'] / thr_p), xytext=(0, 5), textcoords='offset points', color='#56B4E9', fontsize=7.5, va='bottom', ha='right')
bx.text(-0.3, 1.02, 'b', transform=bx.transAxes, fontweight='bold', fontsize=10)
words = sum(any(c.isalpha() for c in w) for t in fig.findobj(Text) if t.get_visible() for w in t.get_text().split())
print('words on canvas:', words)
fig.savefig(f'{R}/sweep_curve.pdf')
fig.savefig(f'{R}/sweep_curve.png', dpi=200)
