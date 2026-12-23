"""Figure: error of the midpoint reference against the CPHD precise model along the Panama diagonal from the scene
reference point to the corner region, measured (markers) and predicted in closed form (lines), with the gain alone,
after a linear phase ramp, and after a shift and a ramp.
    uv run --with matplotlib --with numpy python fig_receive.py <panama_scores.json> <panama_closed_form.json> <out.pdf>"""
import sys, json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "figure.figsize": (3.25, 2.3), "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.5, "lines.markersize": 4, "pdf.fonttype": 42, "ps.fonttype": 42})
NAMES = {'raw': 'gain only', 'ramp': 'ramp removed', 'both': 'shift and ramp removed'}
COL = {'raw': '#999999', 'ramp': '#D55E00', 'both': '#0072B2'}
MEAS = {'raw': 'raw_db', 'ramp': 'ramp_removed_db', 'both': 'shift_and_ramp_removed_refined_db'}
PRED = {'raw': 'gain_only_db', 'ramp': 'ramp_removed_db', 'both': 'shift_and_ramp_removed_db'}

sc, cf = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
names = ['diag0', 'diag1', 'diag2', 'diag3', 'corner']
dist = np.array([np.hypot(*cf['patches'][n]['center_offset_from_srp_m']) / 1e3 for n in names])
fig, ax = plt.subplots()
for k in ('raw', 'ramp', 'both'):
    yp = [cf['patches'][n]['cphd'][PRED[k]] for n in names]
    ym = [sc['patches'][n]['cphd'][MEAS[k]] for n in names]
    ax.plot(dist, yp, color=COL[k], lw=1.25)
    ax.plot(dist, ym, 'o', color=COL[k], ms=3.5, mfc='white' if k == 'raw' else COL[k])
    ax.annotate(NAMES[k], (dist[-1], yp[-1]), xytext=(4, 0), textcoords='offset points', va='center', color=COL[k], fontsize=8, annotation_clip=False)
ax.set_xlabel('Distance from scene reference point (km)')
ax.set_ylabel('Error (dB)')
ax.set_xlim(-0.1, dist[-1] + 0.1)
fig.savefig(sys.argv[3])
fig.savefig(sys.argv[3].replace('.pdf', '.png'))
from matplotlib.text import Text
print('words', sum(any(c.isalpha() for c in w) for t in fig.findobj(Text) if t.get_visible() for w in t.get_text().split()))
