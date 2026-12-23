"""Small figure of the omega-k analysis from summary.json: error against the float64 reference of the distributed
scene for omega-k with one effective velocity, omega-k with the velocity of each range block, and factorized
backprojection, on the orbital track, (a) against the slant-range offset from the velocity's reference range
(Capella-like 1.1 s aperture), (b) against the processed aperture time at offsets of 1.2 and 2.5 km, (c) against
the squint at 2.5 km, with pixels placed by the orbit (geolocated) or by the fitted hyperbola (registered).
    uv run --with matplotlib --with numpy python -I figure.py <summary.json> <out.pdf>
"""
import json, sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

mpl.rcParams.update({
    "figure.figsize": (5.5, 2.1), "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.3,
    "lines.markersize": 3.5, "pdf.fonttype": 42, "ps.fonttype": 42})
FFBP, OK1, OKB, MODEL = '#0072B2', '#D55E00', '#009E73', '#999999'
s = json.load(open(sys.argv[1]))['probes']


def get(name, key, field='dist_error_db'):
    r = s.get(name, {}).get('results', {}).get(key)
    return None if r is None else r[field]


plain = FuncFormatter(lambda v, _: f'{v:,.0f}' if v >= 1 else f'{v:g}')
fig, axs = plt.subplots(1, 3, sharey=True, gridspec_kw=dict(wspace=0.25))

# (a) range offset, 1.1 s aperture, 200 MHz
ax = axs[0]
drs = [300, 600, 1200, 2500, 5000]
x = np.array(drs, float)
ax.plot(x, [get(f'o_dr{d}', 'omegak_global_M1') for d in drs], 'o-', color=OK1, label='omega-k, one velocity')
ax.plot(x, [get(f'o_dr{d}', 'omegak_block_M1') for d in drs], 's-', color=OKB, label='omega-k, per block')
ax.plot(x, [get(f'o_dr{d}', 'ffbp') for d in drs], '^-', color=FFBP, label='factorized BP')
real = json.load(open(sys.argv[1]))['real']
for k, rr in real.items():           # the Capella 2021-12-29 stripmap patches at -1.5 and +1.5 km from the fit point
    for t, p in rr['patches'].items():
        if p['offset_m'] == 0:
            continue
        ax.plot([abs(p['offset_m'])], [p['results']['omegak_global']['error_db']], 'D', color=OK1, mfc='white', label='_real')
        ax.plot([abs(p['offset_m'])], [p['results']['omegak_block']['error_db']], 'D', color=OKB, mfc='white', label='_realb')
        ax.plot([abs(p['offset_m'])], [p['results']['ffbp']['error_db']], 'D', color=FFBP, mfc='white', label='_realf')
xm = np.geomspace(250, 6000, 50)
m0 = s['o_dr300']['model_single_velocity']['error_db']
ax.plot(xm, m0 + 20 * np.log10(xm / 300), '--', color=MODEL, lw=0.8, label='_model')
ax.set_xscale('log'); ax.xaxis.set_major_formatter(plain); ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
ax.set_xticks([300, 1000, 3000])
ax.set_xlabel('Range offset (m)'); ax.set_ylabel('Error (dB)')
ax.text(0.02, 1.0, 'a', transform=ax.transAxes, fontweight='bold', va='bottom')

# (b) aperture time, 50 MHz
ax = axs[1]
Ds = [0.006, 0.012, 0.024, 0.048]
for dr, mk, ls in ((1200, 'o', '-'), (2500, 'o', ':')):
    T = [s[f'ap{D}_o_dr{dr}']['aperture_s'] for D in Ds if f'ap{D}_o_dr{dr}' in s]
    e = [get(f'ap{D}_o_dr{dr}', 'omegak_global_M1') for D in Ds if f'ap{D}_o_dr{dr}' in s]
    ax.plot(T, e, mk + ls, color=OK1, label='_ok')
    eb = [get(f'ap{D}_o_dr{dr}', 'omegak_block_M1') for D in Ds if f'ap{D}_o_dr{dr}' in s]
    ax.plot(T, eb, 's' + ls, color=OKB, label='_okb')
    ef = [get(f'ap{D}_o_dr{dr}', 'ffbp') for D in Ds if f'ap{D}_o_dr{dr}' in s]
    ax.plot(T, ef, '^' + ls, color=FFBP, label='_ff')
ax.set_xscale('log'); ax.xaxis.set_major_formatter(plain); ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
ax.set_xticks([0.5, 1, 2, 4])
ax.set_xlabel('Aperture time (s)')
ax.text(0.02, 1.0, 'b', transform=ax.transAxes, fontweight='bold', va='bottom')

# (c) squint at 2.5 km, 50 MHz, 1.1 s
ax = axs[2]
sq = [0.5, 1, 2, 4, 8]
names = [f'sq{q}_o_dr2500' for q in sq]
ax.plot(sq, [get(n, 'omegak_global_M1') for n in names], 'o-', color=OK1, label='_g')
ax.plot(sq, [get(n, 'omegak_global_M2') for n in names], 'o--', color=OK1, mfc='white', label='_r')
ax.plot(sq, [get(n, 'omegak_block_M2') for n in names], 's-', color=OKB, label='_b')
ax.plot(sq, [get(n, 'ffbp') for n in names], '^-', color=FFBP, label='_f')
ax.set_xscale('log'); ax.xaxis.set_major_formatter(plain); ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
ax.set_xticks([0.5, 1, 2, 4, 8])
ax.set_xlabel('Squint (degrees)')
ax.text(0.02, 1.0, 'c', transform=ax.transAxes, fontweight='bold', va='bottom')
axs[0].legend(loc='upper left', bbox_to_anchor=(0.0, 0.93), handlelength=1.6)
axs[0].set_ylim(-75, 0)
fig.savefig(sys.argv[2])
fig.savefig(sys.argv[2].replace('.pdf', '.png'), dpi=200)
from matplotlib.text import Text
print('words', sum(any(c.isalpha() for c in w) for t in fig.findobj(Text) if t.get_visible() for w in t.get_text().split()))
