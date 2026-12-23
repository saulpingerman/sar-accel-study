"""The inner-ring floor of the released polar format on Panama, block by block: the measured error of each 64-pixel
block in the inner ring (release image against the reference) beside the error error_budget.py predicts from the
final 6-tap read at each pixel's fractional position plus the residual defocus. Writes floor_map.pdf and .png.
  uv run --quiet --with matplotlib --with numpy python fig_floor_map.py"""
import os

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402

R = os.path.expandvars('$STUDY/results/trs_analyses/pfacorr')
mpl.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
                     "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
m = np.load(os.path.join(R, 'blockmaps', 'release_pfa_cpu-c4d16.npz'))
p = np.load(os.path.join(R, 'blockmaps', 'predicted_K1.npz'))
Eb = m['ref'].astype(np.float64)
mx, my = Eb.shape
nx, ny, B = 12207, 8808, 64
cx = np.abs((np.arange(mx) * B + B / 2.0 - nx / 2.0) / (nx / 2.0))
cy = np.abs((np.arange(my) * B + B / 2.0 - ny / 2.0) / (ny / 2.0))
ix, iy = np.where(cx < 0.25)[0], np.where(cy < 0.25)[0]
sl = (slice(ix[0], ix[-1] + 1), slice(iy[0], iy[-1] + 1))
meas = 10 * np.log10(m['diff'][sl] / Eb[sl])
pred = 10 * np.log10((p['read'][sl] + p['defocus'][sl]) / Eb[sl])
ext = [(ix[0] * B - nx / 2) * 0.4129 / 1000, ((ix[-1] + 1) * B - nx / 2) * 0.4129 / 1000,
       (iy[0] * B - ny / 2) * 0.3556 / 1000, ((iy[-1] + 1) * B - ny / 2) * 0.3556 / 1000]
fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.2), sharey=True)
for ax, v, head in zip(axs, (meas, pred), ('measured', 'predicted')):
    im = ax.imshow(v.T, origin='lower', extent=ext, vmin=-56, vmax=-36, cmap='viridis', aspect='equal', interpolation='nearest')
    ax.set_xlabel('Azimuth (km)')
    ax.set_title(head, fontsize=8.5, loc='left')
axs[0].set_ylabel('Range (km)')
cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.02)
cb.set_label('Block error (dB)')
cb.outline.set_linewidth(0.5)
for ext_ in ('pdf', 'png'):
    fig.savefig(os.path.join(R, f'floor_map.{ext_}'))
ok = Eb[sl] > np.percentile(Eb, 10)
print('inner blocks', meas.size, 'corr', np.corrcoef(meas[ok], pred[ok])[0, 1])
