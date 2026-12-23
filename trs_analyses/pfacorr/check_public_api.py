"""One subimage formed two ways: by pfacorr_common.pfa_tile (fastsar.quick._pfa with phase= and the full picture's
scale) and by the public API, fastsar.form_image(S, ant - c, ..., algorithm='pfa', ref=|ant|), which re-references
the history with io.rereference and takes its own scale. They should differ only by a real scale and float32
rounding. Writes results/trs_analyses/pfacorr/check_public_api.json."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                                    # noqa: E402
import pfacorr_common as pc                            # noqa: E402

d = pc.load()
K, m = 4, 64
tx, ty = pc.tiles(d['nx'], K, m)[0], pc.tiles(d['ny'], K, m)[K - 1]      # a corner tile
lx, hx, ly, hy = tx[2], tx[3], ty[2], ty[3]
a = pc.pfa_tile(d, d['S'], lx, hx, ly, hy, pc.full_scale(d), 'cpu')
c = pc.tile_center(d, lx, hx, ly, hy)
b = pc.fastsar.form_image(d['S'], d['ant'] - c, d['fmin'], d['df'], hx - lx, hy - ly, d['spx'], d['spy'], d['e1'], d['e2'],
                          algorithm='pfa', backend='cpu', ref=np.linalg.norm(d['ant'], axis=1))
a, b = a.astype(np.complex128), b.astype(np.complex128)
g = np.vdot(b, a) / np.vdot(b, b)
res = dict(meta=pc.meta(config=dict(K=K, margin=m, tile_formed=[lx, hx, ly, hy], center_m=c.tolist())),
           gain_abs=float(abs(g)), gain_phase_deg=float(np.degrees(np.angle(g))),
           rel_diff_db=float(10 * np.log10(np.sum(np.abs(g * b - a) ** 2) / np.sum(np.abs(a) ** 2))))
print(res)
pc.dump(res, os.path.join(pc.RESULTS, 'check_public_api.json'))
