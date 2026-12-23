"""The residual wavefront-curvature defocus that FastSAR's own estimate (quick._corner_error: the planar-wavefront
phase over the aperture and band at a picture's corners, less its weighted linear part, as the relative energy of the
difference it makes to the weighted point response) predicts at the worst corner of the worst tile, for K x K
subimage polar format on Panama (tiles widened by the margin, formed about their centers). Writes predict_defocus.json."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pfacorr_common as pc

z = np.load(pc.DATA)
d = dict(ant=np.asarray(z['ant']), fmin=float(z['fmin']), df=float(z['df']), nx=int(z['nx']), ny=int(z['ny']),
         spx=float(z['spx']), spy=float(z['spy']), e1=np.asarray(z['e1']), e2=np.asarray(z['e2']))
Ks = 14399
out = {}
for K in (1, 2, 3, 4, 6, 8):
    worst, vals = (0, -200), []
    for (ax, bx, lx, hx) in pc.tiles(d['nx'], K, 64):
        for (ay, by, ly, hy) in pc.tiles(d['ny'], K, 64):
            c = pc.tile_center(d, lx, hx, ly, hy)
            ph, db = pc.quick._corner_error(d['ant'] - c, d['fmin'], d['df'], Ks, hx - lx, hy - ly, d['spx'], d['spy'], d['e1'], d['e2'])
            vals.append(db)
            worst = max(worst, (ph, db), key=lambda v: v[1])
    out[K] = dict(worst_corner_db=worst[1], worst_corner_phase_rad=worst[0], median_tile_worst_corner_db=float(np.median(vals)))
    print(K, out[K])
pc.dump(dict(meta=pc.meta(note='quick._corner_error per tile (margin 64, clipped at the scene edge); FastSAR 0.4.1 defaults (window=True)'),
             predicted=out), os.path.join(pc.RESULTS, 'predict_defocus.json'))
