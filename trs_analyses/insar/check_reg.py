#!/usr/bin/env python3
"""Residual misregistration of the registered pair on the reference images: register.refine (mean 9 x 9 coherence
over the coherent pixels, searched over +-0.5 pixel) on the central 1024 by 1024 pixels of each analysis block,
started at zero, and the mean coherence there. Appends to registration.json under 'check_reference'.

  python -I check_reg.py <ref dir> <registration.json>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import register  # noqa: E402

refd, rpath = sys.argv[1:3]
z1, z2 = np.load(f'{refd}/ref_pass1.npz'), np.load(f'{refd}/ref_pass2.npz')
rec = json.load(open(rpath))
out = {}
for n in ('locks', 'port', 'ships', 'corner'):
    a, b = z1[n], z2[n]
    c0 = a.shape[0] // 2 - 512
    a, b = a[c0:c0 + 1024, c0:c0 + 1024], b[c0:c0 + 1024, c0:c0 + 1024]
    s, v, npx = register.refine(a, b, (0.0, 0.0), half=0.3, step=0.05)
    out[n] = dict(residual_px=s, mean_coherence_of_coherent_pixels=v, coherent_pixels=npx)
    print(n, out[n], flush=True)
rec['check_reference'] = dict(blocks=out, note='residual shift s (I1(p + s) = I2(p)) of the reference pair, central 1024 x 1024 of each block; '
                              'blocks with few coherent pixels (water, vegetation) give no meaningful estimate')
json.dump(rec, open(rpath, 'w'), indent=1)
