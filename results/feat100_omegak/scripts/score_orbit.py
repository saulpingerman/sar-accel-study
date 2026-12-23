"""Scores of sim_orbit.py / real_orbit.py against ref_orbit.py: per block, the Eq. 2 error (one complex least-squares
gain), and the paper's phase (p99 over the brightest 1%) and amplitude (p99 over the brighter half) statistics.
    python -I score_orbit.py OUTDIR out.json
"""
import os, sys, json
sys.path.insert(0, os.path.expandvars('$STUDY/trs_analyses/omegak'))
import numpy as np
import omk_lib as L

d = sys.argv[1]
z, zr = np.load(os.path.join(d, 'sim.npz')), np.load(os.path.join(d, 'ref.npz'))
rec = json.loads(str(z['rec']))
out = dict(record={k: v for k, v in rec.items() if k != 'variants'}, variants={})
for key in sorted(k[:-4] for k in z.files if k.endswith('_pts')):
    img, ref = z[key], zr[key + '_pts']
    r = dict(error_db=L.err_db(img, ref), **L.thresholds(img, ref))
    out['variants'][key] = r
    print(f'{key:28s} {r["error_db"]:7.2f} dB  phase p99 {r["phase_p99_deg"]:6.3f} deg  amp p99 {r["amp_p99_db"]:.4f} dB  '
          f'grade {r["grade"]}')
out['timing'] = {k: dict(seconds=v.get('seconds'), nblocks=v.get('nblocks'), notes=v.get('notes'),
                         predicted_error_db=v.get('predicted_error_db')) for k, v in rec.get('variants', {}).items()}
json.dump(out, open(sys.argv[2], 'w'), indent=1, default=float)
