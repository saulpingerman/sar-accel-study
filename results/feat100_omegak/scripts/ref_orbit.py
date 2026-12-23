"""float64 reference (the study's exact backprojection, oss/modes_common.reference: float64 geometry and phase, range
profiles oversampled `up` times, Hann over the processed band per pulse and pixel) at every saved set of pixel points
of sim_orbit.py or real_orbit.py (keys ending in _pts), from OUTDIR/fx.npz.
    uv run --with numba --with numpy --with scipy python -I ref_orbit.py OUTDIR [up]
"""
import os, sys, json, time
sys.path.insert(0, os.path.expandvars('$FASTSAR_SRC'))
sys.path.insert(0, os.path.expandvars('$STUDY/oss'))
os.environ.setdefault('FASTSAR', os.path.expandvars('$FASTSAR_SRC'))
import numpy as np
import modes_common as mc

d = sys.argv[1]
up = int(sys.argv[2]) if len(sys.argv) > 2 else 32
fx = np.load(os.path.join(d, 'fx.npz'))
meta = json.loads(str(fx['meta']))
z = np.load(os.path.join(d, 'sim.npz'))
P = meta['P']
S = fx['S']
sp = fx['sp'] if 'sp' in fx.files else np.full(P, np.sin(np.radians(meta.get('squint_deg', 0.0))))
ap = dict(d=fx['vhat'], sp=sp, dsin=meta['D'])
fxd = dict(S=S, fmin=meta['fmin'], df=meta['df'], ref=fx['ref'])
res, times = {}, {}
done = {}
for key in [k for k in z.files if k.endswith('_pts')]:
    pts = z[key]
    h = hash(pts.tobytes())
    if h in done:                          # the same points (another algorithm's block): one reference
        res[key] = res[done[h]]
        continue
    t = time.perf_counter()
    res[key] = mc.reference(fxd, fx['ant'], pts.reshape(-1, 3), beam_ap=ap, up=up, block=64).reshape(pts.shape[:-1])
    times[key] = time.perf_counter() - t
    done[h] = key
    print(f'{key}: {times[key]:.1f} s', flush=True)
np.savez(os.path.join(d, 'ref.npz'), **res, meta=json.dumps(dict(up=up, seconds=times)))
