"""Float64 reference of a probe (probe.py): the study's exact backprojection for Capella stripmaps
(oss/modes_common.reference: float64 geometry and phase, range profiles oversampled `up` times and interpolated
linearly, Hann window over the processed band per pulse and pixel), evaluated at every saved set of pixel points
(<variant>_pts1, <variant>_pts2, ffbp_pts1) for the point-target and the distributed scene.
Runs with numba (uv): uv run --with numba --with numpy --with scipy python -I ref.py <probe.npz> <out.npz> [up]
"""
import os, sys, json, time
sys.path.insert(0, os.path.expandvars('$FASTSAR_SRC'))
sys.path.insert(0, os.path.expandvars('$STUDY/oss'))
os.environ.setdefault('FASTSAR', os.path.expandvars('$FASTSAR_SRC'))
import numpy as np
import modes_common as mc

src, out = sys.argv[1], sys.argv[2]
up = int(sys.argv[3]) if len(sys.argv) > 3 else 32
z = np.load(src)
rec = json.loads(str(z['rec']))
P = rec['P']
ap = dict(d=z['vhat'], sp=np.full(P, np.sin(np.radians(rec['spec'].get('squint_deg', 0.0)))), dsin=rec['spec']['D'])
res = {}
times = {}
for key in [k for k in z.files if k.endswith('_pts1') or k.endswith('_pts2')]:
    pts = z[key].reshape(-1, 3)
    for scene in [s for s in ('pts', 'dist') if 'S' + s in z.files]:
        S = z['S' + scene]
        fx = dict(S=S, fmin=rec['fmin'], df=rec['df'], ref=z['ref'])
        t = time.perf_counter()
        r = mc.reference(fx, z['ant'], pts, beam_ap=ap, up=up, block=64)
        times[f'{key}_{scene}'] = time.perf_counter() - t
        res[f'{key}_{scene}'] = r.reshape(z[key].shape[:-1])
        print(f'{key} {scene}: {times[f"{key}_{scene}"]:.1f} s', flush=True)
np.savez(out, **res, meta=json.dumps(dict(up=up, seconds=times)))
