"""The new omega-k and RDA (FastSAR tree NEW, every backend asked for) against the released ones
(tree BASE, 0.5.0) on the same inputs, as the relative energy of the difference in dB.

Inputs: (1) the airborne simulation of tests/test_stripmap.py (raw echoes, five targets, broadside and 5 degrees of
squint, Taylor range window); (2) the T-RS timing problem (Capella-like straight track, random range-compressed
echoes, Hann over the processed band), at --size.
    python -I check_vs_base.py NEW BASE out.json [--backends cpu,cuda,jax] [--size 4096x1024] [--pdt32]
"""
import argparse, importlib, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('new'); ap.add_argument('base'); ap.add_argument('out')
ap.add_argument('--backends', default='cpu,cuda,jax')
ap.add_argument('--size', default='4096x1024')
ap.add_argument('--pdt32', action='store_true', help='also the jax path with float32 two-axis remainders (a TPU\'s)')
a = ap.parse_args()
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np


def load(tree, name):
    for k in [k for k in sys.modules if k == 'fastsar' or k.startswith('fastsar.')]:
        del sys.modules[k]
    sys.path.insert(0, tree)
    try:
        sm = importlib.import_module('fastsar.stripmap')
        wk = importlib.import_module('fastsar._wk') if name == 'new' else None
    finally:
        sys.path.pop(0)
    return sm, wk


def db(x, ref):
    return float(10 * np.log10(np.sum(np.abs(x - ref) ** 2) / np.sum(np.abs(ref) ** 2)))


C = 299792458.0
FC, B, FS, PRF, V, R0, D = 9.65e9, 200e6, 256e6, 10124.19, 7300.98, 644035.2, 0.0120
LAM = C / FC

smb, _ = load(a.base, 'base')
cases = []
for sq in (0.0, 5.0):
    p = smb.make_params(squint_deg=sq)
    tg = np.array([[-24.3, p.r0 - 88.6], [11.7, p.r0 - 41.2], [0.37, p.r0 + 0.41], [-9.8, p.r0 + 46.9], [22.6, p.r0 + 89.3]])
    raw = smb.simulate(p, tg)
    cases.append((f'airborne_sq{sq:.0f}', raw, p, dict(compressed=False, rwin='taylor', awin=None)))
P, N = (int(v) for v in a.size.split('x'))
t0 = 2 * (R0 - (N / 2) * C / (2 * FS)) / C
pt = smb.StripParams(fc=FC, B=B, Tp=1e-12, fs=FS, prf=PRF, v=V, r0=R0, La=2 * LAM / D, squint=0.0, na=P, nr=N, t0=t0,
                     eta0=-(P // 2) / PRF)
rng = np.random.default_rng(1)
data = ((rng.standard_normal((P, N)) + 1j * rng.standard_normal((P, N))) / np.sqrt(2)).astype(np.complex64)
cases.append((f'trs_{a.size}', data, pt, dict(compressed=True, awin='hann', umax=1.0)))

ref = {}
for name, x, p, kw in cases:
    for alg in ('omegak', 'rda'):
        fn = getattr(smb, alg)
        t = time.perf_counter()
        ref[name, alg] = fn(x, p, **kw)[0]
        ref[name, alg, 't'] = time.perf_counter() - t
        if alg == 'omegak':
            ref[name, alg, 'f64'] = fn(x, p, dtype='float64', **kw)[0]
smn, wk = load(a.new, 'new')
out = dict(new=a.new, base=a.base, results=[])
for name, x, p0, kw in cases:
    p = smn.StripParams(**{k: getattr(p0, k) for k in p0.__dataclass_fields__})
    for alg in ('omegak', 'rda'):
        fn = getattr(smn, alg)
        r = ref[name, alg]
        for be in a.backends.split(','):
            variants = [('', {})]
            if be == 'jax' and a.pdt32:
                variants.append(('_pdt32', dict(pdt='float32')))
            for tag, extra in variants:
                if extra:
                    orig = wk.run
                    wk.run = lambda *aa, _o=orig, **kk: _o(*aa, **dict(kk, **extra))
                try:
                    fn(x, p, backend=be, **kw)
                    t = time.perf_counter()
                    img = fn(x, p, backend=be, **kw)[0]
                    dt = time.perf_counter() - t
                    row = dict(case=name, alg=alg, backend=be + tag, vs_base_db=db(img, r), base_s=ref[name, alg, 't'], new_s=dt)
                    if alg == 'omegak':
                        row['vs_base_f64_db'] = db(img, ref[name, alg, 'f64'])
                        row['base_f32_vs_f64_db'] = db(r, ref[name, alg, 'f64'])
                except Exception as e:                       # noqa: BLE001
                    import traceback
                    row = dict(case=name, alg=alg, backend=be + tag, error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-1500:])
                finally:
                    if extra:
                        wk.run = orig
                print(json.dumps(row), flush=True)
                out['results'].append(row)
json.dump(out, open(a.out, 'w'), indent=1)
