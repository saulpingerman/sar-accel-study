"""Feasibility probe: how long FastSAR's TPU kernels take in Pallas interpret mode on this machine's JAX device, on a
small centred grid of the simulated collection (the full history), against the plain JAX program.

  FASTSAR_SRC=... python -I probe_interp.py <panama.npz> <sim_S.npy> <n> <out.json>
"""
import json
import os
import sys
import time

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
import fastsar

src, s_path, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
d = np.load(src)
ant, fmin, df = np.asarray(d['ant'], np.float64), float(d['fmin']), float(d['df'])
G = dict(spx=float(d['spx']), spy=float(d['spy']), e1=d['e1'], e2=d['e2'])
S = np.load(s_path)
P, K = S.shape
import jax
rec = dict(device=str(jax.devices()[0]), n=n)
t = time.perf_counter()
f = fastsar.ImageFormer(ant, fmin, df, K, n, n, backend='jax', **G)
a = f(S)
rec['jax_fp32_s'] = time.perf_counter() - t
rec['plan'] = [(l['sx'], l['sy'], l['Dk'], l['Dp'], l['Ko'], l['Po']) for l in f._plan['levels']]
print(rec, flush=True)
os.environ['FFBP_FORCE_TPU_KERNELS'] = '1'
from fastsar import pallas_ffbp
for name in ('fused_rotate_dec_k2', 'fused_rotate_dec_k3', 'fused_final', 'fused_final2', 'fused_final3'):
    o = getattr(pallas_ffbp, name)
    setattr(pallas_ffbp, name, (lambda o: lambda *a_, **k: o(*a_, **{**k, 'interpret': True}))(o))
for prec in ('single-pass', 'three-pass'):
    t = time.perf_counter()
    f = fastsar.ImageFormer(ant, fmin, df, K, n, n, backend='tpu', precision=prec, **G)
    b = f(S)
    rec[f'tpu_emu_{prec}_s'] = time.perf_counter() - t
    rec[f'tpu_emu_{prec}_vs_jax_db'] = float(10 * np.log10(np.sum(np.abs(b - a) ** 2) / np.sum(np.abs(a) ** 2)))
    print(rec, flush=True)
json.dump(rec, open(out, 'w'), indent=1)
