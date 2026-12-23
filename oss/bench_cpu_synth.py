"""CPU timing of a synthetic stripmap collection (random phase history on a straight track): factorized float32
through the C++ kernels (best of two warm calls) and exact backprojection on a 1024 by 1024 grid; a JSON record.
   python bench_cpu_synth.py <out json> [n=4096]   (the pulses and samples follow from sim.make_collect at 0.5 m)"""
import json, platform, sys, time, os
import numpy as np
import fastsar
from fastsar import sim
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
col = sim.make_collect(res=0.5, scene=N * 0.4, r0=20e3)
P, K = len(col.ant), int(col.K)
rng = np.random.default_rng(0)
S = (rng.standard_normal((P, K), np.float32) + 1j * rng.standard_normal((P, K), np.float32)).astype(np.complex64)
ant, f0, df = np.asarray(col.ant, np.float64), float(col.fmin), float(col.df)
rec = dict(machine=platform.machine(), system=platform.system(), fastsar=fastsar.__version__, pulses=P, samples=K, nx=N, ny=N,
           threads=os.environ.get('OMP_NUM_THREADS'))
f = fastsar.ImageFormer(ant, f0, df, K, N, N, 0.4, 0.4, backend='cpu', precision='float32')
img = f(S)
from fastsar import ffbp_cpu
best = 1e9
for _ in range(2):
    ffbp_cpu.PROFILE.clear(); ffbp_cpu.PROFILE['on'] = True
    t = time.perf_counter(); img = f(S); dt = time.perf_counter() - t
    if dt < best:
        best = dt; rec['stages_s'] = {k: round(v, 3) for k, v in ffbp_cpu.PROFILE.items() if k != 'on'}
ffbp_cpu.PROFILE.clear()
print('stages:', rec['stages_s'])
rec['ffbp_fp32_s'] = best; rec['ffbp_T'] = int(f.T)
print(f'factorized float32 C++ (T={f.T}): {best:.2f} s', flush=True)
ex = fastsar.ExactFormer(ant, f0, df, K, 1024, 1024, 0.4, 0.4, backend='cpu')
t = time.perf_counter(); e = ex(S); rec['exact_1024_s'] = time.perf_counter() - t
print(f'exact 1024^2 all pulses: {rec["exact_1024_s"]:.2f} s', flush=True)
json.dump(rec, open(sys.argv[1], 'w'), indent=1)
