"""Where the interpret-mode TPU program spends host memory on the full Panama grid: runs the single-pass former with
a sampler thread printing the process RSS and the innermost FastSAR frames of the main thread every 2 s.

  FASTSAR_SRC=... JAX_PLATFORMS=cpu python -I probe_mem.py <panama.npz> <sim_S.npy> [nx ny]
"""
import os
import sys
import threading
import time
import traceback

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
import fastsar

src, s_path = sys.argv[1:3]
d = np.load(src)
ant, fmin, df = np.asarray(d['ant'], np.float64), float(d['fmin']), float(d['df'])
nx, ny = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (int(d['nx']), int(d['ny']))
G = dict(spx=float(d['spx']), spy=float(d['spy']), e1=d['e1'], e2=d['e2'])
S = np.load(s_path, mmap_mode='r')
K = S.shape[1]
main = threading.main_thread().ident
t0 = time.perf_counter()


def rss():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS'):
                return int(line.split()[1]) / 1e6
    return -1


def sampler():
    while True:
        fr = sys._current_frames().get(main)
        st = [f'{os.path.basename(s.filename)}:{s.lineno}:{s.name}' for s in traceback.extract_stack(fr) if 'fastsar' in s.filename][-3:] if fr else []
        print(f'{time.perf_counter() - t0:7.1f} s  rss {rss():6.2f} GB  {" < ".join(reversed(st))}', flush=True)
        time.sleep(float(os.environ.get("SAMPLE_S", "2")))


threading.Thread(target=sampler, daemon=True).start()
os.environ['FFBP_FORCE_TPU_KERNELS'] = '1'
from fastsar import pallas_ffbp
for name in ('fused_rotate_dec_k2', 'fused_rotate_dec_k3', 'fused_final', 'fused_final2', 'fused_final3'):
    o = getattr(pallas_ffbp, name)
    setattr(pallas_ffbp, name, (lambda o: lambda *a_, **k: o(*a_, **{**k, 'interpret': True}))(o))
f = fastsar.ImageFormer(ant, fmin, df, K, nx, ny, backend='tpu', precision='single-pass', **G)
print('built', flush=True)
img = f(S)
print('done', time.perf_counter() - t0, flush=True)
