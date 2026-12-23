"""Relative local GPU times of the sweep's fastest settings, robust to other jobs on the shared GPU: every former is
built once and called once (compilation), then the settings are timed in interleaved rounds (each round calls every
setting twice, host memory to host memory, and keeps the shorter call, the release rule), so that a slow period of
the shared GPU falls on all settings alike. Per setting: the per-round times, their minimum and median, and the
median of its per-round ratio to the default of the same round.

    FASTSAR_SRC=<clone at v0.4.1> CUPY_GPU_MEMORY_LIMIT=20% JAX_PLATFORMS=cpu \
        python -I timing_interleaved.py <panama.npz> <out.json> <rounds> <settings, comma list (default first)>
"""
import json
import os
import platform
import subprocess
import sys
import time

sys.path.insert(0, os.environ['FASTSAR_SRC'])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cupy as cp
import fastsar
from l4_timing_sweep import SETTINGS, build

npz, out, rounds, names = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(',')
assert names[0] == 'default'
d = np.load(npz)
S, ant, fmin, df = d['S'], d['ant'], float(d['fmin']), float(d['df'])
nx, ny, spx, spy, e1, e2 = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy']), d['e1'], d['e2']
K = S.shape[1]
formers = {}
for n in names:
    formers[n] = build(fastsar, SETTINGS[n], ant, fmin, df, K, nx, ny, spx, spy, e1, e2)
    img = formers[n](S)
    del img
    print('built', n, flush=True)


def smi():
    return subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                          capture_output=True, text=True).stdout.strip()


t = {n: [] for n in names}
gpu = []
order = list(names)
for r in range(rounds):
    gpu.append(smi())
    for n in (order if r % 2 == 0 else order[::-1]):       # alternate the order between rounds
        runs = []
        for _ in range(2):
            t0 = time.perf_counter(); img = formers[n](S); runs.append(time.perf_counter() - t0)
        del img
        t[n].append(min(runs))
    print('round', r, ' '.join(f'{n} {t[n][-1]:.3f}' for n in names), flush=True)
dev = cp.cuda.Device()
props = cp.cuda.runtime.getDeviceProperties(dev.id)
res = dict(fastsar_version=fastsar.__version__, gpu=props['name'].decode() if isinstance(props['name'], bytes) else str(props['name']),
           host=platform.node(), date_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), rounds=rounds, gpu_at_round_start=gpu,
           protocol='interleaved rounds, order reversed every other round; per round and setting the shorter of two warm calls host memory to host memory',
           settings={})
for n in names:
    ratio = [a / b for a, b in zip(t[n], t['default'])]
    res['settings'][n] = dict(setting=SETTINGS[n], per_round_s=t[n], min_s=min(t[n]), median_s=float(np.median(t[n])),
                              ratio_to_default_median=float(np.median(ratio)), ratio_to_default_min_over_min=min(t[n]) / min(t['default']))
    print(f"{n:20s} min {min(t[n]):.3f} median {np.median(t[n]):.3f} ratio {np.median(ratio):.3f}", flush=True)
json.dump(res, open(out, 'w'), indent=1)
