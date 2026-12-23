"""Factorized backprojection of FastSAR 0.4.1 on Panama over the settings of l4_timing_sweep.SETTINGS, on the local
GPU (CUDA backend): each setting's full image formed and timed (first call, then three warm calls host memory to host
memory as release_record_v041.py times them, and a loop of four images back to back), scored against the float64
reference with score_lib (Eq. 2 whole image and regions, amplitude and phase statistics, grade), and dropped; the
four region crops are kept (complex64) in <crops dir>/<setting>.npz. A 16-bit setting takes the gain of its
float32-class twin (the setting with the same parameters in float32), which must be scored first (same run or an
earlier one in the same results JSON). The default setting is formed again at the end of the run as a check on drift
in the shared GPU's speed. Results accumulate in <out.json> (rewritten after every setting).

    FASTSAR_SRC=<clone at v0.4.1> CUPY_GPU_MEMORY_LIMIT=20% JAX_PLATFORMS=cpu \
        python -I sweep_local.py <panama.npz> <bp_numba_fp64.npy> <out.json> <crops dir> <settings, comma list>
"""
import json
import os
import platform
import subprocess
import sys
import time
import warnings

sys.path.insert(0, os.environ['FASTSAR_SRC'])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cupy as cp
import fastsar
from l4_timing_sweep import SETTINGS, build, plan_summary
from score_lib import Reference

npz, refp, out, cropd, names = sys.argv[1:6]
names = names.split(',')
os.makedirs(cropd, exist_ok=True)
t0 = time.time()
d = np.load(npz)
S, ant, fmin, df = d['S'], d['ant'], float(d['fmin']), float(d['df'])
nx, ny, spx, spy, e1, e2 = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy']), d['e1'], d['e2']
P, K = S.shape
R = Reference(refp)
print(f'loaded in {time.time() - t0:.1f} s', flush=True)


def smi():
    r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True).stdout.strip()
    return r


def twin(s):
    """The float32-class setting with the same parameters as s."""
    for n, v in SETTINGS.items():
        if v['precision'] == 'float32' and all(v[k] == s[k] for k in ('atten', 'T', 'levels', 'pmax', 'final')):
            return n
    return None


rec = json.load(open(out)) if os.path.exists(out) else {}
commit = subprocess.run(['git', '-C', os.environ['FASTSAR_SRC'], 'log', '-1', '--format=%H %d'], capture_output=True, text=True).stdout.strip()
dev = cp.cuda.Device()
props = cp.cuda.runtime.getDeviceProperties(dev.id)
meta = dict(fastsar_version=fastsar.__version__, fastsar_commit=commit, gpu=props['name'].decode() if isinstance(props['name'], bytes) else str(props['name']),
            smem_optin=int(dev.attributes.get('MaxSharedMemoryPerBlockOptin', 0)), sms=int(dev.attributes.get('MultiProcessorCount', 0)),
            cupy_limit_bytes=cp.get_default_memory_pool().get_limit(), host=platform.node(), scene=os.path.basename(npz), pulses=int(P), samples=int(K),
            nx=nx, ny=ny, reference=os.path.basename(refp),
            timing='local, shared GPU (other projects run on it): first call, then three warm calls host memory to host memory; '
                   'run_s = shorter of the first two (release rule), run_min3_s = shortest of three; loop4 = four images back to back')
rec.setdefault('_runs', []).append(dict(meta, settings=names, start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
G = dict(spx=spx, spy=spy, e1=e1, e2=e2)
for idx, name in enumerate(names + ['default']):
    key = name if idx < len(names) else f"default_end_of_run{len(rec['_runs'])}"
    s = SETTINGS[name]
    r = dict(setting=s, date_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), gpu_before=smi())
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            t = time.perf_counter()
            former = build(fastsar, s, ant, fmin, df, K, nx, ny, **G)
            r['setup_s'] = time.perf_counter() - t
            r['plan'] = plan_summary(former)
            r['memory'] = {k: v for k, v in former.memory().items() if k != 'parts'}
            f = lambda: former(S)
            t = time.perf_counter(); img = f(); r['first_s'] = time.perf_counter() - t
            runs = []
            for _ in range(3):
                t = time.perf_counter(); img = f(); runs.append(time.perf_counter() - t)
            r.update(runs=runs, run_s=min(runs[:2]), run_min3_s=min(runs))
            if not key.startswith('default_end_of_run'):
                tw = None if s['precision'] == 'float32' else twin(s)
                g_fam = None
                if tw is not None:
                    g_fam = complex(*rec[tw]['score']['gain_own'])
                    r['gain_from'] = tw
                t = time.perf_counter()
                sc, crops = R.score(img, g_fam)
                r['score_s'] = time.perf_counter() - t
                r['score'] = sc
                np.savez(f'{cropd}/{name}.npz', **crops)
            del img
            t = time.perf_counter()
            for _ in range(4):
                f()
            r['loop4_s_per_image'] = (time.perf_counter() - t) / 4
            r['warnings'] = [str(w.message) for w in wl]
        del former
    except Exception as e:
        import traceback
        r['error'] = f'{type(e).__name__}: {e}'
        r['traceback'] = traceback.format_exc()
    cp.get_default_memory_pool().free_all_blocks()
    r['gpu_after'] = smi()
    rec[key] = r
    sc = r.get('score', {})
    print(f"{key:18s} run {r.get('run_s', float('nan')):.3f} s (min3 {r.get('run_min3_s', float('nan')):.3f}, loop4 {r.get('loop4_s_per_image', float('nan')):.3f}) "
          + (f"err {sc['err_db']:.2f} dB regions {sc['regions']['pooled_db']:.2f} amp99 {sc['amp_db']['p99']:.4f} dB "
             f"phase99 {sc['bright']['phase_p99_deg']:.3f} deg grade {sc['grade']}" if sc else '')
          + (f" ERROR {r['error']}" if 'error' in r else '') + f" | gpu {r['gpu_before']}", flush=True)
    json.dump(rec, open(out, 'w'), indent=1)
print(f'done in {time.time() - t0:.0f} s', flush=True)
