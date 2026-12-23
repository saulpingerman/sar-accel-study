"""Time subimage polar format on a GPU (written for the L4 of a g2-standard-4) under the release timing rules: each
configuration is called once (first call), then twice warm, and the shorter warm call is its time; host memory to
host memory (the history a NumPy array in host memory at the start, the image a NumPy array in host memory at the
end), the polar format's geometry inside the call, as the release records time form_image(..., algorithm='pfa').

Configurations:
  released     fastsar.form_image(S, ant, ..., algorithm='pfa'): FastSAR 0.4.1's polar format as the paper times
               it (backend 'auto' takes the GPU for this history)
  sub<K>       subimage polar format, K x K tiles, each widened by --margin pixels: the history goes up to the device
               once (in 128 MB blocks through two page-locked buffers), then FastSAR's polar format
               (fastsar.quick._pfa, backend 'cuda', the function form_image's polar format calls) forms each tile
               about its own center from the device copy, with the per-pulse reference phase to that center applied
               by its weighting kernel (phase=) and the whole picture's scale; the kept part of each tile goes into a
               device mosaic, which comes down to host memory through page-locked memory (fastsar.api._to_host)
  sub<K>_l8ov4 the same with a longer final read (--read: an 8-tap Lanczos kernel on image transforms padded 4
               times instead of 6 taps on 2 times), set at run time through quick.LANCZOS (compiled into the CUDA
               kernels, which are rebuilt for it) and _geometry's ov; FastSAR's files are not changed. K = 1 is the
               whole picture formed this way.
  ffbp32       fastsar.ImageFormer(..., backend='cuda') (float32 factorized backprojection; setup outside the
               timed call, as in the release records), for a same-instance comparison

Usage (on the L4 VM, FastSAR 0.4.1's tree and the prepared Panama input as paths):
  python -I time_subimage_pfa_l4.py --data panama.npz --fastsar FastSAR-v041 --out pfacorr_l4.json
        [--K 2,3,4,6] [--read-K 1,3,4] [--read 8,4] [--margin 64] [--no-ffbp] [--crops crops.npz] [--save-dir DIR]
        [--price 0.707]

--crops saves the four Panama regions of every image (512 x 512, complex64, about 8 MB per configuration) so that the
images can be checked against the local ones; --save-dir saves every subimage image (.npy, 0.86 GB each; for local
scoring, not needed in the cloud). Output JSON: per configuration first_s, runs, run_s, per-tile stage seconds of one
detailed warm call (sub<K>), device memory, the cost per thousand images at --price US$ per hour (g2-standard-4 on
demand, us-central1, as in the paper).
"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--fastsar', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--K', default='2,3,4,6')
ap.add_argument('--margin', type=int, default=64)
ap.add_argument('--no-ffbp', action='store_true')
ap.add_argument('--no-released', action='store_true')
ap.add_argument('--crops', default='')
ap.add_argument('--save-dir', default='')
ap.add_argument('--price', type=float, default=0.707)
ap.add_argument('--read-K', default='1,3,4', help='subimage K values also timed with the longer final read (1 = whole picture)')
ap.add_argument('--read', default='8,4', help='the longer final read: Lanczos taps, padding of the image transforms')
ap.add_argument('--score-lib', default='auto', help="local scoring (pfacorr_common.py's directory); 'auto': the script's "
                'own directory when it holds pfacorr_common.py and the reference exists; none: off')
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.fastsar))
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')     # in case a FastSAR path imports JAX
import numpy as np                                    # noqa: E402
import cupy as cp                                     # noqa: E402
import fastsar                                        # noqa: E402
from fastsar import quick, pfa2, api                  # noqa: E402

C = 299792458.0
REGIONS = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650), corner=(11400, 8000))

z = np.load(a.data)
S = np.ascontiguousarray(z['S'], np.complex64)
ant, fmin, df = np.asarray(z['ant'], np.float64), float(z['fmin']), float(z['df'])
nx, ny, spx, spy = int(z['nx']), int(z['ny']), float(z['spx']), float(z['spy'])
e1, e2 = np.asarray(z['e1'], np.float64), np.asarray(z['e2'], np.float64)
P, K = S.shape
del z


def full_scale(guard=300.0):
    """form_image's scale of the whole picture (api._pfa_staged: k |dts|), kept by every tile."""
    ur = float(-(ant[P // 2] / np.linalg.norm(ant[P // 2])) @ e2)
    nfx = pfa2._fft_size(nx + int(2 * guard / spx))
    k = 4.0 * (fmin + (K // 2) * df) * df * ur * ur * spx * spy * nfx / C ** 2
    u = ant / np.linalg.norm(ant, axis=1)[:, None]
    t = (u @ e1) / -(u @ e2)
    return float(k * abs((t[-1] - t[0]) / int(quick._places(t)[-1])))


def tiles(n, k, m):
    e = np.round(np.linspace(0, n, k + 1)).astype(int)
    return [(int(lo), int(hi), int(max(0, lo - m)), int(min(n, hi + m))) for lo, hi in zip(e[:-1], e[1:])]


class Uploader:
    """The history to the device in blocks through two page-locked buffers (allocated once, as FastSAR keeps its
    own), the host copy of one block overlapping the transfer of the other."""
    def __init__(self, chunk=128 << 20):
        self.chunk = chunk
        self.mem = [cp.cuda.alloc_pinned_memory(chunk) for _ in range(2)]
        self.stream = cp.cuda.Stream(non_blocking=True)

    def __call__(self, host):
        dev = cp.empty(host.shape, cp.complex64)
        rows = max(1, self.chunk // (host.shape[1] * 8))
        ev = [None, None]
        for i, r in enumerate(range(0, host.shape[0], rows)):
            n = min(rows, host.shape[0] - r)
            b = i % 2
            if ev[b] is not None:
                ev[b].synchronize()
            h = np.frombuffer(self.mem[b], np.complex64, n * host.shape[1]).reshape(n, host.shape[1])
            np.copyto(h, host[r:r + n])
            dev[r:r + n].set(h, stream=self.stream)
            ev[b] = self.stream.record()
        self.stream.synchronize()
        return dev


SCALE = full_scale()
UP = None


def subimage(k, margin, detail=None):
    """K x K subimage polar format of S -> complex64 [nx, ny] in host memory."""
    global UP
    if UP is None:
        UP = Uploader()
    t0 = time.perf_counter()
    Sd = UP(S)
    if detail is not None:
        cp.cuda.get_current_stream().synchronize()
        detail['upload'] = time.perf_counter() - t0
    mosaic = cp.empty((nx, ny), cp.complex64)
    r0 = np.linalg.norm(ant, axis=1)
    for (ax, bx, lx, hx) in tiles(nx, k, margin):
        for (ay, by, ly, hy) in tiles(ny, k, margin):
            t1 = time.perf_counter()
            c = (((lx + hx) / 2.0 - nx / 2.0) * spx) * e1 + (((ly + hy) / 2.0 - ny / 2.0) * spy) * e2
            dref = r0 - np.linalg.norm(ant - c, axis=1)
            timing = {}
            img = quick._pfa(Sd, ant - c, fmin, df, hx - lx, hy - ly, spx, spy, e1, e2, correct=True, window=True,
                             backend='cuda', complex_image=True, timing=timing, warn=False, support='union', scale=SCALE,
                             layout='azimuth', phase=(-2.0 * fmin * dref / C, -2.0 * df * dref / C))
            if isinstance(img, np.ndarray):
                img = cp.asarray(img)
            mosaic[ax:bx, ay:by] = img[ax - lx:bx - lx, ay - ly:by - ly]
            del img
            if detail is not None:
                cp.cuda.get_current_stream().synchronize()
                detail.setdefault('tiles', []).append(dict(kept=[ax, bx, ay, by], formed=[lx, hx, ly, hy],
                                                           seconds=time.perf_counter() - t1,
                                                           stages={n: round(v, 4) for n, v in timing.items() if isinstance(v, float)}))
    del Sd
    t1 = time.perf_counter()
    out = api._to_host(mosaic)                         # page-locked host memory, as form_image returns its image
    if detail is not None:
        detail['download'] = time.perf_counter() - t1
    del mosaic
    return out


def released():
    return fastsar.form_image(S, ant, fmin, df, nx, ny, spx, spy, e1, e2, algorithm='pfa')


def gpu_mem():
    pool = cp.get_default_memory_pool()
    return dict(pool_used_gb=pool.used_bytes() / 1e9, pool_total_gb=pool.total_bytes() / 1e9,
                device_free_gb=cp.cuda.Device().mem_info[0] / 1e9, device_total_gb=cp.cuda.Device().mem_info[1] / 1e9)


def run(name, f, setup=None):
    rec = dict()
    if setup is not None:
        rec['setup_s'] = setup
    t = time.perf_counter(); img = f(); rec['first_s'] = time.perf_counter() - t
    runs = []
    for _ in range(2):
        t = time.perf_counter(); img = f(); runs.append(time.perf_counter() - t)
    rec['runs'] = runs
    rec['run_s'] = min(runs)
    rec['usd_per_1000'] = rec['run_s'] * a.price / 3600 * 1000
    rec['gpu_memory_after'] = gpu_mem()
    if a.crops:
        crops[name] = {r: np.ascontiguousarray(img[i:i + 512, j:j + 512]) for r, (i, j) in REGIONS.items()}
    if SCORE is not None:
        sc = SCORE.score(img, blockmap=os.path.join(SCORE.RESULTS, 'blockmaps', f'gpu_{name}.npz'))
        rec['score'] = sc
        SCORE.dump(dict(meta=SCORE.meta(image=name, device=res['_meta']['gpu'], note='formed by time_subimage_pfa_l4.py on the local GPU'),
                        score=sc), os.path.join(SCORE.RESULTS, f'gpu_{name}.json'))
        print(f"  {name}: err {sc['err_db']:.2f} rings {[round(v, 1) for v in sc['rings']]} pooled {sc['regions_pooled_scored_db']:.2f} "
              f"amp99 {sc['amp_db']['p99']:.3f} ph99 {sc['phase_stat']['p99_deg']:.2f} grade {sc['grade']}", flush=True)
    elif a.save_dir and name.startswith('sub'):
        os.makedirs(a.save_dir, exist_ok=True)
        np.save(os.path.join(a.save_dir, f'{name}.npy'), img)
    rec['image_energy'] = float(np.vdot(img[::7, ::7], img[::7, ::7]).real)
    del img
    print(f'{name}: first {rec["first_s"]:.2f} s, warm {", ".join(f"{v:.3f}" for v in runs)} s -> {rec["run_s"]:.3f} s, '
          f'US${rec["usd_per_1000"]:.3f} per 1000', flush=True)
    return rec


SCORE = None
_lib = os.path.dirname(os.path.abspath(__file__)) if a.score_lib == 'auto' else (None if a.score_lib == 'none' else a.score_lib)
if _lib and os.path.exists(os.path.join(_lib, 'pfacorr_common.py')):
    sys.path.insert(0, _lib)
    import pfacorr_common as _pcm                     # noqa: E402
    if os.path.exists(_pcm.REF):
        SCORE = _pcm
crops = {}
commit = subprocess.run(['git', '-C', os.path.abspath(a.fastsar), 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip()
dev = cp.cuda.Device()
res = dict(_meta=dict(script=os.path.basename(__file__), fastsar_version=fastsar.__version__, fastsar_commit=commit,
                      host=platform.node(), gpu=cp.cuda.runtime.getDeviceProperties(dev.id)['name'].decode(),
                      date_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), data=os.path.abspath(a.data),
                      pulses=P, samples=K, nx=nx, ny=ny, margin=a.margin, price_usd_per_hour=a.price,
                      protocol='host memory to host memory, warm; first call, then the shorter of two warm calls',
                      cupy_limit=os.environ.get('CUPY_GPU_MEMORY_LIMIT'), nvidia_smi=subprocess.run(
                          ['nvidia-smi', '--query-gpu=name,driver_version,clocks.max.sm,memory.total', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout.strip()),
           configs={})
if not a.no_released:
    res['configs']['released'] = run('released', released)
for k in [int(v) for v in a.K.split(',') if v]:
    name = f'sub{k}'
    r = run(name, lambda k=k: subimage(k, a.margin))
    det = {}
    t = time.perf_counter(); subimage(k, a.margin, det); r['detailed_call_s'] = time.perf_counter() - t
    r['detail'] = det
    r['tiles'] = k * k
    res['configs'][name] = r
    json.dump(res, open(a.out, 'w'), indent=1)
if a.read_K:
    taps, ov = (int(v) for v in a.read.split(','))
    _geo, _taps = quick._geometry, quick.LANCZOS
    quick.LANCZOS = taps
    quick._CUDA.clear()                               # the kernels compile the tap count in: rebuilt for the new one
    quick._geometry = lambda *aa, **kk: _geo(*aa, **{**kk, 'ov': ov})
    for k in [int(v) for v in a.read_K.split(',') if v]:
        name = f'sub{k}_l{taps}ov{ov}'
        r = run(name, lambda k=k: subimage(k, a.margin))
        r.update(tiles=k * k, read=dict(lanczos_taps=taps, padding=ov))
        res['configs'][name] = r
        json.dump(res, open(a.out, 'w'), indent=1)
    quick.LANCZOS, quick._geometry = _taps, _geo
    quick._CUDA.clear()
UP = None
cp.get_default_memory_pool().free_all_blocks()
if not a.no_ffbp:
    t = time.perf_counter()
    former = fastsar.ImageFormer(ant, fmin, df, K, nx, ny, spx, spy, e1, e2, backend='cuda')
    setup = time.perf_counter() - t
    res['configs']['ffbp32'] = run('ffbp32', lambda: former(S), setup)
    del former
for name, r in res['configs'].items():
    base = res['configs'].get('released')
    if base:
        r['time_over_released'] = r['run_s'] / base['run_s']
    if 'ffbp32' in res['configs']:
        r['time_over_ffbp32'] = r['run_s'] / res['configs']['ffbp32']['run_s']
json.dump(res, open(a.out, 'w'), indent=1)
if a.crops:
    np.savez_compressed(a.crops, **{f'{n}/{r}': v for n, d in crops.items() for r, v in d.items()})
print('wrote', a.out, flush=True)
