"""Timing of FastSAR 0.4.1 factorized backprojection (CUDA backend) on Panama over a sweep of the algorithm's own
parameters, under the release timing rules of cloud/r041/release_record_v041.py: per setting the former's setup, the
first call, a warm single image host memory to host memory as the shorter of two calls, and a back-to-back loop of at
least four images and 60 s (the loop the cost per image uses), with GPU utilization and power sampled by nvidia-smi.
Self-contained: it needs only the prepared Panama input (panama.npz: S, ant, fmin, df, nx, ny, spx, spy, e1, e2) and
a FastSAR 0.4.1 source tree, and writes one JSON.

    python -I l4_timing_sweep.py --npz /path/panama.npz --fastsar /path/FastSAR-v041 --out l4_sweep.json \
        [--settings default,atten50,...] [--loop-seconds 60] [--min-images 4] [--crop P,NX,NY]

Each setting is ImageFormer(ant, fmin, df, K, nx, ny, spx, spy, e1, e2, backend='cuda', precision=, T=, levels=,
pmax=) as a user calls it, with two parameters the public call does not expose:
  atten   design attenuation (dB) of the Kaiser-windowed sinc decimation filters (FastSAR: 70 dB in ffbp2.make_plan),
          set by calling ffbp2.make_plan with atten= while the former is built (nothing in FastSAR is edited)
  final   'tc3' (release: the float32 final stage as three bfloat16 tensor-core passes, where the card and T = 32 allow
          it) or 'fp32' (FASTSAR_FINAL=fp32: the CUDA-core float32 final stage, which T = 16 and T = 64 always use)
The JSON is rewritten after every setting, so a run cut short keeps what it measured; a setting that fails is recorded
with its error and the run goes on. --crop P,NX,NY (testing only): the middle P pulses and an NX x NY image.
"""
import argparse
import functools
import json
import os
import platform
import subprocess
import sys
import threading
import time
import warnings

# The sweep. Defaults of FastSAR 0.4.1 for Panama: atten 70 dB, T 'auto' (32 here), levels None (3 here), pmax 0.4,
# float32 with the tensor-core final stage.
D = dict(atten=70.0, T='auto', levels=None, pmax=0.4, precision='float32', final='tc3')
SETTINGS = {
    'default':    dict(D),
    # filter attenuation (dB)
    'atten30':    dict(D, atten=30.0),
    'atten40':    dict(D, atten=40.0),
    'atten50':    dict(D, atten=50.0),
    'atten55':    dict(D, atten=55.0),
    'atten60':    dict(D, atten=60.0),
    'atten80':    dict(D, atten=80.0),
    'atten90':    dict(D, atten=90.0),
    # passband fraction (ImageFormer's pmax): the decimation per level, hence the oversampling
    'pmax30':     dict(D, pmax=0.3),
    'pmax50':     dict(D, pmax=0.5),
    'pmax60':     dict(D, pmax=0.6),
    'pmax65':     dict(D, pmax=0.65),
    'pmax70':     dict(D, pmax=0.7),
    'pmax75':     dict(D, pmax=0.75),
    'pmax80':     dict(D, pmax=0.8),
    # tile size and levels (T 64 and two levels are refused by the cuda backend on Panama: final-stage tables beyond
    # shared memory, and no split of the image into 32-pixel tiles with two factors up to 16)
    'T16':        dict(D, T=16),
    'T64':        dict(D, T=64),
    'levels2':    dict(D, levels=2),
    'levels4':    dict(D, levels=4),
    'T64_levels2': dict(D, T=64, levels=2),
    # the float32 final stage on the CUDA cores instead of three bfloat16 tensor-core passes
    'final_fp32': dict(D, final='fp32'),
    # combinations of a wide passband with a lower or higher attenuation
    'pmax60_atten60': dict(D, pmax=0.6, atten=60.0),
    'pmax70_atten50': dict(D, pmax=0.7, atten=50.0),
    'pmax70_atten55': dict(D, pmax=0.7, atten=55.0),
    'pmax70_atten60': dict(D, pmax=0.7, atten=60.0),
    'pmax70_atten80': dict(D, pmax=0.7, atten=80.0),
    # float16 throughout (T 32 only)
    'f16_default': dict(D, precision='float16'),
    'f16_pmax70': dict(D, precision='float16', pmax=0.7),
    'f16_pmax70_atten60': dict(D, precision='float16', pmax=0.7, atten=60.0),
}
# the settings the L4 run times by default (the others: --settings)
CLOUD = ('default,atten50,atten55,atten60,atten80,atten90,pmax30,pmax50,pmax60,pmax70,pmax80,T16,levels4,final_fp32,'
         'pmax60_atten60,pmax70_atten50,pmax70_atten55,pmax70_atten60,f16_default,f16_pmax70,f16_pmax70_atten60')


def build(fastsar, s, ant, fmin, df, K, nx, ny, spx, spy, e1, e2):
    """The ImageFormer of setting s (see the module docstring for atten and final)."""
    from fastsar import ffbp2
    orig = ffbp2.make_plan
    old = os.environ.get('FASTSAR_FINAL')
    if s['final'] == 'fp32':
        os.environ['FASTSAR_FINAL'] = 'fp32'
    else:
        os.environ.pop('FASTSAR_FINAL', None)
    ffbp2.make_plan = functools.partial(orig, atten=float(s['atten']))
    try:
        return fastsar.ImageFormer(ant, fmin, df, K, nx, ny, spx, spy, e1, e2, backend='cuda', precision=s['precision'],
                                   T=s['T'], levels=s['levels'], pmax=s['pmax'])
    finally:
        ffbp2.make_plan = orig
        if old is None:
            os.environ.pop('FASTSAR_FINAL', None)
        else:
            os.environ['FASTSAR_FINAL'] = old


def plan_summary(former):
    """The plan the former runs: splits, decimations, filter lengths and the final stage's samples."""
    p = former._plan
    lv = [dict(split=[int(l['sx']), int(l['sy'])], Dk=int(l['Dk']), Dp=int(l['Dp']),
               Lk=int(l['fir_k']['L']) if l['fir_k'] else 1, Lp=int(l['fir_p']['L']) if l['fir_p'] else 1,
               atten=float(l['Fk'].args[3]), Ko=int(l['Ko']), Po=int(l['Po'])) for l in p['levels']]
    return dict(T=int(p['T']), levels=len(p['levels']), Nx=int(p['Nx']), Ny=int(p['Ny']), level=lv,
                final=dict(P=int(p['final']['P']), K=int(p['final']['K'])), range_gate=former.range_gate and former.range_gate['note'],
                predicted_error_db=former.predicted_error_db)


class Monitor:
    """nvidia-smi utilization and power every 0.5 s (as release_record_v041.py); process CPU utilization."""
    def __init__(self):
        self.s, self.stop, self.c0, self.t0 = [], False, os.times(), time.perf_counter()
        self.gpu = subprocess.run(['which', 'nvidia-smi'], capture_output=True).returncode == 0
        if self.gpu:
            self.th = threading.Thread(target=self.run, daemon=True)
            self.th.start()

    def run(self):
        while not self.stop:
            r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,power.draw', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True)
            try:
                self.s.append(tuple(float(v) for v in r.stdout.strip().split('\n')[0].split(',')))
            except ValueError:
                pass
            time.sleep(0.5)

    def done(self):
        import numpy as np
        self.stop = True
        c1, el = os.times(), time.perf_counter() - self.t0
        m = dict(cpu_util=((c1.user - self.c0.user) + (c1.system - self.c0.system)) / el / (os.cpu_count() or 1), ncpu=os.cpu_count())
        if self.s:
            a = np.array(self.s)
            m.update(gpu_util_mean=float(a[:, 0].mean()), gpu_watts_mean=float(a[:, 1].mean()), gpu_watts_max=float(a[:, 1].max()))
        return m


def load(npz, crop=None):
    import numpy as np
    d = np.load(npz)
    S, ant, fmin, df = d['S'], d['ant'], float(d['fmin']), float(d['df'])
    nx, ny, spx, spy, e1, e2 = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy']), d['e1'], d['e2']
    if crop:
        p, nx, ny = crop
        p0 = (len(S) - p) // 2
        S, ant = np.ascontiguousarray(S[p0:p0 + p]), ant[p0:p0 + p]
    return S, ant, fmin, df, nx, ny, spx, spy, e1, e2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--fastsar', required=True, help='FastSAR 0.4.1 source tree (the directory holding fastsar/)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--settings', default=CLOUD)
    ap.add_argument('--loop-seconds', type=float, default=60.0)
    ap.add_argument('--min-images', type=int, default=4)
    ap.add_argument('--crop', default='', help='P,NX,NY: middle P pulses and an NX x NY image (testing)')
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.fastsar))
    os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
    import numpy as np
    import fastsar
    import cupy as cp
    crop = tuple(int(v) for v in a.crop.split(',')) if a.crop else None
    S, ant, fmin, df, nx, ny, spx, spy, e1, e2 = load(a.npz, crop)
    P, K = S.shape
    commit = subprocess.run(['git', '-C', os.path.abspath(a.fastsar), 'log', '-1', '--format=%H %d'], capture_output=True, text=True).stdout.strip()
    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    rec = json.load(open(a.out)) if os.path.exists(a.out) else {}
    rec['_meta'] = dict(script=os.path.basename(__file__), scene=os.path.basename(a.npz), crop=a.crop, pulses=int(P), samples=int(K),
                        nx=nx, ny=ny, fastsar_version=fastsar.__version__, fastsar_commit=commit, fastsar_path=os.path.abspath(fastsar.__path__[0]),
                        gpu=props['name'].decode() if isinstance(props['name'], bytes) else str(props['name']),
                        smem_optin=int(dev.attributes.get('MaxSharedMemoryPerBlockOptin', 0)), sms=int(dev.attributes.get('MultiProcessorCount', 0)),
                        cupy_limit=cp.get_default_memory_pool().get_limit(), host=platform.node(), ncpu=os.cpu_count(),
                        date_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                        protocol='release_record_v041.py: warm single image host memory to host memory, shorter of two calls; '
                                 f'back to back loop of at least {a.min_images} images and {a.loop_seconds:.0f} s')
    G = dict(spx=spx, spy=spy, e1=e1, e2=e2)
    for name in a.settings.split(','):
        s = SETTINGS[name]
        r = dict(setting=s)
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
                mon = Monitor()
                runs = []
                for _ in range(2):             # the shorter of two warm calls, as the release records
                    t = time.perf_counter(); img = f(); runs.append(time.perf_counter() - t)
                r.update(run_s=min(runs), runs=runs, monitor=mon.done())
                r['image_energy'] = float(np.sum(np.abs(img[::7, ::7].astype(np.complex128)) ** 2))   # sanity: finite, nonzero
                del img
                mon = Monitor(); n = 0; t = time.perf_counter()
                while n < a.min_images or time.perf_counter() - t < a.loop_seconds:
                    f(); n += 1
                el = time.perf_counter() - t
                r['stream'] = dict(images=n, seconds=el, s_per_image=el / n, images_per_s=n / el, monitor=mon.done())
                r['warnings'] = [str(w.message) for w in wl]
            del former
        except Exception as e:                 # recorded; the sweep goes on
            r['error'] = f'{type(e).__name__}: {e}'
        cp.get_default_memory_pool().free_all_blocks()
        rec[name] = r
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ('setup_s', 'first_s', 'run_s', 'error')},
              f"loop {r['stream']['s_per_image']:.3f} s/image over {r['stream']['images']}" if 'stream' in r else '', flush=True)
        json.dump(rec, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
