"""Preparation, first-call and warm times of the released FastSAR (0.4.1, public API) for one Umbra collection, one
configuration and one process: the record release_record_v041.py makes (it times the former's setup but does not
store it), without the back-to-back loop, with the setup stored and taken apart.

    python -I prep_record_trs.py <scene .npz> <out .json> <label> <config> <pass>

config: ffbp_cpu, ffbp_cuda32, ffbp_cuda16, ffbp_tpu3, ffbp_tpu1, pfa (form_image(..., algorithm='pfa'), backend
'auto'), pfa_tpu (backend='tpu'); the API calls are release_record_v041.py's. pass: a name for this process's
place in the job (pass1 on a fresh instance, pass2 a second process for the same scene). The record is added to
<out .json> under [pass][config]; one process per configuration, as the release records ran them.

Steps, each timed with time.perf_counter() in this process, in this order:
  device_init_s  what a process pays before its first former on the device: the CuPy import, the CUDA context and
                 one small allocation (GPU), or the JAX import and jax.devices() (TPU); 0 on the CPU. In the release
                 harness this fell inside the setup of the first former of each process
  setup_s        ImageFormer(...) (factorized backprojection): the plan, the float64 geometry of the collection
                 (ffbp2.collection_arrays), the window, and the backend's arrays (CUDA: make_ffbp_cuda; CPU:
                 make_ffbp_cpu, with any native kernel build; TPU: the program object and ffbp2.device_arrays). Polar
                 format has no former: form_image computes its float64 geometry (quick._geometry) in every call,
                 and setup_s is 0; its geometry time per call is stored as pfa_geometry_s
  first_s        the first call after the setup, host memory to host memory (any compilation falls here)
  runs, run_s    two warm calls and the shorter of them (the records' run_s)
The setup's parts are timed by wrapping the module functions ImageFormer calls (names in setup_parts); a part
called more than once is summed. On the TPU the JAX compile events (jax.monitoring: backend compile time, persistent
cache hits and misses) are summed per step. Compilation caches on disk are listed before and after the process
(files and bytes): FastSAR's native kernels and its JAX cache (~/.cache/fastsar, ~/.cache/fastsar/jax), CuPy's
kernel cache (~/.cupy/kernel_cache) and the driver's (~/.nv/ComputeCache). Peak resident memory of the process
(ru_maxrss) at the end.
"""
import os, sys, json, time, platform, resource, subprocess, functools
T_START = time.perf_counter()
import numpy as np
import fastsar
T_IMPORT = time.perf_counter() - T_START

data, outp, label, name, pas = sys.argv[1:6]
HOME = os.path.expanduser('~')
CACHES = {'fastsar': os.environ.get('FASTSAR_CACHE_DIR') or os.path.join(os.environ.get('XDG_CACHE_HOME') or f'{HOME}/.cache', 'fastsar'),
          'cupy': os.environ.get('CUPY_CACHE_DIR') or f'{HOME}/.cupy/kernel_cache',
          'nv': os.environ.get('CUDA_CACHE_PATH') or f'{HOME}/.nv/ComputeCache'}


def caches():
    out = {}
    for k, d in CACHES.items():
        n = b = 0
        for root, _, files in os.walk(d):
            for f in files:
                try:
                    b += os.path.getsize(os.path.join(root, f)); n += 1
                except OSError:
                    pass
        out[k] = dict(path=d, files=n, bytes=b)
    j = os.path.join(CACHES['fastsar'], 'jax')
    out['fastsar_jax'] = dict(path=j, files=len(os.listdir(j)) if os.path.isdir(j) else 0)
    return out


c0 = caches()
t = time.perf_counter()
d = np.load(data)
S, ant, fmin, df = d['S'], d['ant'], float(d['fmin']), float(d['df'])
nx, ny, spx, spy, e1, e2 = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy']), d['e1'], d['e2']
load_s = time.perf_counter() - t
P, K = S.shape
G = dict(spx=spx, spy=spy, e1=e1, e2=e2)
scene = os.path.basename(data).split('.')[0]

# step accounting: wrapped module functions add their time to the current step's parts
STEP = ['none']
PARTS = {}


def wrap(mod, attr, label_=None):
    f = getattr(mod, attr, None)
    if f is None or getattr(f, '_trs', False):
        return
    key = label_ or f'{mod.__name__.split(".")[-1]}.{attr}'

    @functools.wraps(f)
    def g(*a, **k):
        t0 = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            p = PARTS.setdefault(STEP[0], {})
            p[key] = p.get(key, 0.0) + time.perf_counter() - t0
    g._trs = True
    setattr(mod, attr, g)


from fastsar import api, ffbp2, quick, _build  # noqa: E402
for m, a in ((ffbp2, 'choose_T'), (ffbp2, 'final_phase_error'), (ffbp2, 'make_plan'), (ffbp2, 'collection_arrays'),
             (ffbp2, 'device_arrays'), (api, '_window'), (api, '_gate_plan'), (quick, '_geometry'), (_build, '_native')):
    wrap(m, a)
wrap(api.ImageFormer, '_program', 'api.ImageFormer._program')

JAXEV = {}
TPU = name in ('ffbp_tpu3', 'ffbp_tpu1', 'pfa_tpu')
CUDA = name in ('ffbp_cuda32', 'ffbp_cuda16') or (name == 'pfa' and label.startswith('gpu'))
t = time.perf_counter()
dev_info = {}
if TPU:
    import jax
    from jax import monitoring

    def _dur(ev, sec, **kw):
        e = JAXEV.setdefault(STEP[0], {})
        e[ev] = e.get(ev, 0.0) + sec

    def _ev(ev, **kw):
        e = JAXEV.setdefault(STEP[0], {})
        e[ev + ' (count)'] = e.get(ev + ' (count)', 0) + 1
    monitoring.register_event_duration_secs_listener(_dur)
    monitoring.register_event_listener(_ev)
    dv = jax.devices()
    dev_info = dict(jax=jax.__version__, devices=[str(x) for x in dv])
elif CUDA:
    from fastsar import ffbp_cuda
    wrap(ffbp_cuda, 'make_ffbp_cuda')
    import cupy as cp
    cp.zeros(1, cp.float32).sum().item()
    dev_info = dict(cupy=cp.__version__, gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), mem_info=list(cp.cuda.Device(0).mem_info))
else:
    from fastsar import ffbp_cpu
    wrap(ffbp_cpu, 'make_ffbp_cpu')
device_init_s = time.perf_counter() - t

CONFIGS = {
    'ffbp_cpu': ('ffbp/fp32_cpp', "ImageFormer(..., backend='cpu')", lambda: fastsar.ImageFormer(ant, fmin, df, K, nx, ny, backend='cpu', **G)),
    'ffbp_cuda32': ('ffbp/fp32_cuda', "ImageFormer(..., backend='cuda')", lambda: fastsar.ImageFormer(ant, fmin, df, K, nx, ny, backend='cuda', **G)),
    'ffbp_cuda16': ('ffbp/f16_cuda', "ImageFormer(..., backend='cuda', precision='float16')",
                    lambda: fastsar.ImageFormer(ant, fmin, df, K, nx, ny, backend='cuda', precision='float16', **G)),
    'ffbp_tpu3': ('ffbp/fp32_high_pallas2_direct', "ImageFormer(..., backend='tpu')", lambda: fastsar.ImageFormer(ant, fmin, df, K, nx, ny, backend='tpu', **G)),
    'ffbp_tpu1': ('ffbp/fp32_fast_pallas2_direct', "ImageFormer(..., backend='tpu', precision='single-pass')",
                  lambda: fastsar.ImageFormer(ant, fmin, df, K, nx, ny, backend='tpu', precision='single-pass', **G)),
}
PFA = {'pfa': ('pfa/fp32_taps_corr', "form_image(..., algorithm='pfa')", {}),
       'pfa_tpu': ('pfa/fp32_taps_corr', "form_image(..., algorithm='pfa', backend='tpu')", dict(backend='tpu'))}

if name in PFA:
    tag, call, kw = PFA[name]
    f = lambda: fastsar.form_image(S, ant, fmin, df, nx, ny, algorithm='pfa', **G, **kw)
    setup = 0.0
    extra = {}
else:
    tag, call, build = CONFIGS[name]
    STEP[0] = 'setup'
    t = time.perf_counter(); former = build(); setup = time.perf_counter() - t
    f = lambda: former(S)
    extra = dict(T=former.T, levels=former.levels, range_gate=None if former.range_gate is None else former.range_gate.get('note'),
                 predicted_error_db=former.predicted_error_db)
STEP[0] = 'first'
t = time.perf_counter(); img = f(); first = time.perf_counter() - t
runs = []
for i in range(2):
    STEP[0] = f'warm{i + 1}'
    img = None
    t = time.perf_counter(); img = f(); runs.append(time.perf_counter() - t)
STEP[0] = 'none'
c1 = caches()
geo = {k: v.get('quick._geometry') for k, v in PARTS.items() if 'quick._geometry' in v}
commit = subprocess.run(['git', '-C', os.path.dirname(fastsar.__path__[0]), 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip()
r = dict(tag=tag, api=call, scene=scene, pulses=int(P), samples=int(K), nx=nx, ny=ny,
         import_s=T_IMPORT, load_s=load_s, device_init_s=device_init_s, setup_s=setup, first_s=first, runs=runs, run_s=min(runs),
         first_minus_run_s=first - min(runs), setup_parts=PARTS.get('setup', {}), parts_by_step={k: v for k, v in PARTS.items()},
         pfa_geometry_s=geo or None, jax_events=JAXEV or None, caches_before=c0, caches_after=c1,
         peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, device=dev_info, **extra)
rec = json.load(open(outp)) if os.path.exists(outp) else {}
rec['_meta'] = dict(label=label, fastsar=commit, fastsar_version=fastsar.__version__, host=platform.node(), ncpu=os.cpu_count(),
                    date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), harness='cloud/trs/prep_record_trs.py',
                    protocol='one process per configuration; setup = the former\'s construction; first = the first call after it; '
                             'run_s = the shorter of two warm calls, host memory to host memory')
rec.setdefault(pas, {})[name] = r
json.dump(rec, open(outp, 'w'), indent=1, default=float)
print(scene, label, pas, name, f'init {device_init_s:.2f} setup {setup:.2f} first {first:.2f} run {min(runs):.2f} s '
      f'(runs {" ".join(f"{x:.2f}" for x in runs)}); rss {r["peak_rss_gib"]:.1f} GiB', flush=True)
