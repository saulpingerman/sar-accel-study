"""Form the simulated point-target collection with FastSAR 0.4.1's public API and keep chips around the points.

Configurations (comma list; each writes <outdir>/<config>.npz with chips [npoints, 2 half, 2 half] complex64):

  exact_cpu       ExactFormer(..., backend='cpu') cubic, 8x profiles, on a chip grid around each point (center=);
                  backprojection is per pixel, so the chip equals the full image there
  exact_cuda      the same with backend='cuda'
  ffbp_cpu        ImageFormer(..., backend='cpu'), float32 C++ former, full vendor grid, chips cut
  ffbp_cuda32     ImageFormer(..., backend='cuda'), float32 with the three-pass bfloat16 tensor-core final, full grid
  ffbp_cuda16     ImageFormer(..., backend='cuda', precision='float16'), float16 throughout, full grid
  ffbp_jax32      ImageFormer(..., backend='jax') (float32 policy), full grid, on JAX's default device
  ffbp_jax1       ImageFormer(..., backend='jax', precision='single-pass'), full grid: on a GPU or CPU this is NOT
                  the TPU's single-pass arithmetic (see notes); kept to show what the JAX program does here
  ffbp_tpu3_emu   ImageFormer(..., backend='tpu') with FastSAR's TPU kernels run in Pallas interpret mode
                  (FFBP_FORCE_TPU_KERNELS=1 and interpret=True, as fastsar's tests/test_pallas_e2e.py does): the
                  kernels cast their operands to bfloat16 explicitly, so the three-pass arithmetic is reproduced
  ffbp_tpu1_emu   the same with precision='single-pass' (one bfloat16 pass per product)
  ffbp_xla_bf16   ImageFormer(..., backend='jax') with its precision policy set to FastSAR's 'bf16_mm' (every product's
                  operands cast to bfloat16, float32 accumulation: one bfloat16 pass) in the XLA program; ffbp_xla_fp32
                  the same program with the float32 policy
  ffbp_tpu3       on a Cloud TPU: ImageFormer(..., backend='tpu') (three-pass), natively; ffbp_tpu1 single-pass
  pfa_cpu         form_image(..., algorithm='pfa', backend='cpu'), as released (first-order displacement correction)
  pfa_cuda        the same with backend='cuda'

Full-grid images are formed once per configuration on the vendor grid (12,207 x 8,808); only chips are kept.

  FASTSAR_SRC=<clone at v0.4.1> python -I form_chips.py <panama.npz> <sim_S.npy> <points.json> <outdir>
              <configs> [half=64]
"""
import json
import os
import sys
import time
import warnings

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
import fastsar

src, s_path, pts_path, outdir, configs = sys.argv[1:6]
half = int(sys.argv[6]) if len(sys.argv) > 6 else 64
os.makedirs(outdir, exist_ok=True)
d = np.load(src)
ant, fmin, df = np.asarray(d['ant'], np.float64), float(d['fmin']), float(d['df'])
nx, ny, spx, spy = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy'])
e1, e2 = np.asarray(d['e1'], np.float64), np.asarray(d['e2'], np.float64)
G = dict(spx=spx, spy=spy, e1=e1, e2=e2)
pts = json.load(open(pts_path))['points']
offs = [(int(round(p['fi'])) - half, int(round(p['fj'])) - half) for p in pts]
S = np.load(s_path, mmap_mode='r')      # file-backed: the formers make their own windowed copies
P, K = S.shape

if os.environ.get('SAMPLE_S'):          # a sampler of host memory and the FastSAR frame the main thread is in
    import threading
    import traceback
    _main, _t0 = threading.main_thread().ident, time.perf_counter()

    def _sampler():
        while True:
            fr = sys._current_frames().get(_main)
            st = [f'{os.path.basename(s.filename)}:{s.lineno}:{s.name}' for s in traceback.extract_stack(fr)
                  if 'fastsar' in s.filename][-2:] if fr else []
            rss = next((int(l.split()[1]) / 1e6 for l in open('/proc/self/status') if l.startswith('VmRSS')), -1)
            print(f'[sample] {time.perf_counter() - _t0:7.1f} s rss {rss:6.2f} GB {" < ".join(reversed(st))}', flush=True)
            time.sleep(float(os.environ['SAMPLE_S']))
    threading.Thread(target=_sampler, daemon=True).start()


def cut(img):
    return np.stack([np.asarray(img[i0:i0 + 2 * half, j0:j0 + 2 * half]) for i0, j0 in offs]).astype(np.complex64)


def save(name, chips, **meta):
    meta.update(fastsar_version=fastsar.__version__, fastsar_src=os.environ['FASTSAR_SRC'], date=time.strftime('%Y-%m-%d'),
                host=os.uname().nodename, half=half)
    np.savez(f'{outdir}/{name}.npz', chips=chips, offsets=np.array(offs), names=np.array([p['name'] for p in pts]),
             meta=json.dumps(meta, default=str))
    print(name, 'saved', {k: v for k, v in meta.items() if k in ('api', 'seconds', 'device', 'note')}, flush=True)


def gpu_name():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    except Exception:
        return None


def interpret_tpu_kernels():
    """FastSAR's TPU kernels in Pallas interpret mode on JAX's default device (fastsar tests/test_pallas_e2e.py)."""
    os.environ['FFBP_FORCE_TPU_KERNELS'] = '1'
    from fastsar import pallas_ffbp
    for name in ('fused_rotate_dec_k2', 'fused_rotate_dec_k3', 'fused_final', 'fused_final2', 'fused_final3'):
        o = getattr(pallas_ffbp, name)
        if not getattr(o, '_interp', False):
            w = (lambda o: lambda *a, **k: o(*a, **{**k, 'interpret': True}))(o)
            w._interp = True
            setattr(pallas_ffbp, name, w)


for name in configs.split(','):
    t = time.perf_counter()
    note = None
    if name in ('exact_cpu', 'exact_cuda'):
        be = name.split('_')[1]
        chips = []
        tiles = None
        for (i0, j0) in offs:
            c = (i0 + half - nx / 2.0) * spx * e1 + (j0 + half - ny / 2.0) * spy * e2      # chip pixel (half, half)
            f = fastsar.ExactFormer(ant, fmin, df, K, 2 * half, 2 * half, backend=be, center=c, **G)
            tiles = f.tile
            chips.append(f(S))
            del f
        save(name, np.stack(chips).astype(np.complex64), api=f"ExactFormer(..., backend='{be}', center=c) on {2 * half}x{2 * half} chips",
             interp='cubic', upsample=8, tile=tiles, seconds=time.perf_counter() - t, device=be if be == 'cpu' else gpu_name())
        continue
    if name.startswith('pfa'):
        be = name.split('_')[1]
        img = fastsar.form_image(S, ant, fmin, df, nx, ny, algorithm='pfa', backend=be, **G)
        save(name, cut(img), api=f"form_image(..., algorithm='pfa', backend='{be}')", seconds=time.perf_counter() - t,
             device=be if be == 'cpu' else gpu_name())
        del img
        continue
    kw = dict(ffbp_cpu=dict(backend='cpu'), ffbp_cuda32=dict(backend='cuda'), ffbp_cuda16=dict(backend='cuda', precision='float16'),
              ffbp_jax32=dict(backend='jax'), ffbp_jax1=dict(backend='jax', precision='single-pass'),
              ffbp_jax3=dict(backend='jax', precision='three-pass'),
              ffbp_tpu3_emu=dict(backend='tpu'), ffbp_tpu1_emu=dict(backend='tpu', precision='single-pass'),
              ffbp_xla_bf16=dict(backend='jax'), ffbp_xla_fp32=dict(backend='jax'),
              ffbp_tpu3=dict(backend='tpu'), ffbp_tpu1=dict(backend='tpu', precision='single-pass'))[name]
    dev = 'cpu' if kw['backend'] == 'cpu' else gpu_name()
    if kw['backend'] in ('jax', 'tpu'):
        import jax
        dev = str(jax.devices()[0])
    if name.endswith('_emu'):
        interpret_tpu_kernels()
        note = 'TPU Pallas kernels in interpret mode on ' + dev
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        former = fastsar.ImageFormer(ant, fmin, df, K, nx, ny, **kw, **G)
        if name.startswith('ffbp_xla_'):
            # the JAX program of ImageFormer(backend='jax') (XLA, strided-convolution filters, XLA final stage) with
            # the precision policy replaced: 'bf16_mm' casts every product's operands to bfloat16 and accumulates in
            # float32 (one bfloat16 pass, what a TPU's matrix unit does by default), 'fp32' is the float32 control
            from fastsar import ffbp2
            former._pol = {'ffbp_xla_bf16': 'bf16_mm', 'ffbp_xla_fp32': 'fp32'}[name]
            former._fn, static = former._program(1)
            former._arrs = ffbp2.device_arrays(former._pol, former._plan, ffbp2.collection_arrays(former._plan, former.ant), static)
            note = f"ImageFormer(backend='jax') with policy {former._pol!r} on " + dev
        img = former(S)
    extra = {}
    if kw['backend'] == 'cuda':
        from fastsar import ffbp_cuda
        extra['nvcc'] = bool(ffbp_cuda._have_nvcc())
        extra['final_env'] = os.environ.get('FASTSAR_FINAL', 'tc3 (default)')
    plan = former._plan
    save(name, cut(img), api='ImageFormer(..., ' + ', '.join(f'{k}={v!r}' for k, v in kw.items()) + ')', seconds=time.perf_counter() - t,
         device=dev, note=note, T=former.T, levels=former.levels, predicted_error_db=former.predicted_error_db,
         plan=dict(split=plan['split'], Nx=plan['Nx'], Ny=plan['Ny'], ox=plan['ox'], oy=plan['oy'],
                   levels=[(l['sx'], l['sy'], l['Dk'], l['Dp'], l['Ko'], l['Po']) for l in plan['levels']]),
         policy=getattr(former, '_pol', None), filt=getattr(former, '_filt', None), warnings=[str(w.message) for w in wl], **extra)
    del img, former
