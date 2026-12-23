#!/usr/bin/env python3
"""FastSAR 0.4.1 images of the two Panama passes on the common ground grid (grid.json), on the local GPU, kept on the
four analysis blocks (complex64), and of the first pass on its vendor grid, kept on the paper's four regions (to
check the single-pass emulation against the TPU's release images). Configurations, by the public API:

  cuda32   ImageFormer(..., backend='cuda')                          float32 class (float32, CUDA final stage per
                                                                     FASTSAR_FINAL default)
  cuda16   ImageFormer(..., backend='cuda', precision='float16')     float16 throughout
  jax32    ImageFormer(..., backend='jax')                           the JAX program in float32 (control)
  jaxbf16  ImageFormer(..., backend='jax', precision='single-pass')  with the policy's matmul operand type set to
                                                                     bfloat16 (see below)
  pfa      form_image(..., algorithm='pfa')                          released polar format ('auto': cuda stages)

Single-pass bfloat16 is a TPU setting: one bfloat16 pass per product on the matrix unit, both operands rounded to
bfloat16, float32 accumulation. On the jax backend FastSAR maps precision='single-pass' to its policy 'fp32_fast'
(float32 operands at the device's default precision), which on a GPU is XLA's TF32, not bfloat16. Setting that
policy's operand type to bfloat16 (fastsar.ffbp.POLICIES['fp32_fast']['mm'], as its own 'bf16_mm' policy has it)
makes every filter convolution and matrix product of the JAX program take bfloat16 operands with float32
accumulation, the TPU's single pass; element-wise work stays float32, as on the TPU.

  python -I gpu_forms.py <panama.npz> <pass2s.npz> <grid.json> <outdir> <configs> [vendor configs]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np  # noqa: E402

import fastsar  # noqa: E402
from fastsar import ffbp  # noqa: E402

REGIONS = dict(locks=(3400, 6700), port=(9500, 1150), ships=(6400, 2650), corner=(11400, 8000))
N = 512


def build(cfg, ant, fmin, df, K, nx, ny, G):
    if cfg == 'cuda32':
        return fastsar.ImageFormer(ant, fmin, df, K, nx, ny, backend='cuda', **G)
    if cfg == 'cuda16':
        return fastsar.ImageFormer(ant, fmin, df, K, nx, ny, backend='cuda', precision='float16', **G)
    if cfg == 'jax32':
        ffbp.POLICIES['fp32_fast']['mm'] = 'float32'
        return fastsar.ImageFormer(ant, fmin, df, K, nx, ny, backend='jax', **G)
    if cfg == 'jaxbf16':
        ffbp.POLICIES['fp32_fast']['mm'] = 'bfloat16'
        return fastsar.ImageFormer(ant, fmin, df, K, nx, ny, backend='jax', precision='single-pass', **G)
    if cfg == 'pfa':
        return lambda S: fastsar.form_image(S, ant, fmin, df, nx, ny, algorithm='pfa', **G)
    raise ValueError(cfg)


def release():
    try:
        from fastsar import memory
        memory.cuda_release()
    except Exception:
        pass
    try:
        import jax
        jax.clear_caches()
    except Exception:
        pass


def main():
    p1, p2, gpath, outd = sys.argv[1:5]
    cfgs = sys.argv[5].split(',')
    vcfgs = sys.argv[6].split(',') if len(sys.argv) > 6 and sys.argv[6] else []
    os.makedirs(outd, exist_ok=True)
    g = json.load(open(gpath))
    rec_path = f'{outd}/gpu_forms.json'
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
    import cupy as cp
    import jax
    rec['_meta'] = dict(fastsar=fastsar.__version__, fastsar_src=os.environ['FASTSAR_SRC'], jax=jax.__version__, jax_devices=str(jax.devices()),
                        gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), cupy=cp.__version__,
                        cupy_limit=os.environ.get('CUPY_GPU_MEMORY_LIMIT'), jax_fraction=os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION'),
                        date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    order = [c for c in ('cuda32', 'cuda16', 'pfa', 'jax32', 'jaxbf16') if c in cfgs]
    for tag, path in (('pass1', p1), ('pass2', p2)):
        d = np.load(path)
        S, ant, fmin, df = d['S'], d['ant'], float(d['fmin']), float(d['df'])
        K = S.shape[1]
        G = dict(spx=g['spx'], spy=g['spy'], e1=np.array(g['e1']), e2=np.array(g['e2']))
        jobs = [(c, 'ground', g['nx'], g['ny'], G) for c in order]
        if tag == 'pass1':
            Gv = dict(spx=float(d['spx']), spy=float(d['spy']), e1=d['e1'], e2=d['e2'])
            jobs += [(c, 'vendor', int(d['nx']), int(d['ny']), Gv) for c in ('cuda32', 'pfa', 'jax32', 'jaxbf16') if c in vcfgs]
        for cfg, grid, nx, ny, GG in jobs:
            key = f'{tag}/{grid}/{cfg}'
            try:
                t = time.time()
                f = build(cfg, ant, fmin, df, K, nx, ny, GG)
                setup = time.time() - t
                t = time.time()
                img = f(S)
                first = time.time() - t
                assert img.shape == (nx, ny), img.shape
                if grid == 'ground':
                    blocks = {n: np.ascontiguousarray(img[i0:i0 + ni, j0:j0 + nj]).astype(np.complex64) for n, (i0, j0, ni, nj) in g['blocks'].items()}
                else:
                    blocks = {n: np.ascontiguousarray(img[i0:i0 + N, j0:j0 + N]).astype(np.complex64) for n, (i0, j0) in REGIONS.items()}
                finite = bool(np.isfinite(img).all())
                peak = float(np.abs(img).max())
                del img
                np.savez(f'{outd}/{tag}_{grid}_{cfg}.npz', **blocks)
                rec[key] = dict(ok=True, setup_s=setup, first_call_s=first, finite=finite, peak=peak, nx=nx, ny=ny,
                                policy_fp32_fast=dict(ffbp.POLICIES['fp32_fast']) if cfg.startswith('jax') else None,
                                notes=[str(x) for x in getattr(f, 'notes', [])] if not callable(getattr(f, 'notes', None)) else None)
                print(key, 'ok', f'setup {setup:.1f} s, call {first:.1f} s', flush=True)
                del f
            except Exception as e:
                rec[key] = dict(ok=False, error=f'{type(e).__name__}: {str(e)[:500]}')
                print(key, 'FAILED', rec[key]['error'], flush=True)
            release()
            json.dump(rec, open(rec_path, 'w'), indent=1)
        del S, d


if __name__ == '__main__':
    main()
