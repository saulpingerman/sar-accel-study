"""FastSAR 0.4.1's TPU program on the full Panama grid, with its kernels in Pallas interpret mode (as fastsar's
tests/test_pallas_e2e.py runs them on a CPU), for the first-level tiles that hold the simulated points only.

ImageFormer(backend='tpu', precision=...) is built for the full 12,207 x 8,808 grid (the same plan, filters and
kernels as on a TPU), the history is windowed, scaled and uploaded by the former itself, and the program's own
per-tile function (form.stages['one_tile'], what form() calls for every first-level tile when groups hold one tile)
carries each needed first-level tile through every level and the final stage. A first-level tile's image depends
only on the history and that tile, so the chips equal those of the whole image; the 44 tiles without a point are
skipped (the whole image in interpret mode exceeded the 16 GB memory cap at its assembly, after 27 minutes).
The kernels cast their matrix-product operands to bfloat16 explicitly (one pass, or the three-pass split), so
interpret mode reproduces the TPU's operand rounding; accumulation order and float32 transcendental functions may
differ from the hardware's.

  FASTSAR_SRC=... JAX_PLATFORMS=cpu FASTSAR_TPU_GROUP=1 python -I emu_tiles.py <panama.npz> <sim_S.npy> <points.json>
         <chips dir> <single-pass|three-pass> [half=64]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.environ['FASTSAR_SRC'])
import numpy as np
import fastsar

src, s_path, pts_path, cdir, prec = sys.argv[1:6]
half = int(sys.argv[6]) if len(sys.argv) > 6 else 64
assert os.environ.get('FASTSAR_TPU_GROUP') == '1', 'one first-level tile per group (form() then calls one_tile)'
d = np.load(src)
ant, fmin, df = np.asarray(d['ant'], np.float64), float(d['fmin']), float(d['df'])
nx, ny, spx, spy = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy'])
G = dict(spx=spx, spy=spy, e1=d['e1'], e2=d['e2'])
pts = json.load(open(pts_path))['points']
offs = [(int(round(p['fi'])) - half, int(round(p['fj'])) - half) for p in pts]
S = np.load(s_path, mmap_mode='r')
K = S.shape[1]

os.environ['FFBP_FORCE_TPU_KERNELS'] = '1'
from fastsar import pallas_ffbp
for name in ('fused_rotate_dec_k2', 'fused_rotate_dec_k3', 'fused_final', 'fused_final2', 'fused_final3'):
    o = getattr(pallas_ffbp, name)
    setattr(pallas_ffbp, name, (lambda o: lambda *a, **k: o(*a, **{**k, 'interpret': True}))(o))
import jax

t0 = time.perf_counter()
former = fastsar.ImageFormer(fmin=fmin, df=df, K=K, nx=nx, ny=ny, ant=ant, backend='tpu', precision=prec, **G)
plan, fn = former._plan, former._fn
st = fn.stages
assert st['ng'] == 1, st['ng']
sx0, sy0 = plan['levels'][0]['sx'], plan['levels'][0]['sy']
mx, my = plan['Nx'] // sx0, plan['Ny'] // sy0
ox, oy = plan['ox'], plan['oy']
need = set()
for i0, j0 in offs:
    for a in (i0 + half - 40 + ox, i0 + half + 40 + ox):
        for b in (j0 + half - 40 + oy, j0 + half + 40 + oy):
            need.add((a // mx) * sy0 + (b // my))
need = sorted(need)
print(f'plan {plan["split"]} tiles {st["G"]} of {mx} x {my} px; forming {len(need)}: {need}', flush=True)
Sw = former._host(S)                                   # windowed complex64, checked
hre, him, scale = former._upload(Sw)                   # scaled float32 planes, padded for the first-level kernel
del Sw
img = {}
for n, g in enumerate(need):
    t = time.perf_counter()
    re, im = st['one_tile'](hre, him, former._arrs, np.int32(g))
    img[g] = (np.asarray(re) + 1j * np.asarray(im)).astype(np.complex64) * np.complex64(scale)
    del re, im
    print(f'tile {g} ({n + 1}/{len(need)}) {time.perf_counter() - t:.1f} s', flush=True)


def pixel(i, j):
    """image pixel (i, j) -> (tile, row, col) in the padded grid's first-level tiles"""
    a, b = i + ox, j + oy
    return (a // mx) * sy0 + (b // my), a % mx, b % my


chips = np.zeros((len(pts), 2 * half, 2 * half), np.complex64)
for n, (i0, j0) in enumerate(offs):
    for u in range(2 * half):
        for v in range(2 * half):
            g, a, b = pixel(i0 + u, j0 + v)
            if g in img:
                chips[n, u, v] = img[g][a, b]
name = {'single-pass': 'ffbp_tpu1_emu', 'three-pass': 'ffbp_tpu3_emu'}[prec]
meta = dict(api=f"ImageFormer(..., backend='tpu', precision={prec!r}) with FFBP_FORCE_TPU_KERNELS=1 and the TPU kernels in Pallas "
                f"interpret mode; first-level tiles holding the points only (form.stages['one_tile'])",
            device=str(jax.devices()[0]), note='TPU arithmetic emulated on the CPU (operands cast to bfloat16 by the kernels)',
            tiles=need, policy=former._pol, filt=former._filt, T=former.T, levels=former.levels,
            plan=dict(split=plan['split'], Nx=plan['Nx'], Ny=plan['Ny'], ox=ox, oy=oy),
            seconds=time.perf_counter() - t0, fastsar_version=fastsar.__version__, fastsar_src=os.environ['FASTSAR_SRC'],
            date=time.strftime('%Y-%m-%d'), host=os.uname().nodename, half=half,
            chip_pixels_outside_formed_tiles=int(sum((pixel(i0 + u, j0 + v)[0] not in img) for i0, j0 in offs
                                                     for u in range(2 * half) for v in range(2 * half))))
np.savez(f'{cdir}/{name}.npz', chips=chips, offsets=np.array(offs), names=np.array([p['name'] for p in pts]), meta=json.dumps(meta, default=str))
print(name, 'saved', meta['seconds'], 'chip pixels outside formed tiles:', meta['chip_pixels_outside_formed_tiles'], flush=True)
