"""Survey of FastSAR 0.4.1 factorized plans for Panama over the parameters of the sweep (CPU only, no images): per
setting the splits, each level's range and pulse decimations, filter lengths and passbands, the final stage's samples,
the predicted final-stage error (ffbp2.final_phase_error), the work in samples per level, the CUDA first level's
shared-memory need and the full-speed device memory (fastsar.memory.full_speed).

    FASTSAR_SRC=<clone at v0.4.1> JAX_PLATFORMS=cpu python -I plan_survey.py <panama.npz> <out.json> [names]
"""
import functools
import json
import os
import sys
import time
import zipfile

sys.path.insert(0, os.environ['FASTSAR_SRC'])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fastsar
from fastsar import ffbp2, memory
from fastsar.sim import Collect
from l4_timing_sweep import SETTINGS

npz, out = sys.argv[1:3]
names = sys.argv[3].split(',') if len(sys.argv) > 3 else list(SETTINGS)
d = np.load(npz)
ant, fmin, df = d['ant'], float(d['fmin']), float(d['df'])
nx, ny, spx, spy, e1, e2 = int(d['nx']), int(d['ny']), float(d['spx']), float(d['spy']), d['e1'], d['e2']
with zipfile.ZipFile(npz) as z, z.open('S.npy') as f:          # the history's shape without loading it
    ver = np.lib.format.read_magic(f)
    shape = (np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0)(f)[0]
P, K = shape
assert P == len(ant)
fmax = fmin + K * df
col = Collect(fmin=fmin, df=df, K=K, ant=np.asarray(ant, np.float64), res=0.5)
SMEM_MAX = 101376          # MaxSharedMemoryPerBlockOptin of the L4 (sm_89) and of the local sm_120 card
res = dict(fastsar_version=fastsar.__version__, scene=os.path.basename(npz), P=int(P), K=int(K), nx=nx, ny=ny,
           date=time.strftime('%Y-%m-%d'), settings={})
for name in names:
    s = SETTINGS[name]
    T = 32 if s['T'] == 'auto' else s['T']
    nlev = s['levels'] or 3
    while True:
        try:
            plan = ffbp2.make_plan(col, nx, ny, spx, spy, T=T, nlev=nlev, pmax=s['pmax'], atten=s['atten'], e1=e1, e2=e2)
            break
        except ValueError as e:
            if s['levels'] is not None or 'cannot split' not in str(e):
                res['settings'][name] = dict(error=str(e))
                plan = None
                break
            nlev += 1
    if plan is None:
        print(name, 'ERROR', res['settings'][name]['error'])
        continue
    lvs = []
    for lv in plan['levels']:
        fk, fp = lv['fir_k'], lv['fir_p']
        lvs.append(dict(split=[int(lv['sx']), int(lv['sy'])], C=int(lv['C']), Dk=int(lv['Dk']), Dp=int(lv['Dp']),
                        Lk=int(fk['L']) if fk else 1, Lp=int(fp['L']) if fp else 1, pass_k=lv['pass_k'], pass_p=lv['pass_p'],
                        K_in=int(lv['K']), P_in=int(lv['P']), Ko=int(lv['Ko']), Po=int(lv['Po'])))
    # input samples of each level summed over its parents, and the output samples over its children
    n_par, work = 1, []
    for lv in plan['levels']:
        work.append(dict(in_samples=n_par * lv['P'] * lv['K'], out_samples=n_par * lv['C'] * lv['Po'] * lv['Ko']))
        n_par *= lv['C']
    lv0 = plan['levels'][0]
    smem = None
    if lv0['Dk'] > 1:
        jt, cols = 8, 16
        W = cols * lv0['Dk'] + lv0['fir_k']['L']
        smem = min(((4 if rr == 0 else 2) * pb * (W | 1) + lv0['fir_k']['L'] + 2 * pb * cols) * 4
                   for rr in (0, -1) for pb in (32, 16, 8))
    fin = plan['final']
    isz = 4 if s['precision'] == 'float16' else 8
    need = memory.full_speed(plan, K, 'cuda', isz)[0]
    r = dict(setting=s, T=T, levels=len(plan['levels']), Nx=int(plan['Nx']), Ny=int(plan['Ny']), level=lvs, work=work,
             final=dict(P=int(fin['P']), K=int(fin['K']), tiles=int(len(fin['cen']))),
             final_smem_kb=4 * T * (2 if 4 * T * 2 * fin['K'] * 4 <= 48 * 1024 else 1) * fin['K'] * 4 / 1024,
             first_level_smem_kb=None if smem is None else smem / 1024, first_level_fits=smem is None or smem <= SMEM_MAX,
             predicted_final_error_db=float(ffbp2.final_phase_error(ant, fmax, nx, ny, spx, spy, e1, e2, T)),
             full_speed_gb=need / 1e9)
    res['settings'][name] = r
    print(f"{name:14s} T{T} L{len(plan['levels'])} N {plan['Nx']}x{plan['Ny']} splits {[l['split'] for l in lvs]} "
          f"Dk {[l['Dk'] for l in lvs]} Dp {[l['Dp'] for l in lvs]} Lk {[l['Lk'] for l in lvs]} Lp {[l['Lp'] for l in lvs]} "
          f"final P {fin['P']} K {fin['K']} pred {r['predicted_final_error_db']:.1f} dB "
          f"work {[round(w['out_samples'] / 1e9, 2) for w in work]} G "
          f"smem0 {r['first_level_smem_kb']} fits {r['first_level_fits']} full {need / 1e9:.1f} GB", flush=True)
json.dump(res, open(out, 'w'), indent=1)
