"""The points analysis in one file: the largest change of each image-quality figure from the
float64 ideal per configuration, where it occurs, the polar-format prediction check, and the method facts, all read
from the result files (points_quality.json, pfa_prediction.json, pfa_uncorrected_diag.json, points_sim.json,
interpret_probe_512.json, jax_precision_*.json).

  python3 summarize.py <results dir>
"""
import json
import os
import sys
import time

R = sys.argv[1]
Q = json.load(open(f'{R}/points_quality.json'))
PR = {r['name']: r for r in json.load(open(f'{R}/pfa_prediction.json'))['points']}
PRm = json.load(open(f'{R}/pfa_prediction.json'))
UD = {r['name']: r for r in json.load(open(f'{R}/pfa_uncorrected_diag.json'))['points']}
SIM = json.load(open(f'{R}/points_sim.json'))
extra = {}
for f in ('interpret_probe_512.json', 'jax_precision_cpu.json', 'jax_precision_gpu.json'):
    if os.path.exists(f'{R}/{f}'):
        extra[f] = json.load(open(f'{R}/{f}'))

FIG = ('irw_ratio_az', 'irw_ratio_rg', 'dpslr_az_f', 'dpslr_rg_f', 'dislr_az_f', 'dislr_rg_f', 'dislr_2d_f', 'dpslr_az', 'dpslr_rg',
       'dislr_2d', 'phase_peak_deg', 'peak_db_gain')


def worst(rows, k):
    f = (lambda r: abs(r[k] - 1)) if k.startswith('irw') else (lambda r: abs(r[k]))
    r = max(rows, key=f)
    v = 100 * (r[k] - 1) if k.startswith('irw') else r[k]
    return dict(value=round(v, 4), unit='%' if k.startswith('irw') else ('deg' if 'deg' in k else 'dB'), point=r['name'], cls=r['cls'])


out = dict(analysis='points', date=time.strftime('%Y-%m-%d'), fastsar_version=Q['fastsar_version'], ideal=Q['ideal'],
           geometry=dict(collection='Panama (panama.npz): antenna positions, fmin, df', pulses=SIM['P'], samples=SIM['K'],
                         grid=[SIM['nx'], SIM['ny']], spacing_m=[SIM['spx'], SIM['spy']], points=len(SIM['points']),
                         synthesis=SIM['synthesis'], brute_check_max_rel=max(SIM['brute_check_max_rel'].values())),
           ideal_values={k: [round(min(p[k] for p in Q['ideal_points']), 4), round(max(p[k] for p in Q['ideal_points']), 4)]
                         for k in ('res_az', 'res_rg', 'pslr_az', 'pslr_rg', 'islr_az', 'islr_rg', 'islr_2d')},
           ideal_position_vs_truth_px=max(max(abs(x) for x in p['pos_err_vs_truth_px']) for p in Q['ideal_points']),
           worst_change={}, configs={})
for c, r in Q['configs'].items():
    rows = r['points']
    out['worst_change'][c] = {k: worst(rows, k) for k in FIG}
    out['worst_change'][c]['pos_err_px'] = max(max(abs(v) for v in p['pos_err_px']) for p in rows)
    out['worst_change'][c]['patch_err_db_max'] = r['summary']['patch_err_db_max']
    out['worst_change'][c]['patch_err_local_db_max'] = r['summary']['patch_err_local_db_max']
    out['configs'][c] = dict(api=r['meta'].get('api', r['meta'].get('former')), device=r['meta'].get('device'), note=r['meta'].get('note'),
                             gain_kind=r['gain_kind'])
pfa = {p['name']: p for p in Q['configs']['pfa_cpu']['points']}
out['pfa_prediction_check'] = dict(
    fastsar_corner_estimate=PRm['fastsar_corner_error'],
    points={n: dict(measured=dict(err_db=round(pfa[n]['patch_err_db'], 2), irw_az_pct=round(100 * (pfa[n]['irw_ratio_az'] - 1), 3),
                                  dpslr_az_f=round(pfa[n]['dpslr_az_f'], 2), dpslr_rg_f=round(pfa[n]['dpslr_rg_f'], 2),
                                  dislr_az_f=round(pfa[n]['dislr_az_f'], 2), dislr_2d_f=round(pfa[n]['dislr_2d_f'], 2)),
                    uncorrected=dict(irw_az_pct=round(100 * (UD[n]['irw_ratio_az'] - 1), 3), dpslr_az_f=round(UD[n]['dpslr_az_f'], 2),
                                     dpslr_rg_f=round(UD[n]['dpslr_rg_f'], 2), dislr_2d_f=round(UD[n]['dislr_2d_f'], 2),
                                     displacement_px=[round(v, 2) for v in UD[n]['displacement_px']]),
                    predicted=dict(err_db=round(PR[n]['predicted_patch_err_db'], 2), irw_az_pct=round(100 * (PR[n]['irw_ratio_az'] - 1), 3),
                                   dpslr_az_f=round(PR[n]['dpslr_az_f'], 2), dpslr_rg_f=round(PR[n]['dpslr_rg_f'], 2),
                                   dislr_az_f=round(PR[n]['dislr_az_f'], 2), dislr_2d_f=round(PR[n]['dislr_2d_f'], 2),
                                   residual_phase_max_rad=round(PR[n]['residual_phase_max_rad'], 3),
                                   displacement_px=[round(v, 2) for v in PR[n]['displacement_px']]))
            for n in PR})
out['probes'] = extra
json.dump(out, open(f'{R}/points_summary.json', 'w'), indent=1)
for c, w in out['worst_change'].items():
    print(c, {k: (v['value'], v['point']) if isinstance(v, dict) else round(v, 4) for k, v in w.items()})
print('wrote', f'{R}/points_summary.json')
