"""Text summary of points_quality.json and pfa_prediction.json: per configuration and position class, the largest
deviation from the float64 ideal of each image-quality figure (lists, not wide tables).

  python3 table.py <points_quality.json> <pfa_prediction.json>
"""
import json
import sys

Q = json.load(open(sys.argv[1]))
PR = {r['name']: r for r in json.load(open(sys.argv[2]))['points']}
print('ideal:', Q['ideal'], '| ideal values over the 13 points:')
for k in ('res_az', 'res_rg', 'pslr_az', 'pslr_rg', 'islr_az', 'islr_rg', 'islr_2d'):
    v = [p[k] for p in Q['ideal_points']]
    print(f'  {k}: {min(v):.4f} to {max(v):.4f}')
v = [max(abs(x) for x in p['pos_err_vs_truth_px']) for p in Q['ideal_points']]
print(f'  ideal peak vs true position: max {max(v):.5f} px')
for c, r in Q['configs'].items():
    print(f"\n{c}: {r['meta'].get('api', r['meta'].get('former'))} | device {r['meta'].get('device')} | gain {r['gain_kind']}")
    for cls, b in r['by_class'].items():
        print(f"  {cls:13s} IRW az {b['irw_az_pct']:+.3f}% rg {b['irw_rg_pct']:+.3f}% | dPSLR az {b['dpslr_az']:+.2f} rg {b['dpslr_rg']:+.2f} dB | "
              f"dISLR az {b['dislr_az']:+.2f} rg {b['dislr_rg']:+.2f} 2d {b['dislr_2d']:+.2f} dB | fixed lobe dPSLR az {b['dpslr_az_f']:+.2f} rg {b['dpslr_rg_f']:+.2f} "
              f"dISLR az {b['dislr_az_f']:+.2f} rg {b['dislr_rg_f']:+.2f} 2d {b['dislr_2d_f']:+.2f} dB | phase {b['phase_peak_deg']:+.3f} deg | "
              f"peak {b['peak_db_gain']:+.3f} dB | pos {b['pos_az_px']:+.4f} {b['pos_rg_px']:+.4f} px | err {b['patch_err_db']:.1f} (local {b['patch_err_local_db']:.1f}) dB")
print('\npolar format, measured vs predicted (defocus only), per point:')
for p in Q['configs']['pfa_cpu']['points']:
    q = PR[p['name']]
    print(f"  {p['name']:10s} disp ({q.get('displacement_px', (0, 0))[0]:+.1f}, {q.get('displacement_px', (0, 0))[1]:+.1f}) px | "
          f"err {p['patch_err_db']:.1f} / {q['predicted_patch_err_db']:.1f} dB | IRW az {100 * (p['irw_ratio_az'] - 1):+.2f} / {100 * (q['irw_ratio_az'] - 1):+.2f}% "
          f"rg {100 * (p['irw_ratio_rg'] - 1):+.2f} / {100 * (q['irw_ratio_rg'] - 1):+.2f}% | dPSLR az {p['dpslr_az']:+.2f} / {q['dpslr_az']:+.2f} "
          f"rg {p['dpslr_rg']:+.2f} / {q['dpslr_rg']:+.2f} | dISLR2d {p['dislr_2d']:+.2f} / {q['dislr_2d']:+.2f} | fixed lobe dPSLR az "
          f"{p['dpslr_az_f']:+.2f} / {q['dpslr_az_f']:+.2f} rg {p['dpslr_rg_f']:+.2f} / {q['dpslr_rg_f']:+.2f} dISLR az {p['dislr_az_f']:+.2f} / "
          f"{q['dislr_az_f']:+.2f} 2d {p['dislr_2d_f']:+.2f} / {q['dislr_2d_f']:+.2f} | phase {p['phase_peak_deg']:+.3f} deg")
