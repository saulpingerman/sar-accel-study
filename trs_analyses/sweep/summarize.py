"""Summary of the factorized-backprojection plan sweep on Panama (FastSAR 0.4.1, CUDA backend, local GPU): one row per
setting with its parameters, plan, errors (whole image and pooled regions against the 16-times reference; pooled
regions against FastSAR's exact backprojection of the regions), grade statistics, grade and local time; the default's
place, the cheapest grade-1 setting and its time against the default, and the error's dependence on the filter
attenuation and on the tile size. Inputs: sweep_local.json (sweep_local.py), regions_exact.json (score_regions.py),
plan_survey.json (plan_survey.py). Output: sweep_summary.json.

    python3 summarize.py <results dir>
"""
import json
import sys
import time

import numpy as np

R = sys.argv[1]
sw = json.load(open(f'{R}/sweep_local.json'))
rx = json.load(open(f'{R}/regions_exact.json'))
runs = sw['_runs']
rows = {}
for name, r in sw.items():
    if name.startswith('_') or 'score' not in r:
        continue
    s, sc, p = r['setting'], r['score'], r['plan']
    work = None
    rows[name] = dict(
        setting=s, T=p['T'], levels=p['levels'], splits=[l['split'] for l in p['level']], Dk=[l['Dk'] for l in p['level']],
        Dp=[l['Dp'] for l in p['level']], Lk=[l['Lk'] for l in p['level']], Lp=[l['Lp'] for l in p['level']],
        final_P=p['final']['P'], final_K=p['final']['K'], range_gate=p['range_gate'],
        err_db=sc['err_db'], err_fit_db=sc['err_fit_db'], regions_pooled_16x_db=sc['regions']['pooled_db'],
        regions_16x_db=sc['regions']['errors_db'], regions_pooled_exact_db=rx['settings'][name]['pooled_db'],
        regions_exact_db=rx['settings'][name]['errors_db'], amp_p99_db=sc['amp_db']['p99'], phase_p99_deg=sc['bright']['phase_p99_deg'],
        phase_max_deg=sc['bright']['phase_max_deg'], max_diff_db=sc['max_diff_db'], grade=sc['grade'], gain_from=r.get('gain_from'),
        run_s=r['run_s'], run_min3_s=r['run_min3_s'], runs=r['runs'], loop4_s=r['loop4_s_per_image'], first_s=r['first_s'],
        setup_s=r['setup_s'], warnings=r.get('warnings', []), memory_full_speed=r['memory']['full_speed'], date_utc=r['date_utc'])
# drift of the shared GPU: the default formed at the start of run 1 and at the end of every run
drift = {k: dict(run_s=v['run_s'], run_min3_s=v['run_min3_s'], loop4_s=v['loop4_s_per_image'], date_utc=v['date_utc'])
         for k, v in sw.items() if k == 'default' or k.startswith('default_end_of_run')}
t_def = float(np.median([v['run_min3_s'] for v in drift.values()]))
for r in rows.values():
    r['time_vs_default'] = r['run_min3_s'] / t_def
# interleaved timing of the fastest settings (timing_interleaved.py), where measured: the median per-round ratio to
# the default replaces the ratio of the sequential runs in the choice of the cheapest setting
ils = []
for f in ('timing_interleaved_local.json', 'timing_interleaved_local_b.json'):
    try:
        ils.append(json.load(open(f'{R}/{f}')))
    except FileNotFoundError:
        pass
il = ils[0] if ils else None
for n, r in rows.items():
    r['time_vs_default_sequential'] = r['time_vs_default']
    for j in ils:                               # each file's ratios are to the default of its own rounds
        if n in j['settings'] and n != 'default':
            r['time_vs_default_interleaved'] = j['settings'][n]['ratio_to_default_median']
            r['interleaved_min_s'] = j['settings'][n]['min_s']
            r['time_vs_default'] = r['time_vs_default_interleaved']
            break
rows['default']['time_vs_default'] = 1.0
rows['default']['interleaved_default_min_s'] = [j['settings']['default']['min_s'] for j in ils]
d0 = rows['default']
passing = {n: r for n, r in rows.items() if r['grade'] == 1}
f32 = {n: r for n, r in passing.items() if r['setting']['precision'] == 'float32'}
cheap = min(passing, key=lambda n: rows[n]['time_vs_default'])
cheap32 = min(f32, key=lambda n: rows[n]['time_vs_default'])
fastest_any = min(rows, key=lambda n: rows[n]['time_vs_default'])
# both grade statistics against the whole-image error: stat = c 10^(err / 20) (log fit over the float32 settings whose
# error is above -60 dB, where the 16-times reference's own error does not yet set a floor), and the error at which
# each statistic reaches its threshold
pts = [(r['err_db'], r['amp_p99_db'], r['phase_p99_deg']) for r in rows.values() if r['setting']['precision'] == 'float32' and r['err_db'] > -60.5]
e = np.array([p[0] for p in pts])
law = {}
for key, col, thr in (('amplitude', 1, 0.1), ('phase', 2, 2.3)):
    y = np.log10([p[col] for p in pts]) - e / 20
    c = float(np.mean(y))
    law[key] = dict(log10_c=c, rms_dev_db=float(20 * np.std(y)), threshold=thr, err_db_at_threshold=float(20 * (np.log10(thr) - c)), n=len(pts))
# error against attenuation (T 32, 3 levels, passband fraction 0.4, float32)
att = sorted((r['setting']['atten'], r['err_db'], r['regions_pooled_exact_db']) for n, r in rows.items()
             if n.startswith('atten') or n == 'default')
a = np.array(att)
lo = a[:, 0] <= 70
slope = np.polyfit(a[lo, 0], a[lo, 1], 1)
slope_x = np.polyfit(a[lo, 0], a[lo, 2], 1)
out = dict(fastsar_version=runs[0]['fastsar_version'], gpu=runs[0]['gpu'], date=time.strftime('%Y-%m-%d'),
           scene='Panama (Umbra spotlight), 12207 x 8808 pixels, 15186 pulses x 14399 samples',
           thresholds=dict(phase_p99_deg=2.3, amp_p99_db=0.1),
           timing_note='local shared GPU, indication only: run_min3_s is the shortest of three warm calls host memory to host '
                       'memory; time_vs_default divides it by the median of the default formed at the start and the end of each run',
           default_time_s=dict(median=t_def, records=drift),
           default=dict(name='default', **{k: d0[k] for k in ('err_db', 'regions_pooled_16x_db', 'regions_pooled_exact_db', 'amp_p99_db', 'phase_p99_deg', 'grade', 'run_min3_s')}),
           cheapest_grade1=dict(name=cheap, **{k: rows[cheap][k] for k in ('setting', 'err_db', 'regions_pooled_exact_db', 'amp_p99_db', 'phase_p99_deg', 'run_min3_s', 'time_vs_default')}),
           cheapest_grade1_float32=dict(name=cheap32, **{k: rows[cheap32][k] for k in ('setting', 'err_db', 'regions_pooled_exact_db', 'amp_p99_db', 'phase_p99_deg', 'run_min3_s', 'time_vs_default')}),
           fastest_any=dict(name=fastest_any, grade=rows[fastest_any]['grade'], time_vs_default=rows[fastest_any]['time_vs_default']),
           atten_fit=dict(range_db=[float(a[lo, 0].min()), 70.0], err_db_per_db=float(slope[0]), err_db_at_70=float(np.polyval(slope, 70)),
                          regions_exact_db_per_db=float(slope_x[0]), points=att),
           statistic_vs_error=law,
           interleaved_timing=[dict(rounds=j['rounds'], date_utc=j['date_utc'], settings=list(j['settings']), gpu_at_round_start=j['gpu_at_round_start'])
                               for j in ils],
           time_source='time_vs_default: the median per-round ratio to the default in interleaved rounds (timing_interleaved_local*.json) '
                       'where measured, else run_min3_s over the median sequential default',
           floors=dict(reference_16x_vs_exact_regions_pooled_db=rx['reference_16x_vs_exact']['pooled_db'],
                       note='whole-image and 16x region errors cannot fall much below the 16-times reference\'s own error (about -68 dB on the regions)'),
           method=dict(
               knobs='ImageFormer 0.4.1 public: precision, T, levels, pmax (passband fraction; sets each level decimation), target_db '
                     '(picks T only), window, range_gate (inactive on Panama). Not public: filter attenuation (ffbp2.make_plan atten=, '
                     'set in-process while the former is built; FastSAR not edited) and FASTSAR_FINAL=fp32 (CUDA-core final stage). '
                     'Refused by the cuda backend on Panama: T 64 (final-stage tables 142 to 155 KB, beyond 99 KB of shared memory, '
                     'as on the L4) and two levels (no split into 32-pixel tiles with two factors up to 16).',
               scoring='score_lib.py, as the paper; validated on the release CPU image (score_check.json) and the exact regions on '
                       'truth_proxy_v041.json (regions_exact.json check); the local default image matches the L4 release image '
                       '(-59.97 dB, regions -60.37 against -60.38, float16 -58.94 against -58.945).',
               timing='local shared GPU (RTX PRO 6000 Blackwell, 188 SMs); interleaved rounds, per-round scatter under 3%; indication only'),
           caveats=['one scene (Panama), one GPU; the local card uses the global-memory pulse filter (100 or more SMs), the L4 the '
                    'shared-memory one, so time ratios may differ on the L4; errors and grades do not depend on the card',
                    'attenuation is not a public ImageFormer argument in 0.4.1',
                    'passband 0.7 at 55 dB passes the amplitude threshold by 5% (0.095 dB); no float16 run at that plan',
                    'the lock region is not monotone in the parameters: T 16 and passband 0.3 lose 4 dB there against the default',
                    'above 70 dB attenuation the whole-image and 16x-region errors meet the 16x reference floor (about -67 dB); '
                    'use the exact-region errors there'],
           open_questions=['L4 times (l4_timing_sweep.py) and the TPU and CPU kernels at passband 0.6 to 0.7',
                           'grade 1 at passband 0.7 and 55 to 60 dB on the other collections',
                           'an analytic budget for about 1 dB of error per dB of attenuation, and for the gain from wider passbands',
                           'why FastSAR defaults to passband 0.4'],
           cloud=dict(script='trs_analyses/sweep/l4_timing_sweep.py',
                      command='python -I l4_timing_sweep.py --npz <panama.npz> --fastsar <FastSAR v0.4.1 tree> --out l4_sweep.json',
                      notes='21 settings by default (CLOUD); --loop-seconds 60 --min-images 4; about 30 min on a g2-standard-4; '
                            'tested locally on a crop (l4_timing_sweep_croptest_local.json)'),
           rows=rows)
json.dump(out, open(f'{R}/sweep_summary.json', 'w'), indent=1)
print(f'default {t_def:.3f} s (drift records {[round(v["run_min3_s"], 3) for v in drift.values()]})')
for n, r in sorted(rows.items(), key=lambda kv: kv[1]['time_vs_default']):
    print(f"{n:14s} err {r['err_db']:7.2f} reg16 {r['regions_pooled_16x_db']:7.2f} regX {r['regions_pooled_exact_db']:7.2f} amp99 {r['amp_p99_db']:.4f} "
          f"ph99 {r['phase_p99_deg']:.3f} g{r['grade']} t {r['run_min3_s']:.3f} s ({r['time_vs_default']:.2f}) loop4 {r['loop4_s']:.3f}")
print('cheapest grade 1:', cheap, 'float32:', cheap32, '; atten slope', round(slope[0], 3), 'dB/dB')
print('statistics against error:', {k: (round(v['err_db_at_threshold'], 1), round(v['rms_dev_db'], 1)) for k, v in law.items()})
