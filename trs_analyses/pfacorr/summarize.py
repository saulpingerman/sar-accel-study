"""Collect the pfacorr results into results/trs_analyses/pfacorr/summary.json: for every configuration formed (host
and local GPU), the whole-image error, the rings, the pooled region error, the amplitude and phase statistics and the
grade; the diagnosis of the inner-ring floor; the error-budget predictions; the local GPU times.
  python3 summarize.py"""
import glob
import json
import os

R = os.path.expandvars('$STUDY/results/trs_analyses/pfacorr')


def row(s):
    return dict(err_db=round(s['err_db'], 2), err_complex_gain_db=round(s['err_complex_gain_db'], 2),
                rings=[round(v, 1) for v in s['rings']], regions={k: round(v, 1) for k, v in s['regions'].items()},
                regions_pooled_scored_db=round(s['regions_pooled_scored_db'], 2), amp_p99_db=round(s['amp_db']['p99'], 3),
                phase_p99_deg=round(s['phase_stat']['p99_deg'], 2), grade=s['grade'])


out = dict(host={}, gpu={}, diagnosis={}, budget={}, timing_local_gpu={})
for p in sorted(glob.glob(f'{R}/subimage_K*.json')):
    d = json.load(open(p))
    out['host'][os.path.basename(p)[:-5]] = dict(row(d['score']), seconds_host=round(d['seconds_total'], 1))
for p in sorted(glob.glob(f'{R}/gpu_*.json')):
    out['gpu'][os.path.basename(p)[4:-5]] = row(json.load(open(p))['score'])
base = json.load(open(f'{R}/subimage_K1_m64.json'))['score']
kt = json.load(open(f'{R}/kernel_theory.json'))['predicted_db']
out['diagnosis'] = dict(
    released=dict(inner_ring_real_gain=round(base['rings'][0], 2), inner_ring_complex_gain=round(base['rings_complex_gain'][0], 2),
                  inner_ring_own_complex_gain=round(base['rings_own_complex_gain'][0], 2)),
    changes={n: round(json.load(open(f'{R}/subimage_K1_m64{suf}.json'))['score']['rings'][0], 2)
             for n, suf in (('released (6-tap read, 2x, PASS 0.65)', ''), ('8-tap read, 2x', '_lanczos8'),
                            ('6-tap read, 4x', '_oversample4'), ('8-tap read, 4x', '_lanczos8_oversample4'),
                            ('stage kernels at PASS 0.45', '_pass0.45')) if os.path.exists(f'{R}/subimage_K1_m64{suf}.json')},
    kernel_prediction_uniform_offsets={k: v for k, v in kt.items()})
for p in sorted(glob.glob(f'{R}/error_budget*.json')):
    b = json.load(open(p))['K']
    out['budget'][os.path.basename(p)[:-5]] = {k: dict(predicted_rings=[round(x, 1) for x in v['total_rings']],
                                                      read_rings=[round(x, 1) for x in v['read_rings']],
                                                      defocus_rings=[round(x, 1) for x in v['defocus_rings']],
                                                      predicted_whole_db=round(v['total_whole_db'], 2),
                                                      measured_rings=[round(x, 1) for x in v['measured_rings']] if 'measured_rings' in v else
                                                      [round(x, 1) for x in json.load(open(f"{R}/subimage_K{k}_m64{'' if p.endswith('budget.json') else '_lanczos8_oversample4'}.json"))['score']['rings']],
                                                      inner_block_corr=round(v['inner_block_corr_db'], 3) if 'inner_block_corr_db' in v else None)
                                               for k, v in b.items()}
for p in sorted(glob.glob(f'{R}/timing_local_gpu*.json')):
    t = json.load(open(p))
    out['timing_local_gpu'][os.path.basename(p)[:-5]] = dict(gpu=t['_meta']['gpu'], date=t['_meta']['date_utc'],
                                                             configs={n: dict(run_s=round(r['run_s'], 3), first_s=round(r['first_s'], 2),
                                                                              over_released=round(r.get('time_over_released', float('nan')), 2),
                                                                              over_ffbp32=round(r.get('time_over_ffbp32', float('nan')), 2))
                                                                      for n, r in t['configs'].items()})
out['_method'] = (
    'Subimage polar format (the subimage idea of Doerry, SAND2007-0046, Sec. 3.8, in its re-formation form): the Panama grid '
    'split into K x K tiles, each widened by 64 pixels (clipped at the scene edge) and formed by FastSAR 0.4.1 polar format '
    '(fastsar.quick._pfa, the function form_image(algorithm=pfa) calls) about its own center: history re-referenced to the '
    'tile center by the phase= argument, antenna positions relative to it, the whole picture scale; kept centers mosaicked. '
    'K = 1 reproduces the release image bit for bit; one tile matches the public form_image(..., ref=) path to -128 dB. '
    'Scored as the paper scores polar format (real energy gain over the whole image; one complex gain per region). '
    'Longer-read variants (8-tap Lanczos, transforms padded 4x) set quick.LANCZOS and _geometry ov at run time; FastSAR files '
    'unchanged.')
out['_caveats'] = [
    'The longer final read is not in FastSAR 0.4.1 (runtime override); with the released read the best grade is 2.',
    'Host times include a history copy and a phase pass per tile; only GPU times indicate cost; the L4 times are in ../cloud/l4leg2.',
    'Local GPU (RTX PRO 6000) was shared with other jobs; its times are indicative. timing_local_gpu.json (first run) timed '
    'an extra host copy of each subimage mosaic and is superseded by timing_local_gpu_clean.json for times (its scores stand).',
    'The lock region (weakest, 1% of the port energy) varies by several dB with the tile layout; pooled and whole-image errors are stable.',
    'Panama only.']
json.dump(out, open(f'{R}/summary.json', 'w'), indent=1)
print(json.dumps(out, indent=1)[:6000])
