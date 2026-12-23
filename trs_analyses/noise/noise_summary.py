#!/usr/bin/env python3
"""Thermal noise, part 4: summary of the processing errors against the thermal noise, from the outputs of
noise_metadata.py, noise_floor_panama.py, noise_errors_full.py and noise_errors_regions.py, plus the whole-image
error of every Panama row of results/release_0_4_1/fastsar/panama_metrics.json (all six processors) expressed
against the noise, and the same for the metrics' darkest block class (64-pixel blocks whose power lies 10 to 15 dB
below the image mean, which on Panama sit within 3 dB of the noise: calm water).

Writes results/trs_analyses/noise/noise_summary.json.

    python3 -I trs_analyses/noise/noise_summary.py
"""
import datetime
import json
import math
import os

REPO = os.path.expandvars('$STUDY')
OUTD = f'{REPO}/results/trs_analyses/noise'
L = lambda f: json.load(open(f'{OUTD}/{f}'))
META, FLOOR, FULL, REG = L('noise_metadata.json'), L('noise_floor_panama.json'), L('noise_errors_full.json'), L('noise_errors_regions.json')
MET = json.load(open(f'{REPO}/results/release_0_4_1/fastsar/panama_metrics.json'))
NAME = {'bp/cubic': 'exact BP, cubic 8x', 'bp/linear': 'exact BP, linear 8x', 'bp/linear_ov16': 'exact BP, linear 16x',
        'ffbp/fp32': 'factorized float32 (JAX)', 'ffbp/fp32_cpp': 'factorized float32 (C++)', 'ffbp/fp32_cuda': 'factorized float32',
        'ffbp/f16_cuda': 'factorized float16 throughout', 'ffbp/fp32_high_pallas2_direct': 'factorized three-pass bfloat16',
        'ffbp/fp32_fast_pallas2_direct': 'factorized single-pass bfloat16', 'pfa/fp32_taps_corr': 'polar format',
        'pfa/fp32_taps_corr_auto': 'polar format (automatic orientation)'}


def db(x):
    return 10 * math.log10(x)


def main():
    nrel = FLOOR['reference_image']['noise_rel_mean_db']
    edges = MET['edges']
    whole = []
    for r in MET['rows']:
        if r.get('bad'):
            continue
        # metrics bin [-15, -10) dB of block power over the image mean; block error over block power (median) -> over noise
        b = r['bins'][1]
        whole.append(dict(device=r['label'], tag=r['tag'], name=NAME[r['tag']], err_db=r['err_db'], err_over_noise_db=r['err_db'] - nrel,
                          rings_over_noise_db=None,
                          darkest_blocks_err_over_noise_db=None if b is None else [b + edges[1] - nrel, b + edges[2] - nrel]))
    # regions pooled over the four regions, per pixel class (pixel-count weighted mean of the error power)
    pooled = {}
    for key, c in REG['configurations'].items():
        row = {}
        for k in ('all', 'top1', 'beside_top1', 'dark_half'):
            num = sum(10 ** (c['regions'][r][k]['err_over_noise_db'] / 10) * REG['regions'][r]['pixels'][k] for r in c['regions'])
            den = sum(REG['regions'][r]['pixels'][k] for r in c['regions'])
            row[k] = db(num / den)
            fr = sum(c['regions'][r][k]['frac_err_above_noise'] * REG['regions'][r]['pixels'][k] for r in c['regions']) / den
            row[f'{k}_frac_above_noise'] = fr
        row['dark_half_err_over_local_db'] = db(sum(10 ** (c['regions'][r]['dark_half']['err_over_local_db'] / 10) * 10 ** (REG['regions'][r]['dark_half_mean_power_over_noise_db'] / 10)
                                                    * REG['regions'][r]['pixels']['dark_half'] for r in c['regions'])
                                                / sum(10 ** (REG['regions'][r]['dark_half_mean_power_over_noise_db'] / 10) * REG['regions'][r]['pixels']['dark_half'] for r in c['regions']))
        pooled[key] = dict(name=c['name'], **row, per_region={r: dict(all=v['all']['err_over_noise_db'], beside_top1=v['beside_top1']['err_over_noise_db'],
                                                                      top1=v['top1']['err_over_noise_db'], dark_half=v['dark_half']['err_over_noise_db'],
                                                                      top1_frac_above_noise=v['top1']['frac_err_above_noise'],
                                                                      beside_frac_above_noise=v['beside_top1']['frac_err_above_noise'])
                                                          for r, v in c['regions'].items()})
    full = {k: {c: v[c] for c in ('err_db', 'all', 'top1', 'beside_top1', 'dark_half', 'dark_far', 'rings', 'blocks64_err_over_noise_db', 'blocks64_frac_above_noise')}
            for k, v in FULL['images'].items()}
    col = META['collections']
    out = dict(_meta=dict(script='trs_analyses/noise/noise_summary.py', date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                          fastsar='0.4.1 release records', inputs=['noise_metadata.json', 'noise_floor_panama.json', 'noise_errors_full.json',
                                                                   'noise_errors_regions.json', 'results/release_0_4_1/fastsar/panama_metrics.json']),
               noise=dict(panama=dict(nesz_sigma0_db_cphd=col['panama']['nesz_from_cphd']['sigma0_db'], nesz_sigma0_db_sicd=col['panama']['sicd']['sigma0_db'],
                                      nesz_beta0_db_cphd=col['panama']['nesz_from_cphd']['beta0_db'], nesz_beta0_db_sicd=col['panama']['sicd']['beta0_db'],
                                      noise_rel_mean_image_db=nrel, noise_rel_median_pixel_db=FLOOR['reference_image']['noise_rel_median_db'],
                                      darkest_64blocks_over_noise_db=FLOOR['reference_image']['blocks64']['rel_noise_db'],
                                      darkest_16blocks_over_noise_db=FLOOR['reference_image']['blocks16']['rel_noise_db'],
                                      range_doppler_least_cell_over_PN_db={k: v['min_over_PN_db'] for k, v in FLOOR['phase_history']['range_doppler']['cells'].items()},
                                      fraction_pixels_below_noise=FLOOR['reference_image']['fraction_pixels_below_noise']),
                          iowa=dict(nesz_sigma0_db_cphd=col['iowa']['nesz_from_cphd']['sigma0_db'], nesz_beta0_db_cphd=col['iowa']['nesz_from_cphd']['beta0_db'],
                                    noise_rel_mean_image_db=None, note='no Iowa image or phase history on this machine: the mean image power is unknown'),
                          melbourne=dict(note=col['melbourne']['note']),
                          capella_ss2022=dict(nesz_sigma0_db_sicd_as_stated=col['ss2022']['sicd']['sigma0_db'],
                                              noise_rel_mean_image_db_as_stated=col['ss2022']['sicd']['image_power']['noise_rel_mean_db'],
                                              darkest_64blocks_rel_mean_db=col['ss2022']['sicd']['image_power']['blocks64_rel_mean_db']['min'],
                                              note='the SICD NoisePoly puts the noise 8.7 dB above the image mean and 14 dB above its darkest 64-pixel '
                                                   'blocks; it cannot be the noise in the image units and is not used'),
                          capella_others=dict(sp2024=col['sp2024']['note'], sp2025=col['sp2025']['note'], sm2021=col['sm2021']['note'], sm2025=col['sm2025']['note'])),
               whole_image_all_rows=whole, regions_pooled=pooled, full_images=full)
    json.dump(out, open(f'{OUTD}/noise_summary.json', 'w'), indent=1)
    print(f'noise rel mean {nrel:.2f} dB')
    for w in whole:
        print(f"{w['device']:10s} {w['name']:36s} err {w['err_db']:7.2f}  vs noise {w['err_over_noise_db']:7.2f}  darkest blocks {w['darkest_blocks_err_over_noise_db']}")
    for k, v in pooled.items():
        print(f"{k:44s} all {v['all']:6.1f} top1 {v['top1']:6.1f} ({100 * v['top1_frac_above_noise']:.1f}%>N) beside {v['beside_top1']:6.1f} ({100 * v['beside_top1_frac_above_noise']:.2f}%>N) dark {v['dark_half']:6.1f} dark/local {v['dark_half_err_over_local_db']:6.1f}")


if __name__ == '__main__':
    main()
