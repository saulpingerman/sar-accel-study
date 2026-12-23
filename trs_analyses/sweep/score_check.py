"""Check of score_lib against the release records: the CPU's C++ factorized image of FastSAR 0.4.1
(data_local/v041_records/cpu-c4d16/ffbp_fp32_cpp.npy, bit for bit the release image) scored here and compared with
results/release_0_4_1/fastsar/panama_metrics.json (err_db, err_fit_db, max_diff_db, amp_db p99) and
results/release_0_4_1/quality/bright_scatterers_v041.json (phase_p99_deg, rounded there to 0.01 degree).

    NUMPY_MADVISE_HUGEPAGE=0 python3 score_check.py <bp_numba_fp64.npy> <image.npy> <this repository> <out.json>
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from score_lib import Reference

refp, imgp, root, out = sys.argv[1:5]
t0 = time.time()
R = Reference(refp)
t1 = time.time()
img = np.load(imgp, mmap_mode='r')
s, _ = R.score(img)
t2 = time.time()
rec = {(r['label'], r['tag']): r for r in json.load(open(f'{root}/results/release_0_4_1/fastsar/panama_metrics.json'))['rows']}[('cpu-c4d16', 'ffbp/fp32_cpp')]
bs = json.load(open(f'{root}/results/release_0_4_1/quality/bright_scatterers_v041.json'))['cpu-c4d16/ffbp_fp32_cpp']
cmp = dict(err_db=[s['err_db'], rec['err_db']], err_fit_db=[s['err_fit_db'], rec['err_fit_db']], max_diff_db=[s['max_diff_db'], rec['max_diff_db']],
           amp_p99_db=[s['amp_db']['p99'], rec['amp_db']['p99']], amp_max_db=[s['amp_db']['max'], rec['amp_db']['max']],
           phase_half_p99_deg=[s['phase_bright_half_deg']['p99'], rec['phase_deg']['p99']],
           bright_phase_p99_deg=[s['bright']['phase_p99_deg'], bs['phase_p99_deg']], bright_phase_max_deg=[s['bright']['phase_max_deg'], bs['phase_max_deg']],
           bright_amp_p99_db=[s['bright']['amp_p99_db'], bs['amp_p99_db']])
for k, (a, b) in cmp.items():
    print(f'{k:22s} here {a:.5f} record {b:.5f} diff {a - b:+.5f}')
print(f'reference {t1 - t0:.1f} s, score {t2 - t1:.1f} s')
json.dump(dict(image=imgp, compare_here_vs_record=cmp, score=s, ref_seconds=t1 - t0, score_seconds=t2 - t1,
               date=time.strftime('%Y-%m-%d')), open(out, 'w'), indent=1)
