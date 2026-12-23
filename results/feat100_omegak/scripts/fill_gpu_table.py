"""Prints the GPU columns of docs/performance.md's omega-k/RDA table from data/timing_gpu_{base,new}_TAG.json
(seconds: 0.5.0 on the GPU, cuda, jax on the GPU) and the check's numbers.  python3 fill_gpu_table.py TAG"""
import json, sys
tag = sys.argv[1]
d = 'data/'
rows = {}
for f in (f'{d}timing_gpu_base_{tag}.json', f'{d}timing_gpu_new_{tag}.json'):
    for r in json.load(open(f))['runs']:
        rows[(r['config'], r.get('samples'))] = r.get('seconds', r.get('error'))
for alg, name in (('omegak', 'omega-k'), ('rda', 'RDA')):
    for n in (512, 2048, 4096):
        v = [rows.get((f'base:{alg}', n)), rows.get((f'new:{alg}:cuda', n)), rows.get((f'new:{alg}:jax', n))]
        print(name, n, ' | '.join(f'{x:.3g}' if isinstance(x, float) else str(x) for x in v))
c = json.load(open(f'{d}check_gpu_{tag}.json'))
for r in c['results']:
    print(r['case'], r['alg'], r['backend'], round(r.get('vs_base_db', 0), 1), round(r.get('vs_base_f64_db') or 0, 1), r.get('error', ''))
