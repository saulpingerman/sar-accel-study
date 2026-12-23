"""Compare every image of the 0.4.1 records (bucket prefix v16, Capella tags *v041) with the published 0.4.0 records
(Umbra under v15, Capella tags *v040) by the objects' CRC32C checksums, without downloading them, and, once post_v041.sh
has run, every Umbra image's error against the float64 reference (<scene>_metrics.json of both releases). Read-only on
the bucket.

    python3 cloud/r041/compare_v041.py [--new v16] [--sfx v041] [--old v15] [--old-sfx v040] [--no-metrics] [--no-capella]

Every image is expected to be identical, bit for bit, to 0.4.0's: 0.4.1 changes no former, no kernel and no stage of
polar format; its one library change reads Capella's older CPHD files (processor 2.45 to 2.58) on another grid, and none
of the record collections is such a file.

Errors (after post_v041.sh, unless --no-metrics): an identical image must have the same err_db; any change beyond
1e-9 dB, an error worse by more than 0.02 dB, or a regime change is reported. Exit status 1 if an image is not as
expected, an error moved, a regime changes, or anything is missing; 0 otherwise."""
import argparse
import json
import os
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument('--new', default='v16'); ap.add_argument('--sfx', default='v041')
ap.add_argument('--old', default='v15'); ap.add_argument('--old-sfx', default='v040')
ap.add_argument('--no-metrics', action='store_true'); ap.add_argument('--no-capella', action='store_true')
ap.add_argument('--limit-db', type=float, default=0.02)
a = ap.parse_args()
B = 'gs://' + os.environ.get('GCS_BUCKET', 'set-GCS_BUCKET')
DEVS = ('cpu-c4d16', 'tpu-v5e', 'tpu-v6e', 'gpu-l4', 'gpu-a100', 'gpu-h100')
TPU_FFBP = ('ffbp_fp32_high_pallas2_direct.npy', 'ffbp_fp32_fast_pallas2_direct.npy')


def expect(sc, dev, k):
    """'identical' for every image of the published 0.4.0 records (the docstring says why)."""
    return 'identical'


def crcs(pattern):
    out = subprocess.run(['gcloud', 'storage', 'objects', 'list', pattern, '--format=json'], capture_output=True, text=True).stdout
    return {o['name'].split('/')[-1]: o.get('crc32c_hash') for o in json.loads(out or '[]')}


def word(x, y, k):
    return 'identical' if y.get(k) == x[k] else ('MISSING' if y.get(k) is None else 'DIFFERENT')


def ok(want, w):
    return {'identical': w == 'identical', 'changed': w == 'DIFFERENT', 'moves': w in ('DIFFERENT', 'identical')}[want]


tot, bad, empty, notes = {}, [], [], []
for sc in ('panama', 'melbourne', 'iowa'):
    for dev in DEVS:
        x, y = crcs(f'{B}/{a.old}/out/{sc}/{dev}/*.npy'), crcs(f'{B}/{a.new}/out/{sc}/{dev}/*.npy')
        if not x:
            empty.append(f'{a.old}/out/{sc}/{dev}')
        for k in sorted(x):
            w, want = word(x, y, k), expect(sc, dev, k)
            t = tot.setdefault(dev, [0, 0]); t[0] += 1; t[1] += ok(want, w)
            if not ok(want, w):
                bad.append(f'{sc} {dev} {k}: {w}, expected {want}')
            print(sc, dev, k, w, '' if ok(want, w) else f'   (expected {want})')
        for k in sorted(set(y) - set(x)):
            print(sc, dev, k, 'new   (not expected)')
            bad.append(f'{sc} {dev} {k}: an image the published records do not have')
        if dev == 'gpu-l4':          # the two fresh L4 instances of this release must agree bit for bit
            y2 = crcs(f'{B}/{a.new}r/out/{sc}/{dev}/*.npy')
            if not y2:
                notes.append(f'no second L4 instance under {a.new}r/out/{sc} (PART=l4r not run)')
            for k in sorted(y) if y2 else ():
                w = word(y, y2, k)
                if w != 'identical':
                    bad.append(f'{sc} gpu-l4 {k}: second instance {w}')
                print(sc, dev, k, 'second instance:', w)
if not a.no_capella:
    for k in ('sp2024', 'sp2025', 'ss2022', 'sm2021', 'sm2025'):
        for p, dev in (('c', 'cpu-c4d16'), ('', 'tpu-v6e'), ('g', 'gpu-l4'), ('a', 'gpu-a100'), ('h', 'gpu-h100')):
            old, new = f'{p}{k}{a.old_sfx}', f'{p}{k}{a.sfx}'
            x, y = crcs(f'{B}/oss/modes/{old}/*.npz'), crcs(f'{B}/oss/modes/{new}/*.npz')
            if not x:
                empty.append(f'oss/modes/{old}')
            want = 'identical'
            for f in sorted(x):
                w = word(x, y, f)
                t = tot.setdefault(dev + ' (Capella)', [0, 0]); t[0] += 1; t[1] += ok(want, w)
                if not ok(want, w):
                    bad.append(f'{new} {f}: {w}, expected {want}')
                print(f'{new} vs {old}', f, w, '' if ok(want, w) else f'   (expected {want})')

regimes = lambda c: 1 if c >= 0.999 else (2 if c >= 0.99 else 3)
if not a.no_metrics:
    print('\nerrors against the float64 reference (post_v041.sh), new against published:')
    for sc in ('panama', 'melbourne', 'iowa'):
        get = lambda pre: json.loads(subprocess.run(['gcloud', 'storage', 'cat', f'{B}/{pre}/results/{sc}_metrics.json'],
                                                    capture_output=True, text=True).stdout or 'null')
        mo, mn = get(a.old), get(a.new)
        if not mo or not mn:
            bad.append(f'{sc}: no metrics under {a.old if not mo else a.new}/results (post_v041.sh not run?)'); print(sc, 'metrics MISSING'); continue
        rows = lambda m: {(r['label'], r['tag']): r for r in m['rows'] if not r.get('bad')}
        ro, rn = rows(mo), rows(mn)
        for key in sorted(ro):
            dev, tag = key
            k = tag.replace('/', '_', 1) + '.npy'
            want = expect(sc, dev, k)
            if key not in rn:
                bad.append(f'{sc} {dev} {tag}: no metrics row'); print(sc, dev, tag, 'no row'); continue
            eo, en = ro[key]['err_db'], rn[key]['err_db']
            co, cn = ro[key]['coh_p001'], rn[key]['coh_p001']
            d = en - eo
            line = f'   {sc:9s} {dev:10s} {tag:32s} err {eo:8.3f} -> {en:8.3f} ({d:+.3f} dB)  coh_p001 {co:.5f} -> {cn:.5f}'
            if d > a.limit_db:
                line += '   WORSE'; bad.append(f'{sc} {dev} {tag}: err {eo:.3f} -> {en:.3f} dB')
            elif want == 'identical' and abs(d) > 1e-9:
                line += '   MOVED (the image should be identical)'; bad.append(f'{sc} {dev} {tag}: err moved {d:+.4f} dB')
            elif d < -a.limit_db:
                line += '   improved'
            if regimes(cn) != regimes(co):
                line += f'   REGIME {regimes(co)} -> {regimes(cn)}'; bad.append(f'{sc} {dev} {tag}: regime {regimes(co)} -> {regimes(cn)}')
            print(line)
        for key in sorted(set(rn) - set(ro)):
            print(f'   {sc:9s} {key[0]:10s} {key[1]:32s} err {rn[key]["err_db"]:8.3f} (new row)  coh_p001 {rn[key]["coh_p001"]:.5f}')
print()
for dev, (n, s) in tot.items():
    print(f'{dev}: {s} of {n} as expected')
for m in notes:
    print('note:', m)
if empty:
    print('no images to compare with under:', ', '.join(empty))
n = sum(t[0] for t in tot.values())
print('not as expected:', bad or 'none')
print(f'all devices: {n - sum(1 for b in bad if "expected" in b)} of {n} images as expected' + ('' if not (bad or empty) else '   NOT AS EXPECTED (see the docstring)'))
raise SystemExit(1 if bad or empty or n == 0 else 0)
