"""Times of the 0.4.1 release records against the 0.4.0 records, read from the bucket (read-only). The 0.4.0 records: Umbra under v15 (and v15r, its second L4),
Capella under the tags *v040, so every line compares 0.4.1 with 0.4.0.

    python3 cloud/r041/compare_times_v041.py [--new v16] [--sfx v041] [--hash <release commit>] [--version 0.4.1]
                                             [--old v15] [--old-sfx v040] [--limit 5] [--no-capella]

Umbra (gs://BUCKET/<prefix>/out/<scene>/<device>/timing.json): run_s, the better of two warm calls, and the loop's
seconds per image, which the cost tables use. Capella (gs://BUCKET/oss/modes/<tag>/fastsar_<backend>.json): the
mosaic or whole-image seconds and the regions' error_db. The L4 record is the first of two fresh instances (v16 and
v16r); the second is shown beside it.

Every new record must name the release commit and version (a tag directory or prefix can hold an older run), or it
is reported STALE and counts as missing.

A configuration more than --limit percent slower than the 0.4.0 record on the same device is flagged SLOWER (on the L4
Umbra records, if both fresh instances are over the limit), one as much faster is marked "faster", and a Capella region
whose error is more than 0.05 dB worse is flagged ERROR.
The last block prints the median and the worst change per device. Exit status 1 if anything is flagged, stale or missing."""
import argparse
import json
import os
import statistics
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument('--new', default='v16'); ap.add_argument('--sfx', default='v041')
ap.add_argument('--old', default='v15'); ap.add_argument('--old-sfx', default='v040')
ap.add_argument('--hash', default=''); ap.add_argument('--version', default='0.4.1')
ap.add_argument('--no-capella', action='store_true')
ap.add_argument('--limit', type=float, default=5.0)
ap.add_argument('--devices', default='gpu-l4,gpu-a100,gpu-h100,cpu-c4d16,tpu-v5e,tpu-v6e')
a = ap.parse_args()
B = 'gs://' + os.environ.get('GCS_BUCKET', 'set-GCS_BUCKET')
if not a.hash:      # the commit the release tag names on origin
    out = subprocess.run(['git', 'ls-remote', 'https://github.com/saulpingerman/FastSAR.git', f'refs/tags/v{a.version}^{{}}', f'refs/tags/v{a.version}'],
                         capture_output=True, text=True).stdout.split('\n')
    peeled = [l.split()[0] for l in out if l.endswith('^{}')] or [l.split()[0] for l in out if l.strip()]
    a.hash = peeled[0] if peeled else ''
print(f'release {a.version} at {a.hash or "UNKNOWN COMMIT (give --hash)"}; new {a.new}, *{a.sfx}; old {a.old}, *{a.old_sfx}; limit {a.limit}%')
flags, missing, moved = [], [], {}


def get(url):
    r = subprocess.run(['gcloud', 'storage', 'cat', url], capture_output=True, text=True)
    try:
        return json.loads(r.stdout) if r.returncode == 0 else None
    except ValueError:
        return None


def pct(x, y):
    return 100.0 * (y / x - 1.0)


def fresh(meta, what):
    ok = bool(a.hash) and meta.get('fastsar') == a.hash and meta.get('fastsar_version') == a.version
    if not ok:
        print(f'   STALE {what}: FastSAR {str(meta.get("fastsar"))[:7]} version {meta.get("fastsar_version")}')
        missing.append(what)
    return ok


for dev in a.devices.split(','):
    for sc in ('panama', 'melbourne', 'iowa'):
        old, new = get(f'{B}/{a.old}/out/{sc}/{dev}/timing.json'), get(f'{B}/{a.new}/out/{sc}/{dev}/timing.json')
        if not old or not new:
            print(dev, sc, 'missing'); missing.append(f'{dev} {sc}'); continue
        print(dev, sc, old['_meta'].get('fastsar_version'), old['_meta']['fastsar'][:7], '->', new['_meta'].get('fastsar_version'), new['_meta']['fastsar'][:7])
        if not fresh(new['_meta'], f'{dev} {sc}'):
            continue
        new2 = get(f'{B}/{a.new}r/out/{sc}/{dev}/timing.json') if dev == 'gpu-l4' else None
        old2 = get(f'{B}/{a.old}r/out/{sc}/{dev}/timing.json') if dev == 'gpu-l4' else None
        if new2 and not fresh(new2['_meta'], f'{dev} {sc} second instance'):
            new2 = None
        for k in sorted(set(new) - set(old)):
            if k != '_meta' and isinstance(new[k], dict) and 'run_s' in new[k]:
                st = (new[k].get('stream') or {}).get('s_per_image')
                print(f'   {k:32s} new  run {new[k]["run_s"]:9.3f}' + (f'  loop {st:9.3f}' if st else '') + f'  (backend {new[k].get("backend_auto", "?")}; no published record)')
        for k in old:
            if k == '_meta' or not isinstance(old[k], dict) or 'run_s' not in old[k]:
                continue
            if k not in new:
                print(f'   {k:32s} MISSING in the new record'); missing.append(f'{dev} {sc} {k}'); continue
            for name, f in (('run', lambda r: r['run_s']), ('loop', lambda r: (r.get('stream') or {}).get('s_per_image'))):
                x, y = f(old[k]), f(new[k])
                if x is None or y is None:
                    continue
                p = pct(x, y)
                moved.setdefault((dev, 'Umbra'), []).append((p, f'{sc} {k} {name}'))
                line = f'   {k:32s} {name:4s} {x:9.3f} {y:9.3f} {p:+6.1f}%'
                over = p > a.limit
                if dev == 'gpu-l4':
                    y2 = f(new2[k]) if new2 and k in new2 else None
                    x2 = f(old2[k]) if old2 and k in old2 else None
                    if y2 is not None:
                        line += f'   second instance {y2:9.3f} {pct(x, y2):+6.1f}%' + (f' ({a.old}r {x2:.3f})' if x2 else '')
                        over = over and pct(x, y2) > a.limit
                    elif over:
                        line += '   (no second instance yet: run PART=l4r before judging)'
                if over:
                    line += '   SLOWER'; flags.append(f'{dev} {sc} {k} {name} {p:+.1f}%')
                elif p < -a.limit:
                    line += '   faster'
                print(line)

for k in (('sp2024', 'sp2025', 'ss2022', 'sm2021', 'sm2025') if not a.no_capella else ()):
    for pre, be, log, dev in (('g', 'cuda', 'gpu', 'gpu-l4'), ('a', 'cuda', 'gpu', 'gpu-a100'), ('h', 'cuda', 'gpu', 'gpu-h100'), ('c', 'cpu', 'cpu', 'cpu-c4d16'), ('', 'tpu', 'tpu', 'tpu-v6e')):
        if dev not in a.devices.split(','):
            continue
        ot, nt = f'{pre}{k}{a.old_sfx}', f'{pre}{k}{a.sfx}'
        old, new = get(f'{B}/oss/modes/{ot}/fastsar_{be}.json'), get(f'{B}/oss/modes/{nt}/fastsar_{be}.json')
        if not old or not new:
            print(nt, 'missing'); missing.append(nt); continue
        text = subprocess.run(['gcloud', 'storage', 'cat', f'{B}/oss/modes/{nt}/strip_{log}.log'], capture_output=True, text=True).stdout
        h = next((l.split()[1] for l in text.splitlines() if l.startswith('FastSAR ')), '?')
        if not a.hash or h != a.hash or 'PREFLIGHT OK' not in text:
            print(f'{nt} STALE (FastSAR {h[:7]}, preflight {"ok" if "PREFLIGHT OK" in text else "not passed"})'); missing.append(nt); continue
        ea = [round(r['error_db'], 2) for r in old['regions'].values()]; eb = [round(r['error_db'], 2) for r in new['regions'].values()]
        p = pct(old['seconds'], new['seconds'])
        moved.setdefault((dev, 'Capella'), []).append((p, nt))
        line = f'{nt:14s} {old["seconds"]:8.2f} {new["seconds"]:8.2f} {p:+6.1f}%  err {ea} -> {eb}'
        if p > a.limit:
            line += '   SLOWER'; flags.append(f'{nt} {p:+.1f}%')
        elif p < -a.limit:
            line += '   faster'
        if len(ea) == len(eb) and any(y - x > 0.05 for x, y in zip(ea, eb)):
            line += '   ERROR'; flags.append(f'{nt} region error {ea} -> {eb}')
        print(line)

print()
print('median and worst change per device (first instance; the published time is run for Umbra, seconds for Capella):')
for (dev, fam), v in moved.items():
    worst = max(v)
    print(f'  {dev:10s} {fam:8s} n {len(v):3d}  median {statistics.median(p for p, _ in v):+5.1f}%  worst {worst[0]:+5.1f}% ({worst[1]})  best {min(v)[0]:+5.1f}%')
print('flagged:', flags or 'none')
print('missing or stale:', missing or 'none')
raise SystemExit(1 if flags or missing else 0)
