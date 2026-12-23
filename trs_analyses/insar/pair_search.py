#!/usr/bin/env python3
"""Repeat-pass candidates for the paper's Panama collection among the open-data Panama collects: each METADATA.json
of the archive's "Panama Canal, Panama" folder (downloaded to <dir>), ranked by the grazing-angle, azimuth-angle and
squint differences from the 2023-07-18 02:30:32 collection; the best ten written into geometry.json as pair_search.

  python -I pair_search.py <dir of METADATA.json> <geometry.json>
"""
import glob
import json
import sys

d, gpath = sys.argv[1:3]
rows = []
for f in sorted(glob.glob(f'{d}/*METADATA.json')):
    m = json.load(open(f))
    c = m['collects'][0]
    rows.append(dict(collect=f.split('/')[-1][:28], mode=m.get('imagingMode'), satellite=m.get('umbraSatelliteName'),
                     graze=c['angleGrazingDegrees'], azimuth=c['angleAzimuthDegrees'], squint=c['angleSquintDegrees'],
                     look=c['observationDirection'], track=c['satelliteTrack']))
ref = [r for r in rows if r['collect'].startswith('2023-07-18-02-30-32')][0]
for r in rows:
    r['d_graze'] = round(r['graze'] - ref['graze'], 3)
    r['d_azimuth'] = round((r['azimuth'] - ref['azimuth'] + 180) % 360 - 180, 3)
    r['d_squint'] = round(r['squint'] - ref['squint'], 3)
cand = sorted([r for r in rows if r is not ref], key=lambda r: abs(r['d_graze']) + abs(r['d_azimuth']) + abs(r['d_squint']) / 10)
g = json.load(open(gpath))
g['pair_search'] = dict(collects=len(rows), reference=ref['collect'], best=[{k: r[k] for k in ('collect', 'mode', 'satellite', 'look', 'track', 'd_graze', 'd_azimuth', 'd_squint')} for r in cand[:10]])
json.dump(g, open(gpath, 'w'), indent=1)
for r in cand[:5]:
    print(r['collect'], r['d_graze'], r['d_azimuth'], r['d_squint'])
