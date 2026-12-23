"""On-demand hourly prices of the instances the paper measures (Table III and paper/build.py MODES_RECORD),
from the Cloud Billing Catalog API (Compute Engine, service 6F81-5844-456A) as of a given day, us-central1.

    python3 -I cloud/trs/prices_of_record.py --fetch 2026-12-14     # query the catalog (free), write the snapshot
    python3 -I cloud/trs/prices_of_record.py 2026-12-14             # prices from results/pricing/skus_<day>.json

--fetch asks the catalog for the pricing versions in force on <day> (startTime/endTime over that Pacific day) and
keeps the SKUs of the families used (G2, C4D, A2, A3 cores and memory; L4, A100 80GB, H100 80GB GPUs; TPU v5e and
v6e; local SSD; balanced persistent disk and Hyperdisk Balanced) in every region and usage type (on demand, spot,
committed), as results/pricing/skus_<day>.json. The prices are then the sum of the components of each machine type:
vCPUs x core SKU + memory x RAM SKU + GPU SKU + bundled local SSD x SSD SKU / 730 hours a month. The C4D RAM SKU is
priced per decimal gigabyte (usage unit GBy.h; the G2, A2 and A3 RAM SKUs are per GiB, GiBy.h), and Google's own
machine-type price on its public page (c4d-highmem-16 $0.996177886, read 2026-12-16) is the rate times the machine's
129,024 MiB in decimal gigabytes (135.29 GB); the script applies the same rule. The machine shapes are those
`gcloud compute machine-types describe <type> --zone us-central1-a` returned on 2026-12-16 (memoryMb, guestCpus,
bundledLocalSsds.partitionCount x 375 GiB).
Writes results/trs_analyses/cloud/prices_of_record.json.
"""
import json, os, re, subprocess, sys, urllib.parse, urllib.request
import datetime as dt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SVC = '6F81-5844-456A'
KEEP = re.compile(r'(G2 Instance (Core|Ram)|C4D Instance (Core|Ram)|A2 Instance (Core|Ram)|A3 Instance (Core|Ram)|'
                  r'Nvidia L4 GPU|Nvidia Tesla A100 80GB GPU|Nvidia H100 80GB GPU|TpuV5e|TpuV6e|V5e TPU|V6e TPU|'
                  r'SSD backed Local Storage|Balanced PD Capacity|Hyperdisk Balanced (Capacity|IOPS|Throughput))')
# us-central1 on-demand SKUs (descriptions as the catalog gives them, region group "Americas")
SKU = {'g2_core': 'D18E-3563-415F', 'g2_ram': 'F0A4-E3D3-33BD', 'l4': 'A88A-5A60-E821',
       'c4d_core': '80C2-B3C5-BD5E', 'c4d_ram': '159A-6F40-D544',
       'a2_core': '2922-40C5-B19F', 'a2_ram': '2390-DCAF-DA38', 'a100_80': 'EDA0-3A70-3138',
       'a3_core': 'A9CB-099C-53ED', 'a3_ram': '9633-B98B-1CFD', 'h100_80': 'D4E2-451A-15B9',
       'lssd': '62AF-A39E-269B', 'v5e': '8CCB-D501-DA04', 'v6e': '446F-AA1E-245D',
       'pd_balanced': '6AE1-525F-8B80', 'hd_balanced': '83FF-9C17-D184'}
# machine shapes (gcloud compute machine-types describe, us-central1-a, 2026-12-16)
SHAPE = {'g2-standard-4': (4, 16384, 0, 'g2', 'l4'), 'g2-standard-8': (8, 32768, 0, 'g2', 'l4'),
         'g2-standard-12': (12, 49152, 0, 'g2', 'l4'), 'g2-standard-16': (16, 65536, 0, 'g2', 'l4'),
         'g2-standard-32': (32, 131072, 0, 'g2', 'l4'), 'c4d-highmem-16': (16, 129024, 0, 'c4d', None),
         'a2-ultragpu-1g': (12, 174080, 1, 'a2', 'a100_80'), 'a3-highgpu-1g': (26, 239616, 2, 'a3', 'h100_80')}
# list prices read in October 2026 (the arXiv version's), kept beside the prices of record
OCTOBER = {'g2-standard-4': 0.707, 'g2-standard-32': 1.734, 'c4d-highmem-16': 0.964, 'a2-ultragpu-1g': 5.02,
         'a3-highgpu-1g': 10.97, 'v5litepod-1': 1.200, 'v6e-1': 2.700}
PUBLIC = {'g2-standard-4': 0.706832276, 'g2-standard-8': 0.853624312, 'g2-standard-12': 1.000416348,
          'g2-standard-16': 1.147208384, 'g2-standard-32': 1.734376528, 'c4d-highmem-16': 0.996177886,
          'a2-ultragpu-1g': 5.06879789, 'a3-highgpu-8g/8': 88.490000119 / 8}


def fetch(day):
    tok = subprocess.run([os.path.expanduser('~/google-cloud-sdk/bin/gcloud'), 'auth', 'print-access-token'],
                         capture_output=True, text=True).stdout.strip()
    d0 = dt.datetime.fromisoformat(day) + dt.timedelta(hours=8)          # the Pacific day, in UTC
    q0 = dict(currencyCode='USD', pageSize=5000, startTime=d0.strftime('%Y-%m-%dT%H:%M:%SZ'),
              endTime=(d0 + dt.timedelta(hours=24, seconds=-1)).strftime('%Y-%m-%dT%H:%M:%SZ'))
    out, page = [], None
    while True:
        q = dict(q0, **({'pageToken': page} if page else {}))
        req = urllib.request.Request(f'https://cloudbilling.googleapis.com/v1/services/{SVC}/skus?' + urllib.parse.urlencode(q),
                                     headers={'Authorization': f'Bearer {tok}', 'x-goog-user-project': os.environ['GCP_PROJECT']})
        d = json.load(urllib.request.urlopen(req))
        out += [s for s in d.get('skus', []) if KEEP.search(s['description'])]
        page = d.get('nextPageToken')
        if not page:
            break
    p = f'{ROOT}/results/pricing/skus_{day}.json'
    json.dump(out, open(p, 'w'), indent=1)
    print(len(out), 'SKUs ->', p)


def rate(s):
    pi = s['pricingInfo'][-1]
    r = pi['pricingExpression']['tieredRates'][-1]['unitPrice']
    return int(r['units']) + r['nanos'] / 1e9, pi['pricingExpression']['usageUnit'], pi['effectiveTime']


def prices(day):
    snap = {s['skuId']: s for s in json.load(open(f'{ROOT}/results/pricing/skus_{day}.json'))}
    r = {k: rate(snap[v]) for k, v in SKU.items()}
    for k in SKU:
        assert 'us-central1' in snap[SKU[k]]['serviceRegions'], k
    assert r['c4d_ram'][1] == 'GBy.h' and r['g2_ram'][1] == r['a2_ram'][1] == r['a3_ram'][1] == 'GiBy.h'
    out = {'_meta': dict(date_of_prices=day, region='us-central1', model='on demand', source=(
        f'Cloud Billing Catalog API, service {SVC} (Compute Engine), pricing in force on {day} (Pacific day); '
        f'snapshot results/pricing/skus_{day}.json; cloud/trs/prices_of_record.py'),
        rule='vCPUs x core + memory x RAM (GiB for G2/A2/A3; decimal GB for C4D, unit GBy.h) + GPU + bundled local SSD '
             'x SSD backed Local Storage per GiB-month / 730 h',
        public_page_check=('https://cloud.google.com/products/compute/pricing/accelerator-optimized and '
                           '.../general-purpose, read 2026-12-16: ' + json.dumps(PUBLIC)),
        sku_rates={k: dict(sku=SKU[k], description=snap[SKU[k]]['description'], usd=v[0], unit=v[1], effective=v[2])
                   for k, v in r.items()})}
    for mt, (ncpu, mb, nssd, fam, gpu) in SHAPE.items():
        mem_gib = mb / 1024
        mem_units = mb * 2 ** 20 / 1e9 if fam == 'c4d' else mem_gib
        parts = {'vcpu': ncpu * r[f'{fam}_core'][0], 'memory': mem_units * r[f'{fam}_ram'][0]}
        if gpu:
            parts['gpu'] = r[gpu][0]
        if nssd:
            parts['bundled_local_ssd'] = nssd * 375 * r['lssd'][0] / 730
        tot = sum(parts.values())
        e = dict(usd_per_hour=round(tot, 6), components=parts, vcpus=ncpu, memory_gib=mem_gib,
                 memory_billed=f'{mem_units:.3f} {"GB" if fam == "c4d" else "GiB"}',
                 bundled_local_ssd_gib=375 * nssd,
                 skus=[SKU[f'{fam}_core'], SKU[f'{fam}_ram']] + ([SKU[gpu]] if gpu else []) + ([SKU['lssd']] if nssd else []))
        if nssd:
            e['without_bundled_local_ssd'] = round(tot - parts['bundled_local_ssd'], 6)
        if mt in OCTOBER:
            e['october'] = OCTOBER[mt]
            e['october_vs_record_pct'] = round(100 * (OCTOBER[mt] / tot - 1), 2)
        out[mt] = e
    for mt, k in (('v5litepod-1', 'v5e'), ('v6e-1', 'v6e')):
        out[mt] = dict(usd_per_hour=r[k][0], components={'tpu_chip': r[k][0]}, skus=[SKU[k]], october=OCTOBER[mt],
                       october_vs_record_pct=round(100 * (OCTOBER[mt] / r[k][0] - 1), 2),
                       note='one chip with its host VM; the 0.4.1 records ran the v5e in us-south1-a ($1.416 there) and '
                            'the v6e in europe-west4-a ($2.97) and us-east5-b ($2.70); the paper prices us-central1')
    out['boot_disk_150GB'] = dict(pd_balanced=150 * r['pd_balanced'][0] / 730, hyperdisk_balanced_capacity=150 * r['hd_balanced'][0] / 730,
                                  note='per hour; not part of the paper prices')
    p = f'{ROOT}/results/trs_analyses/cloud/prices_of_record.json'
    json.dump(out, open(p, 'w'), indent=1)
    for mt, e in out.items():
        if not mt.startswith('_') and 'usd_per_hour' in e:
            print(f"{mt:16s} {e['usd_per_hour']:9.5f}  October {e.get('october', '-')!s:6s} {e.get('october_vs_record_pct', '')}"
                  + (f"  (without bundled SSD {e['without_bundled_local_ssd']:.5f})" if 'without_bundled_local_ssd' in e else ''))
    print('->', p)


if __name__ == '__main__':
    if sys.argv[1] == '--fetch':
        fetch(sys.argv[2])
        prices(sys.argv[2])
    else:
        prices(sys.argv[1])
