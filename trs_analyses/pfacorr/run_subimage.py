"""Form Panama by subimage polar format (K x K tiles, FastSAR 0.4.1's polar format per tile) and score each image
against the float64 reference; one JSON per configuration in results/trs_analyses/pfacorr/. No image is kept.

  FASTSAR_SRC=<clone at v0.4.1> python -I run_subimage.py --K 1,2,3,4,6 [--margin 64]
      [--backend cpu] [--noclip] [--tag name] [--release-check] [--lanczos 8] [--ov 4] [--pass 0.45]

--lanczos, --ov and --pass override the released polar format's constants at run time (pfacorr_common.apply_overrides,
host backend), for the diagnosis of the inner-ring floor; without them the released code runs unchanged.

--release-check also scores the 0.4.1-identical release image of the CPU (data_local/pfa031_records/pfa_cpu-c4d16.npy,
0.3.1's, which 0.4.1 left bit for bit unchanged) and compares K = 1 with it.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                                    # noqa: E402
import pfacorr_common as pc                            # noqa: E402


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--K', default='1,2,3,4,6')
    ap.add_argument('--margin', type=int, default=64)
    ap.add_argument('--backend', default='cpu')
    ap.add_argument('--noclip', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--release-check', action='store_true')
    ap.add_argument('--lanczos', type=int, help='override: taps of the final read (released 6)')
    ap.add_argument('--ov', type=int, help='override: padding of the image transforms the final read samples (released 2)')
    ap.add_argument('--pass', dest='pass_', type=float, help='override: stage kernels\' PASS (released 0.65)')
    a = ap.parse_args()
    ovr = pc.apply_overrides(a.lanczos, a.ov, a.pass_)
    d = pc.load()
    log('loaded', d['S'].shape, 'threads', pc.quick._workers())
    rel = None
    if a.release_check:
        rel = np.load(os.path.expandvars('$DATA/pfa031_records/pfa_cpu-c4d16.npy'), mmap_mode='r')
        s = pc.score(rel)
        log('release image', s['err_db'], s['rings'], s['amp_db']['p99'], s['phase_stat']['p99_deg'], s['regions'])
        pc.dump(dict(meta=pc.meta(image='FastSAR 0.3.1 release image of the CPU (pfa031_records/pfa_cpu-c4d16.npy), '
                                        'bit for bit 0.4.1\'s polar format'), score=s),
                os.path.join(pc.RESULTS, 'score_release_image_cpu.json'))
    for K in [int(v) for v in a.K.split(',')]:
        t0 = time.perf_counter()
        img, recs = pc.subimage_pfa(d, K, a.margin, a.backend, clip=not a.noclip, log=log)
        el = time.perf_counter() - t0
        log(f'K={K} formed in {el:.1f} s')
        res = dict(meta=pc.meta(config=dict(K=K, margin=a.margin, clip=not a.noclip, backend=a.backend,
                                            method='subimage polar format: fastsar.quick._pfa per tile about its center, '
                                                    'phase= re-reference, full-picture scale',
                                            overrides=ovr or 'none (released constants)'),
                                device=f'{a.backend} (local, {pc.quick._workers()} threads), shared machine: times indicative only'),
                   seconds_total=el, tiles=recs)
        if rel is not None and K == 1:
            dd = np.asarray(img, np.complex128) - np.asarray(rel, np.complex128)
            res['k1_vs_release_image'] = dict(max_abs=float(np.abs(dd).max()), rel_db=float(10 * np.log10(np.sum(np.abs(dd) ** 2) / np.sum(np.abs(np.asarray(rel, np.complex128)) ** 2) + 1e-300)))
            log('K=1 vs release image', res['k1_vs_release_image'])
            del dd
        ov_tag = ''.join(f'_{k.lower()}{v}' for k, v in ovr.items())
        base = f"subimage_K{K}_m{a.margin}{'_noclip' if a.noclip else ''}{ov_tag}{'_' + a.tag if a.tag else ''}"
        s = pc.score(img, blockmap=os.path.join(pc.RESULTS, 'blockmaps', base + '.npz'))
        res['score'] = s
        log(f"K={K}: err {s['err_db']:.2f} (complex {s['err_complex_gain_db']:.2f}) rings {[round(v, 1) for v in s['rings']]} "
            f"own {[round(v, 1) for v in s['rings_own_complex_gain']]} regions {({k: round(v, 1) for k, v in s['regions'].items()})} "
            f"pooled {s['regions_pooled_scored_db']:.2f} amp99 {s['amp_db']['p99']:.3f} ph99 {s['phase_stat']['p99_deg']:.2f} grade {s['grade']}")
        pc.dump(res, os.path.join(pc.RESULTS, base + '.json'))
        del img


if __name__ == '__main__':
    main()
