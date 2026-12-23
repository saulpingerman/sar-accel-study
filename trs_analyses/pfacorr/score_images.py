"""Score saved Panama images against the float64 reference (pfacorr_common.score) and delete each image after it is
scored (--delete). One JSON per image: results/trs_analyses/pfacorr/<prefix><image name>.json.
  python -I score_images.py --prefix gpu_ [--delete] [--note text] img1.npy img2.npy ..."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                                    # noqa: E402
import pfacorr_common as pc                            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--prefix', default='')
ap.add_argument('--delete', action='store_true')
ap.add_argument('--note', default='')
ap.add_argument('images', nargs='+')
a = ap.parse_args()
for p in a.images:
    img = np.load(p, mmap_mode='r')
    s = pc.score(img, blockmap=os.path.join(pc.RESULTS, 'blockmaps', f'{a.prefix}{os.path.basename(p)[:-4]}.npz'))
    name = os.path.basename(p)[:-4]
    pc.dump(dict(meta=pc.meta(image=name, note=a.note), score=s), os.path.join(pc.RESULTS, f'{a.prefix}{name}.json'))
    print(f"{name}: err {s['err_db']:.2f} rings {[round(v, 1) for v in s['rings']]} regions "
          f"{({k: round(v, 1) for k, v in s['regions'].items()})} pooled {s['regions_pooled_scored_db']:.2f} "
          f"amp99 {s['amp_db']['p99']:.3f} ph99 {s['phase_stat']['p99_deg']:.2f} grade {s['grade']}", flush=True)
    del img
    if a.delete:
        os.remove(p)
