# Release records (paper inputs)

Every time and image here comes from FastSAR's public interface (`ImageFormer`, `ExactFormer`, `form_image`). The release
records are of FastSAR 0.1.7 (tag `v0.1.7`, commit 98006bd), the version of the arXiv paper; each names its commit. The
T-RS paper reads the FastSAR 0.4.1 records in `../release_0_4_1`, in the same formats, and takes from this directory the
files that do not depend on the release.

| Records | Device | Release |
|---|---|---|
| `timing/<scene>_<device>.json`, `logs/rec_<device>_v017.log` | c4d-highmem-16, L4 (g2-standard-4), A100 (a2-ultragpu-1g), H100 (a3-highgpu-1g), TPU v5e, TPU v6e | 0.1.7 |
| `*_metrics.json`, `exact_regions.json`, `pareto_regions_v3.json`, `fastsar_pfa_scores_v3.json`, `logs/metrics_*.log` | c4d-highmem-16 | 0.1.7 |
| Capella `../comparison/modes/all/{c,g,a,h,}<collection>V` | c4d-highmem-16, L4 (g2-standard-32), A100, H100, v6e | 0.1.7 |
| `determinism_cost/<scene>_<device>_<release>.json` | A100, H100 (0.1.4, 0.1.6rc1); L4 (0.1.4, 0.1.6 on two other instances) | the CUDA kernel before and after its images became independent of the free memory |
| `truth64/`, `tpu_exact/rc6` | c4d-highmem-16, v5e, v6e | `rel-rc6-20261009` (version 0.1.1) |
| `crossover/crossover_{cpu,gpu}.json` | c4d-highmem-16, L4 (g2-standard-4) | `rel-rc7-20261009` (4f14e4b) |
| `logs/arm2/` | c4a-highmem-16 (Neoverse V2) | 0.1.1 |

The records of the 0.1.0 release candidates that stood here before, `pareto_regions_v3.json` of the pre-release build
among them, are in this repository's history at commit 26916b1; `logs/rec_<device>.log`, `logs/tests_*` and
`logs/xover_*` are theirs.

Produced by the scripts in `../../oss`:

- `timing/<scene>_<device>.json`: `release_record.py`, one process per configuration; the first call, the better of
  two warm calls (`runs` holds both), a back-to-back loop of at least four images and 60 s, the monitor samples.
- `<scene>_metrics.json`: `../../metrics.py` on the saved images against the float64 reference; the family gain
  is fitted on the device's float32-class image.
- `pareto_regions_v3.json`: `region_errors.py`, errors over the lock, port and ship regions.
- `exact_regions.json`: `exact_regions.py`, exact backprojection on the three regions (the open-source estimates'
  method applied to FastSAR).
- `fastsar_pfa_scores_v3.json`: `pfa_region_scores.py`.
- `crossover/`: `crossover.py`, exact against factorized backprojection on n by n grids at the scene center.
- `geometry_facts.json`: `geometry_facts.py`, the plan and polar-format geometry of the released code.
- `logs/`: test-suite and record logs of each device, metrics logs.

Historical files, kept from the development records and used only where the papers say so:
`kernels.json` (device times of the development builds), `bounds.json` and `profiles/` (stage bounds of the profiled
builds), `logs/profile_*.json` (stage profile of the JAX program), `edge_panama.json` and `ptaps_panama.json`
(polar-format resampling variants), `pfa_center_crop.json`, `timing/*_ref.json` (the float64 reference's own time),
`historical.json` (the reference's convergence), `*.info`, `sicd/`, `panama_sicd.xml` and `ship/` (reference
against the vendor image; ship motion), `figs/*_overview*` (images of the reference).

## Record formats

- `timing/<scene>_<device>.json`: `_meta` (scene, grid, pulse and sample counts, the FastSAR commit and version,
  the host label and the protocol), then one entry per configuration (`ffbp/fp32_cpp`, `bp/cubic`, ...) with
  `api` (the public call used), `first_s` (the compile call), `run_s` (the better of two warm calls, `runs` holds
  both), `h2h` and `h2h_stage` (whether the time is host memory to host memory, and how), `monitor` (CPU time and,
  on the L4, the `nvidia-smi` power samples) and `stream` (the back-to-back loop: images formed, elapsed seconds,
  seconds per image).
- `<scene>_metrics.json`: per configuration, the error in dB (`err_db`), the largest pixel difference
  (`max_db`), the 5 by 5 coherence (mean, 0.1 percentile, minimum), the amplitude ratio and phase difference
  (99th percentile, maximum) and the ring errors, as `metrics.py` writes them.
- `pareto_regions_v3.json`, `truth64/score_truth64.json`: errors per region (lock, port, ship) against the
  reference and against the 64-times computation; `exact_regions.json`: the region times and the full-image
  estimate of exact backprojection; `crossover/crossover_<device>.json`: times by grid size for both algorithms;
  `tpu_exact/rc6/tpu_exact_<device>.json`: reads per second, grid error and full-image estimate on the TPUs.
- `logs/tests_<device>[_rcN].log`: the FastSAR test suite on each device at the candidate named in the file name;
  `logs/rec_<device>.log`: the record run's log; `logs/xover_*.log`: an earlier crossover run superseded by the
  JSON files.
