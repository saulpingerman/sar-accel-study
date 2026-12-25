# Spaceborne SAR image formation on CPUs, GPUs and TPUs: measurement records and paper sources

Code, measurement records and paper builds of two papers by Singerman and Braun (Penn State University) on the
[FastSAR](https://github.com/saulpingerman/FastSAR) library:

- **T-RS paper**: *Forming Spaceborne SAR Images on CPUs, GPUs, and TPUs: How Algorithm and Arithmetic Set Accuracy,
  Latency, and Cost*, prepared for IEEE Transactions on Radar Systems. Its measurements are of FastSAR 0.4.1.
- **arXiv paper**: *FastSAR: Open-Source SAR Image Formation on CPUs, GPUs, and TPUs, and a Matched Comparison of
  Algorithms, Precisions, and Processors*, [arXiv:2610.33932](https://arxiv.org/abs/2610.33932) (`paper/paper.pdf`). Its
  measurements are of FastSAR 0.1.7.

Three Umbra spotlight collections are imaged at native size (8,500 to 12,200 pixels on a side) on a TPU v5e, a TPU v6e,
an NVIDIA L4, A100 and H100 and a 16-vCPU AMD instance by exact backprojection, factorized backprojection and polar
format, and every image is compared with a float64 exact backprojection; five Capella collections in three modes extend
the comparison. Every number that a table or the text takes from the records is computed by `paper/build.py`.

## From a table or figure of the T-RS paper to its record

Paths are relative to the repository root. `R41` stands for `results/release_0_4_1/fastsar` and `A` for
`results/trs_analyses`. Tables and figures not listed (Tables I, S2) state the method and hold no measurements.

| Item | Records | Made by |
|---|---|---|
| Fig. 1 (error against cost) | `R41/pareto_regions_v3.json`, `R41/timing/panama_*.json`, `results/fastsar/oss_times.json` | `oss/region_errors.py`, `cloud/r041/`; drawn by `paper/figs.py` |
| Fig. 2 (scenes), Table II | `results/fastsar/*.info`; overviews in the release `figure-data` | `prep.py`, `crops.py` |
| Fig. 3 (four regions) | image crops in the release `figure-data`; checksums in `results/release_0_4_1/quality/panama_crops_v041_sha256.json` | `metrics.py`, `oss/v041_crops.py` |
| Fig. 4 (polar-format rings) | `R41/{panama,melbourne,iowa}_metrics.json` | `metrics.py` |
| Fig. 5, Tables VI, S10 (cost) | `R41/timing/*.json`, `R41/*_metrics.json` | `cloud/r041/release_record_v041.py`, run by `cloud/r041/queue_*.sh` |
| Table III (instances, prices) | `A/cloud/prices_of_record.json` | `cloud/trs/prices_of_record.py` |
| Tables IV, S6 (open-source codes) | `results/comparison/` (index in its README), `cloud/matx/`, `results/fastsar/oss_times.json`, `R41/exact_regions.json` | `oss/`, `cloud/matx/` |
| Tables V, S9 (image quality) | `R41/panama_metrics.json`; phase at bright scatterers: `results/release_0_4_1/quality/bright_scatterers_v041.json`, `results/release_0_3_1/quality/bright_scatterers_pfa.json`, `results/quality/bright_scatterers.json` | `metrics.py`, `oss/v041_crops.py`, `oss/bright_scatterer_errors.py` |
| Tables VII, S20 (preparation, first call) | `A/cloud/prep/<device>/<scene>.json`, `A/cloud/prep_summary.json` | `cloud/trs/prep_record_trs.py`; rows printed by `trs_analyses/prep/` |
| Table S1 (arithmetic) | the FastSAR 0.4.1 source | |
| Tables S3, S4 (kernels, bounds) | `results/fastsar/kernels.json`, `bounds.json`, `profiles/` | `stage_profile.py`, `ubench_*.py`, `paper/bounds.py` |
| Table S5, Fig. S1 (vendor images) | `results/fastsar/sicd/`; the 2022 sliding spotlight's chips: `A/vendor_chips/` | `compare_sicd.py`, `trs_analyses/vendor_chips/` |
| Table S7 (open-source polar formats) | `results/comparison/nga_pfa_scores.json`, `c4d_nga_pfa.log`, `grdl_pfa_scores.json`; `R41/fastsar_pfa_scores_v3.json` | `oss/nga_pfa_*`, `oss/grdl_*.py`, `oss/pfa_region_scores.py` |
| Table S8 (energy) | `R41/timing/*.json` (power samples of the GPU loops) | `cloud/r041/release_record_v041.py` |
| Fig. S2 (moving ship) | `results/fastsar/ship/`, tiles in the release `figure-data` | `ship_refocus.py`, `ship_fig.py` |
| Table S11 (Capella) | `results/release_0_4_1/comparison/modes/all/*v041/`, the L4 on a g2-standard-16: `A/cloud/modes/g16*/`; ISCE3 and GRDL: `results/comparison/modes/all/` | `oss/modes_*.py`, `cloud/r041/`, `cloud/trs/` |
| Tables S12, S13 (receive model) | `A/receive/` | `trs_analyses/receive/` |
| Table S14 (thermal noise) | `A/noise/` | `trs_analyses/noise/` |
| Table S15 (repeat-pass interferogram) | `A/insar/` | `trs_analyses/insar/` |
| Table S16 (point targets) | `A/points/`, on the TPU: `A/cloud/l4leg2/tpu_points/` | `trs_analyses/points/` |
| Table S17, Fig. S3 (factorized plans) | `A/sweep/`, L4 times: `A/cloud/l4leg2/l4_sweep.json`, `summary.json` | `trs_analyses/sweep/` |
| Table S18 (corrected polar format) | `A/pfacorr/`, L4 times: `A/cloud/l4leg2/pfacorr_l4.json` | `trs_analyses/pfacorr/` |
| Table S19 (omega-k) | `A/omegak/`, L4 times: `A/cloud/l4leg2/omegak_l4.json` | `trs_analyses/omegak/` |
| Section S8, reproducibility | `results/release_0_4_1/image_checksums.json`, `cloud/r041/compare_v041.txt`, `compare_times_v041.txt`, `results/fastsar/determinism_cost/` | `cloud/r041/compare_v041.py`, `compare_times_v041.py` |
| Section S8, 64-times computation | `results/fastsar/truth64/`, `R41/truth_proxy_v041.json`, `results/release_0_3_1/pfa_truth_proxy_v031.json` | `oss/truth64.py`, `cloud/r041/truth_proxy_v041.py`, `oss/pfa_truth_proxy.py` |
| Statistics of every configuration | `paper/supplement_tables.pdf` | `paper/build.py` |

The lines beginning `% source:` in `paper/trs/main.src.tex` and `supplement.src.tex` name, after each paragraph, the record and
the entry behind the numbers typed into it; numbers taken from the records by the build are tokens `@@key@@`, explained by
`paper/numbers.json` and `paper/build.py`. The built paper is `paper/trs/main.pdf` with `paper/trs/supplement.pdf`.

## Layout

| Path | Contents |
|---|---|
| `results/release_0_4_1/` | FastSAR 0.4.1 records: timing, metrics and region errors of the Umbra collections (`fastsar/`), the Capella collections (`comparison/modes/all/`), bright-scatterer statistics (`quality/`), checksums of every image |
| `results/release_0_5_0/` | FastSAR 0.5.0 records in the same layout, which the documentation of FastSAR 0.5.0 quotes |
| `results/release_1_0_0/` | FastSAR 1.0.0 records in the same layout, which the documentation of FastSAR 1.0.0 quotes: the configurations of the earlier records, polar format in subimages (`pfa/fp32_taps_corr_sub`), and omega-k and the range-Doppler algorithm on 16,384 pulses of 4,096 samples (`strip/`, in `timing/panama_*.json`). `repeats/`: the other runs of the five times that are medians of three (`medians.json`), and the earlier run of one Capella collection |
| `results/release_0_3_1/`, `results/quality/` | Statistics of images that later releases left bit for bit unchanged |
| `results/trs_analyses/` | Records of the T-RS paper's analyses, and of its second set of cloud runs (`cloud/`) |
| `results/fastsar/` | FastSAR 0.1.7 records (the arXiv paper) and the records that do not depend on the release: reference, geometry, stage profiles, vendor comparison, ship, 64-times computation. Ledger in its README |
| `results/feat100_omegak/` | Tests of the omega-k and range-Doppler processors of FastSAR 1.0 (data and scripts), which its documentation cites |
| `results/comparison/` | Open-source implementations and the earlier Capella records, with `DETAILS.md` (the long account) and `PROVENANCE.txt` (instances) |
| `cloud/r041/`, `cloud/r050/`, `cloud/r100/`, `cloud/trs/`, `cloud/matx/` | Run scripts of the 0.4.1, 0.5.0 and 1.0.0 records, of the second set of cloud runs, and of MatX |
| `cloud/*.sh` | Run scripts of the reference and of the development kernels |
| `trs_analyses/` | Programs of the T-RS paper's analyses, one directory each |
| `oss/` | Records of the released FastSAR (`release_record.py`, `region_errors.py`, `exact_regions.py`, ...), the open-source implementations (RITSAR, the AFRL/NGA toolbox in Octave, ISCE3, torchbp, GRDL, MatX) and the Capella comparison (`modes_*.py`) |
| `dev/` | The development versions of the algorithms, among them `cpu_ref.py`, the float64 reference; the released code is the FastSAR package |
| `prep.py`, `form.py`, `metrics.py`, `crops.py`, `stage_profile.py`, `profile_*.py`, `ubench_*.py`, ... | Preparation of a collection from its CPHD and SICD, image formation with the development code, image statistics against the reference, stage profiles and unit-rate microbenchmarks |
| `compare_sicd.py`, `geo_panama.py`, `eo.py`, `ship_refocus.py`, `ship_fig.py`, `umbra_find.py` | Reference against the vendor's image; pixel-to-ground mapping; Sentinel-2 and multi-pass checks; the ship; the Umbra archive index |
| `paper/` | `build.py` (tables and numbers), `figs.py`, `numbers.json` (every number the texts use), figures, the arXiv paper's source `paper.src.tex` and `paper.pdf`, `supplement_tables.pdf` |
| `paper/trs/` | The T-RS paper: `main.src.tex`, `supplement.src.tex`, their build `make_trs.py`, and the generated `.tex` files and PDFs |
| `tests/` | Checks of the development kernels |

In the records, home directories are written `~`, the storage bucket `BUCKET` and the workstation's name `workstation`.

## Data

The radar data are not redistributed. The three Umbra spotlight collections (Panama Canal 2023-07-18, Melbourne
2023-02-08, Johnston, Iowa 2023-10-20) and the second Panama pass (2023-07-25) come from the
[Umbra Open Data Program](https://umbra.space/open-data) (CC BY 4.0); `cloud/setup_cpu.sh` has the keys. The Capella
collections come from the [Capella Space Open Dataset](https://registry.opendata.aws/capella_opendata/);
`results/comparison/modes/collections.json` names each. The optical images are Copernicus Sentinel-2 Level-2A tiles read
from the AWS open-data mirror (`eo.py`).

The binary inputs of the figures (image crops, downsampled overviews, Sentinel-2 windows, ship tiles) are attached to the
GitHub release `figure-data`; `fetch_data.sh` downloads them.

## Rebuilding the papers from the stored records

```
./fetch_data.sh                              # figure inputs (about 465 MB); not needed for tables and numbers
pip install -r requirements-report.txt       # numpy, scipy, matplotlib
python3 paper/build.py                       # numbers.json, gen/*.tex and supplement_tables.pdf from the 0.4.1 records
python3 paper/trs/make_trs.py                # the T-RS paper and its supplement (paper/trs/main.pdf, supplement.pdf)
TEASER_VARIANT=trs python3 paper/figs.py     # figures of the T-RS paper; python3 paper/figs.py sweep_trs for Fig. S3
python3 ship_fig.py --tiles results          # Fig. S2 (needs rasterio)
```

`PAPER_RECORDS=0.1.7 python3 paper/build.py` builds the arXiv paper from its own records. The dollar figures then differ
slightly from the arXiv version's, because `build.py` holds the prices of December 2026 and that version used
October's. (Without `PAPER_RECORDS`, `build.py` also writes a `paper/paper.pdf` whose tables carry the 0.4.1 records.)
The builds need `pdflatex` with the packages of a TeX Live of the last few years.

## Repeating the measurements

The cloud scripts expect `GCP_PROJECT` and `GCS_BUCKET` in the environment; the instances of `cloud/r041`, `cloud/r050`,
`cloud/r100`, `cloud/trs` and `cloud/matx` delete themselves.

1. `cloud/setup_cpu.sh` on a CPU instance with at least 64 GB of memory downloads the CPHD and SICD files, runs
   `prep.py` for each collection and uploads the `.npz` files.
2. `cloud/ref.sh` on an n2-highmem-48 forms the float64 references (`REF_OVERSAMPLE=16`); `oss/truth64.py` the 64-times
   computation of the three regions.
3. `cloud/r041/queue_cpu_v041.sh`, `queue_gpu_v041.sh` and `queue_tpu_v041.sh` take the FastSAR 0.4.1 records on the six
   instance types, `post_v041.sh` scores the images and `pull_v041.sh` copies the records here. The scripts of
   `cloud/r050` and `cloud/r100` do the same for FastSAR 0.5.0 and 1.0.0.
4. `cloud/trs/queue_trs.sh` and `queue_leg2_trs.sh` take the preparation times, the Capella collections on a
   g2-standard-16, the L4 timings of the analyses and the TPU point targets; `summarize_trs.py` and
   `summarize_leg2_trs.py` collect them.
5. The open-source implementations: the scripts named in `results/comparison/README.md`, each on the instance type in
   `results/comparison/PROVENANCE.txt`; MatX by `cloud/matx/job.sh`.
6. The analyses in `trs_analyses/` run on a workstation. They read `STUDY` (this repository), `DATA` (a directory with the
   prepared collections and reference images, `data_local/` in their comments), `FASTSAR_SRC` (a FastSAR clone at
   v0.4.1) and `PY` (its Python) from the environment; those of `results/feat100_omegak` also `FASTSAR_050` and
   `FASTSAR_NEW` (clones at v0.5.0 and at the version under test).

`requirements-run.txt` pins the software of the 0.4.1 records.

## Citation

`CITATION.cff` gives the software citation and the arXiv paper as the preferred citation. The records and
programs of December 2026 are archived at https://doi.org/10.5281/zenodo.25585692 (release `records-2026.12`).

## License

MIT for the code and scripts (`LICENSE`); the measurement records and the release data under CC BY 4.0
(`LICENSE-DATA.md`). The papers' text, figures and PDFs are copyright of their authors and under neither (`paper/LICENSE.md`). The Umbra, Capella, ICEYE and Copernicus data retain their own licenses.
