#!/usr/bin/env bash
# Download the binary figure inputs from the GitHub release figure-data (about 465 MB) into results/: downsampled
# overviews of the three collections, Sentinel-2 windows, geocoded windows of other Umbra passes, the refocused ship
# tiles, the reference-against-vendor crops, and the image crops of the FastSAR 0.1.7, 0.3.1 (polar format) and 0.4.1
# (TPU and CPU factorized) records.
set -eu
cd "$(dirname "$0")"
D=https://github.com/saulpingerman/sar-accel-study/releases/download/figure-data
get() { [ -f "$2" ] || { mkdir -p "$(dirname "$2")"; curl -fL -o "$2" "$D/$1"; }; }      # asset, destination
F=results/fastsar
for f in gec_channel_windows.npz panama_overview_db.npy melbourne_overview_db.npy iowa_overview_db.npy s2_S2A_20240223.npz s2_S2B_20230723.npz; do
  get $f $F/figs/$f
done
for f in tile_+0.00.npy tile_+3.00.npy; do get $f $F/ship/tiles/$f; done
for f in sicd4_panama_crops.npz sicd_panama_raw_crops.npz; do get $f $F/sicd/$f; done
get panama_crops_v017.npz $F/figs/panama_crops.npz
get panama_crops_pfa.npz results/release_0_3_1/fastsar/figs/panama_crops_pfa.npz
get panama_crops_v041.npz results/release_0_4_1/fastsar/figs/panama_crops_v041.npz
echo done
