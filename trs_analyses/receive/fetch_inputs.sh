#!/usr/bin/env bash
# Inputs of the receive analysis, fetched by HTTP range requests from the public Umbra and Capella buckets: each CPHD's
# header, XML and PVP blocks (bytes 0 .. SIGNAL_BLOCK_BYTE_OFFSET - 1) written into a sparse file of the full size, so
# that FastSAR's CPHD reader reads the PVPs (no signal data is downloaded), and each Capella SICD's XML alone
# (fetch_sicd_xml.py). About 110 MB on disk. The 2022 sliding spotlight is read from its local copy.
set -eu
D=$DATA/trs_analyses/receive
P=${PY:-python3}
H=$(dirname "$0")
mkdir -p $D/panama_hdr_untrusted $D/capella_hdr_untrusted
get() {   # url out
  off=$(curl -s -r 0-1023 "$1" | tr -c '[:print:]\n' ' ' | awk -F' := ' '/SIGNAL_BLOCK_BYTE_OFFSET/{print $2+0}')
  size=$(curl -sI "$1" | awk 'tolower($1)=="content-length:"{print $2+0}')
  curl -s -r 0-$((off - 1)) "$1" -o "$2" && truncate -s "$size" "$2"
}
get "https://umbra-open-data-catalog.s3.amazonaws.com/sar-data/tasks/Panama%20Canal%2C%20Panama/2e00bde3-c6d1-4230-aca0-11cd51c9c998/2023-07-18-02-30-32_UMBRA-04/2023-07-18-02-30-32_UMBRA-04_CPHD.cphd" $D/panama_hdr_untrusted/panama_sparse.cphd
B=https://capella-open-data.s3.amazonaws.com/data
while read tag path id; do
  get "$B/$path/${id/SICD/CPHD}/${id/SICD/CPHD}.cphd" $D/capella_hdr_untrusted/$tag.cphd
  FASTSAR_SRC=$FASTSAR_SRC $P -I $H/fetch_sicd_xml.py "$B/$path/$id/$id.ntf" $D/capella_hdr_untrusted/${tag}_sicd.xml
done <<'L'
sp2024 2024/10/4 CAPELLA_C10_SP_SICD_HH_20241004204250_20241004204257
sp2025 2025/3/3 CAPELLA_C09_SP_SICD_HH_20250303131729_20250303131735
sm2021 2021/11/12 CAPELLA_C03_SM_SICD_HH_20211112205103_20211112205107
sm2025 2025/12/8 CAPELLA_C14_SM_SICD_HH_20251208125808_20251208125824
L
