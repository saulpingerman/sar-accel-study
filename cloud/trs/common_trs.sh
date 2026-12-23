# Settings of the second set of cloud runs (preparation and first-call times, the Capella collections on
# g2-standard-16, the L4 timings of the analyses, the TPU point targets), sourced by its launchers and queues: FastSAR
# v0.4.1 at the tag's commit, on the images of cloud/r041.
#   GCP_PROJECT, GCS_BUCKET   your project and bucket (environment)
#   instances   trs-<label>, label study=sar,trsrun=cloud
#   bucket      gs://BUCKET/trs/{prep/<label>/,modes/<tag>/,logs/}   (inputs read from v2/data, data/, oss/refcache)
# Nothing here creates a resource. The launchers do.
P=${GCP_PROJECT:?set GCP_PROJECT to your Google Cloud project id}; B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}; TB=$B/trs
export PATH=$HOME/google-cloud-sdk/bin:$PATH
export REF=v0.4.1 VER=0.4.1 LBL=trsrun=cloud
R041=$(cd "$(dirname "${BASH_SOURCE[0]}")/../r041" && pwd)                  # preflight_v041.py, tpu_guard_v041.sh (unchanged)
if [ -z "${HASH:-}" ]; then
  _url=https://github.com/saulpingerman/FastSAR.git
  HASH=$(git ls-remote $_url "refs/tags/$REF^{}" | cut -f1)
  [ -n "$HASH" ] || HASH=$(git ls-remote $_url "refs/tags/$REF" | cut -f1)
fi
case "$HASH" in ????????????????????????????????????????) export HASH;; *) echo "common_trs.sh: no commit for $REF"; exit 1;; esac
