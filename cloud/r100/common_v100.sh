# Settings of the FastSAR 1.0.0 release records, sourced by the queue, post and pull scripts of this directory.
#   GCP_PROJECT, GCS_BUCKET   your project and bucket (environment)
#   REF     the FastSAR ref the records are taken at. Those of results/release_1_0_0 were taken at commit
#           3eefc0f411d16ff70f386a0f0936612fe677c474; the tag v1.0.0 differs from it in the reader of ALOS PALSAR's raw
#           data (fastsar/io.py, raw.py, scansar.py), which no record uses; in the bandwidth and the resolution that spotlight
#           products state, with a warning about form_cphd's default spacing (cphd.py, planes.py, process.py, products.py),
#           which change no pixel; in tests, in the pages and in the time limits of the CI
#   VER     the version fastsar must report
#   PIN     optional: the full commit REF must name; nothing starts against another one
#   V       bucket prefix of the Umbra records: gs://BUCKET/$V/{out,logs,results,scripts}; ${V}r holds the second L4 instance
#   SFX     suffix of the Capella tags under gs://BUCKET/oss/modes/ (c<coll>$SFX, g..., a..., h..., <coll>$SFX for the v6e)
#   OLDV, OLDSFX   the earlier records the new ones are compared with (FastSAR 0.5.0: v17, v050)
#   HASH    the commit REF names on origin; every job refuses to time anything else
# Nothing here creates a resource. The launchers do.
P=${GCP_PROJECT:?set GCP_PROJECT to your Google Cloud project id}; B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}
export PATH=$HOME/google-cloud-sdk/bin:$PATH
export REF=${REF:-v1.0.0} V=${V:-v19} SFX=${SFX:-v100f}
export VER=${VER:-1.0.0}
export OLDV=${OLDV:-v17} OLDSFX=${OLDSFX:-v050}
export LBL=rerecord=v100                                                    # the label of every instance of this release
# the six GPU configurations of the earlier records, and three new at 1.0.0: polar format in subimages, omega-k and RDA
C_GPU=ffbp_cuda32,ffbp_cuda16,pfa,pfa_sub,bp_cubic,bp_linear,bp_linear16,omegak_cuda,rda_cuda
# TPU: polar format on the device (backend='tpu') and, under a tag of its own,
# what backend='auto' does on a TPU VM since 0.4.0 (the host's cores below quick.AUTO_TPU_SAMPLES)
C_TPU=ffbp_tpu3,ffbp_tpu1,pfa_tpu,pfa_auto,pfa_sub_tpu,omegak_tpu,rda_tpu
SPECS=${COLLS:-"sp2024,spot ss2022,strip sp2025,spot sm2021,strip sm2025,strip"}   # the five Capella collections (COLLS: a subset)
L4_ZONES=${L4_ZONES:-"us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d"}   # L4_ZONES from the environment widens it
# g2-standard-32 (the Capella collections): the same eight zones, then us-west1 (the same price, $1.734/h) and
# us-west4 ($1.95/h); L4_ZONES_WIDE holds more zones for when these have no capacity
L4_ZONES_32=${L4_ZONES_32:-"$L4_ZONES us-west1-a us-west1-b us-west4-a"}
L4_ZONES_WIDE="us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b us-west1-c us-west4-a us-west4-c northamerica-northeast1-b northamerica-northeast1-c northamerica-northeast2-a northamerica-northeast2-b europe-west1-b europe-west1-c europe-west2-a europe-west2-b europe-west3-a europe-west3-b europe-west4-a europe-west4-b europe-west4-c"
# TPU v6e: a create in us-east1-d or us-central1-b failed with a permission error (code 7), so every TPU launcher
# refuses a list that holds either
V6E_ZONES_WIDE="europe-west4-a us-east5-a us-east5-b us-east5-c us-central1-a us-central1-c us-east4-a us-south1-a us-south1-c us-west1-c asia-northeast1-b asia-east1-c asia-southeast1-b asia-south1-b asia-south1-c southamerica-east1-c southamerica-west1-a"
V5E_ZONES_WIDE="us-west4-a us-west4-b us-central1-a us-south1-a us-south1-b us-east5-a us-east5-b us-east5-c us-east1-b us-east1-c us-east4-b us-west1-c europe-west4-a europe-west4-b"
v6e_zone_guard() { case " $1 " in *" us-east1-d "*|*" us-central1-b "*) echo "$1: us-east1-d and us-central1-b refuse a v6e create (code 7): take them out"; exit 1;; esac; }

# the commit of REF on origin (an annotated tag peeled, else a lightweight tag, else a branch)
if [ -z "${HASH:-}" ]; then
  _url=https://github.com/saulpingerman/FastSAR.git
  HASH=$(git ls-remote $_url "refs/tags/$REF^{}" | cut -f1)
  [ -n "$HASH" ] || HASH=$(git ls-remote $_url "refs/tags/$REF" | cut -f1)
  [ -n "$HASH" ] || HASH=$(git ls-remote $_url "refs/heads/$REF" | cut -f1)
fi
# PIN, if given, is the commit REF must name: nothing starts against another commit
[ -z "${PIN:-}" ] || [ "$HASH" = "$PIN" ] || { echo "common_v100.sh: $REF names ${HASH:-nothing} on origin, not the pinned $PIN: stopped"; exit 1; }
case "$HASH" in
  ????????????????????????????????????????) export HASH;;
  *) echo "common_v100.sh: $REF is not on origin, or HASH is not a full commit"; exit 1;;
esac
