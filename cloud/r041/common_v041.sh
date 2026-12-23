# Settings of the FastSAR 0.4.1 release records, sourced by the queue, post and pull scripts of this directory.
#   GCP_PROJECT, GCS_BUCKET   your project and bucket (environment)
#   REF     the FastSAR tag the records are taken at
#   V       bucket prefix of the Umbra records: gs://BUCKET/$V/{out,logs,results,scripts}; ${V}r holds the second L4 instance
#   SFX     suffix of the Capella tags under gs://BUCKET/oss/modes/ (c<coll>$SFX, g..., a..., h..., <coll>$SFX for the v6e)
#   OLDV, OLDSFX   the earlier records the new ones are compared with (FastSAR 0.4.0: v15, v040)
#   HASH    the commit REF names on origin; every job refuses to time anything else
# Nothing here creates a resource. The launchers do.
P=${GCP_PROJECT:?set GCP_PROJECT to your Google Cloud project id}; B=gs://${GCS_BUCKET:?set GCS_BUCKET to your bucket name}
export PATH=$HOME/google-cloud-sdk/bin:$PATH
export REF=${REF:-v0.4.1} V=${V:-v16} SFX=${SFX:-v041}
export VER=${VER:-${REF#v}}
export OLDV=${OLDV:-v15} OLDSFX=${OLDSFX:-v040}
export LBL=rerecord=v041                                                    # the label of every instance of this release
C_GPU=ffbp_cuda32,ffbp_cuda16,pfa,bp_cubic,bp_linear,bp_linear16            # the six GPU configurations
# TPU: polar format on the device (backend='tpu') and, under a tag of its own,
# what backend='auto' does on a TPU VM since 0.4.0 (the host's cores below quick.AUTO_TPU_SAMPLES)
C_TPU=ffbp_tpu3,ffbp_tpu1,pfa_tpu,pfa_auto
SPECS=${COLLS:-"sp2024,spot ss2022,strip sp2025,spot sm2021,strip sm2025,strip"}   # the five Capella collections (COLLS: a subset)
L4_ZONES=${L4_ZONES:-"us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d"}   # L4_ZONES from the environment widens it
# g2-standard-32 (the Capella collections): the same eight zones, then us-west1 (the same price, $1.734/h) and
# us-west4 ($1.95/h)
L4_ZONES_32=${L4_ZONES_32:-"$L4_ZONES us-west1-a us-west1-b us-west4-a"}

# the commit of REF on origin (an annotated tag peeled, else a lightweight tag, else a branch)
if [ -z "${HASH:-}" ]; then
  _url=https://github.com/saulpingerman/FastSAR.git
  HASH=$(git ls-remote $_url "refs/tags/$REF^{}" | cut -f1)
  [ -n "$HASH" ] || HASH=$(git ls-remote $_url "refs/tags/$REF" | cut -f1)
  [ -n "$HASH" ] || HASH=$(git ls-remote $_url "refs/heads/$REF" | cut -f1)
fi
case "$HASH" in
  ????????????????????????????????????????) export HASH;;
  *) echo "common_v041.sh: $REF is not on origin, or HASH is not a full commit"; exit 1;;
esac
