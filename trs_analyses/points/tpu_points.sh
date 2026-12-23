#!/usr/bin/env bash
# Optional cloud check of the points analysis on a real Cloud TPU (v5e or v6e, the paper's machines): the same
# simulated point-target collection formed by FastSAR 0.4.1's TPU kernels natively, three-pass and single-pass, chips
# cut around the 13 points. Locally the TPU arithmetic was emulated (the kernels in Pallas interpret mode, and the XLA
# program with the bf16_mm policy); this run confirms the emulation on the hardware. About 10 minutes of a TPU VM
# (synthesis about 5 min on the host's cores, each image a few seconds after compilation).
#
#   On the TPU VM, with FastSAR 0.4.1 installed (pip install fastsar==0.4.1[tpu] or the release wheel), finufft, and
#   panama.npz (only ant, fmin, df, nx, ny, spx, spy, e1, e2 and the shape of S are read):
#     bash tpu_points.sh <panama.npz> <outdir>
#   Copy back <outdir>/chips/ffbp_tpu3.npz and ffbp_tpu1.npz to
#     $DATA/trs_analyses/points/chips/ and run measure.py with ffbp_tpu3,ffbp_tpu1
#   added to the configuration list. points.json written here must equal results/trs_analyses/points/points_sim.json
#   in its points (the positions are seeded); the script checks that when that file is given as a third argument.
set -euo pipefail
src=$1; out=$2; ref_pts=${3:-}
H=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out/chips"
export FASTSAR_SRC=${FASTSAR_SRC:-$(python -c 'import fastsar, os; print(os.path.dirname(os.path.dirname(fastsar.__file__)))')}
python -I "$H/sim_points.py" "$src" "$out/sim_S.npy" "$out/points.json"
if [ -n "$ref_pts" ]; then
  python -I -c "import json,sys; a=json.load(open(sys.argv[1]))['points']; b=json.load(open(sys.argv[2]))['points']; assert [(p['fi'],p['fj']) for p in a]==[(p['fi'],p['fj']) for p in b]; print('points identical')" "$out/points.json" "$ref_pts"
fi
python -I "$H/form_chips.py" "$src" "$out/sim_S.npy" "$out/points.json" "$out/chips" ffbp_tpu3,ffbp_tpu1
python -I -c "import jax; print(jax.devices())"
