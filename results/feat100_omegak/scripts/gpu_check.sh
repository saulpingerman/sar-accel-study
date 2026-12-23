#!/usr/bin/env bash
# All GPU work: (1) the new omega-k and RDA (cpu, cuda, jax on
# the GPU, jax with float32 remainders) against the 0.5.0 base on 4096 x 1024 and the airborne scenes; (2) the T-RS
# timings on the GPU: 0.5.0 as released (JAX on the GPU, one warm-up and one timed call) and the new cuda and jax
# backends (three timed calls); (3) the test modules with --require cuda.
cd $STUDY/results/feat100_omegak
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 CUPY_GPU_MEMORY_LIMIT=20% NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=8
PY=${PY:-python3}
echo "== check $(date -u +%FT%TZ)"
taskset -c 40-47 $PY -I scripts/check_vs_base.py $FASTSAR_NEW $FASTSAR_050 data/check_gpu_$1.json --backends cpu,cuda,jax --size 4096x1024 --pdt32
echo "== timing new $(date -u +%FT%TZ)"
taskset -c 40-47 $PY -I scripts/timing.py --out data/timing_gpu_new_$1.json --configs new:omegak:cuda,new:rda:cuda,new:omegak:jax,new:rda:jax --repeat 3
echo "== timing base $(date -u +%FT%TZ)"
taskset -c 40-47 $PY -I scripts/timing.py --out data/timing_gpu_base_$1.json --configs base:omegak,base:rda --repeat 1
echo "== tests $(date -u +%FT%TZ)"
cd $FASTSAR_NEW && FASTSAR_TEST_MAX_GB=24 taskset -c 40-47 $PY -m pytest -q -s -p no:cacheprovider --require cuda tests/test_stripmap.py tests/test_stripmap_orbit.py tests/test_burst.py 2>&1 | grep -v Warning | tail -60
echo "== done $(date -u +%FT%TZ)"
