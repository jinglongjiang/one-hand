#!/bin/bash
set -u
base=/home/abc/temp/paper4-transformer/p0/H6/benchmark
src=/home/abc/temp/paper4-transformer/p0/H6/work
py=/home/abc/temp/paper4-transformer/p0/D/venv-sb3/bin/python
export PYTHONPATH="$src/third_party/KinematicRL:$src" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$src" || exit 1
for seed in 101 102 103 104 105; do
  printf '%s s%s START\n' "$(date -Is)" "$seed"
  nice -n 19 "$py" "$base/eval-b.py" --seed "$seed" --episodes 500 --output "$base/formal-s$seed"
  rc=$?
  printf '%s\n' "$rc" > "$base/formal-s$seed.exit"
  printf '%s s%s EXIT %s\n' "$(date -Is)" "$seed" "$rc"
  if [ "$rc" -ne 0 ]; then exit "$rc"; fi
done
