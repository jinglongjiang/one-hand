#!/bin/bash
set -uo pipefail
root=$1 py=$2 arm=$3 seed=$4 threads=$5
src="$root/src"; job="$root/jobs/$arm-s$seed"; run="$root/runs/$arm-s$seed"
mkdir -p "$root/jobs" "$root/runs"
printf '%s %s\n' "$$" "$(awk '{print $22}' /proc/$$/stat)" > "$job.identity"
finish() { code=$?; printf '%s\n' "$code" > "$job.exit.tmp"; mv "$job.exit.tmp" "$job.exit"; }
trap finish EXIT
set -e
cd "$src"
test "$(git rev-parse HEAD)" = "$(cat "$root/commit")"
test -z "$(git status --porcelain --untracked-files=all)"
export PYTHONPATH="$src:$src/third_party/KinematicRL" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NPY_DISABLE_CPU_FEATURES='AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL' OPENBLAS_CORETYPE=Haswell ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2
future=none; mult=1
case "$arm" in futcv) future=cv;; histlong) mult=2;; futlearn) future=learn;; *) exit 2;; esac
printf 'train start: %s s%s\n' "$arm" "$seed"
nice -n 19 "$py" -m p4.prototypes.kinematic_handoff.independent --config configs/p0-b-independent.yaml --output "$run" --seed "$seed" --machine "$6" --pooling max --order ts --start converge --future "$future" --hist-mult "$mult" --expert-cache "$root/expert/s$seed.npz" --expert-state "$root/expert/s$seed.pkl"
