#!/bin/bash
set -eu
cd "$(dirname "$0")"
P="$PWD/../../H6/opponents3-src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$P:$P/third_party/KinematicRL" TMPDIR="$PWD/tmp" MPLCONFIGDIR="$PWD/tmp/mpl" XDG_CACHE_HOME="$PWD/tmp/cache"
exec ../../D/venv-sb3/bin/python -u "src/$1.py" "${@:2}"
