#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
host=$1; shift
if [[ $host == school ]]; then py=/home/poult/Jasper的文档/paper4/W4-kinematic/jasper_w4_kinematic/bin/python; else py=/home/abc/temp/paper4-transformer/p0/D/venv-sb3/bin/python; fi
arm=${2%-s*}
src=$PWD/eval-src/$arm
export PYTHONPATH="$src:$src/third_party/KinematicRL" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp" MPLCONFIGDIR="$PWD/tmp/mpl-$arm" XDG_CACHE_HOME="$PWD/tmp/cache-$arm"
exec "$py" evaluate.py "$@"
