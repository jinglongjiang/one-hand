#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
P4_ENV=${P4_ENV:-"$ROOT/p4_env"}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export TMPDIR="$ROOT/.artifacts/tmp" MPLCONFIGDIR="$ROOT/.artifacts/matplotlib"
export XDG_CACHE_HOME="$ROOT/.artifacts/cache" TORCH_HOME="$ROOT/.artifacts/torch"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME"
export PYTHONPATH="$ROOT:$ROOT/third_party/CrowdNav"
export LD_LIBRARY_PATH="$P4_ENV/lib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[[ -x "$P4_ENV/bin/python" ]] || { echo 'Build the isolated P4_ENV first' >&2; exit 2; }
cd "$ROOT"
