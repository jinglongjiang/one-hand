#!/usr/bin/env bash
set -euo pipefail
script=$(readlink -f -- "${BASH_SOURCE[0]}")
repo=$(cd -- "$(dirname -- "$script")/.." && pwd)
mkdir -p "$repo/.artifacts/tmp" "$repo/.artifacts/cache"
export TMPDIR="$repo/.artifacts/tmp" XDG_CACHE_HOME="$repo/.artifacts/cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec python3 "$repo/p4/wait.py" "$@"
