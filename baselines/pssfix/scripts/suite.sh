#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$repo/.artifacts/tmp" "$repo/.artifacts/cache"
export TMPDIR="$repo/.artifacts/tmp" XDG_CACHE_HOME="$repo/.artifacts/cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd "$repo"
exec python3 -m p4.suite "$@"
