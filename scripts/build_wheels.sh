#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
case "$ROOT" in /home/poult/Jasper的文档/paper4/*) ;; *) echo 'Downloads are allowed only in the school paper4 directory' >&2; exit 2;; esac
BASE=${P4_PYTHON:-python3}
STORE=${P4_STORE:-/home/poult/Jasper的文档/paper4/dependencies}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$STORE/tmp" PIP_CACHE_DIR="$STORE/pip-cache"
mkdir -p "$TMPDIR" "$STORE/wheels"
"$BASE" -m venv "$STORE/p4_builder"
PY="$STORE/p4_builder/bin/python"
"$PY" -m pip install pip==24.0 setuptools==65.5.0 wheel==0.38.4 Cython==0.29.36 cmake==3.27.9
export PATH="$STORE/p4_builder/bin:$PATH"
"$PY" -m pip wheel --no-build-isolation --wheel-dir "$STORE/wheels" --extra-index-url https://download.pytorch.org/whl/cpu -r "$ROOT/requirements.lock"
# Build in scratch: third_party remains byte-for-byte upstream.
mkdir -p "$STORE/rvo-source"
tar -C "$ROOT/third_party/Python-RVO2" --exclude=.git -cf - . | tar -C "$STORE/rvo-source" -xf -
"$PY" -m pip wheel --no-build-isolation --no-deps --wheel-dir "$STORE/wheels" "$STORE/rvo-source"
(cd "$STORE/wheels" && sha256sum ./*.whl > SHA256SUMS)
echo "$STORE/wheels"
