#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENV=${P4_ENV:-"$ROOT/p4_env"}
WHEELS=${P4_WHEELHOUSE:?Set P4_WHEELHOUSE to the school-built wheel directory}
BASE=${P4_PYTHON:-python3}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$ROOT/.artifacts/tmp" PIP_CACHE_DIR="$ROOT/.artifacts/pip-cache"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"
"$BASE" -c 'import sys; assert sys.version_info[:2] == (3,10), sys.version'
if [[ ! -e "$ENV/bin/python" ]]; then "$BASE" -m venv "$ENV"; fi
"$ENV/bin/python" -m pip install --no-index --find-links "$WHEELS" pip==24.0 setuptools==65.5.0 wheel==0.38.4
"$ENV/bin/python" -m pip install --no-index --find-links "$WHEELS" -r "$ROOT/requirements.lock"
"$ENV/bin/python" -m pip install --no-index --find-links "$WHEELS" pyrvo2==0.0.0
"$ENV/bin/python" -m pip check
"$ENV/bin/python" -c 'import sys, torch, numpy, gym, rvo2, yaml; assert not __import__("site").ENABLE_USER_SITE; print(sys.version); print(torch.__version__, numpy.__version__, gym.__version__, rvo2.__file__)'
