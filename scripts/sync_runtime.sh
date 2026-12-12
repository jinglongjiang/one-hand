#!/usr/bin/env bash
set -euo pipefail
# Stream installed runtime files, never download or stage public wheel caches here.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MACHINE=${1:?usage: sync_runtime.sh local|4090|laptop}
SOURCE=/home/poult/Jasper的文档/paper4/jasper_p4
case "$MACHINE" in
 local) DEST="$ROOT/.artifacts/envs/p4_cpu"; BASE=/home/abc/miniconda3/envs/mamba/bin/python ;;
 4090) DEST=/home/abc/temp/paper4/envs/p4_cpu; BASE=/root/miniconda3/envs/mamba/bin/python ;;
 laptop) DEST=/home/jasper/temp/paper4/envs/p4_cpu; BASE=/home/jasper/miniconda3/envs/cc310/bin/python ;;
 *) echo 'Unknown machine' >&2; exit 2 ;;
esac
prepare='set -e; test ! -e "$1"; mkdir -p "$(dirname "$1")/tmp"; export TMPDIR="$(dirname "$1")/tmp"; PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "$2" -m venv --without-pip "$1"'
if [[ "$MACHINE" == local ]]; then
 bash -c "$prepare" -- "$DEST" "$BASE"
 ssh school nice -n 19 tar -C "$SOURCE/lib/python3.10/site-packages" --exclude=__pycache__ --exclude='*.pyc' -cf - . | tar -C "$DEST/lib/python3.10/site-packages" -xf -
else
 ssh "$MACHINE" bash -s -- "$DEST" "$BASE" <<< "$prepare"
 ssh school nice -n 19 tar -C "$SOURCE/lib/python3.10/site-packages" --exclude=__pycache__ --exclude='*.pyc' -cf - . | ssh "$MACHINE" tar -C "$DEST/lib/python3.10/site-packages" -xf -
fi
check='import sys,site,torch,numpy,gym,rvo2,yaml; assert sys.version_info[:2]==(3,10); assert not site.ENABLE_USER_SITE; assert torch.__version__=="2.2.2+cpu"; print(sys.version); print(torch.__version__,numpy.__version__,gym.__version__,rvo2.__file__)'
if [[ "$MACHINE" == local ]]; then
 # The local system libstdc++ predates the school's RVO2 ABI; use the base Python's compatible runtime.
 cp -L "$(dirname "$BASE")/../lib/libstdc++.so.6" "$DEST/lib/libstdc++.so.6"
 cp -L "$(dirname "$BASE")/../lib/libgcc_s.so.1" "$DEST/lib/libgcc_s.so.1"
 LD_LIBRARY_PATH="$DEST/lib" TMPDIR="$(dirname "$DEST")/tmp" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "$DEST/bin/python" -c "$check"
 LD_LIBRARY_PATH="$DEST/lib" TMPDIR="$(dirname "$DEST")/tmp" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "$DEST/bin/python" -m pip check
else
 ssh "$MACHINE" env LD_LIBRARY_PATH="$DEST/lib" TMPDIR="$(dirname "$DEST")/tmp" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "$DEST/bin/python" -c "$(printf '%q' "$check")"
 ssh "$MACHINE" env LD_LIBRARY_PATH="$DEST/lib" TMPDIR="$(dirname "$DEST")/tmp" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "$DEST/bin/python" -m pip check
fi
echo "RUNTIME_READY $MACHINE $DEST"
