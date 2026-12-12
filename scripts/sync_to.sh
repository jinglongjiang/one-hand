#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MACHINE=${1:?usage: sync_to.sh local|school|4090|laptop}
case "$MACHINE" in
 local) BASE="$ROOT/.artifacts" ;;
 school) BASE=/home/poult/Jasper的文档/paper4 ;;
 4090) BASE=/home/abc/temp/paper4 ;;
 laptop) BASE=/home/jasper/temp/paper4 ;;
 *) echo 'Unknown machine' >&2; exit 2 ;;
esac
COMMIT=$(git -C "$ROOT" rev-parse HEAD)
DEST="$BASE/versions/$COMMIT"
mkdir -p "$ROOT/.artifacts"
git -C "$ROOT" bundle create "$ROOT/.artifacts/source.bundle" --all
if [[ "$MACHINE" == local ]]; then
 mkdir -p "$(dirname "$DEST")"
 if [[ ! -d "$DEST/.git" ]]; then
  git clone "$ROOT/.artifacts/source.bundle" "$DEST"
  git -C "$DEST" checkout --detach "$COMMIT"
 fi
 [[ -z $(git -C "$DEST" status --porcelain) ]]
 [[ $(git -C "$DEST" rev-parse HEAD) == "$COMMIT" ]]
 echo "SYNC_VERIFIED $COMMIT"
 echo "$DEST"
 exit 0
fi
ssh "$MACHINE" mkdir -p "$(dirname "$DEST")"
scp -q "$ROOT/.artifacts/source.bundle" "$MACHINE:$(dirname "$DEST")/source.bundle"
ssh "$MACHINE" bash -s -- "$DEST" "$COMMIT" <<'REMOTE'
set -euo pipefail
dest=$1
commit=$2
bundle=$(dirname "$dest")/source.bundle
if [[ -d "$dest/.git" ]]; then
 [[ -z $(git -C "$dest" status --porcelain) ]] || { echo 'Remote worktree dirty; refusing update' >&2; exit 2; }
 [[ $(git -C "$dest" rev-parse HEAD) == "$commit" ]] || { echo 'Immutable destination mismatch' >&2; exit 2; }
else
 git clone "$bundle" "$dest"
 git -C "$dest" checkout --detach "$commit"
fi
[[ $(git -C "$dest" rev-parse HEAD) == "$commit" ]]
echo "SYNC_VERIFIED $commit"
echo "$dest"
REMOTE
