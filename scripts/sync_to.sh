#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MACHINE=${1:?usage: sync_to.sh school|4090|laptop}
case "$MACHINE" in
 school) DEST=/home/poult/Jasper的文档/paper4/code ;;
 4090) DEST=/home/abc/temp/paper4/code ;;
 laptop) DEST=/home/jasper/temp/paper4/code ;;
 *) echo 'Unknown machine' >&2; exit 2 ;;
esac
COMMIT=$(git -C "$ROOT" rev-parse HEAD)
mkdir -p "$ROOT/.artifacts"
git -C "$ROOT" bundle create "$ROOT/.artifacts/source.bundle" --all
ssh "$MACHINE" mkdir -p "$(dirname "$DEST")"
scp -q "$ROOT/.artifacts/source.bundle" "$MACHINE:$(dirname "$DEST")/source.bundle"
ssh "$MACHINE" bash -s -- "$DEST" "$COMMIT" <<'REMOTE'
set -euo pipefail
dest=$1
commit=$2
bundle=$(dirname "$dest")/source.bundle
if [[ -d "$dest/.git" ]]; then
 [[ -z $(git -C "$dest" status --porcelain) ]] || { echo 'Remote worktree dirty; refusing update' >&2; exit 2; }
 git -C "$dest" fetch "$bundle" main
 git -C "$dest" checkout --detach "$commit"
else
 git clone "$bundle" "$dest"
 git -C "$dest" checkout --detach "$commit"
fi
[[ $(git -C "$dest" rev-parse HEAD) == "$commit" ]]
echo "SYNC_VERIFIED $commit"
REMOTE
