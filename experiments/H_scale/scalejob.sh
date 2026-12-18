#!/bin/bash
# usage: [P=<python>] scalejob.sh <run dir> <smoke|full> [k]   (k given: test-time nearest-k truncation, as H/trunc/evaljob.sh)
# Crowd-size curve: the run's final PPO checkpoint on square_w14_h{5,10,15,20,25,30} (same geometry, only the head count).
# ROOT = the run's deploy root (<ROOT>/runs/<run>); jobs in <ROOT>/jobs/<name>.{identity,exit}.
# Output <ROOT>/runs/<run>-scale[-trunc<k>][-smoke]-eval/ppo/<scene>/<cases>; smoke: h30 and h20, cases 0:2.
# Source: clean clone of h6-scale (traj_record parses square_w14_h<N>; frozen scenes unchanged).
set -uo pipefail
P=${P:-/home/abc/temp/paper4-transformer/p0/D/venv-sb3/bin/python}
run=$(cd "$1" && pwd) || exit 2; mode=$2; k=${3:-}
case $mode in
  smoke) cases=0:2; scenes="square_w14_h30 square_w14_h20";;
  full) cases=0:500; scenes="square_w14_h5 square_w14_h10 square_w14_h15 square_w14_h20 square_w14_h25 square_w14_h30";;
  *) echo "bad mode $mode" >&2; exit 2;;
esac
tag=scale${k:+-trunc$k}; [ "$mode" = smoke ] && tag=$tag-smoke
HEAD_SHA=3eb18bceee28e0fb67b60ecc7108856b3ee72042  # h6-scale (on h6-trunc 6e74db1)
REPO=${REPO:-/home/abc/temp/paper4-transformer/p0/H6/work}
SRC=/home/abc/temp/paper4-transformer/p0/H/scale/src-${HEAD_SHA:0:7}
ROOT=$(dirname "$(dirname "$run")")
name=$(basename "$run")-$tag; J="$ROOT/jobs/$name"; out="$ROOT/runs/$name-eval/ppo"
mkdir -p "$ROOT/jobs" "$ROOT/runs"
printf '%s %s\n' "$$" "$(awk '{print $22}' /proc/$$/stat)" > "$J.identity"
finish() { c=$?; printf '%s\n' "$c" > "$J.exit.tmp"; mv "$J.exit.tmp" "$J.exit"; }
trap finish EXIT
set -e
rm -f "$J.exit"
[ -d "$SRC" ] || { git clone -q --no-checkout "$REPO" "$SRC" && git -C "$SRC" checkout -q --detach "$HEAD_SHA"; }
cd "$SRC"
test "$(git rev-parse HEAD)" = "$HEAD_SHA"
test -z "$(git status --porcelain --untracked-files=all)"
export PYTHONPATH="$SRC/third_party/KinematicRL:$SRC" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
# pin SIMD paths as hjob.sh (p0/E-envs.md §4)
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL" OPENBLAS_CORETYPE=Haswell ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2
# older runs (direction B) predate the pooling/order/repr fields: their defaults are the mother arm
read -r final arm < <("$P" -c 'import json,sys; from p4.prototypes.kinematic_handoff.pooling import arm_name; r=json.load(open(sys.argv[1])); assert r["status"]=="COMPLETED"; print(r["final_checkpoint"], arm_name(r.get("pooling","mean"), r.get("order","st"), r.get("repr","world")))' "$run/result.json")
ck="$run/$final"; sha=$(sha256sum "$ck" | cut -d' ' -f1)
echo "[$(date -Is)] $run final $final ($arm) sha $sha -> $out (k=${k:-none}, $mode)"
for scene in $scenes; do
  [ -e "$out/$scene/${cases/:/-}/completion.json" ] && { echo "[$(date -Is)] skip $scene (complete)"; continue; }
  rm -rf "$out/$scene/${cases/:/-}"  # partial output of a killed attempt (traj_record refuses an existing dir)
  echo "[$(date -Is)] eval $scene"
  nice -n 19 "$P" -m p4.prototypes.kinematic_handoff.traj_record --policy "$(basename "$run")-ppo-$tag" --checkpoint "$ck" \
    --expected-sha256 "$sha" --scene "$scene" --cases "$cases" --output "$out/$scene/${cases/:/-}" --arm "$arm" ${k:+--nearest-k "$k"}
done
echo "[$(date -Is)] all done"
