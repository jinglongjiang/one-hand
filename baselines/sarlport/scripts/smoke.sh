#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${1:?usage: smoke.sh NEW_RUN_ROOT local|school|4090|laptop}
MACHINE=${2:?Machine role required}
"$P4_ENV/bin/python" -m unittest discover -s "$ROOT/tests" -v
"$ROOT/scripts/train.sh" --config "$ROOT/configs/smoke.yaml" --seed 42 --run-dir "$OUT/train" --machine "$MACHINE"
"$ROOT/scripts/eval.sh" --config "$ROOT/configs/smoke.yaml" --seed 42 --run-dir "$OUT/eval" --model-dir "$OUT/train/model" --machine "$MACHINE"
"$ROOT/scripts/collect.sh" "$OUT"
