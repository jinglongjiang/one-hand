#!/bin/bash
set -eu
cd "$(dirname "$0")"
root=$PWD
p="$root/../../D/venv-sb3/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
pids=()
for a in TrackMax B half large; do
  if (("${#pids[@]}")); then sleep 15; fi
  gate=$(nice -n 19 "$p" ../../H10/confirm/gate.py local)
  echo "$(date -Is) $a $gate"
  grep -q '"ok": true' <<<"$gate" || exit 1
  mapfile -t cmd < <("$p" -c "import prepare as t; print(t.source('$a'),*t.args('$a',101,True),sep='\n')")
  src=${cmd[0]}
  test ! -e "${cmd[4]}"
  mkdir -p "$src/../smoke"
  (cd "$src"; export PYTHONPATH="$src:$src/third_party/KinematicRL"; exec setsid --wait nohup nice -n 19 "$p" -m p4.prototypes.kinematic_handoff.independent "${cmd[@]:1}" </dev/null >"../smoke/$a.log" 2>&1) &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
for file in smoke/*.log ../cssens/smoke/*.log; do echo "$file"; sed -n '1p;$p' "$file"; done
exit "$failed"
