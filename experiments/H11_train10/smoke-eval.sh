#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
p=../../D/venv-sb3/bin/python
pids=()
for a in TrackMax B half large; do
  if (("${#pids[@]}")); then sleep 15; fi
  gate=$(nice -n 19 "$p" ../../H10/confirm/gate.py local)
  echo "$(date -Is) $a $gate"
  grep -q '"ok": true' <<<"$gate" || exit 1
  dst=smoke; if [[ $a == half || $a == large ]]; then dst=../cssens/smoke; fi
  setsid --wait nohup nice -n 19 "$p" check.py "$a" </dev/null >"$dst/eval-$a.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
cat smoke/eval-*.log ../cssens/smoke/eval-*.log
exit "$failed"
