#!/bin/bash
set -euo pipefail
p=/home/abc/temp/paper4-transformer/p0
for a in tsmaxcs B mixed sarl dsrnn pss orca; do
  case "$a" in
    tsmaxcs) src=$p/H7/sat6000/src; ck=$p/E-local/runs/full-tsmaxcs-s101/policy-2995.zip; base=$p/E-local/runs/full-tsmaxcs-s101-eval ;;
    B) src=$p/B/results-full/src-6e74db1; ck=$p/B/results-full/runs/full-s101/policy-2995.zip; base=$p/B/results-full/runs/full-s101-eval ;;
    mixed) src=$p/H6/opponents-mixed-src; ck=$p/H7/responsive/checkpoints/mixed-s101.zip; base=$p/H6/auto-chain/results/mixed-s101-eval ;;
    sarl) src=$p/H6/opponents3-src; ck=$p/H6/opponents3-runs/sarl-s101/policy-2995.zip; base=$p/H6/auto-chain/results/sarl-s101-eval ;;
    dsrnn) src=$p/H6/opponents3-dsrnnport-src; ck=$p/H6/opponents3-runs-dsrnnport/dsrnnport-s101/policy-2995.zip; base=$p/H6/auto-chain/results/dsrnnport-s101-eval ;;
    pss) src=$p/H6/opponents3-pssfix-src; ck=$p/H6/opponents3-runs-pssfix/pss-s101/policy-2995.zip; base=$p/H6/auto-chain/results/pssfix-s101-eval ;;
    orca) src=$p/H7/sat6000/src; ck=''; base=$p/H7/nonlearn/results/orca ;;
  esac
  if [ "$a" != tsmaxcs ]; then sleep 15; fi
  load=$(cut -d' ' -f1 /proc/loadavg); avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  awk -v l="$load" -v m="$avail" 'BEGIN {exit !(l <= 12 && m >= 6291456)}'
  PYTHONPATH="$src:$src/third_party/KinematicRL" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' nice -n 19 "$p/D/venv-sb3/bin/python" "$p/H7/responsive/src/scripts/responsive/evaluate.py" --arm "$a" --checkpoint "$ck" --scene square_w10_h20 --baseline "$base/ppo/square_w10_h20/0-500/cases.jsonl" --output "$p/H7/responsive/smoke-$a.json" --count 20
done
