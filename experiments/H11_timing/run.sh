#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$PWD" == /root/temp/paper4-h11-yi34/H11/timing ]]
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src/third_party/KinematicRL:$PWD/src"
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q 'RTX 4090'
taskset -c 4 true
if [[ ${1:-} == gate ]]; then exec python3 gate-4090.py; fi
exec 9>timing.lock
flock -n 9
[[ ! -e chain.pid && ! -e smoke.json && ! -e results.json && ! -e exit.code ]]
awk '{printf "{\"pid\":%d,\"starttime\":%s,\"sid\":%d}\n",$1,$22,$6}' /proc/$$/stat > chain.pid
trap 'echo $? > exit.code' EXIT
sha256sum --quiet -c inputs-4090.sha256
py=/root/temp/paper4-p0E/venv/bin/python
grep -m1 'model name' /proc/cpuinfo
for phase in smoke formal; do
    while ! python3 gate-4090.py | python3 -c 'import json,sys; g=json.load(sys.stdin); print(g); sys.exit(not g["ok"])'; do sleep 60; done
    if [[ $phase == smoke ]]; then
        taskset -c 4 "$py" bench.py --smoke --output smoke.json
        python3 summarize.py --check
        sleep 15
    else
        taskset -c 4 "$py" bench.py --output results.json
    fi
done
echo 0 > exit.code
python3 summarize.py
