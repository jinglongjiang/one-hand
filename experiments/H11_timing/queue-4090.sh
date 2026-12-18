#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
dest=/root/temp/paper4-h11-yi34/H11/timing
exec 8>yi34/queue.lock
flock -n 8
[[ ! -e yi34/queue.pid ]]
awk '{printf "{\"pid\":%d,\"starttime\":%s,\"sid\":%d}\n",$1,$22,$6}' /proc/$$/stat > yi34/queue.pid
state() { echo "$(date '+%F %T') $*" > yi34/status.tmp; mv yi34/status.tmp yi34/status; }
trap 'rc=$?; if ((rc)); then state "CHECK_LOG rc=$rc"; fi' EXIT
remote() { ssh -o BatchMode=yes -o ConnectTimeout=15 -o ControlPath=none 4090 "cd $dest && export OMP_NUM_THREADS=1 && $1"; }
sync_files() { rsync -aL --partial --append-verify -e 'ssh -o BatchMode=yes -o ConnectTimeout=15 -o ControlPath=none' --rsync-path='env OMP_NUM_THREADS=1 nice -n 19 rsync' "$@"; }
admit() {
    while true; do
        if gate=$(remote 'nice -n 19 bash run.sh gate') && python3 -c 'import json,sys; g=json.loads(sys.argv[1]);sys.exit(not(g["host"]=="4090" and g["ok"]))' "$gate"; then return; fi
        state "QUEUED 4090 $gate"
        sleep 60
    done
}
sha256sum --quiet -c inputs-4090.sha256
admit
for arm in mother tsmaxcs; do
    for attempt in {1..12}; do
        state "STAGING $arm attempt=$attempt"
        if sync_files "weights/$arm.zip" "4090:$dest/weights/"; then break; else rc=$?; fi
        if [[ $rc != 255 || $attempt == 12 ]]; then exit "$rc"; fi
        sleep 15
        admit
    done
done
admit
state "DISPATCH 4090 $gate"
remote 'setsid -w nohup nice -n 19 bash run.sh </dev/null >>chain.log 2>&1'
state COLLECT
mkdir yi34/verified
sync_files "4090:$dest/"{chain.pid,chain.log,exit.code,smoke.json,results.json,summary.md,DONE.json} yi34/verified/
python3 - <<'PY'
import json,hashlib,pathlib
root=pathlib.Path('yi34/verified')
d=json.loads((root/'DONE.json').read_text())
assert d['machine']=='4090' and d['samples']==28000 and d['cells']==28
assert hashlib.sha256((root/'results.json').read_bytes()).hexdigest()==d['sha256']
PY
state COMPLETED
