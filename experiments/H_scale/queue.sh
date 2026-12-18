#!/bin/bash
# usage: [SLOTS=8] [LOADMAX=14.5] queue.sh <queue file>   lines: "<root> <jobname> <run dir> <k or ->"; run detached.
# Starts scalejob.sh full jobs one at a time while own running jobs < SLOTS and 1-min load < LOADMAX.
# Queued jobs carry the queue's own pid+starttime in .identity (waitH5.sh sees RUN while it lives, DEAD if it dies);
# a started job overwrites it with its own.
set -uo pipefail
Q=$1; SLOTS=${SLOTS:-8}; LOADMAX=${LOADMAX:-14.5}; D=/home/abc/temp/paper4-transformer/p0/H/scale
me="$$ $(awk '{print $22}' /proc/$$/stat)"
alive() { local p t; read -r p t < "$1" || return 1; [ -e "/proc/$p" ] && [ "$(awk '{print $22}' "/proc/$p/stat" 2>/dev/null)" = "$t" ]; }
pending=()
while read -r root n run k; do
  [ "$(cat "$root/jobs/$n.exit" 2>/dev/null)" = 0 ] && continue
  echo "$me" > "$root/jobs/$n.identity"; rm -f "$root/jobs/$n.exit"; pending+=("$root $n $run $k")
done < "$Q"
echo "[$(date -Is)] queue $me: ${#pending[@]} pending, SLOTS=$SLOTS LOADMAX=$LOADMAX"
for job in "${pending[@]}"; do
  read -r root n run k <<< "$job"
  while :; do
    busy=0
    while read -r r2 n2 _; do
      [ -e "$r2/jobs/$n2.exit" ] && continue
      [ "$(cat "$r2/jobs/$n2.identity" 2>/dev/null)" != "$me" ] && alive "$r2/jobs/$n2.identity" && busy=$((busy + 1))
    done < "$Q"
    load=$(cut -d' ' -f1 /proc/loadavg)
    [ "$busy" -lt "$SLOTS" ] && awk -v l="$load" -v m="$LOADMAX" 'BEGIN{exit !(l < m)}' && break
    sleep 60
  done
  ( cd "$root/jobs" && setsid nohup bash "$D/scalejob.sh" "$run" full ${k#-} > "$n.log" 2>&1 < /dev/null & )
  sleep 2; echo "[$(date -Is)] started $n ($(cat "$root/jobs/$n.identity")) busy=$busy load=$load"
  sleep 120  # let the 1-min load average see the new job
done
echo "[$(date -Is)] queue empty"
