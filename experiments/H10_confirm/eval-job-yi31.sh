#!/bin/bash
set -euo pipefail
key=$1
shift
printf '{"pid":%d,"starttime":%s,"sid":%s}\n' "$$" "$(awk '{print $22}' /proc/$$/stat)" "$(awk '{print $6}' /proc/$$/stat)" > "logs/$key.pid"
finish() { c=$?; echo "$c" > "logs/$key.exit.tmp"; mv "logs/$key.exit.tmp" "logs/$key.exit"; }
trap finish EXIT
bash "$1" "$2" formal "${@:3}"
