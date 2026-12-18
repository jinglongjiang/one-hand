#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
host=$1 arm=$2 seed=$3 mode=$4
case $host in
 local) py="$root/../../D/venv-sb3/bin/python" ;;
 school) py=/home/poult/Jasper的文档/paper4/W4-kinematic/jasper_w4_kinematic/bin/python ;;
 laptop) py=/home/jasper/temp/paper4/futtok-r3/venv/bin/python ;;
 *) exit 3 ;;
esac
tag=$mode-$arm-s$seed
printf '{"pid":%d,"starttime":%s,"sid":%s}\n' "$$" "$(awk '{print $22}' /proc/$$/stat)" "$(awk '{print $6}' /proc/$$/stat)" > "logs/$tag.pid"
finish() { c=$?; echo "$c" > "$root/logs/$tag.exit.tmp"; mv "$root/logs/$tag.exit.tmp" "$root/logs/$tag.exit"; }
trap finish EXIT
cd train-"$arm"
cfg=configs/p0-b-independent.yaml
if [[ $mode == smoke ]]; then cfg=configs/p0-b-independent-smoke.yaml; fi
args=()
if [[ $arm == tsmaxcs ]]; then args=(--pooling max --order ts --start converge); fi
export PYTHONPATH="$PWD:$PWD/third_party/KinematicRL" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR="$root/tmp" MPLCONFIGDIR="$root/tmp/mpl-$tag" XDG_CACHE_HOME="$root/tmp/cache-$tag" NUMBA_CACHE_DIR="$root/tmp/numba-$tag"
"$py" -m p4.prototypes.kinematic_handoff.independent --config "$cfg" --output "$root/$mode/$arm-s$seed" --seed "$seed" --machine "$host" "${args[@]}"
