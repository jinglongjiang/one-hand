set -eu
cd /home/poult/Jasper的文档/paper4/p0/H10/stats
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$PWD MPLCONFIGDIR=$PWD/mpl XDG_CACHE_HOME=$PWD/cache
export OPENBLAS_CORETYPE=Haswell ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2
src=$PWD/../../../p0-E/src-77e5d9e
export PYTHONPATH=$src/third_party/KinematicRL:$src:$PWD
read -r load rest </proc/loadavg
awk -v l="$load" '/MemAvailable/{exit !(l<=10.5 && $2>8388608)}' /proc/meminfo
exec nice -n 19 ../../../W4-kinematic/jasper_w4_kinematic/bin/python -B "$@"
