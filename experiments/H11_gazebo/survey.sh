set -u
echo "load $(cat /proc/loadavg)"; grep MemAvailable /proc/meminfo
ls -d /opt/ros/* 2>/dev/null
for b in gazebo gzserver gz ign ros2; do command -v "$b" || :; done
find "$@" \( -name .git -o -name .cache -o -name .mozilla -o -name .ssh -o -name node_modules -o -name 'ECG*' -o -name 'codex-bus' -o -name 'confirm' -o -name H11 \) -prune -o \( -name '*.launch*' -o -name package.xml -o -iname '*gazebo*' -o -iname '*ignition*' -o -iname 'ign*' -o -iname '*mamba*vl*' -o -iname '*pedsim*' -o -name '*.world' -o -name '*_ws' \) -print 2>/dev/null
