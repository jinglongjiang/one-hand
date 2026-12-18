set -eu
awk '{printf "{\"pid\":%d,\"starttime\":%s,\"sid\":%d}\n",$1,$22,$6}' /proc/$$/stat > finish.pid
read -r pid start sid < <(python3 -c 'import json; x=json.load(open("chain.pid"));print(x["pid"],x["starttime"],x["sid"])')
while [ ! -s exit.code ] && awk -v st="$start" -v s="$sid" '$22==st && $6==s{ok=1}END{exit !ok}' "/proc/$pid/stat"; do sleep 30; done
if [ -s exit.code ] && [ "$(cat exit.code)" = 0 ] && python3 summarize.py; then
    echo COMPLETED > finish.status
else
    echo CHECK_TIMING_LOG > finish.status
fi
cd ../gazebo
while ! awk '$1<=11.5{ok=1} END{exit !ok}' /proc/loadavg || ! awk '/^MemAvailable:/{ok=$2>=6291456}END{exit !ok}' /proc/meminfo || ! nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1<=9728{ok=1} END{exit !ok}'; do sleep 30; done
awk '{printf "{\"pid\":%d,\"starttime\":%s,\"sid\":%d}\n",$1,$22,$6}' /proc/$$/stat > chain.pid
cp -p report.md report.before-probe.md
if bash probe.sh >probe.log 2>&1; then
    echo '隔离启动实测通过，五名行人均发生位移，收到了里程计与仿真时钟，存在速度命令订阅。该检查没有运行策略。' >> report.md
    echo STARTUP_VERIFIED > probe.status
else
    echo '隔离启动未通过全部核验条件，原因须结合 probe.log 复核。' >> report.md
    echo CHECK_PROBE_LOG > probe.status
fi
if [ -s probe.json ]; then
    printf '\n实测记录如下。\n\n```json\n' >> report.md
    cat probe.json >> report.md
    printf '```\n' >> report.md
fi
