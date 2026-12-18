# E7
按 H/paper4-q1-plan.md 12-18 14:15，仅报告。4090 CPU 4，s101，沿用 H7/latency/bench.py，圆形全可见首次重置，四帧重复，20 槽，5/10/15/20 人，每格 50+1000，均值/中位数/p95，四档等权均值。七臂先同路径短测。PSS 使用 H6/opponents3-pssfix-src 的 opponents.py 及 84f71cbd。ORCA 从同一重置状态调用 traj_record.OrcaRobot.act，含状态打包与速度转加速度。各格开始前 load ≤2。28 格全通过才汇总。单核预计数分钟。无效果裁决。

预先记录换机。4090 第一次检查 load 1.09，GPU 2% / 2460 MiB，MemAvailable 46270472 KiB，根盘余 9.2 GiB。传输中负载升至 5.67，GPU 74% / 10012 MiB，MemAvailable 42480780 KiB，根盘余 9.2 GiB。停止本次传输，未在 4090 跑计时。依授权统一改为本机 CPU 12，taskset，默认优先级，本机上限 11.5、6 GiB、9728 MiB 显存，其他协议不变。本机有并行负载，不能声称空载。
