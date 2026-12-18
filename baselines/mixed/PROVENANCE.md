# 来源与不可变上游

未从任何旧项目复制代码；两个源码库均直接取自公开上游。所有文件MD5/SHA256列在 third_party/manifest.json；运行前校验。初次git元数据保存在被忽略的.artifacts/upstream-git，正式运行不依赖它。

| 组件 | URL | commit | 许可证 | 获取方式 |
|---|---|---|---|---|
| CrowdNav / SARL | https://github.com/vita-epfl/CrowdNav | 20d678085c06831e658a65b9e20c8bb6f6ecdc10 | MIT | 公开git clone |
| Python-RVO2 | https://github.com/sybrenstuvel/Python-RVO2 | c2c46ba8d59556aa10faf03479293236efea154d | Apache-2.0 | 公开git clone |

SARL论文：Crowd-Robot Interaction: Crowd-aware Robot Navigation with Attention-based Deep Reinforcement Learning，ICRA 2019，https://arxiv.org/abs/1809.08835 。上游实现原样保留query_env=true、81动作、旋转坐标表示、旧人速扫掠口径、超时样本丢弃及终止候选仍自举；不把这些改成内部修正版。

依赖：Python3.10独立venv，禁用用户site，不继承原环境site-packages。requirements.lock固定包括构建工具的版本。Python-RVO2在school的scratch副本构建，原third_party不写入编译产物。

## 多机隔离运行环境（2026-12-12）

CPU运行包从学校已验证的 paper4/jasper_p4/lib/python3.10/site-packages 流式复制到新的 p4_cpu venv，不复制wheel下载缓存，不继承旧site-packages。学校母体使用的code与jasper_p4不更新。新源码部署到versions/<commit>，原code目录不被同步脚本覆盖。

本机系统C++运行库缺少RVO2所需GLIBCXX_3.4.29。仅将以下已存在、兼容本机的标准运行库复制进新 p4_cpu/lib，LD_LIBRARY_PATH限定该新目录；原环境只读。通过实际RVO2 import与pip check后才能用。

| 源文件 | MD5 | 新位置 |
|---|---|---|
| /home/abc/miniconda3/envs/mamba/lib/libstdc++.so.6 | 49993ca973fb730e5e315956f546ac50 | .artifacts/envs/p4_cpu/lib/libstdc++.so.6 |
| /home/abc/miniconda3/envs/mamba/lib/libgcc_s.so.1 | 96e13f01c970466cbec849f57d171df9 | .artifacts/envs/p4_cpu/lib/libgcc_s.so.1 |

这些是GNU GCC标准运行库（GPL及Runtime Library Exception），不含旧研究源码。跨机包版本一致不等于轨迹等价；须另核固定微轨迹，并为方法比较安排同机器、同软件的配对对照。


### 四机执行证据与限制（2026-12-12 第二阶段）

| 机器 | 已验证环境 | Python / torch | 实际5人SARL步/s | 串行评分/s | 批81评分/s | 训练批100/s |
|---|---|---|---:|---:|---:|---:|
| school | /home/poult/Jasper的文档/paper4/jasper_p4（只读） | 3.10.22 / 2.2.2+cpu | 10.24 | 10822 | 5578 | 1045 |
| local | /home/abc/workspace/paper4-q1/.artifacts/envs/p4_cpu | 3.10.20 / 2.2.2+cpu | 11.77 | 11456 | 6177 | 1287 |
| laptop | /home/jasper/temp/paper4/envs/p4_cpu | 3.10.13 / 2.2.2+cpu | 17.28 | 20177 | 9053 | 1801 |
| 4090 | /home/abc/temp/paper4/envs/p4_cpu（传输不完整，不可用） | 未通过固定栈验证 | 未测 | 未测 | 未测 | 未测 |

`p4.benchmark --devices cpu --repetitions 300 --rollout-steps 10`：10次预热、300次计时，真实SARL仅固定随机权重的10步；三机均一线程。school当时另有3个单线程母体训练，故不是严格同负载机器排名，不据此声称完整训练加速。三条轨迹离散动作索引均为50×5、45×5，reward/done一致；school与local记录SHA相同，laptop浮点坐标/速度最大差1.11e-16，不能称逐位相同或全评测等价。原始JSON在新库.artifacts/benchmarks/cpu-{school,local,laptop}.json。

4090额外只读使用其原有torch2.9.1+cu128解释器做相同纯张量筛查（非正式复现、非2.2.2比较）：CPU/GPU串行9857/4036，批81为5005/3775，训练批100为980/393次/s；GPU在这三项均慢。因此没有再下载多GB的CUDA包。结果在.artifacts/benchmarks/coarse-4090.json。本机原有crowdnav解释器的CUDA筛查明确失败（CPU-only），未冒充GPU证据。

4090隔离环境的传输失败现场保留，未使用其部分文件跑模型：原tar流exit255（仅624KiB），单文件torch/version.py成功，再次完整流exit255；rsync报Broken pipe(32)/exit255。隔离连接的10MiB rsync探针exit20（signal），fresh SSH true则exit0。scp -O因本机旧客户端不支持该选项exit1；普通scp隔离连接的10MiB探针超过180秒未完成，按有界诊断终止该探针PID/start_ticks（记录在.artifacts/transport-probe-stop.json），未动共享ControlMaster、其他进程或旧资产。真实传输根因仍未验证，不能断言磁盘不足或网络故障；4090分支为FIX，local/laptop已验证分支可继续。未自动重试完整复制。

学校原母体日志提供的成本（只读现成数据，无新测）：三种子3000局IL采样93–96秒、50epochs291–292秒，总384–388秒；首次100局VAL378–446秒；RL前200局约4.02–4.39秒/局，已含100次梯度更新。只代表训练早期，不是全流程ETA，正式六场景评测另计。

本机兼容库SHA256：libstdc++.so.6=9ac7e2ec283e4a4a9a1ffdf0a17d688ca90e7f9d020cb8f372af7fa5194618f0；libgcc_s.so.1=bbc0c0723c4ae25324adced7fa6ae6804ddf028fb72c5895312fc3cdba901b2d。

最后一项有界传输诊断：128KiB、fresh连接、IPQoS=none与Compression=yes，15秒截止，实际4.17秒exit0（.artifacts/transport-probe-qos-result.json）。这未定位失败原因或证明完整环境可传输，因此没有扩大或重试大包。资源准入时local可用23.86GiB/load0.47、school可用26.53GiB/load5.15且仅原3个p4母体、laptop可用13.93GiB/load0.15。候选短训按每个seed固定机器、三臂顺序执行；新增school任务只用新versions，原母体目录与环境不更新。
