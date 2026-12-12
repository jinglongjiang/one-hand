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
