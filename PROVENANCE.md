# 来源与不可变上游

未从任何旧项目复制代码；两个源码库均直接取自公开上游。所有文件MD5/SHA256列在 third_party/manifest.json；运行前校验。初次git元数据保存在被忽略的.artifacts/upstream-git，正式运行不依赖它。

| 组件 | URL | commit | 许可证 | 获取方式 |
|---|---|---|---|---|
| CrowdNav / SARL | https://github.com/vita-epfl/CrowdNav | 20d678085c06831e658a65b9e20c8bb6f6ecdc10 | MIT | 公开git clone |
| Python-RVO2 | https://github.com/sybrenstuvel/Python-RVO2 | c2c46ba8d59556aa10faf03479293236efea154d | Apache-2.0 | 公开git clone |

SARL论文：Crowd-Robot Interaction: Crowd-aware Robot Navigation with Attention-based Deep Reinforcement Learning，ICRA 2019，https://arxiv.org/abs/1809.08835 。上游实现原样保留query_env=true、81动作、旋转坐标表示、旧人速扫掠口径、超时样本丢弃及终止候选仍自举；不把这些改成内部修正版。

依赖：Python3.10独立venv，禁用用户site，不继承原环境site-packages。requirements.lock固定包括构建工具的版本。Python-RVO2在school的scratch副本构建，原third_party不写入编译产物。
