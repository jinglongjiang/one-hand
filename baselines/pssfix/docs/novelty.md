# 第四篇：候选方向查新与否证清单

核查日期：2026-12-12。负责人委派 A 查新。本文件是查新记录，不是方法已成立或投稿可行性的承诺。

任务依据：/home/abc/temp/paper4-brainstorm/CODEX_YI_TASK.md。已读指定背景、综述、anty_reply、WHY_report 第9节及 round2。编码前已读指定 Claude Ponytail 5.3.2 full。本分工只写本文件；未训练、未改旧代码/环境、未下载权重/数据、未提交 git。

## 1. 裁决先行

**四个原始提法目前均不能作为已通过查新的新算法立项。** 这是对具体提法的判断，不是宣称四个研究领域已经没有空间。母体的失败证据尚未返回；本轮没有取得方法级进展。

| 方向 | 原提法：已做 / 动机在母体不成立 | 尚可验证的精确差分 | 尚不能确认 |
|---|---|---|---|
| D1 打分与执行一致 | **VERIFIED：**原版 SARL 没有 Mamba-VL 的事后 0.3/0.7 平滑；其 query_env=true 分支调用环境单步检查。把平滑后重新打分、补扫掠或加入上一动作状态称为新学习法，不成立。高阶控制、延迟修正已有专门前人。 | 若以后有真实执行延迟/加速度条件，须区别于 KinematicRL 的高阶动作和 DCAC 的延迟 credit assignment，提出其不能覆盖的学习目标；目前冻结母体中没有这项失配。 | 未找到具有当前失败证据、且超过上述先例的单一改动；不能凭“真实电机总有惯性”给当前任务新增环境条件。 |
| D2 误差感知多步价值 | **VERIFIED：**学习预测器、多步规划、规划价值目标在 RGL 论文中已有；按不确定性融合展开长度是 STEVE；按价值敏感性改预测损失是 VaGraM。 | 只保留一个**待诊断问题**：在同一真实首步下，尾部价值误差还是有限规划深度造成错序？须先用母体失败区分。不是给现成方法换名字。 | 未形成超过 RGL/STEVE/VaGraM 的精确新算子。当前 query_env=true 有真实 ORCA 一步信息，不能先声称恒速首步预测是母体根因。 |
| D3 自速解耦 / SE(2) | **VERIFIED：**SARL 已有目标对齐、自车中心表示，使用全部可观测行人的注意力；SE(2) 表示及去 Top-K 不是其新缺口。旧模型自速置零后成功下降，只支持依赖，不支持“自速有害”。 | 在 invisible + holonomic + 无惯性条件下，传入的旧自速可能是可压缩变量；可先逐动作核验是否保持奖励/转移，而不是直接删输入重训。 | 即使成立，也属于状态抽象/不变性，且与用户 VIV 前作可能重叠。此轮未拿到 VIV 正式方法公式核对，**UNVERIFIED**。不能据此授权“新方法”。 |
| D4 潜空间 + 安全 critic | **VERIFIED：**无解码潜模型/终端价值已有 TD-MPC 系列；瓶颈安全 Bellman 已有 RCRL；世界模型 + 双 critic + Lagrangian 已有 SafeDreamer。把三者拼合不自动产生新算法。 | 只有能明确证明现有模型丢失了某项决定可达安全性的状态、并给出区别于通用可达性和隐模型的新学习约束，才值得实现。当前没有该证据。 | 在没有精确差分和母体失败证据前，连续差速 + 世界模型大工程的收益、成本和新颖性均未验证。 |

科学命题：“原四个提法本身已构成公开方法没有的新算法贡献”——**REFUTED**。主研究决策：**HOLD**（只针对新方法立项）；等待本轮已授权的公开 SARL 失败分类和原始轨迹，成本是读取正在构建的母体复现产物，不另外开训练。公开母体建设和原样复现不受此判断阻塞。

## 2. 母体源码事实：不能从内部实现直接搬动机

此次通过 GitHub API 解析 commit，再用固定 commit 的 raw 源码读取核心分支。以下是源码核验，**不是运行复现**。

### SARL / CrowdNav

公开来源：vita-epfl/CrowdNav，commit 20d678085c06831e658a65b9e20c8bb6f6ecdc10，MIT。论文为 [Crowd-Robot Interaction（ICRA 2019）](https://arxiv.org/abs/1809.08835)。

- `cadrl.py:187–222`：`rotate` 将位置移到机器人中心、轴旋转到目标方向；机器人和行人速度也旋转。因而“新加 SE(2) 不变坐标”不够形成差分。[固定源码](https://github.com/vita-epfl/CrowdNav/blob/20d678085c06831e658a65b9e20c8bb6f6ecdc10/crowd_nav/policy/cadrl.py#L187)
- `sarl.py:28–64`：全体输入行人的特征、全局均值和注意力聚合，没有 Mamba-VL 的 TTC Top-5 裁剪。[固定源码](https://github.com/vita-epfl/CrowdNav/blob/20d678085c06831e658a65b9e20c8bb6f6ecdc10/crowd_nav/policy/sarl.py#L28)
- `multi_human_rl.py:35–52`：query_env=true 调 `env.onestep_lookahead`，false 才用恒速人外推和本地 `compute_reward`。**必须区分分支**，不能笼统说“所有 SARL 都只查终点”或“所有 SARL 都用扫掠打分”。[固定源码](https://github.com/vita-epfl/CrowdNav/blob/20d678085c06831e658a65b9e20c8bb6f6ecdc10/crowd_nav/policy/multi_human_rl.py#L35)
- `crowd_sim.py:314–345`：环境 lookahead 调 step(update=False)，碰撞净距用相对运动线段到原点的最短距离；不是仅检查动作终点。这里扫掠用当前 `human.vx/vy`，环境下一位置又来自刚算的 human action；该口径细节应由 B 保留并核对，不能擅改后仍称原样母体。[固定源码](https://github.com/vita-epfl/CrowdNav/blob/20d678085c06831e658a65b9e20c8bb6f6ecdc10/crowd_sim/envs/crowd_sim.py#L314)

### RGL：论文和公开 trainer 有实质差别

公开来源：ChanganVR/RelationalGraphLearning，commit 8e87aa5ed8221efd688f8e6857ba4c38637bf6e1。GitHub API 未给出许可证字段；代码存在不等于任意再分发许可已核清。

- [论文 III-C/D、算法1](https://arxiv.org/html/1909.13165v3)：定义 d 步规划，算法1第11行写多步规划值作为 bootstrap 目标；论文明确 IROS 2020。**“规划进入学习”已经被提出。**
- [`model_predictive_rl.py:222–227,271–300`](https://github.com/ChanganVR/RelationalGraphLearning/blob/8e87aa5ed8221efd688f8e6857ba4c38637bf6e1/crowd_nav/policy/model_predictive_rl.py#L271)：实际选动作递归调用 `V_planning`，含当前 V 与递归 return 的深度加权。
- [`trainer.py:118–146`](https://github.com/ChanganVR/RelationalGraphLearning/blob/8e87aa5ed8221efd688f8e6857ba4c38637bf6e1/crowd_nav/utils/trainer.py#L118)：价值目标实际是 `rewards + gamma_bar * target_model(next_states)`；预测器以真实下一人状态做监督。这里没有调用 `V_planning`。因此照论文补实现，最多是实现/复现差分，不是原创多步价值方法。

## 3. D1 的三个最近直接先例

### 3.1 KinematicRL — T-ASE 录用（2026）

**VERIFIED：**作者 arXiv 页注明 T-ASE accepted，正文提出高阶控制误差分析、二阶差速动作、随机 iLQR 预训练和 PPO；代码已公开。不要继续沿用旧材料“代码未见”的状态。当前核实到录用声明，未独立核验最终卷页或 JCR 分区。[论文全文](https://arxiv.org/html/2606.12042v1)

源码 Mr-Wonderfool/KinematicRL，commit aa0652be24ca45197a858a154536aae1b296a692：

- [`differential_drive_model.py:158–197`](https://github.com/Mr-Wonderfool/KinematicRL/blob/aa0652be24ca45197a858a154536aae1b296a692/crowd_sim/models/differential_drive/differential_drive_model.py#L158)：二阶状态积分，最后两维导数由输入给出；不是事后滤波。
- [`kinematicRL.py:6,34,150–184`](https://github.com/Mr-Wonderfool/KinematicRL/blob/aa0652be24ca45197a858a154536aae1b296a692/crowd_nav/algorithms/kinematicrl/kinematicRL.py#L150)：PPO 主体及两方向高斯 KL 模仿目标分支。
- [`trainer.py:119–200`](https://github.com/Mr-Wonderfool/KinematicRL/blob/aa0652be24ca45197a858a154536aae1b296a692/crowd_nav/trainer/trainer.py#L119)：BC/DAgger 后 RL。

排除的提法：把加速度动作、执行可行性及从控制器预训练单独声称为新点。未排除：另一个明确不同的学习偏差校正算法，但本任务尚未提出。

### 3.2 DWA-RL — ICRA 2021

**VERIFIED：**以动态可行速度窗为 RL 动作基础，面向移动障碍，已发表且有公开代码。[IEEE 论文](https://ieeexplore.ieee.org/document/9561462/)

源码 NithishkumarS/DWA-RL，commit 1ae5ea51722cb563ed31af90cc1e85602eaa2278：[`dwa.py:22–36`](https://github.com/NithishkumarS/DWA-RL/blob/1ae5ea51722cb563ed31af90cc1e85602eaa2278/openai_ros/openai_ros/src/openai_ros/task_envs/turtlebot2/dwa.py#L22) 按当前速度、加速度和 dt 构造动态窗；`turtlebot2_maze.py` 的 `_set_action` 接收离散动作编号。本轮未运行 ROS/Gazebo，不宣称完整复现。

排除的提法：只把动作集合改成动态窗，或声称首次学习动力学可行动作。

### 3.3 Reinforcement Learning with Random Delays / DCAC — ICLR 2021

**VERIFIED：**通过延迟环境的轨迹重采样构建多步价值估计，不只是控制器补偿。[论文](https://arxiv.org/abs/2010.02966)

源码 rmst/rlrd，commit dd4f71516543d9886f9ad5287c5fe5eca466f3b3：[`dcac.py:66–142`](https://github.com/rmst/rlrd/blob/dd4f71516543d9886f9ad5287c5fe5eca466f3b3/rlrd/dcac.py#L66) 由观测/动作延迟计算有效多步长度并倒序构造 value target。仓库简介写 ICLR 2020，与论文页面 ICLR 2021 不一致；发表年份以论文为准。

最低成本否证 D1：直接记录公开母体的评估动作与执行动作。若同路径无后处理失配，旧项目“平滑导致一半碰撞”不能作为该母体的 D1 立项证据。未运行这项诊断。

## 4. D2 的四个已发表直接先例 + MVE

### 4.1 RGL — IROS 2020

已核事实见第2节。多步学习预测、动作裁剪、规划值作为训练目标均有论文先例；代码目标却是单步，必须同时报告。加历史、加深搜索或补齐算法1，不能独自成为第四篇新算法。

### 4.2 STEVE — NeurIPS 2018

**VERIFIED：**对每个样本、多个 rollout 长度的 value target 按模型/奖励/价值估计的不确定性加权。arXiv journal-ref 的年份写法不稳妥，正式 [NeurIPS 页面](https://proceedings.neurips.cc/paper_files/paper/2018/hash/f02208a057804ee16ac72ff4d3cec53b-Abstract.html) 明确为2018。

作者链接的代码已被主分支移除，但历史 commit 可读：tensorflow/models，5eb294f84bd3f415b548980e69fee63db1f6f1df。该目录 README 明确是论文实现，并注明 TF1/Python2、无维护。[`valuerl.py:102–119`](https://github.com/tensorflow/models/blob/5eb294f84bd3f415b548980e69fee63db1f6f1df/research/steve/valuerl.py#L102) 有 STEVE、lambda-return、MVE 分支；[`263–276`](https://github.com/tensorflow/models/blob/5eb294f84bd3f415b548980e69fee63db1f6f1df/research/steve/valuerl.py#L263) 有目标方差/协方差权重及归一化。

排除的提法：“人群预测不确定时缩短展开，可信时展开更长”作为独立新算法。换成 GNN 人群模型并不消除这个重合。

### 4.3 Iterative Value-Aware Model Learning — NeurIPS 2018

**VERIFIED（论文）；UNVERIFIED（官方可用代码）：**模型损失依据当前价值/规划任务，不只依据下一状态重建误差。[正式论文](https://proceedings.neurips.cc/paper/2018/hash/7a2347d96752880e3d58d72e9813cc14-Abstract.html)

此次未核到作者官方可运行实现，不把第三方同名文件算官方复现。它足以排除“首次让预测误差关注价值”这一主张。

### 4.4 VaGraM — ICLR 2022

**VERIFIED：**用价值函数梯度给状态预测误差加权，并讨论直接 VAML 的优化/覆盖问题。[正式论文 PDF](https://openreview.net/pdf?id=4-D6CZkRXxI)

源码 pairlab/vagram，commit cc7e2e4d280282abfac6bd77dd273c8000ea27a1：[`vaml_mlp.py:279–365`](https://github.com/pairlab/vagram/blob/cc7e2e4d280282abfac6bd77dd273c8000ea27a1/mbrl/models/vaml_mlp.py#L279) 对下一观测求价值梯度；`use_scaling` 分支以梯度逐维缩放模型误差；还保留 Taylor VAML 和可选 MSE 项。不能把“最影响决策的行人预测更重要”一句话当作相对于它的新损失。

### 4.5 MVE（补充基础，不冒充已核实顶会发表）

**VERIFIED：**[Model-Based Value Estimation for Efficient Model-Free RL](https://arxiv.org/abs/1803.00101) 使用固定深度模型 rollout 构造价值目标；公开仓库 vlad17/mve，commit 19835bba87a2e5abc9bca653d011bf2eed68dd62 存在。此次只核仓库结构，没有读完 MVE learner，也没有独立核实正式发表场所，标 **UNVERIFIED（源码细节/场所）**。STEVE 的已核官方代码已包含 MVE 目标分支。

最低成本否证 D2：在训练分布的失败状态上固定真实首步，记录单步 V 排序与有限深度真实转移回报排序；区分“第一步模型错”“尾部 V 错”“动作裁剪遗漏”。先测试 RGL 式现成规划是否足以解释/修复。若收益全由现成加深搜索得到，或误差感知目标只是 STEVE 替换，不支持新算法。任何20人冻结测试不得拿来选择深度或权重。

## 5. D3 的三个直接先例

### 5.1 SARL — ICRA 2019

目标中心坐标和全人注意力的源码已在第2节核实。这是最直接的否证，优先级高于“Transformer 已有人做”等外围查新。

### 5.2 SO(2)-Equivariant Reinforcement Learning — ICLR 2022

**VERIFIED：**价值不变性与策略等变性已有专门 actor-critic 方法。[作者页](https://www.dianwang.io/equi_rl_page/)、[论文](https://arxiv.org/abs/2203.04439)

源码 pointW/equi_rl，commit 59415aefade507ef635af26ec0fee08dfc166e27：[`equivariant_sac_net.py:385–450`](https://github.com/pointW/equi_rl/blob/59415aefade507ef635af26ec0fee08dfc166e27/networks/equivariant_sac_net.py#L385) 以 SO(2) 表示构建 critic/actor，critic 输出 trivial representation。这不是人群算法，但足以排除“对 critic 施加几何不变性本身首次提出”。

### 5.3 Deep Bisimulation for Control — ICLR 2021

**VERIFIED：**按奖励及转移的行为等价性学习去除任务无关变量的表示。[论文](https://arxiv.org/abs/2006.10742)

源码 facebookresearch/deep_bisim4control，commit 5967b6d0ccfc1032837cbe542f7bc5a96dc02cbb：[`agent/bisim_agent.py:228–240`](https://github.com/facebookresearch/deep_bisim4control/blob/5967b6d0ccfc1032837cbe542f7bc5a96dc02cbb/agent/bisim_agent.py#L228) 的表示距离目标由 reward distance + discounted transition distance 构成。故“证明旧自速不影响环境，所以训练其不变性”要说明比精确状态抽象/双模拟多了什么。

附带最近的结构先例：[Dueling Network Architectures（ICML2016）](https://proceedings.mlr.press/v48/wangf16.html) 已分离 V 与 action advantage；本轮未核其官方源码。简单 `V(exogenous state)+A(state,action)` 不能仅靠分解式声称新颖。

最低成本否证 D3：在 invisible、holonomic、无惯性环境固定几何/行人/动作，只改变 incoming robot velocity，核对所有候选的环境转移和奖励是否相同。若不同，所谓因果冗余前提就错；若相同但模型动作不变，则没有所称失效；即使模型有敏感性，也仍需与已有状态抽象及用户 VIV 方法划清差分。**测试时强行置零造成 OOD 性能下降不构成上述证明。**

## 6. D4 的三个已发表直接先例

### 6.1 TD-MPC / TD-MPC2 — ICML2022 / ICLR2024

**VERIFIED：**潜空间动力学、奖励和终端价值共同训练，短视界潜空间规划；无解码世界模型并非新概念。[TD-MPC正式页](https://proceedings.mlr.press/v162/hansen22a.html)、[TD-MPC2论文](https://arxiv.org/abs/2310.16828)

源码 nicklashansen/tdmpc2，commit 332f19e4aba4bffe2dc736f45ea7f7bdc585903a：[`tdmpc2.py:125–136`](https://github.com/nicklashansen/tdmpc2/blob/332f19e4aba4bffe2dc736f45ea7f7bdc585903a/tdmpc2/tdmpc2.py#L125) 累积模型奖励并接终端 Q；[`262–303`](https://github.com/nicklashansen/tdmpc2/blob/332f19e4aba4bffe2dc736f45ea7f7bdc585903a/tdmpc2/tdmpc2.py#L262) 联合 consistency、reward、value 等损失。当前 commit 含后续 episodic 支持，不能当作2024原始结果版本已复现。

### 6.2 Reachability Constrained RL — ICML2022

**VERIFIED：**以安全值函数表示长期最坏约束并参与约束策略学习，不只是后置安全盾。[正式论文](https://proceedings.mlr.press/v162/yu22d/yu22d.pdf)

源码 mahaitongdae/Reachability_Constrained_RL，commit 83993a775081359275bae6dc77b28b0deb5bb499：[`learners/sac.py:96–103`](https://github.com/mahaitongdae/Reachability_Constrained_RL/blob/83993a775081359275bae6dc77b28b0deb5bb499/learners/sac.py#L96) 的 feasibility 分支为 `(1-gamma)*cost + gamma*max(cost,next_Qc)`，终点取当前 cost。把约束换符号得到 min-clearance 形式，不是新 Bellman 算子。

### 6.3 SafeDreamer — ICLR2024

**VERIFIED：**世界模型内的安全规划、reward/cost critic 与 Lagrangian 联合机制已有公开算法。[会议论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/ece182f93af26c64187ba3f7dfd4309a-Paper-Conference.pdf)

源码 PKU-Alignment/SafeDreamer，commit 529221f02b54d5093e304d877eb2aaf6da63a9ff：[`behaviors.py:39–54`](https://github.com/PKU-Alignment/SafeDreamer/blob/529221f02b54d5093e304d877eb2aaf6da63a9ff/SafeDreamer/behaviors.py#L39) 建立 reward 和 cost critics；[`232–259`](https://github.com/PKU-Alignment/SafeDreamer/blob/529221f02b54d5093e304d877eb2aaf6da63a9ff/SafeDreamer/behaviors.py#L232) imagined rollouts 后按回报/代价/Lagrangian 选择轨迹。不能用“有双 critic 的安全世界模型”泛称为第四篇独有。

另有直接人群近邻 **Uncertainty-Calibrated Hamilton-Jacobi Value Learning for Safe Crowd Navigation（RA-L2026）**。作者实验室页已核到预测 + 学到的 HJ 可达性 + 共形校准 + MPC 的描述；全文和官方代码未核到，标 **UNVERIFIED（细节/代码）**，不能当成已完整排除的先例。[作者来源](https://robotai.kw.ac.kr/)

最低成本否证 D4：先在母体失败状态查是否有提前多步的可逃路径；若简单现成规划能完成，不能据“最后一步无安全动作”推导必须世界模型。若确有潜表示的安全混叠，则需展示相同潜表示对应不同可达安全结果；没有这一观察，不应从组成模块反推故障。

## 7. 给负责人的可执行建议

1. 原样公开母体复现可以继续；query_env、碰撞口径、可见性及原预算要明写。不要先弱化母体再制造“预测修复”收益。
2. 目前应保留的不是某个已命名新算法，而是 **D2 的尾部价值错序诊断**：它在真实一步信息下仍可能成立，并可用既有母体轨迹核验。若连现成多步规划也不能区分故障，再由故障推导精确学习变化。
3. 不建议现在把 D1+ D4 拼成大工程。不得把“未找到完全同名论文”当通过，也不因单条近邻自动封死整个领域；封存的是上述已重合的提法。
4. 本轮没有达到“一个精确差分已获科学 GO”。若母体失败分类返回后依然只能提出 RGL/STEVE/RCRL 的直接套用，应如实提交“未找到合格原型依据”，而不是为交付凑方法。

## 8. 核验范围和缺项

已核：每方向至少三个已发表/作者注明录用的主要近邻；上述固定 commit 的核心实现；RGL 论文/代码目标不一致；KinematicRL 和 DWA-RL 实际已有公开代码；STEVE 官方历史源码仍可访问。在线读取均为小型文本/源码，未落盘第三方代码。

未核：所有领域穷尽查新、期刊最终分区、完整母体运行复现、各论文全部训练脚本、所有算法现行环境可构建性、VIV 正式贡献边界。网页 OpenReview forum 曾触发验证页，改用可读的官方 PDF/作者页，未把验证页当全文。MVE、IterVAML、HJ crowd 的缺项分别保留在对应条目。

没有做：原型训练、外部基线训练、旧项目修复、论文文字修改。风险：所列新算法空间仍是未验证问题，不能向用户表述为已找到一区方向。

## 9. 追加：P1/P2 独立审核与 VIV 前作边界

2026-12-12；审核对象：/home/abc/workspace/paper4-q1/docs/prototype-options.md，读取时 SHA256 为 3af1c349fe4238048c7e2e00f5d91f22cd02a17f3c7204a120b764ff7f12037e。本节补足第1/5节尚未核实的 VIV 边界；不改写前面的历史核查状态。

### P1：作为第四篇独立方法，KILL

**原始材料已经证实重合，不再是“可能重合”。** 本次只读了前作原稿和实际实现，没有运行旧代码，也没有重新审计其历史数字。

原稿：

/home/abc/workspace/viv_letter_fcs/VIV_letter_FCS.txt

SHA256：c9484d1ca4570837ca6ba8a1bb9755f6c2ec172633340f050a354fe1dbb6a97f。

- 第43、65–70行：明确指出候选动作写入后继状态的机器人自速，价值网络可能通过这个通道形成动作先验。
- 第72–76行：方法就是投影 `V(s_hat(a)) -> V(Pi s_hat(a))`，Pi 删除机器人自己的 vx、vy，保留人速度及传播后位置。
- 第124–147行：原稿已包含置零、固定向前、随机替换自速的机制干预；第149行限定非完整动力学边界。

原实现：

/home/abc/temp/repro2/bidrun/viv/crowd_nav/policy/sarl.py

SHA256：4cb21f33b9467be0eb253e9efb46e5283de75d22d73b9210b4db0c0a3c54ecf9。第13–16行缩减输入维度；第50–51行实际删除旋转输入的第4、5列；第99–115行由 `value_input=invariant` 开启，并要求 holonomic。

**精确裁决：**P1 的一致性正则与 VIV 的硬投影不是逐行相同实现；但二者针对相同自速通道、同一条件等价性和同一价值不变目标。P1尚未给出硬投影不能处理、而软约束能解决的新问题，更没有独立于 VIV 的算法性质。仅将硬约束换成正则损失或将20人训练改成5人训练，不足以另立第四篇。

命题“P1目前具有区别于用户 VIV 前作的独立贡献”：**REFUTED**。主决策 **KILL** 当前P1提法。允许将这项等价性作为母体诊断知识，不开P1新训练，也不据此继续旧VIV任务。

### P2：排序监督已有直接先例，当前缺算法差分

P2不是被一个标题相似的论文直接判成逐式重复，而是其现有说明还停留在通用 rollout policy improvement 加辅助 ranking loss：

1. **VERIFIED：分类式策略迭代早已由同状态、各动作的 rollout 回报构造动作优劣监督，并分析按 action-value regret 加权的分类损失。**P2的“两个候选接同一后续策略、比较延续回报”与这个数据构造直接相邻。作者原始工作为 [Analysis of Classification-based Policy Iteration Algorithms（JMLR2016）](https://jmlr.org/papers/v17/10-364.html)；[Direct Policy Iteration with Demonstrations（IJCAI2015）算法1](https://ijcai.org/proceedings/2015/476) 明写逐状态逐动作 rollout 后提取改进监督。本轮未复现其代码。
2. **VERIFIED：DQfD已经把TD回归与动作大间隔排序/分类约束联合。**其正例由专家给出，P2由延续回报给出，两者监督来源不同，不能说完全相同；但“价值回归增加成对优劣约束”不是新的训练范式。[Deep Q-learning from Demonstrations（AAAI2018）](https://ojs.aaai.org/index.php/AAAI/article/download/11757/11616)
3. **VERIFIED（预印本和作者伪代码）：RankQ直接在TD目标之外加入多项成对动作排序。**作者页的实现使用 `softplus(q_neg-q_pos)`；正负例来自成功/失败轨迹和动作噪声、随机、置换，不是P2的真实候选延续回报。它不能证明P2逐式重复，却是必须区分的最近先例。[RankQ v4](https://arxiv.org/abs/2605.11151)、[作者方法与伪代码](https://horizonrobotics.github.io/gail/rankq/)。当前页面未声明已发表场所；本轮不将其算已发表顶会，也未找到/核对完整训练仓库。
4. RGL的规划值训练、MVE/STEVE的展开目标已在第4节核实。若P2最终只是把新采样的真实/模拟转移加入价值回归，差分将退化为 Dyna/额外采样；若只换成ranking loss，也必须超出上述已有损失设计。

**当前欠缺的不是一个名字，而是四件具体事：**(a) 母体中排除终止错误后的系统性排序故障；(b) 标准等预算回归不能修复的证据；(c) 关于选择哪些候选/如何生成可靠排序标签的精确新规则，而不只是“取top2”；(d) 相对于已有分类式策略迭代、ranking critic目标的算法性质或受控闭环优势。额外 rollout 预算必须计入，不能把更多交互数据带来的改善归功于损失。

命题“P2当前文字已定义一个足以区别前人的新算法”：**REFUTED**。主决策 **HOLD** P2 的机制诊断；等待母体训练分布失败中的真实排序/延续回报证据，获取成本是既定失败分析中的少量开发状态分叉评估，尚未运行。**不是批准P2原型训练，也不是要求为这个弱提法无限查新。**

## 10. 第8节授权更新后的两个可实现原型（2026-12-12）

本节依据任务书新增第8节：不等母体训完，允许并行实现和做 smoke。前面“先等完整母体再实现”的工作顺序被本节覆盖；P1/VIV 的贡献重合结论不变。下面给的是可以被实验否证的具体学习改动，不是已经证明的一区贡献。没有把源代码疑点当作已经出现且频繁的失败。

### 10.1 集合首达事件 critic：由 C 实现

**具体假设。** SARL 把整个人群压成一个归一化 attention 汇总后，拟合一个标量回报。这个标量没有显式区分“到达概率降低”“撞到不同人”“长期不适成本”。5人训练向20人迁移时，多个人共同构成的失败质量是否被错误压缩，尚待母体与原型验证；不能仅凭 attention 归一化公式说它必然失败。

**只改一个学习表示/目标。** 保留公开 SARL 的 pair encoder、全人 attention、动作集合和测试时一步选动作。学习一个随人数变化的折扣首达事件分布

`p(s) = [g(s), c_1(s), ..., c_N(s), z(s)]`，`sum(p)=1`，每项非负。

其中 g 是折扣后的首次到达质量，c_i 是首次碰撞归于行人 i 的折扣质量，z 接收折扣损失/未吸收的剩余质量；另学不适回报 d≤0。标量输出仍为

`V(s) = g(s) + collision_penalty * sum_i c_i(s) + d(s)`。

本母体 collision_penalty=-0.25，但实现应读配置，而非假定所有母体相同。折扣使用原 `gamma_bar = gamma ** (dt * v_pref)`。

- 非终止：`p_target = gamma_bar*p_target_net(s_next) + (1-gamma_bar)*e_z`；`d_target = r_discomfort + gamma_bar*d_target_net(s_next)`。
- 到达终止：p_target=e_goal，d_target=0。
- 碰撞终止：p_target 的质量分到该步按**原环境扫掠口径**实际碰到的行人，d_target=0。多接触者均分，避免数组里的第一个编号成为伪标签；标量总回报仍等于原碰撞惩罚。
- 超时整局仍按母体规则丢弃，不借机加 tb；IL 使用同轨迹的上述分量 MC 回报。所有分量跟随同一个行为策略，不能让各头各自取 max 后再相加。
- 网络用共享逐人 cause scorer，goal/null 全局 logits，与逐人 logits 共同归一；人数变化不增加独立参数。分布交叉熵加 d 回归是此原型的新学习目标，不能同时暗改奖励、终止或测试动作过滤。

**三个直接近邻及实际差分。**

1. **HRA，NeurIPS2017，VERIFIED 论文与官方核心代码。**[论文](https://proceedings.neurips.cc/paper_files/paper/2017/file/1264a061d82a2edae1574b07249800d6-Paper.pdf)。Maluuba/hra commit `f052da08c45f524fb44a61b1b389648d10b4281d`，[`dqn/ai.py:42–43`](https://github.com/Maluuba/hra/blob/f052da08c45f524fb44a61b1b389648d10b4281d/dqn/ai.py#L42) 为每个固定 reward 维度建独立网络；58–62对每头分别 max/mean 自举；76–88分别训练；110–114相加择动作。HRA已经做“拆奖励分别学价值”。本原型不能声称首次分解；拟推进的是**同一策略下、人数可变的首撞原因集合测度及其折扣质量守恒**，不是固定多头各自最优Q之和。
2. **Successor Features，NeurIPS2017，VERIFIED 论文；原版官方代码本轮 UNVERIFIED。**[正式论文](https://proceedings.neurips.cc/paper_files/paper/2017/file/350db081a661525235354dd3e19b8c05-Paper.pdf)。回报可由未来特征期望与奖励权重点积重构是已有基础。当前目标在数学上属于这个大框架，不能把线性重构等式当成新理论；待验证差分是固定 reward feature 向可变实体事件空间扩展、概率质量约束和人数迁移效果。
3. **DeepHit，AAAI2018，VERIFIED 论文与作者代码。**[正式论文](https://ojs.aaai.org/index.php/AAAI/article/download/11842/11701)。chl8856/DeepHit commit `ecd4e5743e018fa43779ed4a0a0697c8d5ebfe5a`，[`class_DeepHit.py:94–103`](https://github.com/chl8856/DeepHit/blob/ecd4e5743e018fa43779ed4a0a0697c8d5ebfe5a/class_DeepHit.py#L94) 为固定事件数建 cause-specific 子网，输出固定 K×时间 bins softmax；116/131起为生存似然及排序损失，没有策略 Bellman 递推。首次风险/竞争风险建模不是我们的新概念；原型将事件字母表绑定到可置换的人群集合，并在同一策略下递推，未使用 DeepHit 的跨样本排序目标。

**最小否证与强对照。** 先验证逐人重排后 cause 同步重排、标量不变；任意一条已终止轨迹分量重构等于原 MC 回报；分量 TD 重构等于原标量 TD；多接触标签不随数组顺序改变。随后比较固定 goal/collision/discomfort 三头以及同参数量标量网络：若可变逐人事件监督没有额外作用，不能把一般多任务/分类损失收益称为集合方法贡献。最终仍要求完整六场景、三种子稳定胜过公开母体，报告碰撞、超时、效率及计算成本。

**裁决。**“此方案已经证明了人数迁移根因及收益”：**INCONCLUSIVE**；“有可实现且区别于直接HRA/DeepHit搬用的精确对象”：**SUPPORTED（设计层面）**。主决策 **GO** 实现/数值 smoke；一区新颖性与效果尚未成立。

### 10.2 同时间汇合的动作交换 replay：由 D 做数值原型

**具体假设。** 公开 SARL 只训练实际访问状态，而每次决策访问81个动作后的状态。交换局部动作顺序，可产生原轨迹未覆盖的相邻决策状态，并在同一时间重新汇合；它是否比同预算随机分叉更有用，尚未证明。训练仍仅使用5人圆形环境。

**几何构造。** 在 invisible、holonomic 条件下，保留整组人状态时间片 `H_t,...,H_{t+3}`，比较机器人动作 `(a,b,c)` 与 `(b,a,c)`。a、b必须在读取后两步未来人流之前选择；初版从原81动作网格用独立随机数取样，c固定停止。未提前终止时，两分支第3步的位置、自速、朝向、人状态和时间一致。共同末动作 c 是必要条件：只交换 a、b 后位置相同而自速不同，不能宣称完整状态已汇合。这里没有删除/置零价值输入，不是VIV。

**本轮撤回的初始 target。** 初案 `max_sigma[sum_j gamma_bar^j r_sigma,j + gamma_bar^3 V(s_merge)]` 若先看完整未来人流再选分支，会把 `E[max R]` 当成 `max E[R]`。ORCA给定私有目标虽确定，SARL输入没有这些目标；因此这不是“没有学模型就没有偏差”。本轮负责人指出该问题后，A明确撤回将此 target 直接用于正式学习的提议，保留记录。

**冻结合法的最小版本。** 交换仅用于生成反事实状态，不用全段未来回报的事后 max 作为标签。每个仍未终止的生成状态 z，使用与母体 query_env=true 相同的一步信息，在线重算

`y(z)=max_u [ r(z,u,H_next) + gamma_bar*(1-done_u)*V_target(z_next(u)) ]`。

奖励、done必须复制原环境语义：旧人速扫掠、超时优先级、目标半径均不换成“更合理”的版本。每个查询只读取其下一时间片；不能用 H_{t+2} 给 t 时刻选择采样动作。早碰/早达分支保留真实终止转移，不能整对丢弃或只留下安全分支；只有未提前终止的分支才能参与同终态核验。测试仍运行原一步 SARL，不部署交换规划器。训练状态一阶完整动作 backup 本身是已知模型式价值迭代；此原型的候选贡献仅在**保持时间与人群联合转移、可验证汇合的 replay 分布构造**，不是新 Bellman 定理。

**最近工作与源码核验。**

1. **CoDA，NeurIPS2020，VERIFIED。**[正式页](https://papers.nips.cc/paper/2020/hash/294e09f267683c7ddc6cc5134a7e68a8-Abstract.html)。spitis/mrl commit `97b3b638d338473ee5e2c12ed5b6a58a0ae9e095`，[`coda_generic.py:110–140`](https://github.com/spitis/mrl/blob/97b3b638d338473ee5e2c12ed5b6a58a0ae9e095/experiments/coda/coda_generic.py#L110) 在不同转移之间交换共同独立连通分量。它已覆盖因果合法数据增强的大框架。本原型不拆开相互影响的行人、不交换跨局人状态，而生成同一联合人流下保持时间/终态的机器人路径对；这些具体限制是否带来收益必须对照，不能仅靠术语区别。
2. **CAIAC，ICML2024，VERIFIED 作者论文入口与核心代码。**[作者代码/论文入口](https://github.com/martius-lab/caiac)。commit `2c2a12f79f9e88fa1d46aa48112ef464408f83ac`，[`replay_buffer.py:387–428`](https://github.com/martius-lab/caiac/blob/2c2a12f79f9e88fa1d46aa48112ef464408f83ac/causal_slr/rl_training/replay_buffer.py#L387) 交换不受控制的对象，并结合当前/未来mask恢复会受影响的项；40–63合并普通、counterfactual与Dyna数据。本原型不学习因果mask，也不能声称首次利用动作独立因素；其候选差分是解析机器人运动的同时间路径交换，而不是对象替换。
3. **DiffStitch，ICML2024，VERIFIED。**[正式页](https://proceedings.mlr.press/v235/li24bf.html)。guangheli12/DiffStitch commit `084c222baf3c2e461790abe82b73ebd786cde75a`，[`scripts/buffer_utils.py:60–80`](https://github.com/guangheli12/DiffStitch/blob/084c222baf3c2e461790abe82b73ebd786cde75a/scripts/buffer_utils.py#L60) 用 diffusion 生成状态并按相似性选择连接，185–215用学到的动力学偏差过滤。原型只利用解析相等终态，不生成跨轨迹状态桥或训练动力学模型。
4. **LIFT，ICML2026，VERIFIED 正式发表与核心代码。**[正式页](https://proceedings.mlr.press/v306/schmahling26a.html)。HS-Kempten/lift commit `e78b5963810a46a059e7f66b2524f6b72803dab1`，[`lift/policy_augmentations.py:42–53`](https://github.com/HS-Kempten/lift/blob/e78b5963810a46a059e7f66b2524f6b72803dab1/lift/policy_augmentations.py#L42) 累加后续动作寻找shortcut；117–128把多个动作之和压成一个 `interval=1` 转移。这种时间压缩不能原样用于动态人流。原型明确保留每个时间片和每次扫掠，而非把若干步压成一步。LIFT已经研究“利用几何结构改进轨迹数据”，不得泛称首次。

另核到 [Hindsight Learning for Exo-MDPs（ICML2023）](https://proceedings.mlr.press/v202/sinclair23a.html)：复用外源轨迹推演反事实已有先例，且该文讨论 hindsight optimism。本轮未核其完整官方源码，标 UNVERIFIED（代码）。[Relative Value Learning（2026预印本）](https://arxiv.org/html/2607.21120v1) 已给出成对Bellman算子，因此本原型不转向“纯相对价值损失”换名。

**最便宜的否证。** (a) 真实5人短片段中两分支终态无法按上述条件一致，则几何/环境实现失败；(b) 反事实每步与独立真实环境重放的reward/done不同，则不能开训；(c) 2种隐藏未来、2个候选的玩具例必须显示旧事后max的乐观偏差，并证明新版没有使用跨步未来选择root动作；(d) 早碰/早达不得被静默筛掉；(e) 报告交换产生的新状态数、非零奖励差异及有效样本比例，不以“造出了数据”当有效导航证据。

**必须区分的简单解释。** 首先冻结“只对原来实际访问的状态使用完全相同的一步max backup”对照：新目标比母体的实际行为TD更强，单凭赢母体不能归因于交换。再比较同预算随机/普通分叉的Dyna、普通3步TD、只在线刷新旧缓存targets、同预算更多更新/样本。所有臂使用相同target网络刷新、terminal mask、更新次数和人流信息；额外解析转移/网络查询也记账。若真实状态max backup、随机分叉或target刷新即可复现全部收益，动作交换不构成独立贡献；若所有交换仅产生相同奖励/无新增覆盖，当前方案应停投。注意把宏回报target换为合法单步backup后，方法新颖性比初始叙述更窄，不能沿用原先宏算子的理论卖点。

**裁决。**“已得到新方法收益”：**INCONCLUSIVE**；“初始事后max target无偏”：**REFUTED**。主决策 **GO** 合法版本的数值原型和同路径 smoke；是否值得全训由有效样本、正确性及后续配对收益决定，不用缺失的母体频率伪装为已验证动机。

### 10.3 本轮边界

只追加本文、阅读公开论文/小型源码及本地只读代码；未训练、未修改学校正在跑的母体目录、未修改旧项目、未提交。GitHub API额度用尽后改用固定commit raw文本/git ls-remote，没有下载仓库/权重。两个方向都没有全球穷尽查新或已通过一区投稿价值的保证；给C/D的是具体可失败的实验对象，后续必须以公开母体逐种子闭环结果裁决。
