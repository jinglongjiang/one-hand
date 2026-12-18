# Paper 4：公开 SARL 母体与新学习方法

本库正在建立可复现母体，尚无方法收益结论。`third_party/` 固定上游源码，只通过 `p4/` 调用；不依赖旧项目。公开 commit 复现与论文数值复现是两件事：论文 invisible SARL 报 SR=1.00、CR=0、Time=10.55，同时写 Adam、epsilon 衰减5000、去掉 discomfort；本公开 commit 用 SGD(momentum .9)、衰减4000、discomfort系数 .5。此次保留代码，不追着论文数字调参。

## 环境与首个 smoke

依赖只在学校机下载。需要 Linux x86-64、Python3.10（含ensurepip）、g++、git；现有 Python 仅作为新 venv 的解释器基底，不继承其 site-packages。学校源码由本机 `scripts/sync_to.sh school` 按已提交版本同步到新的 `versions/<commit>`，不更新已运行的 `code`。下面是首次构建实际执行过的路径记录；母体运行期间，禁止在这些原目录再次构建或运行同名smoke。新方法须从sync脚本返回的干净版本目录执行，包与临时文件留在paper4内。

```bash
cd /home/poult/Jasper的文档/paper4/code
P4_PYTHON=/home/poult/anaconda3/envs/jasper_used/bin/python scripts/build_wheels.sh
P4_PYTHON=/home/poult/anaconda3/envs/jasper_used/bin/python P4_ENV=/home/poult/Jasper的文档/paper4/jasper_p4 P4_WHEELHOUSE=/home/poult/Jasper的文档/paper4/dependencies/wheels scripts/build_env.sh
export P4_ENV=/home/poult/Jasper的文档/paper4/jasper_p4
scripts/smoke.sh /home/poult/Jasper的文档/paper4/paper4-q1-runs/smoke-001 school
```

smoke 用同一训练/评测入口做2局IL、2局RL、六场景各2局，只验证工程，不是研究证据。输出目录必须全新；失败保留现场，改用新的 smoke 编号，不覆盖。

## 训练、测试、汇总

正式配置 `configs/sarl.yaml` 固定42/47/48三训练种子；训练5人圆r4、3000局IL/50epochs、10000局RL/每局100batches。仅5人VAL100局，每1000局记录，不以20人数据选模型。最终使用10000局checkpoint。测试6场景×500，场景case0–499对应上游固定测试随机种子1000–1499，各训练种子相同场景配对。

独立入口如下；smoke脚本实际调用同样命令，正式运行将 config 换成 sarl.yaml，并依次指定42/47/48和全新运行目录。

```bash
scripts/train.sh --config configs/smoke.yaml --seed 42 --run-dir /home/poult/Jasper的文档/paper4/paper4-q1-runs/smoke-001/train --machine school
scripts/eval.sh --config configs/smoke.yaml --seed 42 --run-dir /home/poult/Jasper的文档/paper4/paper4-q1-runs/smoke-001/eval --model-dir /home/poult/Jasper的文档/paper4/paper4-q1-runs/smoke-001/train/model --machine school
scripts/collect.sh /home/poult/Jasper的文档/paper4/paper4-q1-runs/smoke-001
```

不要在smoke已生成同名目录后再次独立执行训练/测试例子；这些是smoke内部调用的展开。训练和测试拒绝脏git树；`results/registry.csv` 是明确忽略、只追加的运行账本，schema由代码固定。每次运行保存完整config/依赖lock/git hash/seed/机器/命令/开始结束/exit code；失败也写completion且标FAILED。`cases.jsonl` 含每局结局/路径/停顿/折返量，失败轨迹另存，机制默认UNCLASSIFIED，不把相关性写成根因。

## 必须保留的公开母体语义

- `query_env=true`：候选评估读取模拟器ORCA后继人状态，含行人隐藏目标信息；这不是匀速预测。新方法须与同信息母体比较。
- robot.visible=false 用于IL/RL/测试；81动作含停止；无Top-K、无额外平滑。原始坐标旋转保留。
- time_limit=25，而原环境先在`t>=24`判超时再走终步，记录24.25；不静默改成25秒终点。
- 碰撞检查用旧人速扫掠，而更新用新ORCA动作；终止候选仍自举；训练丢弃超时局。均原样保留并单列诊断，不能当新算法贡献。

当前CPU固定栈不支持CUDA；要求CUDA时明确报错，不默默转CPU。四机微负载筛查及跨机10步核验见PROVENANCE.md；该筛查不是完整训练或跨机闭环等价证据。大包、权重不进git；远端原资产不删除。

## 动作交换原型（收益未验证）

仅改变训练replay生成与标签。`p4/prototypes/action_exchange/run.sh`复用母体train/eval入口，测试时仍为原SARL一步决策。exchange、visited、random_fork三臂配置已保存，用来区分交换分布与单步max标签/普通分叉的作用；强对照不取代公开母体比较。边界、失败结果和成本见docs/prototype-options.md末节。

以下数值检查已实际执行：12项测试通过，独立真实5人环境8505个候选动作对账。audit输出必须是新文件，002已存在，重跑时换新编号。

```bash
cd /home/abc/workspace/paper4-q1
export P4_ENV=/home/abc/workspace/paper4-q1/.artifacts/envs/p4_cpu
source scripts/common.sh
"$P4_ENV/bin/python" -m unittest discover -s tests -p test_action_exchange.py -v
"$P4_ENV/bin/python" -m p4.prototypes.action_exchange.smoke --output /home/abc/workspace/paper4-q1/.artifacts/action-exchange-numerical-smoke-002.json
```

以下入口已在笔记本immutable版本实际跑完；001目录已存在，复现时使用新run编号。训练与评测exit0，但2局RL超时未进入replay，六场景共12局全超时，不能声称方法有效。新增replay到原Trainer的完整路径另由固定5人碰撞fixture测试覆盖。

```bash
cd /home/jasper/temp/paper4/versions/1bf88be558c0255a1d533b6641ed4937bbdf0d71
export P4_ENV=/home/jasper/temp/paper4/envs/p4_cpu
bash p4/prototypes/action_exchange/run.sh train --config configs/action-exchange-smoke.yaml --seed 42 --run-dir /home/jasper/temp/paper4/paper4-q1-runs/action-exchange-smoke-001/train --machine laptop
bash p4/prototypes/action_exchange/run.sh eval --config configs/action-exchange-smoke.yaml --seed 42 --run-dir /home/jasper/temp/paper4/paper4-q1-runs/action-exchange-smoke-001/eval --model-dir /home/jasper/temp/paper4/paper4-q1-runs/action-exchange-smoke-001/train/model --machine laptop
```

未启动动作交换长训或完整6×500评测；数值审计、fixture与小smoke均不替代配对科研证据。
