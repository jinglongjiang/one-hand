# 六场景共享评测入口

`p4.evaluation.run_scenes(config, make_episode, on_scene=None)` 是策略无关的 Python 入口；它不创建策略、模拟器，也不改变策略得到的信息。调用方须事先核验训练来源与完整冻结合同，并提供一个适配器：`make_episode(scene)` 每场调用一次，返回 `episode(case_id)`；后者必须执行该场景的实际指定 case 并返回 `scene`、`case_id`、`outcome`、`time`、`path_length`。逐局数据的持久化及模型/环境来源由适配器负责，不能凭回传 case_id 证明初始场景一致。三种合法结局为 `ReachGoal`、`Collision`、`Timeout`。

入口严格检查六场名字及几何顺序、机器人不可见、case 起点 0、formal 每场 500 局（smoke 每场 2 局），并逐个检查返回的 case 身份和结局。它返回每场计数、n、SR/CR/TR、成功局时间和路径长度均值及场景墙钟；没有成功局时均值为 null。`on_scene(rows)` 在每场完成后可保存当前结果，完整性由调用者在完成后核验。代码无法从配置证明适配器真的执行了该场景、不可见条件、训练或特权一致，须单独审计和测试。

现有 `p4.run.evaluate` 使用此入口，继续由原 SARL 环境运行，沿用原训练 manifest、权重及 INI 真实性检查、Trace 和逐局存档；不意味着其他母体已经接入。上游 test 的终止判定和 `query_env=true` 仍为 SARL 特有行为，不自动施加于其他适配器。当前禁止运行原版 SARL 基线。

合成适配器同路径验证（不运行导航模型）：

`python -m unittest tests.test_evaluation`

接入新的真实策略前须在开发数据上做同路径 smoke，检查场景初态与随机流、动作信息、转移、终止、逐局数据和 checkpoint 来源；不把合成测试当作真实环境或策略等价证明。

## 命令行与独立文件

下面命令运行仓库自带的**纯合成**适配器，不运行模型。输出目录必须不存在：

```
python -m p4.evaluation --config configs/smoke.yaml --adapter tests.evaluation_fixture:scene_factory --output-dir /home/abc/temp/paper4-transformer/lanes/L0/adapter-smoke
```

命令输出 `cases.jsonl`、六行 `metrics.csv`、`metrics.json`；全部成功后才原子写入 `completion.json`，包含适配器名称和配置哈希。失败时可能保留不完整的 `cases.jsonl` 或指标文件，不能当完成结果；新尝试必须使用新目录。该完成标记只证明入口完成及案例返回身份检查，并不证明模型来源、真实场景或公平协议。

车道可将 `--adapter` 替换为 Python 模块中的 `module:scene_factory`，由自身模块事先配置并加载冻结权重；它必须提供上面的 `make_episode(scene)` 接口。把模块所在目录加入 `PYTHONPATH`；入口只向该工厂传当前场景字典和 case 编号，不启动训练，也不把测试结果传给训练程序。适配器是用户代码，可能自行训练或使用特权信息，入口无法强制禁止，必须独立审计。正式配置中不得复用此合成策略冒充导航实验。完成记录不替代各车道的版本、权重、信息及环境来源记录。
