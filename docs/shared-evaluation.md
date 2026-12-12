# 六场景共享评测入口

`p4.evaluation.run_scenes(config, make_episode, on_scene=None)` 是策略无关的 Python 入口；它不创建策略、模拟器，也不改变策略得到的信息。调用方须事先核验训练来源与完整冻结合同，并提供一个适配器：`make_episode(scene)` 每场调用一次，返回 `episode(case_id)`；后者必须执行该场景的实际指定 case 并返回 `scene`、`case_id`、`outcome`、`time`、`path_length`。逐局数据的持久化及模型/环境来源由适配器负责，不能凭回传 case_id 证明初始场景一致。三种合法结局为 `ReachGoal`、`Collision`、`Timeout`。

入口严格检查六场名字及几何顺序、机器人不可见、case 起点 0、formal 每场 500 局（smoke 每场 2 局），并逐个检查返回的 case 身份和结局。它返回每场计数、n、SR/CR/TR、成功局时间和路径长度均值及场景墙钟；没有成功局时均值为 null。`on_scene(rows)` 在每场完成后可保存当前结果，完整性由调用者在完成后核验。代码无法从配置证明适配器真的执行了该场景、不可见条件、训练或特权一致，须单独审计和测试。

现有 `p4.run.evaluate` 使用此入口，继续由原 SARL 环境运行，沿用原训练 manifest、权重及 INI 真实性检查、Trace 和逐局存档；不意味着其他母体已经接入。上游 test 的终止判定和 `query_env=true` 仍为 SARL 特有行为，不自动施加于其他适配器。当前禁止运行原版 SARL 基线。

合成适配器同路径验证（不运行导航模型）：

`python -m unittest tests.test_evaluation`

接入新的真实策略前须在开发数据上做同路径 smoke，检查场景初态与随机流、动作信息、转移、终止、逐局数据和 checkpoint 来源；不把合成测试当作真实环境或策略等价证明。
