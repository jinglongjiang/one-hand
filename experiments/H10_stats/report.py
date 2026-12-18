from archive import *
import pandas as pd
here=Path.cwd()
r=read(Path('intervals.json')); slots=read(Path('slots.json'))
probe=pd.read_csv('probe-seeds.csv')
budget=pd.read_csv('budget.csv')
rep=pd.read_json('replay.jsonl',lines=True)
lines=[]
def p(x=''):lines.append(str(x))
def table(head,rows):
    p();p('| '+' | '.join(head)+' |');p('|'+'---|'*len(head))
    for row in rows:
        assert len(row)==len(head)
        p('| '+' | '.join(map(str,row))+' |')
    p()
def triple(z,d=3):
    if z is None:return '无冻结值'
    return f'{z[0]:+.{d}f} [{z[1]:+.{d}f}, {z[2]:+.{d}f}]'
def name(x):return {'tsmaxcs':'TrackMax','dsrnnport':'DS-RNN-W','dsrnn':'DS-RNN','pssfix':'PSS 修复版','orca':'ORCA'}.get(x.replace('R_',''),x.replace('R_',''))
def label(t):return name(t['a'])+' − '+name(t['b']) if t['b']!='0' else t['a']
def cirows(sub):
    table(['组','差值方向','指标','冻结分场独立 95% CI','同号成组 95% CI','翻转'],[(t['group'],label(t),t['metric'],triple(t['frozen'],2 if t['group'] in ['主表','消融','移植'] else 4),triple(t['grouped'],4),'是' if t['flip'] else '否' if t['frozen'] else '—') for t in sub])
def path(*files):
    for f in files:p(str(P/f)+'  ')
    p()
p('''# TrackMax 存档复核 · 2026-12-18

**主结果保留，机制结论需收窄。** 五个已考察外推场中，TrackMax 对 B 的成功率差为 +16.696 点，成组区间 [10.408, 22.440]。碰撞降低，超时增加，共同成功局用时与路径增加。没有新增独立验证集，也未扣除候选选择影响。本轮没有取得方法级进展。

## 1　M2 跨场成组敏感性

**稿内显式跨场区间均未翻转。** 原版 DS-RNN 的 R1 下界仍为 +0.584 点，变人数比较下界 −0.176 点。预登记五个学习对手仍为 4/5 下界正，联合全胜 REFUTED。W 单列，不能替代原版。原版比较去掉 101、102 或 103 中任一种子时区间均含零。主成功差五种子全正，逐一剔除仍全部下界为正。主超时 +4.312 点仍超过原 +2 点估计门槛，区间本身包含 +2。

**唯一翻转在扩展 R2 全表，未列入现稿显式区间。** 可见协议下 TrackMax 减 ORCA 的未定归类率差 +0.064 点，冻结 [0, 0.160]，成组 [0.008, 0.152]。仅为 8/12,500 对 0/2,500，分别剔除 101、103、104 或 105 都会使下界回到零。不能据此推断安全性或责任。

按审稿快照读取原表或 verdict，不覆写。固定场次顺序为圆4米5人、方10米10人、圆4米10人、方10米20人、圆6米12人、方14米20人。种子 101–105，case 0–499，同场初态哈希跨种子、方法、协议核对。NumPy default_rng(20261216) 先抽 10000×5 种子，再抽 10000×500 案例，每次六场共用案例，方法及所有种子配对。ORCA 只取一次，训练种子抽样不增加其独立样本数。外推等权取后五场，5C 单列。成功、碰撞、超时和 R2 用全部局作分母，单位百分点。效率以同种子同场同案例双方成功为条件，每次重算合并分子与分母，单位秒或米。百分位 2.5% 和 97.5%，逐项未校正，端点为零算含零。单场参考不涉及跨场依赖。

R2 的 robot、human、undetermined 指动作前最近者在末 0.5 秒的接近速度分组，不代表首个判碰对象或因果责任。invisible 为主协议，responsive 为可见协议。B 为基线，mixed 为变人数，mixed5 为固定五人混合开局，6k 为续训终点。''')
cirows([t for t in r if t['group'] in ['主表','消融','移植','开局','续训','R1'] or t['group'].startswith('R2') and (t['metric']=='robot' or t['flip'])])
p('其他 R2 类别及全部逐种子、留一结果在文末。冻结表只公布两位时保留其原精度。原始机器数值见 intervals.json 的 frozen，原列副本见 original.json。')
path('H/paper-tables-20261216.md','H/tables/make_tables.py','H/ablation-mixed5.md','H/second-base-dsrnn.md','H6/auto-chain/mixed5-summary.json','H6/auto-chain/dsrnnport-summary.json','H7/responsive/verdict.json','H7/responsive-dsrnn/verdict.json','H7/attribution/verdict.json','H7/sat6000/formal/verdict.json','H10/stats/manifest.json','H10/stats/bootstrap.py')
p('''## 2　M5 读出与删除响应

### 2a　同开局、同顺序的直接差

**外推成功率四组中三组区间为正。** 空间优先两组均伴随超时增加。时间优先普通开局的 +1.224 点不能排除零。最终配置相对 tscs 为 +5.704 点，但五种子中两负，删去 101、102 或 103 中任一后区间含零，碰撞差上界为 +0.0162 点。读出与顺序交互均含零，不据分组显著性差异宣称交互。八格来自主表底表，ablation-mixed5 是另一个开局对照。

普通空间为 max − B，普通时间为 tsmax − ts，定时空间为 maxcs − cstart，定时时间为 TrackMax − tscs。定时指普通与定时交替。直接差使用同一成组抽样，仅原表已有的对比列冻结值。前两项交互为该开局下时间优先读出差减空间优先读出差，三阶为定时减普通。''')
cirows([t for t in r if t['group'] in ['直接差','直接差5C','单因素','交互']])
p('''### 2b　随机删除对照和通道分离

复用 check.py 的两来源种子 101、六场各 500 个中点窗口，四帧均全员可见。人工集按原 20261217 随机流重建 50 组、四种人数。真实目标为末帧最近者，人工目标为指定迎面者。用 20261216 每窗从全部行人均匀抽一个，允许与目标相同，同一随机 ID 供两模型及五种子共用，删掉四帧对应轨迹。真实数据仍填充到 20，人工按实际人数变宽。每种条件 62,000 条，目标组与原 CSV 逐条对齐，聚合及输出范数最大绝对差均为 0。学校机读取部分训练调度对象有兼容警告，前向未调用调度器，权重哈希、原值函数抽查及上述响应核对通过。

记录 20 人时 TrackMax 删最近者与随机删人的聚合差范数均值为 2.573 和 0.473，B 为 2.033 和 0.633。两个模型、两数据集、各人数与种子共 80 格的目标删除响应都大于随机删除，联合分离频率也是如此。B 在记录 20 人时的联合分离频率反而更高。该对照支持最近者或人工迎面者的特征响应较强，不能证明 max 独有此现象，也未检验真实最危险者或删除后的导航收益。

逐窗按末帧空间编码后 128 通道求频率。令 x 为被删者原值，u、v 分别为其余人删除前、重算后的最大值。删前为 x>u，删后为 x>v，联合要求两者同时成立。删后比较保留原 x 作参照。另按本轮预设统一 a=1、b=0，固定前、后分别要求 x≥1 且 u 或 v≤0，固定联合同时要求两边。该阈值只作描述，并非原论文已校准的界。严格胜出允许间隔随窗口变化，不能验证全体样本统一满足 A1′。下表频率为百分比。''')
group=probe.groupby(['dataset','model','kind','N']).mean(numeric_only=True)
table(['数据','模型','删人','N','聚合范数','输出范数','前%','后%','联合%','固定前%','固定后%','固定联合%','抽中目标%'],[(ds,name(a),k,n,f'{v.agg_diff:.4f}',f'{v.feat_diff:.4f}',*[f'{v[m]*100:.4f}' for m in ['pre','post','joint','fixed_pre','fixed_post','fixed_joint']],f'{100*v.same:.2f}' if k=='random' else '—') for (ds,a,k,n),v in group.iterrows()])
p('''### 2c　20 人相对 5 人的响应

先在每个来源和场景内求均值，同人数下来源与场景等权。主列先算每种子 20 人均值除以该种子 5 人均值，再等权平均。末列改为五种子总体均值相除。B 的聚合响应拼接四帧，TrackMax 只用末帧，输出层均为 128 维。记录状态的几何和密度随人数改变。''')
ratios=[]
for (ds,a,k),g in probe.groupby(['dataset','model','kind']):
    for m in ['agg_diff','feat_diff']:
        q=g.pivot(index='seed',columns='N',values=m)
        v=100*q[20]/q[5]
        ratios.append([ds,name(a),k,m,*[f'{x:.2f}' for x in v],f'{v.mean():.2f}',f'{100*q[20].mean()/q[5].mean():.2f}'])
table(['数据','模型','删人','层','101','102','103','104','105','种子内比均值%','总体均值比%'],ratios)
path('H7/theory/check.py','H7/theory/check.json','H7/theory/check.csv','H10/stats/probe.py','H10/stats/probe-seeds.csv','H10/stats/deletion.csv.gz')
p('''## 3　M3 槽位换人

主预算 14 臂共 210,000 局，184 局缺人，182 局出现当前有效槽异人。另列两续训臂。动作前帧总数等于决策窗口数。缺人指可见数小于场景人数，换人帧为相邻两帧共同有效槽对应不同 ID 的后一帧，当前窗口按审稿口径将当前有效槽与前三帧各自共同有效槽比较。全窗另计历史间换人但当前槽已空的窗口，首帧重复填充不增加事件。按存档原始行人序号、20 米可见距离恢复并核对可见计数。每臂 15,000 局，括号内为对应分母百分比。''')
def rate(n,d):return f'{n} ({100*n/d:.5f}%)'
st=[]
for a,v in list(slots.items())+[('全体',np.sum(list(slots.values()),axis=0))]:
    n=v[0]; cases=240000 if a=='全体' else 15000
    st.append([name(a),n,*[rate(v[i],n if i%2 else cases) for i in range(1,9)]])
table(['臂','动作帧','缺人帧','缺人局','换人帧','相邻换人局','当前窗口','当前换人局','全窗','全窗换人局'],st)
p('压紧事件描述原观测。时间优先臂在同一槽上编码历史，空间优先臂先做每帧集合归约，两者受影响机制不同。两版 DS-RNN 在进入策略前另做 ID 对齐。events.json 按局列出缺人帧及当时可见 ID、换人帧与两类窗口的结束步，全部从 0 开始。')
path('H10/stats/archive.py','H10/stats/events.json','H10/stats/slots.json','E-local/src-77e5d9e/third_party/KinematicRL/crowd_sim/crowd_sim.py','E-local/src-77e5d9e/p4/prototypes/kinematic_handoff/varying.py','E-local/src-77e5d9e/p4/prototypes/kinematic_handoff/pooling.py','H6/auto-chain/eval-opponent.py')
p('''## 4　M3 ID 对齐敏感性重放

**TrackMax 11/11 局有动作变化，0/11 局改变结局。** 仅重放缺人局，含三局仅缺人未检出当前槽换人。逐局按原种子、原场景和 case 重置，核验初态与权重哈希。首次缺人前喂入已记录并裁剪的动作，从缺人帧起分别跑原策略和按 ID 对齐的同一策略。每帧仅把当帧可见者散回原 ID 槽，缺席者填充并掩码，不注入隐藏位置。原分支后缀的动作最大误差为 0，步数和终局全部复现。动作变化按任一已裁剪动作分量数值不同计，微小舍入变化也计入。''')
table(['臂','缺人局','当前换人局','动作有变','最大动作分量差','原成功/碰撞/超时','对齐成功/碰撞/超时','结局改变'],[(name(a),len(g),int(g.swap.sum()),int((g.max_action_delta>0).sum()),f'{g.max_action_delta.max():.6g}',f'0/0/{len(g)}',f'0/0/{len(g)}',int((g.outcome!=g.aligned).sum())) for a,g in rep.groupby('arm')])
p('原局均为第 100 步超时，对齐后也全部如此。仅支持这批受影响局的终局不变，不支持稳定跟踪或间歇感知泛化。首次运行在已完成 244 局后遇到 tscs 权重目录映射错误，修正训练目录并检查全部路径后按已完成键续跑 46 局，未重复计数。')
path('H10/stats/replay.py','H10/stats/replay.jsonl','H10/stats/replay.log')
p('''## 5　问题 7　实际训练与计时预算

**相同 PPO 局数不保证等更新量。** B 与 TrackMax 每种子均为 2,995 局，但有效专家示范分别为 1,624–1,673 和 1,268–1,297 条完整成功轨迹，PPO 平均步数相差 12,140.4，平均更新轮数相差 10。TrackMax 种子 103 专家实收 3,001 局。逐种子原始数、权重和日志摘要见 budget.csv。

表为五种子算术均值，PPO 局列为实际范围。专家步为采集计数，DAgger 局和步为最终选择日志减第一块计数。每一步对应一次教师动作标签，缓存命中时专家计数随状态恢复，不能再算本次实际采集开销。6k 行为累计预算，继承原 IL，未重新采集。PPO 更新为日志 _n_updates 的训练轮数，每次完整采样 6×1,536 步，每轮 36 个 256 样本小批量。Adam 列据此换算并用各臂 101 号优化器步数核对。参数按同一权重的策略网络去重，包含共享编码器、动作与价值头及 log_std，排除位置编码常量，并与优化器参数张量数核对。''')
rows=[]
for a,g in budget.groupby('arm',sort=False):
    avg=lambda k:f'{g[k].mean():,.1f}'
    rows.append([name(a),*[avg(k) for k in ['expert','demo','expert_steps','dagger','dagger_steps']],f'{g.PPO.min()}–{g.PPO.max()}',avg('steps'),avg('updates'),avg('adam'),f'{g.params.iloc[0]:,}',int((g.cache=='hit').sum()) if not a.endswith('6k') else '继承',g.timing.iloc[0]])
table(['臂','专家局','成功示范','专家步','DAgger局','DAgger步','PPO局','PPO步','更新轮','Adam步','参数','明确缓存命中','计时'],rows)
p('''所有学习臂均以 iLQR 为教师，输入模拟器机器人状态、目标和传感范围内无额外噪声的行人位置速度，按常速度外推。没有读取真实未来轨迹。BC 只收成功示范，教师给出动作分布，价值目标来自实际贴现回报，DAgger 由学生执行、教师标注，保留所有结局。PPO 部署动作无教师。折扣 0.99。BC 五块各五轮，DAgger 四块各目标六局、聚合后各一轮，初始及块间子集 10,000，IL 批量 128。九个块均在验证 case 0–99 比较平均回报，严格提高才替换，PPO 取最终点。下表列各臂按 101–105 顺序的实际初始化，续训从 2,995 局终点继续。固定五人训练通常关闭可变人数填充。正式评测均用 20 槽。''')
details={'mixed':'4–6 人训练，6 槽原生掩码，评测逐帧压紧','sarl':'末帧距离 <100 的有效项，掩码注意力','dsrnn':'四帧按 ID 散回，末帧有效边加权和','dsrnnport':'四帧按 ID 散回，末帧有效边加权后取最大','pssfix':'当前有效者中取最近五人和群体统计，PPO 加塑形'}
table(['臂','输入与掩码','选中模仿块 101 / 102 / 103 / 104 / 105'],[(name(a),details.get(a,'逐帧压紧，时间注意力屏蔽缺席历史，末帧有效者参与空间归约' if a.startswith('ts') or a=='mixed5' else '逐帧压紧，空间键与池化按有效槽掩码，再做时间注意力'),' / '.join(g.best)) for a,g in budget.groupby('arm',sort=False)])
p('''计时仅含从 NumPy 转张量、确定性策略调用到返回 NumPy。laptop，PyTorch 2.3.1+cpu，单线程、batch 1、种子 101，重复四帧全可见重置输入，预热 50 次，测 1,000 次。排除环境、感知与 DS-RNN 的 ID 对齐。**PSS 延迟权重为旧版 3d4c0326，修复版主表权重为 84f71cbd，不能把旧计时当作修复版权重实测。** 未为未测臂补跑。固定控制器 ORCA、iLQR、两种社会力均无学习训练、示范、验证选点或可训练参数，未进入这次策略计时。''')
lat=read(P/'H7/latency/results.json')
table(['计时权重','5人 ms','10人 ms','15人 ms','20人 ms'],[(dict(mother='B',pss='PSS 旧版').get(a,name(a)),*[f"{g[str(n)]['median_ms']:.3f} / {g[str(n)]['p95_ms']:.3f}" for n in [5,10,15,20]]) for a,g in lat['results'].items()])
p('计时格为中位数 / 第 95 百分位。sources 只存本地缺少的原始训练日志副本，mixed 来自 4090，tsmax-s103 来自 school，其他来自 laptop。budget.csv 的 log 和 log_sha 可定位逐种子来源。')
path('H10/stats/budget.csv','H10/stats/budget.py','H10/stats/sources','E-local/src-77e5d9e/p4/prototypes/kinematic_handoff/independent.py','E-local/src-77e5d9e/p4/prototypes/kinematic_handoff/diagnostic.py','E-local/src-77e5d9e/p4/prototypes/kinematic_handoff/expert_cache.py','E-local/src-77e5d9e/third_party/KinematicRL/crowd_nav/trainer/trainer.py','E-local/src-77e5d9e/third_party/KinematicRL/crowd_nav/trainer/imitation.py','E-local/src-77e5d9e/third_party/KinematicRL/crowd_nav/algorithms/ilqr/nav_ilqr.py','E-local/src-77e5d9e/third_party/KinematicRL/configs/train_benchmark.yaml','H6/opponents-mixed-src/p4/prototypes/kinematic_handoff/independent.py','H6/opponents3-pssfix-src/p4/prototypes/kinematic_handoff/opponents.py','H6/auto-chain/eval-dsrnnport.py','H7/sat6000/src/scripts/sat6000/chain2.py','H7/latency/bench.py','H7/latency/results.json','D/venv-sb3/lib/python3.10/site-packages/stable_baselines3/ppo/ppo.py')
p('''## 裁决与复核

**SUPPORTED**　对已考察五场，成组抽样后整套方法的成功率差仍为正。**REFUTED**　R1 预登记五个对手的下界均为正。**INCONCLUSIVE**　最大池化通过保持危险信号导致闭环收益。主决策 **HOLD**，机制因果主张等待同顺序同开局下的目标与随机干预对动作和结局的配对证据。若没有相应差异则撤回该因果解释，若两层均出现一致差异再评估。成本为额外干预前向及配对仿真，本轮未启动。

存档提取和重放使用本地原环境，成组抽样及探针使用 school 单核。没有训练、改稿或新场景评测。verify.py 直接展开重采样索引复核主差、四个读出差和翻转项，同时复核删除记录和重放覆盖。原表基于既有结果，分析协议见 protocol.md。frozen.sha256 中 replay.py 首条为路径修复前版本，后条为最终版本。''')
path('H10/stats/protocol.md','H10/stats/frozen.sha256','H10/stats/verify.py','H10/stats/intervals.json','H10/stats/paired.npz')
p('## 附表　其余 R2 区间')
cirows([t for t in r if t['group'].startswith('R2') and t['metric']!='robot' and not t['flip']])
p('## 附表　逐种子与留一')
p('两列均按 101 至 105 排列。留一项为去掉该列种子后重新配对计算的点估计与 95% 区间，四种子按同一随机种子重新抽四个。效率每次仅合并剩余种子的共同成功局。')
table(['组','差值方向','指标','五个种子差值','去101','去102','去103','去104','去105'],[(t['group'],label(t),t['metric'],' / '.join(f'{v:+.3f}' for v in t['seed']),*[triple(z) for z in t['loo']]) for t in r])
Path('summary.md').write_text('\n'.join(lines)+'\n')
