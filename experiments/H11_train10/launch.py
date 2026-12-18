import os,fcntl,shutil,time
from chain import *
assert os.getpriority(os.PRIO_PROCESS,0)==19 and os.environ['OMP_NUM_THREADS']=='1'
assert not (R/'chain.pid').exists() and not (R/'chain.log').exists()
assert all(not (root/'runs').exists() and not (root/'DONE.json').exists() for root in (R,E))
verify()
assert 'PASS: 640' in (R/'test-checked.log').read_text()
assert confirm()!='STOP'
plan=P/'H/paper4-q1-plan.md'
take=Path('/home/abc/temp/claude-fallback/yi/takeover-log.md')
for file in [plan,take]:
    assert file.is_file() and os.access(file,os.W_OK)
g=gate()
print(g,flush=True)
assert g['host']=='local'
read,write=os.pipe()
with (R/'chain.log').open('x') as log:
    proc=sp.Popen(['nohup','nice','-n','19',sys.executable,'-B','admit.py',str(os.getsid(0)),str(write)],
                  cwd=R,pass_fds=(write,),stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,start_new_session=True)
os.close(write)
with os.fdopen(read) as pipe:me=json.load(pipe)
assert proc.poll() is None and identity(proc.pid)==me==load(R/'chain.pid') and me['sid']!=os.getsid(0)
assert os.getpriority(os.PRIO_PROCESS,proc.pid)==19
status=load(R/'status.json')
assert len(status['jobs'])==20
identity_text=f"PID {me['pid']} / starttime {me['starttime']} / SID {me['sid']}"
time_text=time.strftime('%m-%d %H:%M')
state=status['h10']+'，Linux 准入等待，核准后同 PID exec 调度器'
eta='预计 12-20 至 12-21 KST（按旧五人单次约 5.1–5.5 小时、十人额外开销和 8 万局评测估算，H10 通过后有 3–5 个空槽，准入等待另计）'
entry=f"""
### {time_text} [yi-30 Codex] E4、E5 合并链
- {R}/commands.diff（SHA256 {sha(R/'commands.diff')}）逐种子核对原始 manifest。TrackMax c64a5ca、B dcbf59e 从头训练，命令仅输出目录与机器标识不同。H7/sat6000 的 command() 是 2995→6000 续训，未套用。隔离副本中 E4 将 human_range、max_human_num、IL/PPO 输入和选模、开发形状检查同步到 10 人（四帧 132→232），训练仍 r4，ORCA max_neighbors=6、奇偶分流、汇聚和出生规则、原始安全检查均保留。E5 五人，纵向范围 ±1/±3 米，按实际汇聚点算到达时间，再对 clip(v_pref×T,2,6) 乘 0.5/1.5。方法及原仓库未改。
- 预登记未给扩展圆场半径。H/scale 原为 square_w14。geometry-proof.log 中 r4 case 1 第 17 人的候选位置全被起终点排斥区覆盖，case 0 仅知拒绝多。四档固定 r10，30 人 500 个初态全可生成，前缀覆盖 15/20/25 人，路程 20 米。沿用 scale 宽度 max(20,N)，六场沿用 H7 步进和主协议不可见，25 秒、测试 0–499。E4 只判 20/25/30 人宏平均成功差配对 95% CI 下界 >0，E5 只报告。protocol.json SHA256 {sha(R/'protocol.json')}，freeze.sha256 SHA256 {sha(R/'freeze.sha256')}。
- 同目录 smoke-train.log、probe.log、smoke-eval.log、smoke-check.log、test-checked.log。s101 四组短训 PPO 30/30/30/31 局，四份末权重 SHA 和加载、101–105 两路真实重置及出生公式、32 场次各 20 局共 640 局配对通过，六场对齐主表。几何初检计数与合成测试目录冲突已修正重验，geometry-debug*.log 的调试截断标签不作不可行证据。
- {R}/chain.pid，{identity_text}，已核验独立会话。启动时 H10={state}，本机 load {g['load']:.2f}，可用 {g['mem']:.2f} GiB。仅本机 CPU，学校、笔记本及 4090 均 0。与 yi-29 共享实测准入，间隔 ≥15 秒，负载未准入、H10 身份待核或评测时不新派，训练期间最多 2 个，H10 通过后最多 5 个，未通过即暂停。{eta}。分别查 {R}/DONE.json 和 {E}/DONE.json。
"""
line=f"- {time_text} [yi-30 Codex] E4/E5 四组短训、640 局冒烟通过，扩展圆场统一 r10（r4 case 1 第 17 人无合法点）。本机合并链 {identity_text}，H10={state}，未过即暂停。{eta}。{R}/status.json\n"
for file,txt in [(plan,entry),(take,line)]:
    with file.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        backup=R/'backup'/(file.name+'.before-yi30-'+str(me['pid']))
        assert not backup.exists()
        shutil.copy2(file,backup)
        f.write(txt)
        f.flush()
        os.fsync(f.fileno())
    assert txt in file.read_text()
assert proc.poll() is None and identity(proc.pid)==me
print(identity_text,state,'verified, both logs appended',flush=True)
