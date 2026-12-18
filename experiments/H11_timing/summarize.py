import csv, hashlib, json, math, statistics, sys
from pathlib import Path

names={'tsmaxcs':'TrackMax','mother':'B','mixed':'variable-count','sarl':'SARL','dsrnn':'原版 DS-RNN','pss':'PSS-Social','orca':'ORCA'}
arms={'mother':'B','pss':'pssfix'}
people=['5','10','15','20']
smoke=json.loads(Path('smoke.json').read_text())
check='--check' in sys.argv
data=smoke if check else json.loads(Path('results.json').read_text())
m=data['meta']
assert (m['warmup'],m['repetitions'])==((2,3) if check else (50,1000))
assert (m['machine'],m['cpu'],m['threads'],m['batch'],m['seed'])==('4090',4,1,1,101)
assert smoke['meta']['machine']=='4090' and smoke['meta']['cpu']==4
assert set(data['results'])==set(names)
with open('../../H10/stats/budget.csv') as f:
    main={r['arm']:r for r in csv.DictReader(f) if r['seed']=='101'}
lines=['# E7 统一计时','',Path('protocol.md').read_text().split('预先记录换机')[0].strip(),'',
       '4090 主机 AMD EPYC 7542，PyTorch '+m['torch']+'。启动记录为 '+json.dumps(m['admission'])+'。GPU 字段依次为利用率百分比与显存 MiB。',
       '学习臂包括 NumPy 转张量、确定性 _predict 和返回 NumPy。排除环境、感知、DS-RNN ID 对齐与权重加载。ORCA 无网络，直接计相同初态上完整控制调用。结果只描述该机当时耗时。','',
       '|臂|5 人|10 人|15 人|20 人|四档均值 ms|','|---|---|---|---|---|---|']
hashes=['','每格为均值 / 中位数 / p95，单位 ms。','', '|臂|可训练参数|权重 SHA256|','|---|---|---|']
overall={}
for a,label in names.items():
    param=m['params'][a]
    sha=m['weights_sha256'].get(a)
    if a=='orca':
        assert param==0 and sha is None
    else:
        row=main[arms.get(a,a)]
        assert param==int(row['params']) and sha==row['sha256']
    hashes.append(f'|{label}|{param:,}|{sha or "无"}|')
    cols=[]; all_ms=[]
    assert list(data['results'][a])==people
    for n in people:
        r=data['results'][a][n]; x=sorted(r['samples_ms'])
        assert len(x)==r['n']==m['repetitions'] and all(math.isfinite(t) and t>0 for t in x)
        assert r['case']==data['results']['tsmaxcs'][n]['case'] and r['action']==smoke['results'][a][n]['action']
        assert r['before']['load'][0]<=2 and r['load_after'][0]<=6.5
        pos=.95*(len(x)-1); i=int(pos)
        triple=statistics.mean(x),statistics.median(x),x[i]+(pos-i)*(x[i+1]-x[i])
        assert all(math.isclose(t,r[k]) for t,k in zip(triple,('mean_ms','median_ms','p95_ms')))
        cols.append(' / '.join(f'{t:.4f}' for t in triple)); all_ms.extend(x)
    overall[label]=statistics.mean(all_ms)
    lines.append('|'+label+'|'+'|'.join(cols)+f'|{overall[label]:.4f}|')
if check:
    print('28 smoke cells verified against main table')
else:
    assert Path('exit.code').read_text().strip()=='0'
    lines.extend(hashes+['','原始样本、各格前后负载、动作与案例保存在 results.json。复核入口为本目录内 python3 summarize.py --check，正式汇总为 python3 summarize.py。'])
    for path,body in [('summary.md','\n'.join(lines)),('DONE.json',json.dumps(dict(status='COMPLETED',machine=m['machine'],cells=28,samples=28000,mean_ms=overall,sha256=hashlib.sha256(Path('results.json').read_bytes()).hexdigest()),ensure_ascii=False,indent=2))]:
        out=Path(path)
        if out.exists(): assert out.read_text()==body+'\n'
        else: out.write_text(body+'\n')
    print(overall)
