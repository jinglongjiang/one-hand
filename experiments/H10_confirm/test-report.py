"""In-memory end-to-end fixture. Never reads confirmation outcomes or writes to results."""
from unittest.mock import patch
import report as r
from pathlib import Path
import json
trained={k:{'sha':'x'} for k in r.newtags}
mock={**r.old,**trained}
def fake(path):
    if path.name=='trained.json': return trained
    group,tag=path.stem.split('-',1)
    result={}
    for scene in r.spec[group]:
        k=scene[0]
        start=2000 if group=='new' else 0
        rows=[dict(case_id=start+i,scene_seed=start+i+1000,time=10.,initial_state_sha256=(r.initial[k][i] if not start else f'{i:064x}'),outcome='ReachGoal' if tag.startswith('tsmaxcs') or i%2 else 'Collision') for i in range(500)]
        result[k]=dict(scene=scene,observed=scene[2:],visible=False,tag=tag,checkpoint_sha256=mock[tag]['sha'],rows=rows)
    return result
with patch.object(r,'get',fake),patch.object(r,'sha',lambda path:'x'),patch.object(r,'save') as save,patch.object(Path,'write_text') as write:
    assert r.summarize()
    v=save.call_args.args[1]
    assert v['delta_pp']==50 and len(v['files'])==51
    assert v['metrics']['旧种子 · 新场景']['orca']['宏平均']['n']==2500
    assert v['metrics']['新种子 · 新场景']['B']['宏平均']['common']==6250
    assert json.dumps(v,allow_nan=False) and '主判据通过' in write.call_args.args[0]
    print('51 blocks, 132500 fixture rows, SR +50 pp, ORCA single run, paired time OK')
bad=fake(Path('new-B-s106.json'))
bad['circle_r5_h8']['rows'][0]['case_id']=1
try: r.validate(bad,r.spec['new'],'B-s106','x',500,{})
except AssertionError: print('invalid test ID rejected')
else: raise AssertionError()
