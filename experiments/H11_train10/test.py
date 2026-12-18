"""Exercise the frozen decision and H10 transitions without writing production results."""
import chain as c,report as r,os
from unittest.mock import patch
from tempfile import mkdtemp
from pathlib import Path
import numpy as np
import json

def check():
    c.verify()
    assert len(c.tasks())==20
    assert sum(j['arm']=='B' for j in c.tasks().values())==5
    paired={}
    for a in r.arms:r.validate(a,101,True,paired)
    assert len(paired)==10
    ids=r.load(r.P/'H10/confirm/local-initial.json')
    ref=r.baseline(ids,{})
    assert ref.shape==(6,5,500)
    d=np.zeros((3,5,500),int);d[0,:,:250]=1;d[1]=-d[0]
    assert r.bootstrap(d)==[0.,0.] and r.bootstrap(np.ones_like(d))==[100.,100.]
    tmp=mkdtemp(prefix="synthetic-",dir=r.R/"backup")
    if tmp:
        base=Path(tmp)/"mock-h10"
        base.mkdir()
        with patch.object(c,'H',base):
            assert c.confirm()=='WAIT'
            c.save(base/'chain.pid',c.identity(os.getpid()))
            c.save(base/'status.json',dict(jobs={'x':dict(phase=0,status='RUNNING')}))
            assert c.confirm()=='TRAIN'
            c.save(base/'status.json',dict(jobs={'x':dict(phase=0,status='COMPLETED')}))
            assert c.confirm()=='EVAL'
            c.save(base/'verdict.json',dict(passed=False))
            assert c.confirm()=='STOP'
            c.save(base/'verdict.json',dict(passed=True))
            c.save(base/'DONE.json',dict(status='COMPLETED',passed=True))
            assert c.confirm()=='PASS'
        base=Path(tmp)/"mock-e4"
        base.mkdir()
        def fake(a,s,smoke,paired):
            x=np.zeros((10 if a in ('TrackMax','B') else 6,500),int)
            if a=='B':x[7:]=1
            if a=='TrackMax':x[:7]=1
            return x,'test'
        with patch.object(r,'validate',fake),patch.object(r,'R',base),patch.object(r,'baseline',lambda *args:ref):
            (base/'protocol.json').write_bytes((c.R/'protocol.json').read_bytes())
            r.summary(base)
            assert r.load(base/'verdict.json')['ci95_pp']==[100.,100.]
            (base/'e5').mkdir()
            r.summary(base/'e5')
            assert not (base/'e5/verdict.json').exists() and '只报告' in (base/'e5/summary.md').read_text()
    print('PASS: 640 smoke cases, 30 reference cells, grouped CI, E4 slices, E5 report-only, H10 WAIT/TRAIN/EVAL/STOP/PASS')
if __name__=='__main__':check()
