from pathlib import Path
import hashlib,json,sys
import numpy as np
P=Path(__file__).resolve().parents[2]
T='tsmaxcs'
scenes='circle_r4_h5 square_w10_h10 circle_r4_h10 square_w10_h20 circle_r6_h12 square_w14_h20'.split()
abl=['B','ts','max','cstart','tsmax','tscs','maxcs',T]
opps=['B','mixed','sarl','dsrnn','dsrnnport','pssfix','orca']
arms=abl+opps[1:-1]+['mixed5','B6k',T+'6k']
seeds=range(101,106)
def folder(a,s):
    if a=='B':return P/f'B/results-full/runs/full-s{s}-eval'
    if a==T:return P/f'E-local/runs/full-{a}-s{s}-eval'
    if a=='orca':return P/'H7/nonlearn/results/orca'
    if a in opps:return P/f'H6/auto-chain/results/{a}-s{s}-eval'
    if a=='mixed5':return P/f'H6/auto-chain/mixed5-results/s{s}-eval'
    if a.endswith('6k'):return P/f'H7/sat6000/formal/eval/{a}-s{s}'
    root={'ts':'E-results/school/runs','cstart':'G-results/'+('school' if s<=103 else 'laptop')+'/runs'}.get(a,'H6/abl-pool')
    return P/root/f'full-{a}-s{s}-eval'
def resp(a,s,sc):
    tag={'dsrnn':'dsrnn-plain','dsrnnport':'dsrnn','pssfix':'pss'}.get(a,a)
    return P/'H7'/('responsive-dsrnn' if a=='dsrnn' else 'responsive')/f'results/{tag}-s{s}/{sc}.json'
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def swapped(ids):
    adjacent=[]; current=[]; anyslot=[]
    for t,x in enumerate(ids):
        prev=ids[max(0,t-3):t]
        def diff(y):return [i for i,(a,b) in enumerate(zip(x,y)) if a!=b]
        if t and diff(prev[-1]):adjacent.append(t)
        if any(diff(y) for y in prev):current.append(t)
        if any(len(set(col))>1 for col in zip_padded(prev+[x])):anyslot.append(t)
    return adjacent,current,anyslot
def zip_padded(rows):
    return [[x[i] for x in rows if i<len(x)] for i in range(max(map(len,rows)))]
assert swapped([[0,1,2],[0,2],[0],[0,1,2]])==([1],[1,3],[1,2,3])
def main(smoke):
    from evaluate import attribution
    import check
    out={}; hashes={}; events=[]; stats={}; manifest={}; batches={}
    for a in ([T] if smoke else arms+['orca']):
        stat=np.zeros(9,int)
        for visible in ([False,True] if a in opps+[T] else [False]):
            data=np.zeros((6,1 if a=='orca' else 5,500,6))
            for j,sc in enumerate(scenes):
                n=int(sc.split('_h')[-1])
                for i,s in enumerate([101] if a=='orca' else seeds):
                    if smoke and (s!=102 or j!=4):continue
                    d=folder(a,s)/'ppo'/sc/'0-500'
                    f=resp(a,s,sc) if visible else d/'cases.jsonl'
                    rr=read(f) if visible else [json.loads(l) for l in f.read_text().splitlines()]
                    assert [r['case_id'] for r in rr]==list(range(500)),f
                    h=[r['initial_state_sha256'] for r in rr]
                    assert hashes.setdefault(sc,h)==h,f
                    entry={'file':str(f.relative_to(P)),'sha256':sha(f)}
                    manifest[f'{int(visible)}/{a}/{s}/{sc}']=entry
                    if not visible:
                        assert all(r['scene']==sc and r['scene_seed']==1000+r['case_id'] for r in rr),f
                        done=read(d/'completion.json')
                        assert done['sha256'][f.name]==entry['sha256'] and done['status']=='COMPLETED'
                        entry['traj']=done['sha256']['traj.npz']
                        entry['ck']=rr[0]['checkpoint_sha256']
                        assert all(r['checkpoint_sha256']==entry['ck'] for r in rr)
                        with np.load(d/'traj.npz') as z:
                            steps=z['steps']; v=z['visible']
                            assert np.array_equal(steps,[r['steps'] for r in rr])
                            valid=np.arange(100)<steps[:,None]
                            partial=(v!=n)&valid
                            if a!='orca':stat[:3]+=[valid.sum(),partial.sum(),partial.any(1).sum()]
                            if partial.any() or a in opps+[T]:
                                robot=z['robot']; humans=z['humans'][:,:,:n]
                            if a in opps+[T]:
                                for k,r in enumerate(rr):
                                    if r['outcome']=='Collision':
                                        t=int(steps[k])
                                        r['attribution']=attribution([(robot[k,l],humans[k,l]) for l in range(max(0,t-2),t)],.25)
                            if a in [T,'B'] and s==101:
                                assert entry['traj']==sha(d/'traj.npz')
                                k=np.arange(500); mid=steps//2; ix=k[:,None],np.maximum(0,mid[:,None]+np.arange(-3,1))
                                assert (v[ix]==n).all()
                                full=check.observations(robot[ix],humans[ix]).numpy()
                                near=np.linalg.norm(humans[k,mid,:,:2]-robot[k,mid,None,:2],axis=-1).argmin(1)
                                batches[a+'_'+sc]=full,near,z['value'][k,mid]
                            if a=='orca':continue_slots=[]
                            else:continue_slots=np.flatnonzero(partial.any(1))
                            for k in continue_slots:
                                t=int(steps[k])
                                seen=np.linalg.norm(humans[k,:t,:,:2]-robot[k,:t,None,:2],axis=-1)<=20
                                assert np.array_equal(seen.sum(1),v[k,:t])
                                ids=[np.flatnonzero(x).tolist() for x in seen]
                                adj,cur,anys=swapped(ids)
                                stat[3:]+=[len(adj),bool(adj),len(cur),bool(cur),len(anys),bool(anys)]
                                events.append(dict(arm=a,seed=s,scene=sc,case=int(k),outcome=rr[k]['outcome'],steps=t,initial=h[k],
                                    ck=entry['ck'],partial={l:x for l,x in enumerate(ids) if len(x)!=n},adjacent=adj,current=cur,anyslot=anys))
                    for k,r in enumerate(rr):
                        o=['ReachGoal','Collision','Timeout'].index(r['outcome'])
                        at=r.get('attribution')
                        if a in opps+[T]:assert (o==1)==(at is not None)
                        data[j,i,k]=[o==0,o==1,o==2,r.get('time',0),r.get('path_length',0),[None,'robot','human','undetermined'].index(at)]
            out[('R_' if visible else '')+a]=data
        if a!='orca':stats[a]=stat.tolist()
        print(a,stat,flush=True)
    if smoke:
        assert any(r['case']==10 and 95 in r['adjacent'] for r in events)
        return
    assert stats[T][:3]==[646545,135,11] and stats[T][5]==80 and stats['B'][:2]==[473097,0]
    assert len(batches)==12
    for name,obj in [('manifest',manifest),('slots',stats),('events',events)]:
        Path(name+'.json').write_text(json.dumps(obj,indent=1))
    np.savez_compressed('paired.npz',**out)
    np.savez_compressed('windows.npz',**{k+'_'+str(i):v for k,b in batches.items() for i,v in enumerate(b)})
if __name__=='__main__':main('--smoke' in sys.argv)
