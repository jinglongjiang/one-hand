import check as c
import torch,numpy as np,pandas as pd,time,os
from archive import *
def samples():
    random=np.random.default_rng(20261216)
    synth=np.random.default_rng(20261217)
    worlds=[c.scene(synth) for _ in range(50)]
    for n in c.NS:
        x=torch.tensor([c.raw_obs(r,[h]+far[:n-1]) for r,h,far in worlds],dtype=torch.float32)
        yield 'synthetic','synthetic','synthetic',n,x,torch.zeros(50,dtype=torch.long),torch.from_numpy(random.integers(n,size=50)),None
    with np.load('windows.npz') as z:
        for sc in scenes:
            n=int(sc.split('_h')[-1])
            for a in [T,'B']:
                x,k,v=[z[f'{a}_{sc}_{i}'] for i in range(3)]
                yield 'real',a,sc,n,torch.from_numpy(x),torch.from_numpy(k),torch.from_numpy(random.integers(n,size=len(k))),v
def remove(x,k,n,real):
    b=len(x); f=x.reshape(b,4,-1)
    h=f[:,:,8:8+5*(20 if real else n)].reshape(b,4,-1,5)[:,:,:n]
    keep=torch.arange(n)[None,:]!=k[:,None]
    other=h.transpose(1,2)[keep].reshape(b,n-1,4,5).transpose(1,2)
    if real:return c.observations(f[:,:,:7].numpy(),other.numpy())
    return torch.cat((f[:,:,:8],other.reshape(b,4,-1),torch.ones(b,4,n-1)),2).reshape(b,-1)
def measure(net,x,full,k,n,real):
    y,f,z=full
    y0,f0,z0=c.aggregate(net,remove(x,k,n,real))
    z=z[:,:n]; z0=z0[:,:n-1]
    i=torch.arange(len(k)); own=z[i,k]
    rest=z[torch.arange(n)[None,:]!=k[:,None]].reshape_as(z0)
    before=rest.amax(1);after=z0.amax(1)
    win=own>before; persist=own>after
    fixed=(own>=1)&(before<=0)&(after<=0)
    if c.arm_of(net.policy.features_extractor)=='tsmax':
        torch.testing.assert_close(y,z.amax(1));torch.testing.assert_close(y0,after)
    else:
        torch.testing.assert_close(y.reshape(len(k),4,-1)[:,-1],z.mean(1),atol=1e-5,rtol=1e-5)
    frac=lambda v:v.float().mean(1)
    return pd.DataFrame(dict(agg_diff=(y-y0).norm(dim=1),feat_diff=(f-f0).norm(dim=1),pre=frac(win),post=frac(persist),
        joint=frac(win&persist),fixed_pre=frac((own>=1)&(before<=0)),fixed_post=frac((own>=1)&(after<=0)),
        fixed_joint=frac(fixed),nonnegative=frac(fixed&(rest.amin(1)>=0)&(z0.amin(1)>=0))))
def main(smoke):
    torch.set_num_threads(1)
    ref=read(Path('check.json'))
    data=list(samples()); results=[]
    for name,obj in ref['models'].items():
        a,ss=name.split('-s'); s=int(ss)
        if smoke and s!=101:continue
        assert os.getloadavg()[0]<=10.5
        ck=Path(name+'.zip') if a==T else Path(f'../../../p0-B/runs/full-s{s}/policy-2995.zip')
        assert sha(ck)==obj['sha256']
        net=c.PPO.load(str(ck),device='cpu');net.policy.set_training_mode(False)
        start=time.monotonic()
        for ds,src,sc,n,x,k,r,v in data:
            if smoke and not (ds=='synthetic' and n==5 or ds=='real' and sc==scenes[-1]):continue
            for j in range(0,len(x),100):
                ix=slice(j,j+100)
                full=c.aggregate(net,x[ix])
                if v is not None and a==src and s==101:
                    with torch.no_grad():
                        val=net.policy.value_net(net.policy.mlp_extractor.forward_critic(full[1]))
                    np.testing.assert_allclose(val.numpy().ravel(),v[ix],rtol=1e-5,atol=1e-5)
                for kind,person in [('target',k),('random',r)]:
                    m=measure(net,x[ix],full,person[ix],n,ds=='real')
                    results.append(m.assign(dataset=ds,model=a,seed=s,N=n,source=src,scene=sc,case=np.arange(j,j+len(m)),kind=kind,
                                            person=person[ix].numpy(),same=(k[ix]==r[ix]).numpy()))
                if smoke:break
        print(name,round(time.monotonic()-start,2),flush=True)
    q=pd.concat(results,ignore_index=True)
    keys=['dataset','model','seed','N','kind']
    assert not q.duplicated(keys+['source','scene','case']).any()
    assert (q.joint<=q.pre).all() and (q.joint<=q.post).all()
    assert np.isfinite(q.loc[:,'agg_diff':'nonnegative']).all().all()
    if smoke:return
    assert len(q)==124000
    m=q.groupby(keys+['source','scene'])[list(q.loc[:,'agg_diff':'nonnegative'])+['same']].mean().groupby(level=list(range(5))).mean()
    for row in ref['by_seed']:
        for met in ('agg_diff','feat_diff'):
            np.testing.assert_allclose(m.loc[tuple(row[k] for k in keys[:-1])+('target',),met],row[met],rtol=1e-5,atol=1e-5)
    q.to_csv('deletion.csv.gz',index=False)
    m.reset_index().to_csv('probe-seeds.csv',index=False)
    print('validated',len(q))
if __name__=='__main__':main('--smoke' in sys.argv)
