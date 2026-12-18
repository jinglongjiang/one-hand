from archive import *
import io,zipfile,torch,pandas as pd
def record(a,s):
    if a.endswith('6k'):return P/f'H7/sat6000/runs/{a}-s{s}/training.json'
    if a=='mixed':return Path(f'sources/mixed-{s}.json')
    if a=='mixed5':return P/f'H6/mixed5-work/runs/s{s}/result.json'
    if a in opps[2:-1]:
        suffix={'pssfix':'-pssfix','dsrnnport':'-dsrnnport'}.get(a,'')
        return P/f'H6/opponents3-runs{suffix}/{a.replace("pssfix","pss")}-s{s}/result.json'
    if Path(f'sources/{a}-s{s}.json').exists():return Path(f'sources/{a}-s{s}.json')
    if a=='tsmax' and s>=104:return P/f'H6/auto-chain/tsmax-import/full-tsmax-s{s}/result.json'
    d=folder(a,s)
    if a in ('max','maxcs','tscs','tsmax'):
        d=P/f'E-local/runs/full-{a}-s{s}-eval'
        if a=='maxcs' and s<=103:d=P/f'G-results/school/runs/full-maxcs-s{s}-eval'
    return d.with_name(d.name[:-5])/'result.json'
def ckfile(a,s,r,f):
    if a=='mixed':return P/f'H7/responsive/checkpoints/mixed-s{s}.zip'
    if f.parent==Path('sources'):
        return P/f'H5-results/laptop/runs/full-{a}-s{s}'/r['final_checkpoint']
    return f.parent/r['final_checkpoint']
def ckstats(f):
    with zipfile.ZipFile(f) as z:
        load=lambda k:torch.load(io.BytesIO(z.read(k+'.pth')),map_location='cpu',weights_only=True)
        d=load('policy');o=load('policy.optimizer')
        pars={v.data_ptr():v.numel() for k,v in d.items() if not k.endswith('.positional_encoding')}
        assert len(pars)==len(o['param_groups'][0]['params']),(f,len(pars),len(o['param_groups'][0]['params']))
        updates={int(x['step']) for x in o['state'].values()}
        assert len(updates)==1
        meta=json.loads(z.read('data'))
        return sum(pars.values()),updates.pop(),meta['n_steps'],meta['batch_size'],meta['n_epochs']
def main():
    import math
    manifest=read(Path('manifest.json')); rows=[]; latency=read(P/'H7/latency/results.json')['meta']
    for a in arms:
        for s in seeds:
            f=record(a,s);r=read(f)
            assert r['status']=='COMPLETED' and r['seed']==s
            cont=a.endswith('6k')
            base=a[:-2] if cont else a
            b=read(record(base,s)) if cont else r
            if cont:assert r['source_sha256']==b['curve'][-1]['checkpoint_sha256']
            ck=r['checkpoint_sha256'] if cont else r['curve'][-1]['checkpoint_sha256']
            assert all(manifest[f'0/{a}/{s}/{sc}']['ck']==ck for sc in scenes),(a,s)
            end=r['records' if cont else 'curve'][-1]
            assert end['actual_episodes']==r['ppo_episodes']
            if not cont:assert end['updates']==r['ppo_updates'] and end['timesteps']==r['ppo_timesteps']
            sel=b['selection']; e,l=sel[0],sel[-1]
            assert len(sel)==9 and all(len(z['cases'])==100 for z in sel)
            i=np.argmax([z['mean_reward'] for z in sel])
            assert b['best_il_origin']==('BC-'+str(i+1) if i<5 else 'DAgger-'+str(i-4))
            if s==101:
                path=ckfile(a,s,r,f)
                assert sha(path)==ck,(a,path)
                params,adam,nsteps,batch,epochs=ckstats(path)
                assert adam==end['updates']*math.ceil(nsteps*6/batch),(a,adam,nsteps,batch,end)
                timed=latency['weights_sha256'].get({'B':'mother','pssfix':'pss'}.get(a,a))
                timing='同权重' if timed==ck else '异权重' if timed else '未测'
            cache=b.get('expert_cache',{}).get('status','未标')
            row=dict(arm=a,seed=s,expert=e['il_episodes'],demo=e['il_successes'],expert_steps=e['il_env_steps'],
                dagger=l['il_episodes']-e['il_episodes'],dagger_steps=l['il_env_steps']-e['il_env_steps'],
                teacher_actions=l['teacher_actions'],cache=('继承' if cont else cache),best=b['best_il_origin'],
                PPO=r['ppo_episodes'],steps=end['timesteps'],updates=end['updates'],adam=end['updates']*math.ceil(nsteps*6/batch),
                params=params,timing=timing,checkpoint=r['final_checkpoint'],sha256=ck,log=str(f.absolute()),log_sha=sha(f),
                demo_sha=b['demonstration_sha256'],n_steps=nsteps,batch=batch,epochs=epochs)
            rows.append(row)
        print(a,params,timing,nsteps,batch,epochs,flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==80
    print(df.groupby('arm',sort=False)[['expert','demo','expert_steps','dagger','dagger_steps','PPO','steps','updates','adam']].mean().to_string())
    print(df.groupby(['arm','cache']).size())
    df.to_csv('budget.csv',index=False)
if __name__=='__main__':main()
