from archive import *
import re
D=dict(np.load('paired.npz'))
metrics=['成功','碰撞','超时','共同成功秒','共同成功米','robot','human','undetermined']
pairs=[]
def add(group,a,b,k,old=None,ref=False):
    x,y=D[a],D[b]
    if k<3:
        u=(x[...,k]-y[...,k])*100
    elif k<5:
        ok=x[...,0]*y[...,0]
        u=(x[...,k]-y[...,k])*ok
    else:u=((x[...,5]==k-4).astype(float)-(y[...,5]==k-4))*100
    sl=slice(0,1) if ref else slice(1,6)
    num=u[sl].sum(0)
    den=ok[sl].sum(0) if k in (3,4) else np.full_like(num,len(u[sl]))
    assert num.shape==(5,500)
    pairs.append((dict(group=group,a=a,b=b,metric=metrics[k],frozen=old),num,den))
def parsed(t):return [float(x) for x in re.findall(r'[+-]?\d+\.\d+',t)]
def ci(r):
    return [r.get('difference_pp',r.get('mean_pp'))]+r['ci95_pp']
def build():
    z=read(Path('original.json'))
    lines=z['table'].splitlines()
    for j,b in enumerate(['B','mixed','sarl','dsrnn','pssfix']):
        for k in range(4):add('主表',T,b,k,parsed(lines[34+8*j+k]))
    add('主表',T,'B',4,parsed(lines[222].split('|')[4]))
    for i,a in enumerate(abl[1:]):
        for k in range(4):add('消融',a,'B',k,parsed(lines[126+i].split('|')[5+k]))
    for k in range(3):
        add('开局',T,'mixed5',k,z['mix']['ci']['外推'+metrics[k]])
        add('移植','dsrnnport','dsrnn',k,z['port']['ci']['port-dsrnn 外推 '+metrics[k]])
    for a,b in [('B6k','B'),(T+'6k',T),(T+'6k','B6k')]:
        for k,key in enumerate(['success','collision','timeout']):
            add('续训',a,b,k,ci(z['sat']['comparisons'][a+'-'+(b if b.endswith('6k') else b+'3k')]['extrapolation'][key]))
    for b in opps:
        tag={'dsrnn':'dsrnn-plain','dsrnnport':'dsrnn','pssfix':'pss'}.get(b,b)
        orig=b=='dsrnn'
        v=z['plain'] if orig else z['r1']
        add('R1','R_'+T,'R_'+b,0,ci(v['comparisons'][tag]['extrapolation']))
        for prot,pre in [('invisible',''),('responsive','R_')]:
            attr=z['plain']['attribution'] if orig else z['r2']['comparisons']
            for k in [5,6,7]:
                add('R2-'+prot,pre+T,pre+b,k,ci(attr[prot][metrics[k]][tag]['extrapolation']))
    for a,b in [('max','B'),('tsmax','ts'),('maxcs','cstart'),(T,'tscs')]:
        for k in range(4):
            add('直接差',a,b,k, next((p['frozen'] for p,_,_ in pairs if p['a']==a and p['b']==b and p['metric']==metrics[k]),None))
            add('直接差5C',a,b,k,None,True)
    for b in ['maxcs','tsmax']:add('单因素',T,b,0)
    for label,coef in [('顺序×读出-普通',[1,-1,-1,0,1,0,0,0]),('顺序×读出-定时',[0,0,0,1,0,-1,-1,1]),('三阶',[-1,1,1,1,-1,-1,-1,1])]:
        num=sum(w*D[a][1:,:,:,0].sum(0)*100 for w,a in zip(coef,abl))
        pairs.append((dict(group='交互',a=label,b='0',metric='成功',frozen=None),num,np.full_like(num,5)))
def sign(bounds):return 1 if bounds[0]>0 else -1 if bounds[1]<0 else 0
def run(smoke):
    build()
    x=np.stack([np.stack([n,d],-1) for _,n,d in pairs],axis=-2)
    pt=x.sum((0,1))
    for j,(r,_,_) in enumerate(pairs):
        if r['frozen'] is not None:
            assert len(r['frozen'])==3 and abs(pt[j,0]/pt[j,1]-r['frozen'][0])<.00501,r
    N=20 if smoke else 10000
    def calc(indices):
        rng=np.random.default_rng(20261216)
        si=rng.integers(0,len(indices),(N,len(indices)))
        cases=rng.integers(0,500,(N,500))
        # Product of multinomial counts equals the crossed index expansion.
        block=x[indices]
        byseed=block.sum(1)
        total=byseed.sum(0)
        sums=np.zeros((N,len(pairs)*2))
        for j in range(0,N,400):
            c=cases[j:j+400]
            w=np.zeros((len(c),500))
            np.add.at(w,(np.arange(len(c))[:,None],c),1)
            for k,m in enumerate(block):
                sums[j:j+len(c)]+=(w@m.reshape(500,-1))*(si[j:j+len(c)]==k).sum(1)[:,None]
        sums=sums.reshape(N,-1,2)
        np.testing.assert_allclose(sums[0],block[si[0,:,None],cases[0,None,:]].sum((0,1)),atol=1e-8)
        assert (sums[...,1]>0).all()
        q=np.percentile(sums[...,0]/sums[...,1],[2.5,97.5],axis=0)
        return np.column_stack([total[:,0]/total[:,1],q.T])
    all5=calc(list(range(5)))
    loo=np.stack([calc([i for i in range(5) if i!=j]) for j in range(5)])
    rows=[]
    for j,(r,n,d) in enumerate(pairs):
        r.update(grouped=all5[j].tolist(),seed=(n.sum(1)/d.sum(1)).tolist(),loo=loo[:,j].tolist(),
                 flip=bool(r['frozen'] and sign(r['frozen'][1:])!=sign(all5[j,1:])))
        if r['flip'] or (r['group'] in ['R1','直接差','交互','单因素'] and r['metric']=='成功') or j<4:print(r['group'],r['a'],r['b'],r['metric'],r['grouped'],r['flip'])
        rows.append(r)
    print(len(rows),'contrasts',sum(r['flip'] for r in rows),'flips')
    if not smoke:Path('intervals.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1,allow_nan=False))
if __name__=='__main__':run('--smoke' in sys.argv)
