import random, sys, time, json
from types import SimpleNamespace as NS
import numpy as np
import torch
from gymnasium.spaces import Box,Discrete
from protocol import ROOT, ARMS, SEEDS, SCENES, sha, save, reference, gate
from adapter import Batch, visible_discs, increments
from height_config import Config
from arguments import get_args

torch.set_num_threads(1)

def model(arm,seed,n,batch=None):
    height = arm=='height'
    if height:
        from training.networks.model import Policy
        from training.networks.storage import RolloutStorage
        from training.algo.ppo import PPO
        c=Config()
        c.training.cuda=False
        c.env.seed=seed
        a,p=c.training,c.ppo
        batch=batch or a.num_processes
        shapes=dict(robot_node=(1,5),spatial_edges=(n,4),detected_human_num=(1,),point_clouds=(1,180))
        action=Discrete(9)
        policy=c.robot.policy
        epoch,gamma=p.epoch,c.reward.gamma
        hidden=(c.SRNN.human_node_rnn_size,)
    else:
        from rl.networks.model import Policy
        from rl.networks.storage import RolloutStorage
        from rl.ppo.ppo import PPO
        argv=sys.argv
        try:
            sys.argv=['train','--no-cuda','--seed',str(seed)]
            a=p=c=get_args()
        finally: sys.argv=argv
        a.channel_max=arm=='crowdnavpp-max'
        batch=batch or a.num_processes
        shapes=dict(robot_node=(1,7),temporal_edges=(1,2),spatial_edges=(n,12),detected_human_num=(1,))
        action=Box(-1,1,(2,))
        policy='selfAttn_merge_srnn'
        epoch,gamma=p.ppo_epoch,p.gamma
        hidden=(a.human_node_rnn_size,a.human_human_edge_rnn_size)
    spaces={k:NS(shape=v) for k,v in shapes.items()}
    net=Policy(spaces,action,policy,c)
    net.base.nenv=batch
    buf=RolloutStorage(p.num_steps,batch,spaces,action,*hidden)
    opt=PPO(net,p.clip_param,epoch,p.num_mini_batch,p.value_loss_coef,p.entropy_coef,a.lr,a.eps,a.max_grad_norm)
    cfg=dict(arm=arm,seed=c.env.seed if height else a.seed,budget=int(a.num_env_steps),batch=batch,
        rollout=p.num_steps,epochs=epoch,minibatches=p.num_mini_batch,lr=a.lr,decay=a.use_linear_lr_decay,
        entropy=p.entropy_coef,clip=p.clip_param,value=p.value_loss_coef,gae=p.use_gae,gamma=gamma,
        lam=p.gae_lambda,proper=a.use_proper_time_limits,params=sum(t.numel() for t in net.parameters()))
    return net,buf,opt,cfg

def verify_max():
    torch.manual_seed(101)
    original=model(ARMS[0],101,5)[0]
    torch.manual_seed(101)
    changed=model(ARMS[1],101,5)[0]
    for k,t in original.state_dict().items(): assert torch.equal(t,changed.state_dict()[k])
    counts=[sum(p.numel() for p in net.parameters()) for net in (original,changed)]
    assert counts[0]==counts[1]
    x=torch.tensor([[[[1.,4.],[3.,2.],[100.,100.]]]])
    y=torch.zeros_like(x)
    for net,expected in [(original,[2.,3.]),(changed,[3.,4.])]:
        att=net.base.attn
        att.human_num=3
        out,_=att.att_func(y,y,x,torch.tensor([[[True,True,False]]]))
        assert out.flatten().tolist()==expected
    att=changed.base.attn
    assert sum(p.numel() for p in att.parameters())==32896
    for perm in ([0,1,2],[1,0,2]):
        out,_=att.att_func(y,y,-x[:,:,perm],torch.tensor([[[True,True,False]]]))
        assert out.flatten().tolist()==[-1.,-2.]
    assert visible_discs(np.array([[1.,0.],[2.,0.]]),np.array([.3,.3])).tolist()==[True,False]
    assert (increments[4]==0).all()
    print('CrowdNav++ / CrowdNav++-max params',*counts,'identical init; masked readout OK',flush=True)

def train(arm,seed,path,smoke):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net,buf,opt,cfg=model(arm,seed,5)
    b,t=cfg['batch'],cfg['rollout']
    height=arm=='height'
    assert torch.initial_seed()==seed==cfg['seed']
    assert (b,t,cfg['budget'])==((28,30,200000000) if height else (16,30,20000000))
    total=cfg['budget']//(b*t)
    updates=2 if smoke else total
    first=10000000*(seed-100)
    cfg.update(scene=SCENES[0],visible=False,dt=.25,first_scene_seed=2000+first,updates=updates,
               actual_steps=updates*b*t,smoke=smoke,torch=str(torch.__version__))
    print(cfg,flush=True)
    save(path/'config.json',cfg)
    batch=Batch(SCENES[0],b,height,True)
    for i in range(b): batch.reset(i,first+i)
    episodes=b
    done=np.zeros(b,bool)
    obs,_=batch.observe(done)
    for k,v in obs.items(): buf.obs[k][0].copy_(v)
    start=time.monotonic()
    for j in range(updates):
        if not gate():
            torch.save(dict(state=net.state_dict(),optimizer=opt.optimizer.state_dict(),updates=j),path/'paused.pt')
            raise SystemExit(42)
        if cfg['decay']:
            for group in opt.optimizer.param_groups: group['lr']=cfg['lr']*(1-j/total)
        for step in range(t):
            with torch.no_grad():
                states={k:v[step] for k,v in buf.recurrent_hidden_states.items()}
                val,act,logp,h=net.act(obs,states,buf.masks[step])
            assert torch.isfinite(act).all()
            rewards=np.zeros((b,1),np.float32)
            for i,u in enumerate(act.numpy()):
                result,rewards[i,0]=batch.step(i,u)
                done[i]=result is not None
                if done[i]:
                    batch.reset(i,first+episodes)
                    episodes+=1
            obs,extra=batch.observe(done)
            if smoke and batch.gst and done.any():
                assert not torch.stack(list(batch.gst.mask_buffer)[:-1])[:,done].any()
            masks=torch.from_numpy(~done).float()[:,None]
            buf.insert(obs,h,act,logp,val,torch.from_numpy(rewards)+extra,masks,torch.ones_like(masks))
        with torch.no_grad():
            nxt=net.get_value(obs,{k:v[-1] for k,v in buf.recurrent_hidden_states.items()},buf.masks[-1])
        buf.compute_returns(nxt,cfg['gae'],cfg['gamma'],cfg['lam'],cfg['proper'])
        losses=opt.update(buf)
        assert np.isfinite(losses).all()
        buf.after_update()
        if j%100==0 or j==updates-1:
            speed=(j+1)*t*b/(time.monotonic()-start)
            print('update',j+1,'episodes started',episodes,'loss',losses,'steps/s',round(speed,2),flush=True)
        if not smoke and (j+1)%5000==0 and j+1<updates:
            torch.save(net.state_dict(),path/f'policy-{j+1}.pt')
    batch.close()
    torch.save(dict(state=net.state_dict(),config=cfg),path/'final.pt')
    save(path/'training.json',dict(sha=sha(path/'final.pt'),steps_per_second=speed,episodes_started=episodes))

@torch.no_grad()
def evaluate(arm,seed,path,smoke):
    train_info=json.loads((path/'training.json').read_text())
    ck=path/'final.pt'
    assert sha(ck)==train_info['sha']
    data=torch.load(ck,map_location='cpu',weights_only=True)
    cfg=data['config']
    assert cfg==json.loads((path/'config.json').read_text())
    assert (cfg['arm'],cfg['seed'],cfg['smoke'])==(arm,seed,smoke)
    count=20 if smoke else 500
    b=20
    for scene in SCENES:
        name,_,n,r,w=scene
        refs=reference(seed,name)
        net,buf,_,_=model(arm,seed,n,b)
        net.load_state_dict(data['state'],strict=True)
        net.eval()
        batch=Batch(scene,b,arm=='height',False)
        rows=[]
        for first in range(0,count,b):
            if not gate(): raise SystemExit(42)
            torch.manual_seed(1000+first)
            if batch.gst: batch.gst.reset()
            states={k:v[0].clone() for k,v in buf.recurrent_hidden_states.items()}
            done=np.zeros(b,bool)
            for i in range(b):
                case=first+i
                digest=batch.reset(i,case)
                assert digest==refs[case]['initial_state_sha256'],(name,case,digest)
                rows.append(dict(case_id=case,scene_seed=1000+case,initial_state_sha256=digest))
            distance=np.zeros(b)
            for step in range(100):
                obs,_=batch.observe(done)
                _,act,_,states=net.act(obs,states,torch.ones(b,1),deterministic=True)
                assert torch.isfinite(act).all()
                for i,u in enumerate(act.numpy()):
                    if done[i]: continue
                    robot=batch.raw[i].robot
                    x,y=robot.px,robot.py
                    outcome,_=batch.step(i,u)
                    distance[i]+=np.hypot(robot.px-x,robot.py-y)
                    if outcome:
                        rows[first+i].update(outcome=outcome,path_length=float(distance[i]),steps=step+1,time=float(batch.raw[i].global_time))
                        done[i]=True
                if done.all(): break
            assert done.all()
        observed=[len(batch.raw[0].humans),batch.raw[0].circle_radius,batch.raw[0].square_width]
        assert observed==[n,r,w]
        batch.close()
        save(path/(name+'.json'),dict(scene=scene,observed=observed,visible=False,arm=arm,seed=seed,
              checkpoint_sha256=train_info['sha'],rows=rows))
        print('paired',arm,seed,name,len(rows),observed,flush=True)

if __name__=='__main__':
    mode,folder,*args=sys.argv[1:]
    smoke=mode=='smoke'
    assert mode in ('smoke','formal')
    if smoke: verify_max()
    for arm in ARMS if smoke else args[:1]:
        seed=101 if smoke else int(args[1])
        assert seed in SEEDS and arm in ARMS
        path=ROOT/folder/f'{arm}-s{seed}'
        path.mkdir(parents=True)
        train(arm,seed,path,smoke)
        evaluate(arm,seed,path,smoke)
    print('PASS',mode,flush=True)
