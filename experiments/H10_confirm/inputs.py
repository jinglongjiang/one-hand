from prepare import *
import sys
sys.path.insert(0,str(P/'H7/responsive/src/scripts/responsive'))
import chain as h7
inputs={}
for a in h7.ARMS:
    for s in ([101] if a=='orca' else h7.SEEDS):
        name=h7.SCENES[0]
        if a=='dsrnn':
            run=P/f'H6/opponents3-runs/dsrnn-s{s}'
            r=get(run/'result.json')
            assert (r['status'],r['seed'],r['pooling'],r['start'])==('COMPLETED',s,'dsrnn','circle')
            src=P/'H6/opponents3-src'
            ck=run/r['final_checkpoint']
            base=P/f'H6/auto-chain/results/dsrnn-s{s}-eval/ppo/{name}/0-500'
        else:
            src,ck,base=h7.paths(a,s,name)
        tag=f'{a}-s{s}'
        assert sha(base/'cases.jsonl')==get(base/'completion.json')['sha256']['cases.jsonl']
        digest=sha(ck) if ck else None
        assert all(json.loads(row)['checkpoint_sha256']==digest for row in (base/'cases.jsonl').read_text().splitlines())
        for root in ('p4','third_party/KinematicRL'):
            for f in (src/root).rglob('*.py'):
                assert sha(f)==sha(R/'eval-src'/a/f.relative_to(src))
        inputs[tag]=dict(src=str(src),ck=str(ck) if ck else None,sha=digest)
        if ck:
            (R/'weights'/f'{tag}.zip').symlink_to(ck)
assert len(inputs)==31
save(R/'inputs.json',inputs)
