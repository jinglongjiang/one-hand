from pathlib import Path
import hashlib, json
ROOT = Path(__file__).resolve().parents[1]
P0 = ROOT.parents[1]
CONFIRM = P0/'H10/confirm'
GST_PATH = next(Path('/home/abc/temp/CrowdNav_Prediction_AttnGraph/gst_updated/results').glob('*_rand/sj'))
ARMS = ('crowdnavpp','crowdnavpp-max','height')
SEEDS = range(101,106)
SCENES = json.loads((CONFIRM/'protocol.json').read_text())['old']
OUT = ['ReachGoal','Collision','Timeout']

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p,data):
    with p.open('x') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')

def reference(seed,scene):
    p = P0/f'E-local/runs/full-tsmaxcs-s{seed}-eval/ppo'/scene/'0-500'
    file = p/'cases.jsonl'
    assert sha(file)==json.loads((p/'completion.json').read_text())['sha256']['cases.jsonl']
    rows = [json.loads(x) for x in file.read_text().splitlines()]
    ck = json.loads((CONFIRM/'inputs.json').read_text())[f'tsmaxcs-s{seed}']['sha']
    assert len(rows)==500 and all(r['case_id']==i and r['scene_seed']==1000+i and r['scene']==scene
        and r['checkpoint_sha256']==ck and r['outcome'] in OUT for i,r in enumerate(rows))
    return rows

def gate():
    for name in ('DONE.json','verdict.json'):
        p = CONFIRM/name
        if p.exists():
            try:
                data=json.loads(p.read_text())
            except json.JSONDecodeError:
                return False
            return data.get('passed') is True and data.get('status','COMPLETED')=='COMPLETED'
    return True
