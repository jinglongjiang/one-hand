import os,runpy,sys
from unittest.mock import patch
from protocol import ROOT,CONFIRM,gate,ARMS,SEEDS
from chain import verify,identity,resources,execute
assert gate()
assert identity(os.getpid())['sid']!=int(sys.argv[1])
print('resources',resources())
verify()
with patch('chain.gate',return_value=False):
    jobs={'probe':dict(status='PENDING')}
    assert execute(jobs)=='PARTIAL' and jobs['probe']['status']=='PAUSED_H10'
with patch('pathlib.Path.exists',return_value=True),patch('pathlib.Path.read_text',return_value='{"status":"COMPLETED","passed":false}'):
    assert not gate()
with patch('pathlib.Path.exists',return_value=True),patch('pathlib.Path.read_text',return_value='{"status":"COMPLETED","passed":true}'):
    assert gate()
sys.argv=['report.py','test']
runpy.run_module('report',run_name='__main__')
print('PASS: freeze, session, H10 gate, budget, bootstrap, checkpoint hashes, scenes')
