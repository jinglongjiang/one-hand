import importlib.util
import json
import pytest
from pathlib import Path


spec = importlib.util.spec_from_file_location('futtok_r3_test', Path(__file__).resolve().parents[1] / 'scripts/futtok/futtok_r3.py')
r3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r3)


def test_machine_admission_limits(monkeypatch):
    def probe(load, mem_gib, free_gib, gpu=0):
        def call(host, script):
            return str(gpu) if 'nvidia-smi' in script else json.dumps([load, mem_gib * 1024 * 1024, free_gib * 1024**3])
        monkeypatch.setattr(r3, 'call', call)
    probe(6.5, 8, 3.5, 20000)
    assert r3.admit('4090')
    probe(6.51, 8, 3.5)
    assert not r3.admit('4090')
    probe(4.5, 3.5, 10)
    assert r3.admit('laptop')
    probe(4.5, 3.49, 10)
    assert not r3.admit('laptop')
    probe(11.01, 8, 10)
    assert not r3.admit('school')


def test_adoption_requires_same_starttime(monkeypatch):
    items = [{'arm':arm, 'seed':seed, 'pid':pid, 'host':'school', 'stem':str(pid), 'ticks':r3.STARTTICKS[arm,seed]}
             for (arm,seed),pid in r3.EXISTING.items()]
    ticks = {str(pid):r3.STARTTICKS[key] for key,pid in r3.EXISTING.items()}
    monkeypatch.setattr(r3.old, 'probe', lambda host, stem: {'ident':[stem,ticks[stem]], 'alive':True, 'exit':None})
    assert all(item['adopted'] for item in r3.adopt_jobs({'jobs':items}))
    items[0]['ticks'] = '41'
    with pytest.raises(RuntimeError, match='starttime'):
        r3.adopt_jobs({'jobs':items})
