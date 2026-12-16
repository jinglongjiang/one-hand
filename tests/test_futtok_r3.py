import importlib.util
import json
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
