"""Use the frozen trajectory recorder with evaluation-only opponent adapters."""
import argparse
import json
from pathlib import Path
from types import MethodType
import numpy as np
import torch
from stable_baselines3 import PPO
from p4.evaluation import SCENES
from p4.prototypes.kinematic_handoff import traj_record as rec
from p4.prototypes.kinematic_handoff.varying import encode_varying

H = 20

class Agent:
    def __init__(self, checkpoint, arm):
        self.sha = rec.sha256(checkpoint)
        self.policy = PPO.load(checkpoint, device='cpu').policy
        self.policy.set_training_mode(False)
        self.enc = self.policy.features_extractor
        self.arm = arm
        self.label = arm
        self.slot_windows = 0
        self.slot_mismatch = 0
        assert self.enc.n_past == 4
        if arm == 'mixed':
            self.enc.forward_method = lambda obs: encode_varying(self.enc, obs, H)
        else:
            assert self.enc.pooling == arm
            self.enc.forward = MethodType(self.forward, self.enc)

    def forward(self, enc, obs):
        frame = obs.reshape(obs.shape[0], 4, 8 + 6 * H)
        robots = frame[..., :8]
        humans = frame[..., 8:8+5*H].reshape(-1, 4, H, 5)
        mask = frame[..., -H:].bool()
        if self.arm == 'pss':
            return enc.encode_raw(robots[:, -1], humans[:, -1], mask[:, -1])
        rp, hp = enc.transform_to_polar(robots, humans)
        if not torch.all(hp[..., 0][~mask] >= 100):
            raise ValueError('Padded slots do not satisfy the trained encoder mask')
        joint = torch.cat((hp, rp.unsqueeze(-2).expand(-1, -1, H, -1)), -1)
        return enc.encode(joint)

    def reset(self, raw):
        pass

    def act(self, obs, raw):
        if self.arm == 'dsrnn':
            frames = np.array(obs, copy=True).reshape(4, 8+6*H)
            history = raw.sensor_mask[-4:]
            history = [history[0]] * (4-len(history)) + history
            packed_ids = [np.flatnonzero(seen) for seen in history]
            for slot in range(H):
                occupants = {int(ids[slot]) for ids in packed_ids if slot < len(ids)}
                self.slot_windows += 1
                self.slot_mismatch += len(occupants) > 1
            for frame, seen in zip(frames, history):
                ids = np.flatnonzero(seen)
                assert len(ids) == int(frame[-H:].sum())
                packed = frame[8:8+H*5].reshape(H, 5).copy()
                aligned = np.zeros((H, 5), dtype=frame.dtype)
                aligned[:, :2] = -100
                aligned[ids] = packed[:len(ids)]
                frame[8:8+H*5] = aligned.ravel()
                frame[-H:] = 0
                frame[-H+ids] = 1
            obs = frames.ravel()
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            action = self.policy._predict(x, deterministic=True).cpu().numpy()[0]
            value = float(self.policy.predict_values(x)[0, 0])
        return action, value, None, np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--arm', required=True, choices=['mixed', 'sarl', 'dsrnn', 'pss'])
    p.add_argument('--scene', required=True)
    p.add_argument('--cases', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    start, stop = map(int, a.cases.split(':'))
    assert 0 <= start < stop <= 500
    scene = next(s for s in SCENES if s[0] == a.scene)
    agent = Agent(a.checkpoint, a.arm)
    sim = rec.yaml_file(rec.NATIVE / 'configs' / 'sim_benchmark.yaml')
    rows = rec.record_scene(agent, a.scene, scene, sim, list(range(start, stop)), Path(a.output))
    print(json.dumps({'outcomes': {o: sum(r['outcome'] == o for r in rows) for o in ('ReachGoal', 'Collision', 'Timeout')}, 'packed_slot_windows': agent.slot_windows, 'packed_slot_mismatch': agent.slot_mismatch}))

if __name__ == '__main__':
    main()
