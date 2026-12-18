"""Five-human numerical audit against independent native CrowdSim replays, no training."""

import argparse
import configparser
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from crowd_nav.policy.sarl import SARL
from crowd_sim.envs.crowd_sim import CrowdSim
from crowd_sim.envs.policy.orca import ORCA
from crowd_sim.envs.utils.robot import Robot
from crowd_sim.envs.utils.state import JointState

from p4.run import ROOT, UPSTREAM
from .numerics import (Rules, bellman_backup, merge_certificate, rollout, sample_actions,
                       state_from_agents)


def make_env():
    env_config = configparser.RawConfigParser()
    env_config.read(str(UPSTREAM / 'crowd_nav/configs/env.config'))
    policy_config = configparser.RawConfigParser()
    policy_config.read(str(UPSTREAM / 'crowd_nav/configs/policy.config'))
    policy = SARL()
    policy.configure(policy_config)
    policy.set_device(torch.device('cpu'))
    policy.set_phase('test')
    policy.build_action_space(1.0)
    env = CrowdSim()
    env.configure(env_config)
    robot = Robot(env_config, 'robot')
    robot.set_policy(policy)
    env.set_robot(robot)
    policy.set_env(env)
    env.reset('train', 0)
    return env


def restore(env, robot, humans, clock):
    for target, source in zip([env.robot] + env.humans, [robot] + list(humans)):
        target.set(source.px, source.py, source.gx, source.gy, source.vx, source.vy,
                   source.theta, source.radius, source.v_pref)
    env.global_time = clock
    env.states = []


def check_state(actual, expected):
    np.testing.assert_allclose(actual.robot, expected.robot, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual.humans, expected.humans, rtol=0, atol=1e-12)
    assert actual.time == expected.time


def run_audit(cases=3, steps=36, seed=42):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env, replay_env = make_env(), make_env()
    policy = env.robot.policy
    rules = Rules.from_env(env)
    sampler = random.Random(seed + 1000003)
    teacher = ORCA()
    teacher.time_step = rules.dt
    result = dict(cases=cases, requested_steps=steps, humans=5, seed=seed, windows=0,
                  native_transition_checks=0, scalar_backup_checks=0, action_candidate_checks=0,
                  eligible_merges=0, certified_merges=0, max_merge_error=0.0,
                  early_terminal_branches=0, reward_different_windows=0, novel_source_slots=0,
                  max_target_error=0.0, max_candidate_error=0.0, terminal_records=[])
    started = time.monotonic()

    def values(states):
        with torch.no_grad():
            return policy.model(torch.stack([policy.transform(s.joint()) for s in states])).flatten().tolist()

    for case in range(cases):
        env.reset('train', case)
        for _ in range(steps // 3):
            plan = sample_actions(policy.action_space, sampler, 'exchange')
            snapshots = []
            complete = True
            for offset in range(3):
                snapshots.append((env.robot.get_full_state(), [h.get_full_state() for h in env.humans],
                                  env.global_time))
                action = teacher.predict(JointState(env.robot.get_full_state(),
                                         [h.get_observable_state() for h in env.humans]))
                _, _, done, _ = env.step(action)
                if done:
                    complete = offset == 2
                    break
            if not complete:
                break
            snapshots.append((env.robot.get_full_state(), [h.get_full_state() for h in env.humans],
                              env.global_time))
            actual = [state_from_agents(*snapshot) for snapshot in snapshots]
            frames = [s.humans for s in actual]
            branches = [rollout(actual[0], frames, sequence, rules) for sequence in plan]
            certificate = merge_certificate(*branches)
            result['windows'] += 1
            result['eligible_merges'] += int(certificate['eligible'])
            result['certified_merges'] += int(certificate['merged'])
            result['max_merge_error'] = max(result['max_merge_error'], certificate['max_error'] or 0)
            assert not certificate['eligible'] or certificate['merged']
            result['reward_different_windows'] += int([t.reward for t in branches[0]] !=
                                                       [t.reward for t in branches[1]])
            for branch in branches:
                restore(replay_env, *snapshots[0])
                for offset, transition in enumerate(branch):
                    check_state(state_from_agents(replay_env.robot, replay_env.humans, replay_env.global_time),
                                transition.state)
                    result['novel_source_slots'] += int(transition.state != actual[offset])
                    # The oracle independently computes each candidate's true ORCA next crowd.
                    expected_scores = []
                    expected_next = []
                    expected_terminal = []
                    expected_rewards = []
                    for action in policy.action_space:
                        humans, reward, terminal, _ = replay_env.onestep_lookahead(action)
                        robot = policy.propagate(transition.state.joint().self_state, action)
                        expected_next.append(state_from_agents(robot, humans, transition.state.time + rules.dt))
                        expected_rewards.append(reward)
                        expected_terminal.append(terminal)
                    gamma_bar = policy.gamma ** (rules.dt * env.robot.v_pref)
                    for reward, terminal, value in zip(expected_rewards, expected_terminal, values(expected_next)):
                        expected_scores.append(reward + (0 if terminal else gamma_bar * value))
                    target, _, candidates, scores = bellman_backup(transition.state, frames[offset + 1],
                                                                 policy.action_space, rules, policy.gamma, values)
                    for candidate, successor, reward, terminal in zip(candidates, expected_next,
                                                                     expected_rewards, expected_terminal):
                        check_state(candidate.next_state, successor)
                        assert abs(candidate.reward - reward) <= 1e-12 and candidate.done == terminal
                    difference = max(abs(a - b) for a, b in zip(scores, expected_scores))
                    target_error = abs(target - max(expected_scores))
                    assert difference <= 1e-7 and target_error <= 1e-7
                    result['max_candidate_error'] = max(result['max_candidate_error'], difference)
                    result['max_target_error'] = max(result['max_target_error'], target_error)
                    result['scalar_backup_checks'] += 1
                    result['action_candidate_checks'] += len(candidates)
                    _, reward, terminal, info = replay_env.step(transition.action)
                    assert abs(reward - transition.reward) <= 1e-12
                    assert terminal == transition.done and type(info).__name__ == transition.outcome
                    check_state(state_from_agents(replay_env.robot, replay_env.humans, replay_env.global_time),
                                transition.next_state)
                    result['native_transition_checks'] += 1
                    if transition.done:
                        result['early_terminal_branches'] += 1
                        result['terminal_records'].append(asdict(transition))
            if done:
                break
    result['elapsed_seconds'] = time.monotonic() - started
    result['old_hindsight_toy'] = {'hidden_futures': [[1.0, 0.0], [0.0, 1.0]],
                                  'old_E_max': 1.0, 'legal_max_E': 0.5, 'optimism': 0.5}
    result['status'] = 'NUMERICAL_AUDIT_PASSED'
    result['claims'] = 'No training and no navigation-benefit or novelty claim; training-distribution states only'
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError('Audit output already exists')
    result = run_audit()
    result['git_hash'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    result['worktree_dirty'] = bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain']))
    result['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(Path(__file__).parent.glob('*.py'))}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'terminal_records'}, allow_nan=False))


if __name__ == '__main__':
    main()
