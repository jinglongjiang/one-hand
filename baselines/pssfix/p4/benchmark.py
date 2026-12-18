"""Short hardware screening, not navigation evidence or a training run."""
import argparse
import hashlib
import json
import platform
import time


def tensor_probe(torch, device, repetitions):
    torch.manual_seed(42)
    model = torch.nn.Sequential(torch.nn.Linear(65, 150), torch.nn.ReLU(),
                                torch.nn.Linear(150, 100), torch.nn.ReLU(),
                                torch.nn.Linear(100, 100), torch.nn.ReLU(), torch.nn.Linear(100, 1)).to(device)
    result = {}
    for batch, label in ((1, 'serial_value_proxy'), (81, 'batched_actions_proxy'), (100, 'training_batch_proxy')):
        torch.manual_seed(47)
        x = torch.randn(batch, 65).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        def step():
            output = model(x)
            if batch == 100:
                optimizer.zero_grad()
                loss = output.square().mean()
                loss.backward()
                optimizer.step()
                return loss.item()
            return output.sum().item()
        for _ in range(10):
            step()
        start = time.perf_counter()
        for _ in range(repetitions):
            step()
        elapsed = time.perf_counter() - start
        result[label] = dict(repetitions=repetitions, elapsed_seconds=elapsed, per_second=repetitions/elapsed)
    return result


def rollout_probe(torch, steps):
    import configparser
    from p4.run import UPSTREAM
    from crowd_nav.policy.sarl import SARL
    from crowd_sim.envs.crowd_sim import CrowdSim
    from crowd_sim.envs.utils.robot import Robot
    torch.manual_seed(42)
    policy_config = configparser.RawConfigParser()
    policy_config.read(str(UPSTREAM / 'crowd_nav/configs/policy.config'))
    policy = SARL()
    policy.configure(policy_config)
    policy.set_device(torch.device('cpu'))
    policy.set_phase('test')
    env_config = configparser.RawConfigParser()
    env_config.read(str(UPSTREAM / 'crowd_nav/configs/env.config'))
    env = CrowdSim()
    env.configure(env_config)
    robot = Robot(env_config, 'robot')
    robot.set_policy(policy)
    env.set_robot(robot)
    policy.set_env(env)
    observation = env.reset('test', 0)
    records = []
    start = time.perf_counter()
    for _ in range(steps):
        action = robot.act(observation)
        observation, reward, done, info = env.step(action)
        records.append([list(action), [robot.px, robot.py], reward, done, type(info).__name__])
        if done:
            break
    elapsed = time.perf_counter()-start
    return dict(steps=len(records), elapsed_seconds=elapsed, steps_per_second=len(records)/elapsed,
                records=records, records_sha256=hashlib.sha256(json.dumps(records).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--devices', nargs='+', choices=['cpu', 'cuda'], default=['cpu'])
    parser.add_argument('--repetitions', type=int, default=200)
    parser.add_argument('--rollout-steps', type=int, default=0)
    args = parser.parse_args()
    if args.repetitions < 1 or args.rollout_steps < 0:
        parser.error('repetitions must be positive and rollout-steps nonnegative')
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    results = dict(status='HARDWARE_SCREEN_ONLY', torch=torch.__version__, python=platform.python_version(), devices={})
    for device in args.devices:
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        results['devices'][device] = tensor_probe(torch, device, args.repetitions)
    if args.rollout_steps:
        results['rollout'] = rollout_probe(torch, args.rollout_steps)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
