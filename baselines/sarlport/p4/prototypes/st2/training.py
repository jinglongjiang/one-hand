"""Shared episode collection and value regression for ST² policy variants."""
import copy
import math
import random
import time
from collections import deque
from pathlib import Path

import torch
from torch.nn import functional as F

from crowd_sim.envs.policy.orca import ORCA
from p4.run import dump, now
from p4.prototypes.st2.replay import collect_episode, replay_rows


def _base_rows(trajectory, outcome, discount, target):
    return replay_rows(trajectory[1:], outcome, discount, target)


def _base_update(model, optimizer, rows):
    model.train()
    histories, labels = zip(*rows)
    histories = torch.stack(histories)
    parameter = next(model.parameters())
    histories = histories.to(device=parameter.device, dtype=parameter.dtype)
    prediction = model(histories)
    if prediction.shape != (len(rows),):
        raise ValueError('model must return one value per history')
    loss = F.mse_loss(prediction, prediction.new_tensor(labels))
    if not torch.isfinite(loss):
        raise ValueError('nonfinite value loss')
    optimizer.zero_grad()
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError('nonfinite value gradient')
    optimizer.step()
    return loss.item()


def train(env, policy, config, output, *, rows_for_episode=None, update_batch=None):
    """Train policy.model; callbacks accept (trajectory, outcome, discount, target)
    and (model, optimizer, rows), respectively. The update callback must reject
    nonfinite gradients before stepping. Returns the progress record.

    Random exploration and minibatch selection use separate seeded streams.
    Model initialization must be seeded by the caller before model construction.
    """
    c = config
    for key in ('il_episodes', 'il_epochs', 'rl_episodes', 'rl_batches'):
        if not isinstance(c[key], int) or c[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    for key in ('batch_size', 'target_interval', 'capacity'):
        if not isinstance(c[key], int) or c[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if c['epsilon_decay'] <= 0 or not 0 <= c['epsilon_start'] <= 1 or not 0 <= c['epsilon_end'] <= 1:
        raise ValueError('invalid epsilon schedule')
    if c['il_lr'] <= 0 or c['rl_lr'] <= 0:
        raise ValueError('learning rates must be positive')
    rows_for_episode = rows_for_episode or _base_rows
    update_batch = update_batch or _base_update
    model = policy.model
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    progress = {'status': 'running', 'config': dict(c), 'episodes': [],
                'il_epochs_completed': 0, 'il_updates': 0, 'rl_updates': 0,
                'il_rows': 0, 'rl_rows': 0, 'il_examples_used': 0, 'rl_examples_used': 0,
                'il_environment_steps': 0, 'rl_environment_steps': 0,
                'replay_rows': 0, 'replay_online_rows': 0, 'target_copies': 0,
                'rl_online_examples_used': 0, 'rl_batches_with_online': 0,
                'il_epochs': [], 'started_at': now()}

    def save_progress():
        dump(output / 'progress.json', progress)

    def batch_update(optimizer, rows, phase):
        loss = float(update_batch(model, optimizer, rows))
        if not math.isfinite(loss):
            raise ValueError('nonfinite value loss')
        progress[f'{phase}_updates'] += 1
        progress[f'{phase}_examples_used'] += len(rows)
        return loss

    def check_parameters():
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError('nonfinite value parameter')

    rng_explore = random.Random(c['seed'])
    rng_batch = random.Random(c['seed'] + 1)
    torch.manual_seed(c['seed'])
    discount = policy.gamma ** (policy.time_step * env.robot.v_pref)
    expert = ORCA()
    expert.time_step = policy.time_step
    expert.safety_space = c['orca_safety_space']

    def episode(case, phase, target=None, epsilon=0.):
        saved_state = random.getstate()
        random.setstate(rng_explore.getstate())
        try:
            trajectory, outcome, greedy, timings = collect_episode(
                env, policy, model, case, expert=expert if phase == 'il' else None, epsilon=epsilon)
        finally:
            rng_explore.setstate(random.getstate())
            random.setstate(saved_state)
        reset_info = dict(env.last_training_reset)
        if reset_info.get('case_id') != case or 'seed' not in reset_info or 'initial_sha256' not in reset_info:
            raise ValueError('training reset identity does not match requested case')
        rows = rows_for_episode(trajectory, outcome, discount, target)
        if outcome == 'Timeout' and rows:
            raise ValueError('timeout episodes must not contribute replay rows')
        progress['episodes'].append({'phase': phase, 'case': case, 'outcome': outcome,
                                     'steps': len(trajectory), 'eligible_rows': len(rows),
                                     'greedy_steps': greedy, 'epsilon': epsilon,
                                     'training_reset': reset_info})
        progress[f'{phase}_rows'] += len(rows)
        progress[f'{phase}_environment_steps'] += len(trajectory)
        save_progress()
        return rows

    save_progress()
    try:
        il_start = time.monotonic()
        progress['il_started_at'] = now()
        demonstrations = []
        for i in range(c['il_episodes']):
            demonstrations.extend(episode(c['il_start'] + i, 'il'))
        if c['il_epochs'] and not demonstrations:
            raise ValueError('no eligible demonstration rows')
        optimizer = torch.optim.AdamW(model.parameters(), lr=c['il_lr'])
        for epoch in range(c['il_epochs']):
            epoch_start = time.monotonic()
            losses = []
            order = list(range(len(demonstrations)))
            rng_batch.shuffle(order)
            for start in range(0, len(order), c['batch_size']):
                losses.append(batch_update(optimizer, [demonstrations[j] for j in order[start:start + c['batch_size']]], 'il'))
            check_parameters()
            progress['il_epochs_completed'] += 1
            progress['il_epochs'].append({'epoch': epoch + 1, 'last_loss': losses[-1],
                                          'mean_loss': sum(losses) / len(losses),
                                          'seconds': time.monotonic() - epoch_start})
            save_progress()
        torch.save(model.state_dict(), output / 'il.pt')
        progress['il_seconds'] = time.monotonic() - il_start
        progress['il_finished_at'] = now()
        memory = deque(((False, row) for row in demonstrations), maxlen=c['capacity'])
        del demonstrations
        progress['replay_rows'] = len(memory)
        if c['rl_episodes']:
            rl_start = time.monotonic()
            progress['rl_started_at'] = now()
            target = copy.deepcopy(model).eval().requires_grad_(False)
            progress['target_copies'] += 1
            optimizer = torch.optim.AdamW(model.parameters(), lr=c['rl_lr'])
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.9)
            for i in range(c['rl_episodes']):
                episode_start = time.monotonic()
                fraction = min(i / c['epsilon_decay'], 1.)
                epsilon = c['epsilon_start'] + fraction * (c['epsilon_end'] - c['epsilon_start'])
                for row in episode(c['online_start'] + i, 'rl', target, epsilon):
                    if len(memory) == memory.maxlen and memory[0][0]:
                        progress['replay_online_rows'] -= 1
                    memory.append((True, row))
                    progress['replay_online_rows'] += 1
                progress['replay_rows'] = len(memory)
                if c['rl_batches'] and not memory:
                    raise ValueError('no eligible replay rows')
                pool = list(memory)
                losses = []
                for _ in range(c['rl_batches']):
                    batch = rng_batch.sample(pool, min(c['batch_size'], len(pool)))
                    online_count = sum(online for online, _ in batch)
                    losses.append(batch_update(optimizer, [row for _, row in batch], 'rl'))
                    progress['rl_online_examples_used'] += online_count
                    progress['rl_batches_with_online'] += int(online_count > 0)
                check_parameters()
                progress['episodes'][-1].update(last_loss=losses[-1] if losses else None,
                                                 mean_loss=sum(losses) / len(losses) if losses else None,
                                                 seconds=time.monotonic() - episode_start)
                if c['rl_batches']:
                    scheduler.step()
                progress['rl_learning_rate'] = optimizer.param_groups[0]['lr']
                if (i + 1) % c['target_interval'] == 0:
                    target = copy.deepcopy(model).eval().requires_grad_(False)
                    progress['target_copies'] += 1
                if (i + 1) % 1000 == 0 and i + 1 < c['rl_episodes']:
                    torch.save(model.state_dict(), output / f'rl-{i + 1}.pt')
                save_progress()
            progress['rl_seconds'] = time.monotonic() - rl_start
            progress['rl_finished_at'] = now()
        torch.save(model.state_dict(), output / 'final.pt')
        progress['status'] = 'completed'
        progress['finished_at'] = now()
    except Exception as exc:
        progress['status'] = 'failed'
        progress['error'] = f'{type(exc).__name__}: {exc}'
        save_progress()
        raise
    save_progress()
    return progress
