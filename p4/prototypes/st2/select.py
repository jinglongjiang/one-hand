"""Validate a finished dev run's intermediate rl-N.pt checkpoints and pick the best by validation.

dev.py already validated final.pt (validation/); this adds validation-rl-N/ with the same validate()
and cases, then writes selection.json: highest ReachGoal, then lowest Collision, then earliest.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from p4.run import dump, seed_all
from p4.prototypes.st2.dev import check_split, environment
from p4.prototypes.st2.validation import validate


def rank(counts, episode):
    return (-counts['ReachGoal'], counts['Collision'], episode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    manifest = json.loads((args.run / 'manifest.json').read_text())
    if manifest['status'] != 'COMPLETED':
        raise ValueError('dev run did not complete')
    config = manifest['config']
    cases = list(check_split(config))
    seed_all(config['seed'], 1, args.device)
    env, policy = environment(config)
    policy.set_device(args.device)
    policy.set_phase('val')
    final_episode = config['rl_episodes']
    candidates = {final_episode: ('final.pt', 'validation')}
    for path in args.run.glob('rl-*.pt'):
        episode = int(path.stem.split('-')[1])
        candidates[episode] = (path.name, f'validation-rl-{episode}')
    def case_keys(stage):
        with (args.run / stage / 'episodes.jsonl').open() as stream:
            return [(row['case_id'], row['seed'], row['initial_sha256']) for row in map(json.loads, stream)]
    keys = case_keys('validation')
    table = []
    for episode in sorted(candidates):
        name, stage = candidates[episode]
        progress = args.run / stage / 'progress.json'
        if not progress.exists() or json.loads(progress.read_text()).get('status') != 'COMPLETED':
            policy.model.load_state_dict(torch.load(args.run / name, map_location='cpu', weights_only=True))
            validate(env, policy, args.run / stage, case_ids=cases, phase=config['validation_phase'])
        result = json.loads(progress.read_text())['result']
        if case_keys(stage) != keys:
            raise RuntimeError('checkpoints did not see identical validation cases')
        table.append(dict(episode=episode, checkpoint=name, counts=result['counts'],
                          sha256=hashlib.sha256((args.run / name).read_bytes()).hexdigest()))
    best = min(table, key=lambda row: rank(row['counts'], row['episode']))
    dump(args.run / 'selection.json', dict(rule='max ReachGoal, then min Collision, then earliest',
                                           phase=config['validation_phase'], cases=[cases[0], cases[-1]],
                                           best=best, table=table))
    print(json.dumps(best))


if __name__ == '__main__':
    main()
