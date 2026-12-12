"""Reuse the mother runner and patch only this process's replay generation."""

import argparse
from functools import partial
from pathlib import Path
import sys

from p4 import run as mother


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--run-dir', required=True)
    args, _ = parser.parse_known_args()
    config = mother.load_config(args.config)
    method = config.get('method', {})
    expected = {'name': 'action_exchange', 'arm': method.get('arm'), 'window': 3,
                'stride': 3, 'slots_per_window': 6, 'terminal_mask': True,
                'tail_action': 'stop', 'target': 'one_step_max', 'replay_seed_offset': 1000003}
    if method != expected or method['arm'] not in ('exchange', 'visited', 'random_fork'):
        raise ValueError('Unrecognized or unfrozen action-exchange configuration')
    sys.path.insert(0, str(mother.UPSTREAM))
    from crowd_nav import train as upstream_train
    from .learning import ExchangeExplorer
    previous = upstream_train.Explorer
    try:
        upstream_train.Explorer = partial(ExchangeExplorer, arm=method['arm'],
            replay_seed=args.seed + method['replay_seed_offset'],
            audit_path=Path(args.run_dir) / 'action-exchange-stats.jsonl')
        return mother.main()
    finally:
        upstream_train.Explorer = previous


if __name__ == '__main__':
    main()
