"""Use the audited mother runner; inject only this process's learning objects."""

import argparse
from functools import partial
import sys

from p4 import run as mother


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', required=True)
    args, _ = parser.parse_known_args()
    config = mother.load_config(args.config)
    method = config.get('method', {})
    if method != {'name': 'set_event_critic', 'discomfort_weight': 1.0,
                  'collision_attribution': 'uniform_swept_contacts'}:
        raise ValueError('Unrecognized or unfrozen event-critic method config')
    sys.path.insert(0, str(mother.UPSTREAM))
    from crowd_nav import train as upstream_train
    from crowd_nav.policy import sarl
    from crowd_nav.policy.policy_factory import policy_factory
    from p4.prototypes.event_critic.learning import EventExplorer, EventTrainer
    from p4.prototypes.event_critic.model import EventSARL
    previous = upstream_train.Trainer, upstream_train.Explorer, sarl.SARL, policy_factory['sarl']
    try:
        upstream_train.Trainer = partial(EventTrainer, discomfort_weight=method['discomfort_weight'])
        upstream_train.Explorer = EventExplorer
        sarl.SARL = policy_factory['sarl'] = EventSARL
        return mother.main()
    finally:
        upstream_train.Trainer, upstream_train.Explorer, sarl.SARL, policy_factory['sarl'] = previous


if __name__ == '__main__':
    main()
