"""Synthetic adapter for command-line smoke only; no simulator or trained model."""


def scene_factory(scene):
    def episode(case):
        index = (scene['humans'] + case) % 3
        return {'scene': scene['name'], 'case_id': case,
                'outcome': ('ReachGoal', 'Collision', 'Timeout')[index],
                'time': 4.0, 'path_length': 3.0}
    return episode


def broken_factory(scene):
    def episode(case):
        return {'scene': scene['name'], 'case_id': 0, 'outcome': 'Timeout'}
    return episode
