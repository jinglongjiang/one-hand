"""Read upstream logs; never changes a running experiment."""
import csv
import json
from pathlib import Path
import re
import sys

METRIC = re.compile(r'(TRAIN|VAL|TEST)\s+(?:in episode (\d+) )?has success rate: ([\d.]+), collision rate: ([\d.]+), nav time: ([\d.]+), total reward: ([-\d.]+)')


def metric_rows(log):
    rows = []
    for match in METRIC.finditer(log):
        phase, episode, sr, cr, nav, reward = match.groups()
        rows.append(dict(phase=phase, episode=int(episode) if episode is not None else None,
                         success_rate=float(sr), collision_rate=float(cr), nav_time=float(nav), reward=float(reward)))
    return rows


def write_curve(log_path, output):
    rows = [row for row in metric_rows(Path(log_path).read_text()) if row['phase'] != 'TRAIN']
    with Path(output).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['phase', 'episode', 'success_rate', 'collision_rate', 'nav_time', 'reward'])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def count(root):
    total = 0
    for manifest_path in Path(root).rglob('manifest.json'):
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('mode') == 'eval':
            cases = manifest_path.parent / 'cases.jsonl'
            if cases.exists():
                with cases.open() as stream:
                    total += sum(1 for line in stream if line.endswith('\n'))
            continue
        if manifest.get('mode') != 'train':
            continue
        path = manifest_path.parent / 'model/output.log'
        if not path.exists():
            continue
        text = path.read_text()
        if 'Finish imitation learning. Weights saved.' in text:
            total += manifest['config']['training']['il_episodes']
        episodes = [row['episode'] for row in metric_rows(text) if row['phase'] == 'TRAIN' and row['episode'] is not None]
        total += max(episodes) + 1 if episodes else 0
    return total


if __name__ == '__main__':
    print(count(sys.argv[1]))
