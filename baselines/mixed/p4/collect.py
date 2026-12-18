"""Print completed run evidence; incomplete/failed runs never count as successes."""
import json
from pathlib import Path
import sys


def main():
    root = Path(sys.argv[1])
    rows = []
    for path in sorted(root.rglob('manifest.json')):
        row = json.loads(path.read_text())
        if 'git_hash' not in row:
            continue
        rows.append(dict(run=str(path.parent), seed=row['seed'], mode=row['mode'],
                         status=row['status'], exit_code=row['exit_code'], git_hash=row['git_hash'],
                         result=row.get('result'), error=row.get('error')))
    if not rows:
        raise RuntimeError('No run manifests found')
    print(json.dumps(rows, indent=2, allow_nan=False))
    if any(r['status'] != 'COMPLETED' or r['exit_code'] != 0 for r in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
