"""Fail-closed provenance and paired case summaries for the W4 diagnostic."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
OUTCOMES = ("success", "collision", "timeout")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def start_run(output, config_paths, *, machine, seed, device, command):
    """Create a new run; require five tracked configs and a clean committed checkout."""
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True):
        raise RuntimeError("Diagnostic requires a clean, committed source tree")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    paths = [Path(path).resolve(strict=True) for path in config_paths]
    if len(paths) != 5 or len(set(paths)) != 5 or any(ROOT not in path.parents for path in paths):
        raise ValueError("Expected five distinct configuration files in the checkout")
    subprocess.run(["git", "ls-files", "--error-unmatch", "--"] +
                   [str(path.relative_to(ROOT)) for path in paths], cwd=ROOT,
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    inputs = {str(path.relative_to(ROOT)): {"contents": path.read_text(encoding="utf-8"), "sha256": sha256(path)}
              for path in paths}
    output = Path(output).resolve()
    if output == ROOT or ROOT in output.parents:
        raise ValueError("Output must be outside the source tree")
    output.mkdir(parents=True, exist_ok=False)
    ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
    manifest = dict(status="RUNNING", git_hash=revision, config_path=str(paths[0]), configurations=inputs,
                    machine=machine, seed=seed, device=str(device), command=list(command),
                    start_time=now(), end_time=None, exit_code=None, pid=os.getpid(), start_ticks=ticks,
                    python=sys.version)
    write_json(output / "manifest.json", manifest)
    return manifest


def summarize(records, rows, expected_cases, output):
    """Validate exact coverage and calculate transitions against the PPO-zero checkpoint."""
    ids = list(expected_cases)
    if (not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids)
            or not all(500 <= i < 1000 for i in ids)):
        raise ValueError("Expected unique held-out native val case IDs in 500..999")
    if not records:
        raise ValueError("No diagnostic checkpoints")
    points = [r["scheduled_episodes"] for r in records]
    if any(type(p) is not int for p in points) or len(set(points)) != len(points) or points != sorted(points) or 0 not in points:
        raise ValueError("Checkpoint schedules must be unique and ordered")
    grouped = {point: {} for point in points}
    expected = {case - 500: case for case in ids}
    for row in rows:
        point, case = row["scheduled_episodes"], row["case_id"]
        if (point not in grouped or case not in expected or case in grouped[point]
                or row["native_case_id"] != expected[case] or row["scene_seed"] != expected[case]):
            raise ValueError("Unexpected, duplicate, or mismatched diagnostic case")
        if (row["outcome"] not in OUTCOMES or type(row["steps"]) is not int or row["steps"] <= 0
                or not isinstance(row["reward"], (float, int)) or not math.isfinite(row["reward"])
                or not isinstance(row["initial_state_sha256"], str)
                or len(row["initial_state_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in row["initial_state_sha256"])):
            raise ValueError("Invalid diagnostic outcome, reward, or steps")
        grouped[point][case] = row
    curve, baseline = [], grouped[0]
    if set(baseline) != set(expected):
        raise ValueError("Incomplete PPO-zero baseline cases")
    root = Path(output).resolve()
    for record in records:
        point = record["scheduled_episodes"]
        cases = grouped[point]
        if (set(cases) != set(expected)
                or any(row["actual_episodes"] != record["actual_episodes"] for row in cases.values())
                or any(cases[i]["initial_state_sha256"] != baseline[i]["initial_state_sha256"]
                       for i in expected if i in baseline)):
            raise ValueError("Incomplete diagnostic cases or inconsistent checkpoint identity")
        counts = Counter(row["outcome"] for row in cases.values())
        path = (root / record["checkpoint"]).resolve(strict=True)
        if path.parent != root or not path.is_file():
            raise ValueError("Checkpoint must be a regular file in the run directory")
        transitions = None if point == 0 else {
            old: {new: sum(baseline[i]["outcome"] == old and cases[i]["outcome"] == new for i in expected)
                  for new in OUTCOMES} for old in OUTCOMES}
        curve.append(dict(**record, checkpoint_sha256=sha256(path),
                          outcomes={name: counts[name] for name in OUTCOMES}, paired_transitions=transitions))
    return curve


def finish_run(output, manifest, result, rows, records, expected_cases, exit_code):
    """Write case archive, verified result, then completion last; failures remain failures."""
    output = Path(output)
    if manifest.get("status") != "RUNNING" or type(exit_code) is not int:
        raise ValueError("Expected a running manifest and integer exit code")
    expected_cases = list(expected_cases)
    error = None
    reported_failure = exit_code != 0 or result.get("status") != "COMPLETED"
    try:
        if reported_failure:
            raise ValueError(result.get("error", "Diagnostic reported failure"))
        curve = summarize(records, rows, expected_cases, output)
        write_json(output / "cases.json", rows)
        result = dict(result, curve=curve, case_count=len(expected_cases), cases_sha256=sha256(output / "cases.json"))
        write_json(output / "result.json", result)
        manifest.update(status="COMPLETED", exit_code=0, end_time=now(), result_sha256=sha256(output / "result.json"))
    except Exception as exc:
        error = exc
        manifest.update(status="FAILED", exit_code=exit_code if exit_code else 1, end_time=now(),
                        error=f"{type(exc).__name__}: {exc}")
    write_json(output / "manifest.json", manifest)
    write_json(output / "completion.json", dict(state=manifest["status"], exit_code=manifest["exit_code"],
                                                 manifest_sha256=sha256(output / "manifest.json")))
    if error is not None and not reported_failure:
        raise error
    return result
