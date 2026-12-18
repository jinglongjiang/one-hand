"""External, read-only controller wait followed by one fresh Codex invocation."""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import shlex
import subprocess
import time


SCENES = ("circle_r4_h5", "square_w10_h10", "circle_r4_h10", "square_w10_h20",
          "circle_r6_h12", "square_w14_h20")


def process_identity(pid):
    try:
        fields = Path("/proc/{}/stat".format(pid)).read_text().rsplit(")", 1)[1].split()
        return int(fields[19]), fields[0]
    except FileNotFoundError:
        return None


def verify_suite_counts(metrics, expectation=None):
    if expectation is None:
        expected = {"completed_train_runs": 3, "completed_eval_runs": 3,
                    "completed_scenes": 18, "total_seeds": 3, "total_scenes": 18}
        return isinstance(metrics, dict) and all(type(metrics.get(k)) is int and metrics[k] == v for k, v in expected.items())
    try:
        methods, seeds, scenes = (expectation[k] for k in ("methods", "seeds", "scenes"))
        if (not methods or len(set(methods)) != len(methods) or seeds != [42, 47, 48] or
                scenes != list(SCENES) or expectation["episodes_per_scene"] != 500):
            return False
        runs, scene_count = len(methods) * len(seeds), len(methods) * len(seeds) * len(scenes)
        expected = dict(completed_train_runs=runs, completed_eval_runs=runs, completed_scenes=scene_count,
                        total_seeds=len(seeds), total_scenes=scene_count)
        if any(type(metrics.get(k)) is not int or metrics[k] != v for k, v in expected.items()):
            return False
        expected_keys = {(method, seed, mode) for method in methods for seed in seeds for mode in ("train", "eval")}
        rows = metrics["results"]
        keys = [(r["method"], r["seed"], r["mode"]) for r in rows]
        if len(keys) != len(expected_keys) or set(keys) != expected_keys:
            return False
        if set(metrics["by_method"]) != set(methods):
            return False
        for method in methods:
            arm = metrics["by_method"][method]
            if (arm["completed_train_seeds"] != seeds or arm["completed_eval_seeds"] != seeds or
                    arm["completed_scenes"] != len(seeds) * len(scenes)):
                return False
        for row in rows:
            if row["mode"] != "eval":
                continue
            results = row["result"]["scenes"]
            if [s["scene"] for s in results] != scenes:
                return False
            for scene in results:
                counts = scene["counts"]
                if (set(counts) != {"ReachGoal", "Collision", "Timeout"} or
                        any(type(n) is not int or n < 0 for n in counts.values()) or
                        sum(counts.values()) != expectation["episodes_per_scene"]):
                    return False
        return True
    except (KeyError, TypeError, AttributeError):
        return False


def verify_completion(run_dir, identity_mtime_ns):
    path = run_dir / "completion.json"
    if not path.exists():
        return {"state": "FAILED", "reason": "controller_exited_without_completion", "exit_code": None}
    try:
        completion = json.loads(path.read_text())
        if path.stat().st_mtime_ns < identity_mtime_ns:
            raise ValueError("completion predates controller identity")
        if completion.get("state") not in ("COMPLETED", "FAILED"):
            raise ValueError("invalid completion state")
        if type(completion.get("exit_code")) is not int:
            raise ValueError("exit_code must be an integer")
        success = completion["state"] == "COMPLETED" and completion["exit_code"] == 0
        plan_path = run_dir / "plan.json"
        plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
        expectation = plan.get("expectation")
        if "methods" in plan and expectation is None:
            raise ValueError("Paired plan has no frozen method/seed expectation")
        if expectation is not None:
            if (expectation["methods"] != list(plan["methods"]) or
                    sorted((a["method"], a["seed"]) for a in plan["assignments"]) !=
                    sorted((m, s) for m in expectation["methods"] for s in expectation["seeds"])):
                raise ValueError("Paired expectation differs from frozen assignments")
        if success and not verify_suite_counts(completion.get("metrics"), expectation):
            raise ValueError("Incomplete or duplicated method/seed/scene coverage")
        return {"state": "COMPLETED" if success else "FAILED",
                "reason": "completion_verified" if success else "controller_reported_failure",
                "exit_code": completion["exit_code"], "metrics": completion.get("metrics", {})}
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        return {"state": "FAILED", "reason": "invalid_completion", "detail": str(error), "exit_code": None}


def resource_snapshot():
    code = """import json,os,pathlib,subprocess
m=dict(line.split(':',1) for line in pathlib.Path('/proc/meminfo').read_text().splitlines())
r={'load':os.getloadavg(),'MemAvailable':m.get('MemAvailable','').strip()}
try:
 g=subprocess.run(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=4)
 r['gpu']=g.stdout.strip() if g.returncode==0 else 'unavailable'
except (OSError,subprocess.TimeoutExpired): r['gpu']='unavailable'
print(json.dumps(r))
"""
    result = {}
    for machine in ("local", "school", "4090", "laptop"):
        command = (["python3", "-c", code] if machine == "local" else
                   ["ssh", "-oBatchMode=yes", "-oConnectTimeout=4", machine, "python3 -c " + shlex.quote(code)])
        try:
            process = subprocess.run(command, capture_output=True, text=True, timeout=10)
            result[machine] = json.loads(process.stdout) if process.returncode == 0 else {"snapshot_exit_code": process.returncode}
        except (OSError, subprocess.TimeoutExpired, ValueError) as error:
            result[machine] = {"snapshot_error": type(error).__name__}
    return result


def wait_controller(run_dir):
    identity_path = run_dir / "controller.json"
    identity = json.loads(identity_path.read_text())
    if type(identity.get("pid")) is not int or identity["pid"] <= 0 or type(identity.get("start_ticks")) is not int:
        raise ValueError("controller.json requires positive pid and integer start_ticks")
    identity_mtime_ns = identity_path.stat().st_mtime_ns
    while True:
        current = process_identity(identity["pid"])
        if current is None or current[0] != identity["start_ticks"] or current[1] == "Z":
            break
        time.sleep(30)
    summary = verify_completion(run_dir, identity_mtime_ns)
    summary["controller"] = identity
    summary["process_end"] = ("not_present" if current is None else
                              "pid_reused" if current[0] != identity["start_ticks"] else "zombie_exited")
    status = run_dir / "status.json"
    if status.exists():
        try:
            summary["last_status"] = json.loads(status.read_text())
        except ValueError:
            summary["last_status"] = {"error": "invalid_json"}
    if summary["state"] != "COMPLETED":
        log = run_dir / "controller.log"
        if log.exists():
            with log.open(errors="replace") as stream:
                summary["error_log_last_20_lines"] = list(deque(stream, maxlen=20))
    summary["resources"] = resource_snapshot()
    destination = run_dir / "wait-summary.json"
    with destination.open("x") as stream:
        stream.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def trigger_once(run_dir, prompt_path, repo):
    prompt = prompt_path.read_text()
    prompt += "\n\n外部等待结果（先核验，退出不等于实验成功）：\n" + str(run_dir / "wait-summary.json")
    command = ["codex", "exec", "-m", "gpt-6.1-terra", "-c", 'model_reasoning_effort="high"',
               "-s", "danger-full-access", "-c", 'approval_policy="never"',
               "-C", str(repo), "--color", "never", "-o", str(run_dir / "handoff-response.md"), "-"]
    marker = run_dir / "handoff-trigger.json"
    with marker.open("x") as stream:
        stream.write(json.dumps({"state": "ATTEMPTED", "command": command}) + "\n")
    # One attempt only; no resume, model override file, retry, or hook-trust bypass.
    with (run_dir / "handoff.log").open("x") as log:
        try:
            process = subprocess.run(command, input=prompt, text=True, stdout=log, stderr=subprocess.STDOUT)
            exit_code = process.returncode
        except OSError as error:
            log.write(type(error).__name__ + ": " + str(error) + "\n")
            exit_code = 127
    marker.write_text(json.dumps({"state": "EXITED", "exit_code": exit_code, "command": command}) + "\n")
    return exit_code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("handoff_prompt", type=Path)
    args = parser.parse_args()
    args.handoff_prompt.read_text()
    run_dir = args.run_dir.resolve()
    summary = wait_controller(run_dir)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return trigger_once(run_dir, args.handoff_prompt, Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    raise SystemExit(main())
