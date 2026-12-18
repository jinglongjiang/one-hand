"""Queue each paper-four milestone once for the coordinating Codex session."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from uuid import UUID


MILESTONES = {
    "five_literature_files": (
        "W1 至 W5 的五份 lit.md 均已写入，请在乙窗口核实调研内容并更新汇总。",
        [f"lanes/W{index}/lit.md" for index in range(1, 6)],
    ),
    "directions": (
        "DIRECTIONS.md 已写入，请在乙窗口核对 Claude 的正式方向与当前授权。",
        ["DIRECTIONS.md"],
    ),
    "short_matrix_exit": (
        "两臂矩阵的等待进程已发布退出摘要，请在乙窗口核对原始完成记录、覆盖和错误。",
        ["lanes/L0/short-wake-summary.json"],
    ),
    "env_waiter_exit": (
        "4090 的既有环境等待进程已退出，请核对远端重试日志、退出码、锁版本与数值测试。",
        ["lanes/L0/4090-wait-exit", "lanes/L0/4090-wait-sentinel"],
    ),
}


def save(path, state):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def ready_evidence(project, paths):
    digests = {}
    for relative in paths:
        try:
            data = (project / relative).read_bytes()
        except FileNotFoundError:
            return None
        if not data.strip():
            return None
        digests[relative] = hashlib.sha256(data).hexdigest()
    return digests


def env_waiter_finished(project, expected):
    lane = project / "lanes/L0"
    identity_files = [lane / "4090-wait-pid", lane / "4090-wait-start-ticks"]
    if [int(path.read_text()) for path in identity_files] != expected:
        raise ValueError("4090 waiter identity differs from the designated PID and start ticks")
    exit_file, sentinel = (project / p for p in MILESTONES["env_waiter_exit"][1])
    try:
        exit_time = exit_file.stat().st_mtime_ns
        if exit_time < max(p.stat().st_mtime_ns for p in identity_files):
            return False
        if sentinel.stat().st_mtime_ns < exit_time or not exit_file.read_text().strip().isdigit():
            return False
    except FileNotFoundError:
        return False
    try:
        process = Path(f"/proc/{expected[0]}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return True
    return int(process[19]) != expected[1] or process[0] in ("X", "Z")


def deliver_ready(project, ledger, state):
    for name, (description, paths) in MILESTONES.items():
        if name in state["events"]:
            continue
        if name == "env_waiter_exit" and not env_waiter_finished(project, state["env_waiter"]):
            continue
        digests = ready_evidence(project, paths)
        if digests is None:
            continue
        event = {"delivery": "unconfirmed", "sha256": digests}
        state["events"][name] = event
        # The CLI has no idempotency key. Preserve an uncertain attempt for reconciliation.
        save(ledger, state)
        message = f"【第四篇乙窗口事件 {name}】{description}\n" + "\n".join(
            str(project / relative) for relative in paths
        )
        try:
            result = subprocess.run(
                ["codex", "queue", "--thread", state["thread"], "--resume", "--message", message],
                capture_output=True, text=True, errors="replace", timeout=45,
            )
            event["returncode"] = result.returncode
            event["delivery"] = "queued" if result.returncode == 0 else "needs_review"
            output = (result.stdout + result.stderr).casefold()
            event["resume"] = "warning_unconfirmed" if "warn" in output else "unconfirmed"
        except (OSError, subprocess.TimeoutExpired) as error:
            event["error"] = type(error).__name__
            event["delivery"] = "needs_review"
        save(ledger, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--thread", required=True, type=UUID)
    parser.add_argument("--env-waiter", required=True, type=int, nargs=2, metavar=("PID", "TICKS"))
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    ledger = project / "yi-event-relay.json"
    with (project / "yi-event-relay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        thread = str(args.thread)
        if min(args.env_waiter) <= 0:
            parser.error("Expected a positive waiter PID and start ticks")
        state = json.loads(ledger.read_text()) if ledger.exists() else {
            "thread": thread, "env_waiter": args.env_waiter, "events": {},
        }
        if state["thread"] != thread or state["env_waiter"] != args.env_waiter:
            parser.error("Existing ledger belongs to another thread or 4090 waiter")
        env_waiter_finished(project, args.env_waiter)
        ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
        state.update(pid=os.getpid(), start_ticks=ticks, status="waiting")
        save(ledger, state)
        while True:
            deliver_ready(project, ledger, state)
            if MILESTONES.keys() <= state["events"].keys():
                break
            time.sleep(30)
        success = all(event["delivery"] == "queued" for event in state["events"].values())
        state["status"] = "queued_all" if success else "needs_review"
        save(ledger, state)
        return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
