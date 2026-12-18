"""Static paired method/seed train/eval chains; never retry or kill workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import hashlib
import logging
import os
from pathlib import Path
import shlex
import subprocess
import threading
import traceback

from p4.run import ROOT, dump, load_config, now, verify_source
from p4.wait import SCENES, process_identity, verify_suite_counts


ENTRIES = {"sarl": None, "set_event_critic": "p4/prototypes/event_critic/run.sh",
           "action_exchange": "p4/prototypes/action_exchange/run.sh"}


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    paired = "methods" in plan
    if paired:
        methods = plan["methods"]
        if not methods or set(methods) - set(ENTRIES) or "sarl" not in methods:
            raise ValueError("Paired plans require SARL and only recognized methods")
        budget = plan["budget"]
        if budget != dict(il_episodes=3000, il_epochs=50, train_episodes=2000, train_batches=100, batch_size=100):
            raise ValueError("The paired short protocol is frozen to 3000 IL / 2000 RL")
    else:
        if plan.get("config") != "configs/sarl.yaml":
            raise ValueError("Legacy controller requires configs/sarl.yaml")
        methods = {"sarl": plan["config"]}
    configs = {}
    for method, filename in methods.items():
        config_path = (ROOT / filename).resolve()
        if config_path.parent != ROOT / "configs":
            raise ValueError("Suite configs must be tracked files in configs/")
        config = load_config(config_path)
        if config["kind"] != "formal" or config["seeds"] != [42, 47, 48] or config["threads"] != 1:
            raise ValueError("Suite requires the formal three-seed protocol")
        if [s["name"] for s in config["evaluation"]["scenes"]] != list(SCENES):
            raise ValueError("Suite requires the six frozen scene identities")
        if config.get("method", {}).get("name", "sarl") != method:
            raise ValueError("Method does not match configuration")
        if paired and any(config["training"].get(k) != v for k, v in budget.items()):
            raise ValueError("Method budget differs from the frozen plan")
        if not paired and any(config["training"].get(k) != v for k, v in
                              dict(il_episodes=3000, il_epochs=50, train_episodes=10000, train_batches=100, batch_size=100).items()):
            raise ValueError("Legacy mother protocol remains 3000 IL / 10000 RL")
        configs[method] = config
    mother = configs["sarl"]
    for config in configs.values():
        if any(config[k] != mother[k] for k in ("training", "evaluation", "threads", "query_env", "seeds")):
            raise ValueError("All methods must use identical training/evaluation information and budgets")
    assignments = plan["assignments"]
    expected_keys = {(method, seed) for method in methods for seed in (42, 47, 48)}
    keys = [(a.get("method", "sarl"), a["seed"]) for a in assignments]
    if len(keys) != len(expected_keys) or set(keys) != expected_keys:
        raise ValueError("Exactly one assignment for every method x seed is required")
    lanes = {}
    matched = {}
    for a in assignments:
        if a["machine"] not in ("local", "school", "4090", "laptop") or a["device"] not in ("cpu", "cuda"):
            raise ValueError("Invalid machine/device")
        if not a["lane"] or any(not Path(a[k]).is_absolute() for k in ("repo", "env", "run_root")):
            raise ValueError("lane and absolute repo/env/run_root paths are required")
        previous = lanes.setdefault(a["lane"], a["machine"])
        if previous != a["machine"]:
            raise ValueError("A static lane must stay on one machine")
        if a["machine"] == "school":
            base = Path("/home/poult/Jasper的文档/paper4")
            if any(base not in Path(a[k]).parents for k in ("repo", "env", "run_root")):
                raise ValueError("All school paths must be below the paper4 directory")
            if Path(a["env"]).name != "jasper_p4" or base / "paper4-q1-runs" not in Path(a["run_root"]).parents:
                raise ValueError("School requires jasper_p4 and a fresh paper4-q1-runs suite subdirectory")
        if a["machine"] == "local" and Path(a["repo"]).resolve() != ROOT:
            raise ValueError("Local source must be this repository")
        if paired:
            identity = (a["machine"], a["env"], a["device"], a["lane"])
            if matched.setdefault(a["seed"], identity) != identity:
                raise ValueError("Each seed's methods must share one machine/environment/device/lane")
        method = a.get("method", "sarl")
        a["config"] = methods[method]
        a["expected_config"] = configs[method]
        a["config_sha256"] = hashlib.sha256((ROOT / methods[method]).read_bytes()).hexdigest()
    if sum(machine == "local" for machine in lanes.values()) > 1:
        raise ValueError("At most one local training lane")
    if paired:
        plan["expectation"] = dict(methods=list(methods), seeds=[42, 47, 48], scenes=list(SCENES), episodes_per_scene=500)
    return plan


def phase_path(assignment, mode):
    return Path(assignment["run_root"]) / phase_stem(assignment, mode)


def phase_stem(assignment, mode):
    prefix = assignment["method"] + "-" if "method" in assignment else ""
    return prefix + "s{}-{}".format(assignment["seed"], mode)


def phase_command(assignment, mode, git_hash):
    a = assignment
    directory = phase_path(a, mode)
    entry = ENTRIES[a.get("method", "sarl")]
    arguments = ([entry, mode] if entry else ["scripts/{}.sh".format(mode)])
    arguments += ["--config", a.get("config", "configs/sarl.yaml"),
                 "--seed", str(a["seed"]), "--run-dir", str(directory),
                 "--machine", a["machine"], "--device", a["device"]]
    if mode == "eval":
        arguments += ["--model-dir", str(phase_path(a, "train") / "model")]
    check = "import subprocess,sys; assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==sys.argv[1], 'source commit mismatch'"
    identity = """import json,os,pathlib,sys
pid=os.getppid()
fields=pathlib.Path('/proc/{}/stat'.format(pid)).read_text().rsplit(')',1)[1].split()
with pathlib.Path(sys.argv[1]).open('x') as f:
 json.dump({'pid':pid,'start_ticks':int(fields[19])},f)
 f.write('\\n')
"""
    worker = "set -euC\n{}\nexec {}\n".format(
        shlex.join([str(Path(a["env"]) / "bin/python"), "-c", identity, str(directory) + ".launcher.json"]),
        shlex.join(["env", "P4_ENV=" + a["env"], "nice", "-n", "19"] + arguments))
    shell = "set -euC\ncd {}\n{}\nmkdir -p {}\nif test -e {}; then exit 73; fi\n{} >{} 2>&1 </dev/null &\nworker=$!\nwait \"$worker\"\n".format(
        shlex.quote(a["repo"]),
        shlex.join([str(Path(a["env"]) / "bin/python"), "-c", check, git_hash]),
        shlex.quote(a["run_root"]), shlex.quote(str(directory)),
        shlex.join(["setsid", "nohup", "bash", "-c", worker]),
        shlex.quote(str(directory) + ".launch.log"))
    if a["machine"] == "local":
        return ["bash", "-c", shell]
    return ["ssh", "-oBatchMode=yes", "-oConnectTimeout=10", "-oServerAliveInterval=30",
            "-oServerAliveCountMax=3", a["machine"], "bash -c " + shlex.quote(shell)]


def read_evidence(assignment, mode):
    code = """import json,pathlib,sys
from collections import deque
p=pathlib.Path(sys.argv[1]); r={}
for name in ('manifest.json','completion.json','metrics.json'):
 q=p/name
 try: r[name]=json.loads(q.read_text()) if q.exists() else None
 except ValueError: r[name]={'read_error':'invalid_json'}
q=pathlib.Path(str(p)+'.launcher.json')
try: r['launcher.json']=json.loads(q.read_text()) if q.exists() else None
except ValueError: r['launcher.json']={'read_error':'invalid_json'}
q=pathlib.Path(str(p)+'.launch.log')
if q.exists():
 with q.open(errors='replace') as f: r['log_last_20_lines']=list(deque(f,maxlen=20))
print(json.dumps(r))
"""
    command = ["python3", "-c", code, str(phase_path(assignment, mode))]
    if assignment["machine"] != "local":
        command = ["ssh", "-oBatchMode=yes", "-oConnectTimeout=5", assignment["machine"], shlex.join(command)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        if result.returncode:
            return {"read_error": "evidence_transport_failed", "exit_code": result.returncode}
        return json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        return {"read_error": type(error).__name__}


def execute_phase(assignment, mode, git_hash, output):
    command = phase_command(assignment, mode, git_hash)
    stem = phase_stem(assignment, mode)
    dump(output / (stem + "-command.json"), command)
    with (output / (stem + "-transport.log")).open("x") as log:
        try:
            exit_code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        except OSError as error:
            log.write(type(error).__name__ + ": " + str(error) + "\n")
            exit_code = 127
    evidence = read_evidence(assignment, mode)
    dump(output / (stem + "-evidence.json"), evidence)
    return exit_code, evidence


def validate_completion(completion, assignment, mode, git_hash, checkpoint_hash=None):
    if not isinstance(completion, dict):
        raise ValueError("Missing completion; process exit does not prove success")
    expected = {"status": "COMPLETED", "exit_code": 0, "seed": assignment["seed"],
                "mode": mode, "git_hash": git_hash, "machine": assignment["machine"]}
    if any(completion.get(key) != value for key, value in expected.items()):
        raise ValueError("Completion identity/status/source mismatch")
    if type(completion.get("pid")) is not int or type(completion.get("start_ticks")) is not int:
        raise ValueError("Missing worker PID/start_ticks")
    if not completion.get("start_time") or not completion.get("end_time"):
        raise ValueError("Missing worker start/end time")
    if "expected_config" in assignment:
        if completion.get("config") != assignment["expected_config"] or completion.get("device") != assignment["device"]:
            raise ValueError("Worker configuration/device differs from the frozen assignment")
        if completion.get("config_path") != str(Path(assignment["repo"]) / assignment["config"]):
            raise ValueError("Worker configuration path differs from the frozen assignment")
    result = completion["result"]
    checksum = result["checkpoint_sha256"]
    if len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
        raise ValueError("Invalid checkpoint digest")
    expected_checkpoint = str(phase_path(assignment, "train") / "model/rl_model.pth")
    if result.get("checkpoint") != expected_checkpoint:
        raise ValueError("Checkpoint belongs to another run")
    if mode == "train":
        budget = assignment.get("expected_config", {}).get("training", {"train_episodes": 10000, "il_episodes": 3000})
        if result.get("rl_episodes") != budget["train_episodes"] or result.get("il_episodes") != budget["il_episodes"]:
            raise ValueError("Training did not use the frozen budget")
    else:
        if checksum != checkpoint_hash or result.get("training_git_hash") != git_hash:
            raise ValueError("Evaluation checkpoint/source differs from completed training")
        scenes = result["scenes"]
        if [s["scene"] for s in scenes] != list(SCENES):
            raise ValueError("Missing or reordered frozen scenes")
        for scene in scenes:
            counts = scene["counts"]
            if set(counts) != {"ReachGoal", "Collision", "Timeout"}:
                raise ValueError("Invalid outcome categories")
            if any(type(v) is not int or v < 0 for v in counts.values()) or sum(counts.values()) != 500:
                raise ValueError("Each formal scene must contain exactly 500 cases")
    return result


class Suite:
    def __init__(self, plan, output, git_hash):
        self.plan, self.output, self.git_hash = plan, Path(output), git_hash
        self.output.mkdir(parents=True, exist_ok=False)
        dump(self.output / "controller.json", {"pid": os.getpid(), "start_ticks": process_identity(os.getpid())[0]})
        dump(self.output / "plan.json", dict(plan, git_hash=git_hash, start_time=now()))
        self.lock = threading.Lock()
        self.failed = threading.Event()
        self.expectation = plan.get("expectation")
        methods = self.expectation["methods"] if self.expectation else ["sarl"]
        self.status = dict(state="RUNNING", completed_train_runs=0, completed_eval_runs=0,
                           completed_scenes=0, total_seeds=3, total_scenes=18 * len(methods),
                           active=[], failures=[], results=[])
        if self.expectation:
            self.status["by_method"] = {method: dict(completed_train_seeds=[], completed_eval_seeds=[], completed_scenes=0)
                                        for method in methods}
        self.logger = logging.getLogger("p4-suite-" + str(self.output))
        self.logger.setLevel(logging.INFO)
        handler = logging.FileHandler(str(self.output / "controller.log"), mode="x")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.logger.addHandler(handler)
        dump(self.output / "status.json", self.status)

    def chain(self, assignments):
        for assignment in assignments:
            checksum = None
            for mode in ("train", "eval"):
                with self.lock:
                    if self.failed.is_set():
                        return
                    key = phase_stem(assignment, mode)
                    self.status["active"].append(key)
                    dump(self.output / "status.json", self.status)
                self.logger.info("START %s machine=%s", key, assignment["machine"])
                evidence = {}
                try:
                    transport_exit, evidence = execute_phase(assignment, mode, self.git_hash, self.output)
                    if transport_exit != 0:
                        raise RuntimeError("Transport/worker exited {}; no automatic retry; remote state may need verification".format(transport_exit))
                    completed = evidence.get("completion.json")
                    result = validate_completion(completed, assignment, mode, self.git_hash, checksum)
                    if evidence.get("launcher.json") != {k: completed[k] for k in ("pid", "start_ticks")}:
                        raise ValueError("Completed worker does not match the detached launcher identity")
                    with self.lock:
                        self.status["completed_{}_runs".format(mode)] += 1
                        if mode == "eval":
                            self.status["completed_scenes"] += len(result["scenes"])
                        method = assignment.get("method", "sarl")
                        self.status["results"].append(dict(method=method, seed=assignment["seed"], machine=assignment["machine"], mode=mode, result=result))
                        if self.expectation:
                            arm = self.status["by_method"][method]
                            arm["completed_{}_seeds".format(mode)].append(assignment["seed"])
                            arm["completed_{}_seeds".format(mode)].sort()
                            if mode == "eval":
                                arm["completed_scenes"] += len(result["scenes"])
                    checksum = result["checkpoint_sha256"]
                    self.logger.info("VERIFIED %s", key)
                except Exception:
                    error = traceback.format_exc()
                    with self.lock:
                        self.failed.set()
                        self.status["state"] = "FAILED"
                        self.status["failures"].append(dict(run=key, error=error))
                    self.logger.error("FAILED %s\n%s\n%s", key, error, "".join(evidence.get("log_last_20_lines", [])))
                finally:
                    with self.lock:
                        self.status["active"].remove(key)
                        dump(self.output / "status.json", self.status)

    def run(self):
        lanes = {}
        for assignment in self.plan["assignments"]:
            lanes.setdefault(assignment["lane"], []).append(assignment)
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            futures = [pool.submit(self.chain, assignments) for assignments in lanes.values()]
            for future in as_completed(futures):
                future.result()
        complete = not self.failed.is_set() and verify_suite_counts(self.status, self.expectation)
        self.status["state"] = "COMPLETED" if complete else "FAILED"
        dump(self.output / "status.json", self.status)
        completion = dict(state=self.status["state"], exit_code=0 if complete else 1,
                          git_hash=self.git_hash, end_time=now(), metrics=self.status)
        dump(self.output / "completion.json", completion)
        self.logger.info("SUITE %s train=%s eval=%s scenes=%s", self.status["state"],
                         self.status["completed_train_runs"], self.status["completed_eval_runs"], self.status["completed_scenes"])
        return completion["exit_code"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    plan = load_plan(args.plan)
    git_hash = verify_source()
    output = Path(args.run_dir).resolve()
    if output == ROOT or ROOT in output.parents:
        raise ValueError("Suite artifacts must be outside the source repository")
    return Suite(plan, output, git_hash).run()


if __name__ == "__main__":
    raise SystemExit(main())
