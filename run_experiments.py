"""Run CSRL and the baselines on clinical photographs of external ocular lesions."""

import argparse
import csv
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "external_ocular_lesions"
SHOTS = (3, 5)
METHODS = ("dn4", "frn", "deepemd", "feat", "msenet", "relationnet", "trna",
           "dsn", "ctx", "labelprop", "deepbdc", "qsformer", "helavfa")
PAPERS = {
    "densenet121": ("s41746-022-00571-3", "densenet121-a639ec97.pth"),
    "efficientnet_v2_s": ("s41746-025-01539-9", "efficientnet_v2_s-dd5fe13b.pth"),
}


@dataclass(frozen=True)
class Stage:
    group: str
    script: str
    name: str
    expected: tuple
    arguments: tuple
    requires: tuple = ()

    def command(self):
        return [sys.executable, "-u", str(ROOT / self.script), *map(str, self.arguments)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_inputs():
    expected_paths = set()
    checksum_path = ROOT / "reference" / "DATA_WEIGHTS_SHA256SUMS.txt"
    for line in checksum_path.read_text(encoding="utf-8-sig").splitlines():
        expected, relative = line.split("  ", 1)
        expected_paths.add(relative)
        path = ROOT / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Data/weight checksum mismatch: {relative}")
    actual_paths = {path.relative_to(ROOT).as_posix() for directory in (ROOT / "data", ROOT / "weights")
                    for path in directory.rglob("*") if path.is_file()}
    if actual_paths != expected_paths:
        raise RuntimeError(f"Unexpected or missing data files: {sorted(actual_paths ^ expected_paths)}")

    manifest = read_json(DATA / "dataset_manifest.json")
    observed = set()
    for split, expected_count in (("base", 2818), ("val", 187), ("test", 298)):
        classes = {path.name: sum(1 for image in path.iterdir()
                                  if image.suffix.lower() in {".jpg", ".jpeg", ".png"})
                   for path in (DATA / split).iterdir() if path.is_dir()}
        if (set(classes) != set(manifest[f"{split}_classes"]) or observed.intersection(classes)
                or sum(classes.values()) != expected_count or min(classes.values()) < 20):
            raise RuntimeError(f"Invalid {split} split: {classes}")
        observed.update(classes)
        print(f"{split}: {len(classes)} classes, {sum(classes.values())} images", flush=True)
    print(f"Verified {len(expected_paths)} data and weight files.", flush=True)


class StageFailure(RuntimeError):
    def __init__(self, stage, log):
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 32768))
            tail = stream.read().lower()
        self.oom = b"cuda out of memory" in tail or b"torch.outofmemoryerror" in tail
        super().__init__(f"{stage.name} failed or did not write its required outputs. See {log}")


def complete_stage(log, stage):
    if not all(path.is_file() for path in stage.expected):
        raise StageFailure(stage, log)
    log.with_suffix(".done").touch()


def run_stage(run, stage, env):
    log = run / "logs" / f"{stage.name}.log"
    command = stage.command()
    print(f"Running {stage.name}. Log: {log}", flush=True)
    with log.open("a", encoding="utf-8") as output:
        output.write(shlex.join(command) + "\n")
        output.flush()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        raise StageFailure(stage, log)
    complete_stage(log, stage)


def main_method(run, args, trainer_budget, test_episodes):
    out = run / "main_method"
    out.mkdir(exist_ok=True)
    smoke = args.smoke
    for shot in SHOTS:
        common = (*trainer_budget, "--k_shot", shot)
        for variant in ("proto", "dual"):
            stage = f"s1_{variant}_{shot}"
            stage_out = out / stage
            yield Stage("main", "code/train_stage1_ddp.py", stage, (stage_out / "best.pt",),
                        (*common, "--out_dir", stage_out, "--model_variant", variant, "--skip_test",
                         "--epochs", 1 if smoke else 40, "--eval_every", 2,
                         "--episode_batch", 1 if smoke else args.episode_batch))
        stage_out = out / f"primary_{shot}"
        legacy_out = out / f"chapter4_{shot}"
        if not stage_out.is_dir() and (legacy_out / "best.pt").is_file():
            stage_out = legacy_out
        stage = stage_out.name
        yield Stage("main", "code/train_primary_ddp.py", stage, (stage_out / "best.pt",),
                    (*common, "--out_dir", stage_out, "--variant", "relation",
                     "--init_checkpoint", out / f"s1_dual_{shot}" / "best.pt", "--no_pretrained",
                     "--epochs", 1 if smoke else 10, "--patience", 0 if smoke else 4,
                     "--episode_batch", 1 if smoke else args.episode_batch, "--lr", "0.001",
                     "--dense_weight", "0.9", "--bcaa_lambda", "0.01", "--local_width", 4,
                     "--attention_hidden", 4, "--attention_limit", "0.1", "--agg_topk", 3),
                    requires=(f"s1_dual_{shot}",))
        results = out / "evaluation"
        yield Stage("main", "code/run_main_method.py", f"evaluate_main_{shot}",
                    (results / f"correction_recipe_{shot}.json", results / f"final_{shot}.json"),
                    ("--data-root", DATA, "--run-root", out, "--shot", shot,
                     "--val-episodes", 3 if smoke else 1000, "--test-episodes", test_episodes),
                    requires=(f"s1_proto_{shot}", f"s1_dual_{shot}", stage))


def fewshot_baselines(run, args, trainer_budget, test_episodes):
    for method in METHODS:
        for shot in SHOTS:
            stage = f"{method}_{shot}shot"
            out = run / "fewshot_baselines" / stage
            yield Stage("fewshot", "external/train_external_baselines_ddp.py", stage,
                        (out / "best.pt", out / "final.json"),
                        (*trainer_budget, "--method", method, "--k_shot", shot, "--out_dir", out,
                         "--epochs", 1 if args.smoke else 20, "--episode_batch", 1 if args.smoke else 4,
                         "--final_ep", test_episodes, "--run_test"))


def npj_baselines(run, args, test_episodes):
    for model, (_, weights) in PAPERS.items():
        out = run / "npj_baselines" / model
        smoke_options = ("--max_train_batches", 1) if args.smoke else ()
        yield Stage("npj", "npj/paper_backbone_linear_probe.py", model,
                    (out / "backbone.pt", out / "paper_linear_probe_results.json"),
                    ("--model", model, "--weights", ROOT / "weights" / weights,
                     "--data_root", DATA, "--out_dir", out, "--epochs", 1 if args.smoke else 15,
                     "--batch_size", 4 if args.smoke else args.paper_batch_size,
                     "--val_episodes", 3 if args.smoke else 1000, "--test_episodes", test_episodes,
                     *smoke_options))


def read_process(pid):
    stat = (Path("/proc") / str(pid) / "stat").read_text()
    fields = stat.rsplit(") ", 1)[1].split()
    return fields[0], int(fields[1]), int(fields[49])


def take_over(run, stage, old_pid, worker_pid):
    """Let the live worker finish, then replace only the stopped launcher."""
    old = Path("/proc") / str(old_pid)
    worker = Path("/proc") / str(worker_pid)
    old_args = old.joinpath("cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    worker_args = worker.joinpath("cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    if (old_args[-2:] != [b"run_experiments.py", b"all"]
            or old.joinpath("cwd").resolve() != ROOT
            or worker_args != list(map(os.fsencode, stage.command()))
            or read_process(worker_pid)[1] != old_pid):
        raise RuntimeError("Previous launcher or worker does not match the selected stage.")
    os.kill(old_pid, signal.SIGSTOP)
    print(f"Keeping live stage {stage.name} (PID {worker_pid}); paused its sequential launcher.", flush=True)

    def finish_worker():
        try:
            while True:
                state, parent, status = read_process(worker_pid)
                if parent != old_pid:
                    raise RuntimeError("The inherited worker no longer belongs to the previous launcher.")
                if state == "Z":
                    break
                time.sleep(2)
            if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
                raise RuntimeError(f"Inherited stage {stage.name} failed with wait status {status}.")
            complete_stage(run / "logs" / f"{stage.name}.log", stage)
            os.kill(old_pid, signal.SIGKILL)
        except BaseException:
            os.kill(old_pid, signal.SIGCONT)
            raise

    return finish_worker


def dispatch(run, stages, env, jobs, takeover):
    completed = set()
    pending = []
    for stage in stages:
        log = run / "logs" / f"{stage.name}.log"
        if log.with_suffix(".done").is_file():
            if not all(path.is_file() for path in stage.expected):
                raise RuntimeError(f"Missing output from completed stage {stage.name}. Inspect {log}.")
            completed.add(stage.name)
            print(f"Skipping completed stage {stage.name}", flush=True)
        else:
            pending.append(stage)
    active = {}
    retry_alone = set()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        if takeover:
            name, old_pid, worker_pid = takeover
            stage = next(item for item in pending if item.name == name)
            finish_worker = take_over(run, stage, int(old_pid), int(worker_pid))
            pending.remove(stage)
            active[pool.submit(finish_worker)] = stage
        while pending or active:
            while len(active) < jobs:
                if any(stage.group == "npj" or stage.name in retry_alone for stage in active.values()):
                    break
                ready = [stage for stage in pending if set(stage.requires) <= completed]
                if not ready:
                    break
                if jobs > 1:
                    group_counts = {group: sum(stage.group == group for stage in active.values())
                                    for group in ("main", "fewshot")}
                    ready.sort(key=lambda stage: (stage.group == "npj",
                                                  group_counts.get(stage.group, 0)))
                stage = next((item for item in ready if item.name in retry_alone), ready[0])
                if active and (stage.group == "npj" or stage.name in retry_alone):
                    break
                pending.remove(stage)
                active[pool.submit(run_stage, run, stage, env)] = stage
            if not active:
                raise RuntimeError("Pending stages have unmet dependencies.")
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                stage = active.pop(future)
                try:
                    future.result()
                except StageFailure as error:
                    if jobs == 1 or not error.oom or stage.name in retry_alone or stage.group == "npj":
                        raise
                    print(f"{stage.name} hit CUDA OOM. It will retry with the GPU to itself.", flush=True)
                    retry_alone.add(stage.name)
                    pending.insert(0, stage)
                else:
                    completed.add(stage.name)
                    print(f"Completed {stage.name}", flush=True)


def summarize(run, test_episodes, smoke):
    rows = []
    for shot in SHOTS:
        path = run / "main_method" / "evaluation" / f"final_{shot}.json"
        if path.is_file():
            result = read_json(path)
            rows.append(("main_method", "Main method", shot, result["main_method"]))
        for method in METHODS:
            path = run / "fewshot_baselines" / f"{method}_{shot}shot" / "final.json"
            if path.is_file():
                rows.append(("fewshot_baselines", method, shot, read_json(path)["test"]))
        for model, (paper_id, _) in PAPERS.items():
            path = run / "npj_baselines" / model / "paper_linear_probe_results.json"
            if path.is_file():
                rows.append(("npj_baselines", f"{paper_id} / {model}", shot,
                             read_json(path)["results"][str(shot)]["test"]))
    destination = run / "comparison.csv"
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group", "method", "shot", "accuracy_pct", "ci95_halfwidth_pct", "test_episodes", "smoke"))
        for group, method, shot, result in rows:
            writer.writerow((group, method, shot, f"{result['acc'] * 100:.4f}",
                             f"{result['ci'] * 100:.4f}", test_episodes, int(smoke)))
    temporary.replace(destination)
    print(f"Saved {len(rows)} rows to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", choices=("check", "all", "main", "fewshot", "npj"), default="all")
    parser.add_argument("--smoke", action="store_true", help="Short smoke test, with CPU fallback")
    parser.add_argument("--run-dir", type=Path, help="Defaults to runs/full or runs/smoke")
    parser.add_argument("--episode-batch", type=int, default=16, help="Main method episodes per optimizer step")
    parser.add_argument("--paper-batch-size", type=int, default=64)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1,
                        help="Maximum concurrent GPU stages; NPJ training runs alone")
    parser.add_argument("--take-over", nargs=3, metavar=("STAGE", "LAUNCHER_PID", "WORKER_PID"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.episode_batch, args.paper_batch_size) < 1:
        parser.error("Batch sizes must be positive.")

    verify_inputs()
    import torch
    import torchvision

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}, device {device}", flush=True)
    if device != "CPU":
        matrix = torch.ones((4, 4), device="cuda:0")
        if (matrix @ matrix)[0, 0].item() != 4:
            raise RuntimeError("CUDA calculation check failed.")
    if args.group == "check":
        return
    if device == "CPU" and not args.smoke:
        parser.error("Full runs require CUDA. Use --smoke for a CPU pipeline check.")
    if any(int(os.environ.get(key, default)) != int(default)
           for key, default in (("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0"))):
        parser.error("Run this entry point as a single process. Select the GPU using CUDA_VISIBLE_DEVICES.")

    run = (args.run_dir or ROOT / "runs" / ("smoke" if args.smoke else "full")).resolve()
    run.mkdir(parents=True, exist_ok=True)
    (run / "logs").mkdir(exist_ok=True)
    config_path = run / "run_config.json"
    config = {"dataset": DATA.name, "smoke": args.smoke, "episode_batch": args.episode_batch,
              "paper_batch_size": args.paper_batch_size, "device": device,
              "torch": torch.__version__, "torchvision": torchvision.__version__}
    if config_path.exists():
        if read_json(config_path) != config:
            parser.error(f"Run settings differ from {config_path}. Select a new --run-dir.")
    else:
        write_json(config_path, config)
    env = os.environ.copy()
    env["TORCH_HOME"] = str(ROOT / "weights" / "torch")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "code"), env.get("PYTHONPATH"))))
    env.setdefault("OMP_NUM_THREADS", "3")
    env.setdefault("MKL_NUM_THREADS", "3")
    env.setdefault("PYTHONUTF8", "1")
    trainer_budget = ("--data_root", DATA, "--n_way", 3, "--n_query", 15,
                      "--steps", 1 if args.smoke else 100, "--eval_ep", 3 if args.smoke else 600)
    test_episodes = 5 if args.smoke else 2000
    stages = []
    if args.group in ("all", "main"):
        stages.extend(main_method(run, args, trainer_budget, test_episodes))
    if args.group in ("all", "fewshot"):
        stages.extend(fewshot_baselines(run, args, trainer_budget, test_episodes))
    if args.group in ("all", "npj"):
        stages.extend(npj_baselines(run, args, test_episodes))
    dispatch(run, stages, env, args.jobs, args.take_over)
    summarize(run, test_episodes, args.smoke)


if __name__ == "__main__":
    main()
