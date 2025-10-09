"""src/main.py
Orchestrates *all* experiments defined in a YAML config file.
It sequentially launches ``src.train`` as a subprocess, captures logs, and finally
invokes ``src.evaluate`` for comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


class Tee:
    """Duplicate a stream into a file and the original target (stdout/stderr)."""

    def __init__(self, file_path: Path, std_stream):
        self.file = open(file_path, "w")
        self.std_stream = std_stream

    def write(self, data):
        self.file.write(data)
        self.file.flush()
        self.std_stream.write(data)
        self.std_stream.flush()

    def flush(self):  # Needed for Py3 I/O wrapper
        self.file.flush()
        self.std_stream.flush()


def _run_subprocess(cmd: List[str], log_stdout: Path, log_stderr: Path) -> None:
    with open(log_stdout, "w") as out_f, open(log_stderr, "w") as err_f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        # Tee behaviour -------------------------------------------------------
        for line in proc.stdout:
            sys.stdout.write(line)
            out_f.write(line)
        for line in proc.stderr:
            sys.stderr.write(line)
            err_f.write(line)
        proc.wait()
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)


def _prepare_run_configs(base_cfg: Dict[str, Any], results_dir: Path) -> List[Path]:
    run_cfg_paths = []
    for exp_cfg in base_cfg.get("experiments", []):
        if "run_id" not in exp_cfg:
            raise ValueError("Each experiment config must contain 'run_id'.")
        run_id = exp_cfg["run_id"]
        run_dir = results_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = run_dir / "exp_config.yaml"
        with open(cfg_path, "w") as f:
            yaml.safe_dump(exp_cfg, f)
        run_cfg_paths.append(cfg_path)
    return run_cfg_paths


def main(args):
    cfg_path = REPO_ROOT / ("config/smoke_test.yaml" if args.smoke_test else "config/full_experiment.yaml")
    with open(cfg_path) as f:
        base_cfg = yaml.safe_load(f)

    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    run_cfg_paths = _prepare_run_configs(base_cfg, results_dir)

    # -------------------------- RUN TRAINING ----------------------------------
    for cfg_p in run_cfg_paths:
        run_id = cfg_p.parent.name
        stdout_path = cfg_p.parent / "stdout.log"
        stderr_path = cfg_p.parent / "stderr.log"

        cmd = [sys.executable, "-m", "src.train", "--config", str(cfg_p), "--results-dir", str(cfg_p.parent)]
        print(f"\n>>> Launching {run_id}\n$ {' '.join(cmd)}\n", flush=True)
        _run_subprocess(cmd, stdout_path, stderr_path)

    # -------------------------- EVALUATION ------------------------------------
    eval_cmd = [sys.executable, "-m", "src.evaluate", "--results-dir", str(results_dir)]
    print("\n>>> Aggregating results\n", flush=True)
    _run_subprocess(eval_cmd, results_dir / "evaluate_stdout.log", results_dir / "evaluate_stderr.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run experiment variations defined in a YAML config file.")
    parser.add_argument("--results-dir", required=True, help="Where to save all experiment outputs.")
    parser.add_argument("--smoke-test", action="store_true", help="Run config/smoke_test.yaml (lightweight).")
    parser.add_argument("--full-experiment", action="store_true", help="Run config/full_experiment.yaml (heavy).")
    args = parser.parse_args()

    if args.smoke_test and args.full_experiment:
        parser.error("Choose at most one of --smoke-test or --full-experiment.")
    if not args.smoke_test and not args.full_experiment:
        parser.error("You must specify one of --smoke-test or --full-experiment.")

    main(args)
