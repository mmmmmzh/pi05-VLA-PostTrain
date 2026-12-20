#!/usr/bin/env python3
"""Record one clean suite/seed run using the separate LIBERO evaluator environment."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
try:
    from . import v100_common as common
except ImportError:
    import v100_common as common


def build_plan(args):
    run = common.recipe(args.recipe, args.train_seed)
    cfg = common.settings()["evaluation"]
    if args.eval_seed not in cfg["clean_seeds"] or args.suite not in cfg["clean_suites"]:
        raise ValueError("clean suite or evaluation seed is outside the frozen protocol")
    common.verify_checkpoint_identity(args.checkpoint, run)
    return {"model": run["exp_name"], "recipe": args.recipe, "train_seed": args.train_seed,
            "seed": args.eval_seed, "num_trials": 1, "task_suite": args.suite,
            "replan_steps": 5, "action_horizon": 10, "resize_size": 224, "num_steps_wait": 10,
            "policy_config": "pi05_libero_plus_lora", "policy_dir": args.checkpoint,
            "checkpoint_step": run["steps"] - 1}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=tuple(common.settings()["recipes"]), required=True)
    parser.add_argument("--train-seed", type=int, choices=common.settings()["train_seeds"], required=True)
    parser.add_argument("--eval-seed", type=int, required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--openpi-dir", type=Path, required=True)
    parser.add_argument("--eval-python", default=sys.executable)
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    plan = build_plan(args)
    print(json.dumps(plan, indent=2))
    if not args.execute:
        return 0
    if args.output_dir is None or args.output_dir.exists():
        raise ValueError("execution requires a new --output-dir")
    common.verify_openpi(args.openpi_dir)
    args.output_dir.mkdir(parents=True)
    common.write_new_json(args.output_dir / "run_identity.json", plan)
    with (args.output_dir / "run_config.txt").open("x", encoding="utf-8", newline="\n") as stream:
        for key, value in plan.items():
            stream.write(f"{key}={value}\n")
    command = [args.eval_python, str(args.openpi_dir.resolve() / "examples/libero/main.py"),
        "--args.host", "127.0.0.1", "--args.port", str(args.port), "--args.task-suite-name", args.suite,
        "--args.num-trials-per-task", "1", "--args.replan-steps", "5", "--args.seed", str(args.eval_seed),
        "--args.resize-size", "224", "--args.num-steps-wait", "10",
        "--args.video-out-path", str(args.output_dir.resolve() / "videos")]
    status = 1
    try:
        with (args.output_dir / "libero_eval.log").open("x", encoding="utf-8") as log:
            status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    finally:
        (args.output_dir / "pipeline.log").write_text(f"pipeline_exit_status={status}\n", encoding="utf-8")
        (args.output_dir / "finished_at.txt").write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
