#!/usr/bin/env python3
"""Plan a validation run or execute it against an already started policy server."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
try:
    from . import v100_common as common, eval_libero_plus_manifest as evaluator, paired_noise
except ImportError:
    import v100_common as common
    import eval_libero_plus_manifest as evaluator
    import paired_noise

MANIFEST = common.PROJECT / "configs/eval_pilots/pilot-v1-validation-80-full.json"
PANEL = common.PROJECT / "configs/eval_pilots/paired-noise-panel16.json"


def build_plan(args):
    official = getattr(args, "official", False)
    if official:
        if args.recipe is not None or args.train_seed is not None:
            raise ValueError("official evaluation has no training recipe or training seed")
        run = {"exp_name": "official-pi05-libero", "steps": None}
    else:
        run = common.recipe(args.recipe, args.train_seed)
    if args.eval_seed not in common.settings()["evaluation"]["shifted_seeds"]:
        raise ValueError("unsupported shifted evaluation seed")
    if not official:
        common.verify_checkpoint_identity(args.checkpoint, run)
    num_shards = 1
    index = 0
    if args.paired:
        panel = common.read_json(PANEL)
        if panel["source_manifest_sha256"] != common.sha256(MANIFEST):
            raise ValueError("paired panel source manifest changed")
        if args.manifest_index not in panel["selected_indices"] or args.eval_seed not in panel["eval_seeds"]:
            raise ValueError("task index or evaluation seed is outside the frozen paired panel")
        index, num_shards = args.manifest_index, 80
    elif args.manifest_index is not None:
        raise ValueError("--manifest-index is only valid for the paired panel")
    pilot = evaluator.load_and_validate_pilot(MANIFEST)
    shard = evaluator.build_shard_plan(pilot, shard_index=index, num_shards=num_shards)
    step = None if official else run["steps"] - 1
    label = run["exp_name"] if official else f"{run['exp_name']}-step{step}"
    return {"recipe": args.recipe, "train_seed": args.train_seed, "eval_seed": args.eval_seed,
            "checkpoint_step": step, "model_label": label, "paired": args.paired,
            "model_config": "pi05_libero" if official else "pi05_libero_plus_lora",
            "manifest_sha256": common.sha256(MANIFEST), "task_indices": shard["task_indices"],
            "shard_index": index, "num_shards": num_shards}


def execute(args, plan):
    if args.output_dir is None or args.output_dir.exists():
        raise ValueError("--execute requires a new --output-dir")
    args.output_dir.mkdir(parents=True)
    common.write_new_json(args.output_dir / "run_identity.json", plan)
    original = evaluator._evaluate_one_task
    def paired_evaluate(resolved, **kwargs):
        proxy = paired_noise.PairedNoiseClient(kwargs["client"], resolved.plan_task, kwargs["seed"], plan["manifest_sha256"])
        kwargs["client"] = proxy
        result = original(resolved, **kwargs)
        trace = evaluator._task_output_directory(kwargs["output_dir"], resolved.plan_task) / "paired_noise_trace.jsonl"
        with trace.open("x", encoding="utf-8", newline="\n") as stream:
            for row in proxy.rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        result.update(paired_noise_trace=str(trace.relative_to(kwargs["output_dir"])),
                      paired_noise_trace_sha256=common.sha256(trace), paired_noise_queries=len(proxy.rows))
        evaluator._write_jsonl(kwargs["output_dir"] / result["result_jsonl"], [result])
        return result
    if args.paired:
        evaluator._evaluate_one_task = paired_evaluate
    try:
        return evaluator.main(["--manifest", str(MANIFEST), "--shard-index", str(plan["shard_index"]),
            "--num-shards", str(plan["num_shards"]), "--output-dir", str(args.output_dir),
            "--host", "127.0.0.1", "--port", str(args.port), "--model-label", plan["model_label"],
            "--policy-config", plan["model_config"], "--policy-dir", args.checkpoint,
            "--seed", str(args.eval_seed), "--resize-size", "224", "--replan-steps", "5", "--num-steps-wait", "10"])
    finally:
        evaluator._evaluate_one_task = original


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=tuple(common.settings()["recipes"]))
    parser.add_argument("--train-seed", type=int, choices=common.settings()["train_seeds"])
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--eval-seed", type=int, required=True)
    parser.add_argument("--checkpoint", required=True, help="absolute POSIX checkpoint directory ending in step 4999")
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--manifest-index", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    plan = build_plan(args)
    print(json.dumps(plan, indent=2))
    return execute(args, plan) if args.execute else 0


if __name__ == "__main__":
    raise SystemExit(main())
