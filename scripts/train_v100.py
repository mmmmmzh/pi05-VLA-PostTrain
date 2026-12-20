#!/usr/bin/env python3
"""Plan or execute a frozen V100 recipe; model imports occur only with --execute."""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import sys

try:
    from . import v100_common as common
except ImportError:
    import v100_common as common


def build_plan(args) -> dict:
    run = common.recipe(args.recipe, args.seed)
    cfg = common.settings()
    devices = args.devices.split(",")
    if len(devices) != cfg["fsdp_devices"] or len(set(devices)) != len(devices):
        raise ValueError("this recipe requires two distinct visible devices")
    if not all(device.isdecimal() for device in devices):
        raise ValueError("devices must be comma-separated GPU indices")
    return {
        **run, "batch_size": cfg["batch_size"], "fsdp_devices": cfg["fsdp_devices"],
        "model_config": cfg["model_config"], "action_horizon": cfg["action_horizon"],
        "ema_decay": None, "resume": False,
        "lr_schedule": {key: value * run["lr_multiplier"] if key in ("peak_lr", "decay_lr") else value
                        for key, value in cfg["baseline_lr"].items()},
        "checkpoint_step": run["steps"] - 1,
        "source_contract": "configs/openpi_source_contract.json",
    }


def execute(args, plan):
    required = (args.openpi_dir, args.artifact_root, args.official_checkpoint, args.data_cache)
    if any(path is None for path in required):
        raise ValueError("execution requires --openpi-dir, --artifact-root, --official-checkpoint and --data-cache")
    root = args.openpi_dir.resolve()
    artifacts = args.artifact_root.resolve()
    initial = args.official_checkpoint.resolve()
    source_hashes = common.verify_openpi(root)
    norm_hash = common.verify_normstats(initial)
    run_dir = artifacts / "checkpoints" / plan["model_config"] / plan["exp_name"]
    config_path = artifacts / "outputs" / (plan["exp_name"] + ".config.json")
    if run_dir.exists() or config_path.exists():
        raise FileExistsError("refusing to overwrite an existing run or effective configuration")
    if not (initial / "params").is_dir() or not args.data_cache.is_dir():
        raise ValueError("preloaded checkpoint params and dataset cache are required")
    os.environ.update(CUDA_VISIBLE_DEVICES=args.devices, HF_HUB_OFFLINE="1", WANDB_MODE="disabled",
                      HF_LEROBOT_HOME=str(args.data_cache.resolve()), JAX_PLATFORMS="cuda",
                      XDG_CACHE_HOME=str(artifacts / "cache"), OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0, str(root / "src"))
    from openpi.training import config
    base = config.get_config(plan["model_config"])
    if dataclasses.asdict(base.lr_schedule) != common.settings()["baseline_lr"]:
        raise ValueError("base learning-rate schedule changed")
    if (base.model.action_horizon, base.model.discrete_state_input, base.ema_decay) != (10, False, None):
        raise ValueError("model or EMA contract changed")
    if (base.model.paligemma_variant, base.model.action_expert_variant) != ("gemma_2b_lora", "gemma_300m_lora"):
        raise ValueError("LoRA model variants changed")
    data = dataclasses.replace(base.data, demo_budget=plan["demo_budget"],
        episode_indices_path=str(common.PROJECT / "configs/demo_budgets/mix-v1.json"),
        assets=dataclasses.replace(base.data.assets, assets_dir=str(initial / "assets")))
    actual = dataclasses.replace(base, exp_name=plan["exp_name"], seed=plan["seed"],
        batch_size=plan["batch_size"], fsdp_devices=plan["fsdp_devices"], num_train_steps=plan["steps"],
        log_interval=20, keep_period=1_000_000, data=data,
        weight_loader=dataclasses.replace(base.weight_loader, params_path=str(initial / "params")),
        checkpoint_base_dir=str(artifacts / "checkpoints"), wandb_enabled=False, overwrite=False, resume=False,
        lr_schedule=dataclasses.replace(base.lr_schedule, **plan["lr_schedule"]))
    common.write_new_json(config_path, {"plan": plan, "source_sha256": source_hashes,
        "norm_stats_sha256": norm_hash, "manifest_sha256": common.sha256(common.PROJECT / "configs/demo_budgets/mix-v1.json"),
        "effective_config": repr(actual)})
    spec = importlib.util.spec_from_file_location("v100_openpi_trainer", root / "scripts/train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.main(actual)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=tuple(common.settings()["recipes"]), required=True)
    parser.add_argument("--seed", type=int, choices=common.settings()["train_seeds"], required=True)
    parser.add_argument("--devices", default="1,2")
    parser.add_argument("--openpi-dir", type=Path)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--official-checkpoint", type=Path)
    parser.add_argument("--data-cache", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    plan = build_plan(args)
    print(json.dumps(plan, indent=2))
    if args.execute:
        execute(args, plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
