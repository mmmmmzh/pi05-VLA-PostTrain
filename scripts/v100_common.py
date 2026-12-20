"""Portable contracts shared by the V100 entry points (stdlib only)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

PROJECT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings():
    return read_json(PROJECT / "configs/recipes/v100.json")


def pins():
    return read_json(PROJECT / "configs/upstream_pins.json")


def recipe(name: str, seed: int) -> dict:
    cfg = settings()
    if seed not in cfg["train_seeds"] or name not in cfg["recipes"]:
        raise ValueError("unsupported recipe or training seed")
    return dict(cfg["recipes"][name], name=name, seed=seed, exp_name=f"{name}-seed{seed}")


def verify_checkpoint_identity(checkpoint: str, run: dict) -> None:
    path = PurePosixPath(checkpoint)
    if not path.is_absolute() or "\\" in checkpoint:
        raise ValueError("evaluation checkpoint must be an absolute POSIX path")
    legacy = (f"lr02-5demo-seed{run['seed']}-5000steps-20261003" if run["lr_multiplier"] == 0.2
              else f"matched-exposure-5demo-seed{run['seed']}-5k-20260929")
    if path.name != str(run["steps"] - 1) or path.parent.name not in (run["exp_name"], legacy):
        raise ValueError("checkpoint recipe, training seed or step does not match declared run")


def verify_openpi(root: Path) -> dict[str, str]:
    contract = read_json(PROJECT / "configs/openpi_source_contract.json")
    observed = {name: sha256(root / name) for name in contract}
    changed = [name for name in contract if contract[name] != observed[name]]
    if changed:
        raise ValueError("OpenPI source contract mismatch: " + ", ".join(changed))
    return observed


def verify_normstats(checkpoint: Path) -> str:
    spec = pins()["official_checkpoint"]
    digest = sha256(checkpoint / "assets" / spec["asset_id"] / "norm_stats.json")
    if digest != spec["norm_stats_sha256"]:
        raise ValueError("checkpoint normalization statistics do not match the frozen official assets")
    return digest


def write_new_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
