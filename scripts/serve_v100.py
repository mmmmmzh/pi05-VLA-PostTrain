#!/usr/bin/env python3
"""Serve an explicitly selected checkpoint; opt in to starting a server with --execute."""
from __future__ import annotations
import argparse
import dataclasses
import json
import os
from pathlib import Path
import sys
try:
    from . import v100_common as common, paired_noise
except ImportError:
    import v100_common as common
    import paired_noise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", choices=("pi05_libero", "pi05_libero_plus_lora"), required=True)
    parser.add_argument("--device", default="3")
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.device.isdecimal() or not 1024 <= args.port <= 65535:
        raise ValueError("one GPU index and a user port are required")
    print(json.dumps({"config": args.config, "device": args.device, "port": args.port, "paired": args.paired}))
    if not args.execute:
        return 0
    common.verify_openpi(args.openpi_dir)
    common.verify_normstats(args.checkpoint)
    if not (args.checkpoint / "params").is_dir():
        raise ValueError("preloaded JAX checkpoint required")
    os.environ.update(CUDA_VISIBLE_DEVICES=args.device, HF_HUB_OFFLINE="1", JAX_PLATFORMS="cuda")
    if args.paired:
        current = os.environ.get("XLA_FLAGS", "")
        if current not in ("", paired_noise.XLA_FLAGS):
            raise ValueError("paired protocol requires the exact deterministic XLA flag")
        os.environ["XLA_FLAGS"] = paired_noise.XLA_FLAGS
    sys.path.insert(0, str(args.openpi_dir.resolve() / "src"))
    from openpi.training import config
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    cfg = config.get_config(args.config)
    data_changes = {"assets": dataclasses.replace(cfg.data.assets, assets_dir=str(args.checkpoint.resolve() / "assets"))}
    if args.config == "pi05_libero_plus_lora":
        data_changes["episode_indices_path"] = str(common.PROJECT / "configs/demo_budgets/mix-v1.json")
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, **data_changes))
    policy = policy_config.create_trained_policy(cfg, args.checkpoint.resolve())
    metadata = dict(policy.metadata)
    if args.paired:
        metadata.update(paired_noise_protocol=paired_noise.PROTOCOL, paired_noise_key=paired_noise.NOISE_KEY,
                        paired_noise_xla_flags=paired_noise.XLA_FLAGS)
        policy = paired_noise.ExplicitNoisePolicy(policy)
    websocket_policy_server.WebsocketPolicyServer(policy=policy, host="127.0.0.1", port=args.port, metadata=metadata).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
