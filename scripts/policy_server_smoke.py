#!/usr/bin/env python3
"""Exercise one policy-server connection repeatedly before simulator eval."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from openpi_client import websocket_client_policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--action-horizon", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    observation = {
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "pick up the black bowl and place it on the plate",
    }

    timings = []
    for request_index in range(args.requests):
        started = time.monotonic()
        result = client.infer(observation)
        elapsed = time.monotonic() - started
        actions = np.asarray(result["actions"])
        if actions.shape != (args.action_horizon, 7):
            raise RuntimeError(
                f"request {request_index}: expected {(args.action_horizon, 7)}, got {actions.shape}"
            )
        if not np.isfinite(actions).all():
            raise RuntimeError(f"request {request_index}: actions contain NaN or Inf")
        timings.append(elapsed)
        print(
            json.dumps(
                {
                    "request": request_index,
                    "elapsed_s": round(elapsed, 4),
                    "server_timing": result.get("server_timing", {}),
                    "action_min": float(actions.min()),
                    "action_max": float(actions.max()),
                }
            ),
            flush=True,
        )

    print(
        json.dumps(
            {
                "status": "pass",
                "requests": len(timings),
                "mean_elapsed_s": float(np.mean(timings)),
                "max_elapsed_s": float(np.max(timings)),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
