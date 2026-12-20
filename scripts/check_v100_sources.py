#!/usr/bin/env python3
"""Verify small source files and optional checkpoint normstats without loading weights."""
import argparse
import json
from pathlib import Path
try:
    from . import v100_common as common
except ImportError:
    import v100_common as common

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    result = {"source_sha256": common.verify_openpi(args.openpi_dir)}
    if args.checkpoint:
        result["norm_stats_sha256"] = common.verify_normstats(args.checkpoint)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
