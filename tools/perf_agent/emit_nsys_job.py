#!/usr/bin/env python3
"""Extract a single batch_id from suite batch_config.json plus identity.yaml."""

from __future__ import annotations

import argparse
import os
import sys

from lib import find_batch, load_batch_config, write_json, write_yaml_like


def emit_job(batch_config_path: str, batch_id: str, out_dir: str, token_seed: int = 42,
             timing_mode: str = "unsync") -> None:
    cfg = load_batch_config(batch_config_path)
    batch = find_batch(cfg, batch_id)
    os.makedirs(out_dir, exist_ok=True)
    write_json(os.path.join(out_dir, "batch_config.json"), {"batches": [batch]})
    identity = {
        "batch_id": batch_id,
        "token_seed": token_seed,
        "timing_mode": timing_mode,
        "shape": batch.get("dp_batches", []),
    }
    write_yaml_like(os.path.join(out_dir, "identity.yaml"), identity)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-config", required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--token-seed", type=int, default=42)
    parser.add_argument("--timing-mode", default="unsync")
    args = parser.parse_args(argv)
    try:
        emit_job(args.batch_config, args.batch_id, args.out_dir, args.token_seed, args.timing_mode)
    except KeyError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
