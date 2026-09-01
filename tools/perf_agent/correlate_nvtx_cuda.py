#!/usr/bin/env python3
"""Structure-consistency: ModelPerf attn/ffn ranking vs NVTX parent GPU ranking."""

from __future__ import annotations

import argparse
import json
import sys

from typing import Optional

from lib import main_forward_ops, op_fractions, ranking_keys


NAME_BRIDGE_OPS = ("attn", "ffn")


def nvtx_parent_fracs(nvtx_json: dict, rank_key: Optional[str] = None) -> dict:
    by_rank = nvtx_json.get("by_rank", {})
    if rank_key is not None:
        buckets = [by_rank[rank_key]] if rank_key in by_rank else []
    else:
        buckets = list(by_rank.values())
    totals = {k: 0.0 for k in NAME_BRIDGE_OPS}
    for bucket in buckets:
        children = bucket.get("children", {})
        for name in NAME_BRIDGE_OPS:
            node = children.get(name, {})
            totals[name] += float(node.get("total_us", 0) or 0)
    denom = sum(totals.values()) or 1.0
    return {k: v / denom for k, v in totals.items()}


def check_alignment(model_perf: dict, batch_id: str, nvtx_json: dict) -> dict:
    ops, fwd, _ = main_forward_ops(model_perf, batch_id)
    mp_fracs = op_fractions(ops, fwd)
    nv_fracs = nvtx_parent_fracs(nvtx_json)
    mp_rank = ranking_keys(mp_fracs, NAME_BRIDGE_OPS)
    nv_rank = ranking_keys(nv_fracs, NAME_BRIDGE_OPS)
    aligned = mp_rank == nv_rank
    return {
        "batch_id": batch_id,
        "model_perf_ranking": mp_rank,
        "nvtx_ranking": nv_rank,
        "model_perf_fracs": {k: mp_fracs.get(k, 0.0) for k in NAME_BRIDGE_OPS},
        "nvtx_fracs": nv_fracs,
        "aligned": aligned,
        "misaligned": not aligned,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-perf", required=True)
    parser.add_argument("--nvtx-json", required=True)
    parser.add_argument("--batch-id", required=True)
    args = parser.parse_args(argv)
    with open(args.model_perf, "r", encoding="utf-8") as f:
        model_perf = json.load(f)
    with open(args.nvtx_json, "r", encoding="utf-8") as f:
        nvtx_json = json.load(f)
    result = check_alignment(model_perf, args.batch_id, nvtx_json)
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if result["aligned"] else 1


if __name__ == "__main__":
    sys.exit(main())
