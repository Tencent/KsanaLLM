#!/usr/bin/env python3
"""Write hotspots.json; fail when ModelPerf vs NVTX attn/ffn ranking disagrees."""

from __future__ import annotations

import argparse
import json
import sys

from correlate_nvtx_cuda import check_alignment
from lib import write_json
from select_hotspot import select_hotspots


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-perf", required=True)
    parser.add_argument("--nvtx-json", required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--json-out", default="hotspots.json")
    args = parser.parse_args(argv)
    with open(args.model_perf, "r", encoding="utf-8") as f:
        model_perf = json.load(f)
    with open(args.nvtx_json, "r", encoding="utf-8") as f:
        nvtx_json = json.load(f)

    alignment = check_alignment(model_perf, args.batch_id, nvtx_json)
    hotspots = select_hotspots(model_perf)
    payload = {"hotspots": hotspots, "structure": alignment}
    write_json(args.json_out, payload)
    if alignment["misaligned"]:
        print("structure consistency failed: rankings reversed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
