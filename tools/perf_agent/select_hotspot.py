#!/usr/bin/env python3
"""Select (batch_id, op, hypothesis) from model_perf_result.json."""

from __future__ import annotations

import argparse
import json
import sys

from lib import main_forward_ops, op_fractions, write_json


def select_hotspots(model_perf: dict, interval_frac_threshold: float = 0.15) -> list:
    rows = []
    for batch in model_perf.get("batches", []):
        batch_id = batch.get("batch_id")
        ops, fwd, interval = main_forward_ops(model_perf, batch_id)
        fracs = op_fractions(ops, fwd)
        interval_frac = (interval / fwd) if fwd > 0 else 0.0
        ranked = sorted(fracs.items(), key=lambda kv: kv[1], reverse=True)
        for op, frac in ranked:
            hypothesis = "op_compute"
            if interval_frac > interval_frac_threshold and interval_frac > frac:
                hypothesis = "schedule_forward_interval"
            rows.append(
                {
                    "batch_id": batch_id,
                    "op": op,
                    "op_frac": frac,
                    "schedule_forward_interval_frac": interval_frac,
                    "hypothesis": hypothesis if hypothesis != "op_compute" else ("dominant_op:%s" % op),
                }
            )
        if ranked:
            rows[-(len(ranked))]["hypothesis"] = "dominant_op:%s" % ranked[0][0]
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-perf", required=True)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)
    with open(args.model_perf, "r", encoding="utf-8") as f:
        model_perf = json.load(f)
    rows = select_hotspots(model_perf)
    if args.json_out:
        write_json(args.json_out, {"hotspots": rows})
    else:
        json.dump({"hotspots": rows}, sys.stdout, indent=2)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
