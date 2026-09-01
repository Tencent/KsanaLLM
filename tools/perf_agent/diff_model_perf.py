#!/usr/bin/env python3
"""Diff two model_perf JSON files by batch_id + ops."""

from __future__ import annotations

import argparse
import json
import sys

from lib import main_forward_ops


def diff_tables(left: dict, right: dict) -> list:
    ids = sorted(
        {b.get("batch_id") for b in left.get("batches", [])}
        | {b.get("batch_id") for b in right.get("batches", [])}
    )
    rows = []
    for batch_id in ids:
        try:
            l_ops, l_fwd, l_int = main_forward_ops(left, batch_id)
        except KeyError:
            l_ops, l_fwd, l_int = {}, 0.0, 0.0
        try:
            r_ops, r_fwd, r_int = main_forward_ops(right, batch_id)
        except KeyError:
            r_ops, r_fwd, r_int = {}, 0.0, 0.0
        names = sorted(set(l_ops) | set(r_ops) | {"forward_time_ns", "schedule_forward_interval_ns"})
        for name in names:
            if name == "forward_time_ns":
                lv, rv = l_fwd, r_fwd
            elif name == "schedule_forward_interval_ns":
                lv, rv = l_int, r_int
            else:
                lv, rv = l_ops.get(name, 0.0), r_ops.get(name, 0.0)
            rows.append(
                {
                    "batch_id": batch_id,
                    "metric": name,
                    "left": lv,
                    "right": rv,
                    "delta": rv - lv,
                }
            )
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    args = parser.parse_args(argv)
    with open(args.left, "r", encoding="utf-8") as f:
        left = json.load(f)
    with open(args.right, "r", encoding="utf-8") as f:
        right = json.load(f)
    rows = diff_tables(left, right)
    print("batch_id\tmetric\tleft\tright\tdelta")
    for row in rows:
        print("%(batch_id)s\t%(metric)s\t%(left)s\t%(right)s\t%(delta)s" % row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
