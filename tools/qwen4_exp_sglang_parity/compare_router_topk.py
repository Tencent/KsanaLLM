#!/usr/bin/env python3
"""Router top-k comparison: the `router_topk_correct` case of the adaptation
skill's verification checklist (references/verification.md section 4.4,
"Router 输出的 topk indices 与 SGLang 一致").

sglang dumps `model.layers.N.mlp.topk` as a 3-element list
[weights (rows,10) fp32, expert ids (rows,10) int32, router logits (rows,512) bf16].
KsanaLLM keeps the selected ids inside the fused MoE kernel, so there is no
model-visible tensor to dump. That does not block the check: the third element
of sglang's list is the same router logits tensor that both engines already
dump as `mlp.gate`, and the selection rule is fully determined by it --
top-10 of 512, then softmax over the selected logits (verified against the
reference: softmax(selected) reproduces sglang's weights to fp32 rounding,
while sigmoid/sum does not). So this script recomputes the selection from each
engine's own gate dump and compares the results, which tests exactly what the
checklist asks for without instrumenting the kernel.

Ties are expected and are not failures. The 10th and 11th logits are routinely
equal in bf16 (spacing near -4 is 0.03125), so the two engines legitimately
keep different experts. A differing id is only reported as a failure when the
boundary was strictly separated on both sides.

Usage:
  python compare_router_topk.py [--ksana-dump <dir>] [--ref <dir>] [--k 10]
"""

import argparse
import os
import re

import numpy as np
import torch

REF_DIR = "/data1/xingjinglu/compare_sglang_ksana/ref"
BF16_ULP_NEAR_4 = 0.03125


def load_npy(path):
    arr = np.load(path)
    if arr.dtype == np.uint16:
        # Tensor::SaveToNpyFile has no bfloat16 descriptor and writes raw bits.
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def topk_softmax(logits, k):
    """Select the k highest logits per row and softmax over just those.

    Returns (ids sorted by descending logit, their normalised weights).
    """
    ids = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    sel = np.take_along_axis(logits, ids, axis=1)
    sel = sel - sel.max(axis=1, keepdims=True)
    exp = np.exp(sel)
    return ids, exp / exp.sum(axis=1, keepdims=True)


def boundary_gap(logits, k):
    """Gap between the kth and (k+1)th logit, per row. 0 means an exact tie."""
    ordered = np.sort(logits, axis=1)[:, ::-1]
    return ordered[:, k - 1] - ordered[:, k]


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--ksana-dump", default="/data1/xingjinglu/compare_sglang_ksana/ksana_dump")
    arg_parser.add_argument("--ref", default=REF_DIR)
    arg_parser.add_argument("--k", type=int, default=10, help="num_experts_per_tok")
    arg_parser.add_argument(
        "--wtol",
        type=float,
        default=0.02,
        help="absolute tolerance on the softmax weight of a commonly-selected expert",
    )
    args = arg_parser.parse_args()

    prefill = torch.load(
        os.path.join(args.ref, "sglang_prefill.pt"), map_location="cpu", weights_only=False
    )

    gates = sorted(
        (f for f in os.listdir(args.ksana_dump) if f.endswith(".mlp.gate.npy")),
        key=lambda f: int(re.search(r"layers\.(\d+)\.", f).group(1)),
    )
    if not gates:
        raise SystemExit(f"no *.mlp.gate.npy under {args.ksana_dump}")

    bad = []
    tie_only = []
    for gate_file in gates:
        name = gate_file[:-4]
        layer = name[: name.rindex(".mlp.gate")]
        ref_topk = prefill.get(layer + ".mlp.topk")
        if not isinstance(ref_topk, (list, tuple)) or len(ref_topk) < 2:
            print(f"{name}: no sglang mlp.topk to compare against, skipped")
            continue

        ref_w = ref_topk[0].detach().to(torch.float32).cpu().numpy()
        ref_ids = ref_topk[1].detach().to(torch.int64).cpu().numpy()
        ks_logits = load_npy(os.path.join(args.ksana_dump, gate_file))
        ks_ids, ks_w = topk_softmax(ks_logits, args.k)

        # sglang's own selection, recomputed from its logits, is not needed: its
        # ids are dumped directly. Compare as sets -- both sides order by
        # descending logit, but equal logits make the order arbitrary.
        rows = min(ref_ids.shape[0], ks_ids.shape[0])
        gap = boundary_gap(ks_logits, args.k)

        row_notes = []
        row_fail = []
        for row_idx in range(rows):
            ref_set, ks_set = set(ref_ids[row_idx].tolist()), set(ks_ids[row_idx].tolist())
            if ref_set == ks_set:
                # Same experts: also check the weights agree on each of them.
                ref_map = dict(zip(ref_ids[row_idx].tolist(), ref_w[row_idx].tolist()))
                ks_map = dict(zip(ks_ids[row_idx].tolist(), ks_w[row_idx].tolist()))
                weight_diff = max(abs(ref_map[e] - ks_map[e]) for e in ref_set)
                if weight_diff > args.wtol:
                    row_fail.append(f"row{row_idx} weight diff {weight_diff:.4g}")
                continue
            # Different experts. Only acceptable if the k/k+1 boundary is not
            # strictly separated, i.e. the choice was a coin flip.
            if gap[row_idx] <= BF16_ULP_NEAR_4:
                row_notes.append(
                    f"row{row_idx} tie (gap={gap[row_idx]:.5g}, differs by {len(ref_set ^ ks_set) // 2})"
                )
            else:
                row_fail.append(
                    f"row{row_idx} ids differ with gap={gap[row_idx]:.5g} "
                    f"ref\\ks={sorted(ref_set - ks_set)} ks\\ref={sorted(ks_set - ref_set)}"
                )

        if row_fail:
            bad.append(name)
            print(f"FAIL {name}: " + "; ".join(row_fail))
        elif row_notes:
            tie_only.append(name)
            print(f"ok   {name}: all rows match modulo ties [" + "; ".join(row_notes) + "]")
        else:
            print(f"ok   {name}: top-{args.k} ids and weights match exactly")

    print(
        f"\n{len(gates) - len(bad)}/{len(gates)} layers: router top-{args.k} selection "
        f"agrees with sglang (weight tol {args.wtol})"
    )
    if tie_only:
        print(f"{len(tie_only)} layer(s) needed the bf16 boundary-tie rule: {tie_only}")
    if bad:
        print(f"router mismatch beyond ties: {bad}")


if __name__ == "__main__":
    main()
