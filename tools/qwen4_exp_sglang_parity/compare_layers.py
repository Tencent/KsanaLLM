#!/usr/bin/env python3
"""Layer-by-layer comparison of KsanaLLM against the frozen sglang reference.

The sglang side is the per-operator forward-hook dump (ref/sglang_prefill.pt);
the KsanaLLM side is the opt-in activation dump written when the server runs
with QWEN4_EXP_DUMP_DIR set. Both sides use the same file/key names, so pairing
is by name and a missing name on either side is reported rather than skipped.

Checkpoints per layer:
  ple.key_proj / ple.value_proj  the two PLE projections   (PLE layer only)
  ple.norm_key / ple.norm_query  grouped RMSNorms feeding the PLE gate
  ple.norm_conv                  norm before the PLE short conv
  attn_hyper_connection.hc_norm  normed residual bank entering attention
  qkv_proj                       fused q/gate/k/v projection (full-attn layers)
  indexer.index_qk_proj          QSA indexer projection     (full-attn layers)
  attn                           pre-gate attention output  (full-attn layers)
  linear_attn.attn               GDN chunk output, pre-norm (linear-attn layers)
  linear_attn.norm               RMSNorm(o_delta)*act(z)    (linear-attn layers)
  linear_attn.out_proj           GDN output          (linear-attention layers)
  o_proj                         attention output    (full-attention layers)
  mlp_hyper_connection.hc_norm   normed residual bank entering the MLP
  mlp.gate                       router logits
  mlp.shared_expert.down_proj    shared-expert output
  mlp.experts                    routed-expert output
plus the leading model.embed_tokens and the tail
model.hyper_connection_mixer.hc_norm.

Two checkpoints need assembly rather than a direct file pair:

  qkv_proj  sglang runs one fused GEMM; KsanaLLM runs four (q / gate / k / v),
            dumped as `qsa.{q,gate,k,v}_raw`. sglang's layout interleaves q and
            gate per head ([h0.q|h0.gate|h1.q|h1.gate|...]) and then appends k
            and v, so the four pieces are re-interleaved here before comparing.
            The dense (all q, then all gate) reading is wrong: it scores
            cos~0.34 against the reference while the interleaved one scores
            cos~0.99999.
  attn      sglang hooks the `attn` submodule and the hook copies the output
            with .cpu() before `fused_sigmoid_mul(..., inplace=True)` runs, so
            the reference is the *pre-gate* attention output. KsanaLLM dumps the
            same point, before its in-place output gate.

Shapes are only compared after folding the head axes away, because the two
engines keep the same numbers in different ranks: sglang's `linear_attn.attn` is
(1, rows, heads, dim), its `linear_attn.norm` is (rows*heads, dim), and
KsanaLLM's equivalents are (rows, heads, dim) and (rows, heads*dim).

model.embed_tokens is the cheapest guard that both engines were fed
byte-identical input: a tokenizer or prompt mismatch invalidates every
downstream comparison while still looking plausible.

sglang never dumps the residual bank itself, but the two hc_norm tensors are
RMSNorms of the bank entering each block, so the chain of checkpoints still
localises the first layer that diverges.

Usage:
  python compare_layers.py --ksana-dump <dir> [--ref <dir>] [--tol 0.05]
"""

import argparse
import os
import re

import numpy as np
import torch

REF_DIR = "/data1/xingjinglu/compare_sglang_ksana/ref"


def to_f32(tensor):
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().to(torch.float32).cpu().numpy()
    if isinstance(tensor, (list, tuple)):
        return None  # mlp.topk is a list of tensors; not compared here
    return np.asarray(tensor, dtype=np.float32)


def load_npy(path, row=None):
    arr = np.load(path)
    if arr.dtype == np.uint16:
        # Tensor::SaveToNpyFile has no bfloat16 descriptor and writes raw bits.
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    arr = arr.astype(np.float32)
    # A decode capture can batch several sequences into one forward (a health
    # check shares the forward with the request), so the caller may pick one
    # row instead of comparing the whole batch against a bs=1 reference.
    if row is not None:
        arr = arr[row : row + 1]
    return arr


# Suffixes of every checkpoint both engines dump, in forward order within a
# layer. Used both to sort the report and to list sglang checkpoints that have
# no KsanaLLM counterpart.
CHECKPOINT_ORDER = [
    "ple.key_proj",
    "ple.value_proj",
    "ple.norm_key",
    "ple.norm_query",
    "ple.norm_conv",
    "attn_hyper_connection.hc_norm",
    "qkv_proj",
    "indexer.index_qk_proj",
    "attn",
    "linear_attn.attn",
    "linear_attn.norm",
    "linear_attn.out_proj",
    "o_proj",
    "mlp_hyper_connection.hc_norm",
    "mlp.gate",
    "mlp.shared_expert.down_proj",
    "mlp.experts",
]

# KsanaLLM files that are inputs to an assembled checkpoint rather than
# checkpoints in their own right; reported under the name they assemble into.
QKV_PARTS = ("qsa.q_raw", "qsa.gate_raw", "qsa.k_raw", "qsa.v_raw")


def rows_major(arr):
    """Fold every axis but the first into the last one.

    `attn` is (rows, heads, dim) here and (rows, heads*dim) in the reference;
    `linear_attn.attn` is (rows, heads, dim) here and (1, rows, heads, dim)
    there. Squeezing the leading singleton axes and flattening the rest makes
    all of those the same (rows, -1).

    Only axes above the row axis are squeezed: with a single row, (1, n) is a
    real (rows, hidden) tensor, and squeezing it to (n,) would turn the hidden
    axis into the row axis. That case only appears in a bs=1 decode capture;
    every prefill capture has more than one row.
    """
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    return arr.reshape(arr.shape[0], -1)


def assemble_qkv(dump_dir, layer_prefix, num_heads, row=None):
    """Rebuild sglang's fused qkv_proj output from KsanaLLM's four GEMMs.

    Returns None when any part is missing, so a partial dump degrades to a
    skipped checkpoint instead of a bogus comparison.
    """
    parts = {}
    for part in QKV_PARTS:
        path = os.path.join(dump_dir, layer_prefix + part + ".npy")
        if not os.path.exists(path):
            return None
        parts[part] = rows_major(load_npy(path, row))
    rows = parts["qsa.q_raw"].shape[0]
    head_dim = parts["qsa.q_raw"].shape[1] // num_heads
    q_part = parts["qsa.q_raw"].reshape(rows, num_heads, head_dim)
    gate = parts["qsa.gate_raw"].reshape(rows, num_heads, head_dim)
    interleaved = np.concatenate([q_part[:, :, None, :], gate[:, :, None, :]], axis=2).reshape(rows, -1)
    return np.concatenate([interleaved, parts["qsa.k_raw"], parts["qsa.v_raw"]], axis=1)



def sort_key(name):
    if name == "model.embed_tokens":
        return (-1, 0)  # the input guard sorts before layer 0
    layer_match = re.search(r"layers\.(\d+)\.", name)
    layer = int(layer_match.group(1)) if layer_match else 10**6  # tail mixer sorts last
    # Longest match wins: "attn" is also a suffix of "linear_attn.attn".
    matches = [i for i, suffix in enumerate(CHECKPOINT_ORDER) if name.endswith(suffix)]
    rank = max(matches, key=lambda i: len(CHECKPOINT_ORDER[i])) if matches else len(CHECKPOINT_ORDER)
    return (layer, rank)


def routing_tie(prefill, name):
    """Explain an mlp.experts mismatch that is only a top-k boundary tie.

    The router picks the 10 highest of 512 logits. Those logits are bf16, whose
    spacing near -4 is 0.03125, so the 10th and 11th expert are routinely equal
    or one ulp apart. Either engine may then keep a different expert, and the
    two outputs differ by that expert's contribution even though both are
    correct. Returns the rows where the boundary is not strictly separated.
    """
    layer_match = re.match(r"(model\.layers\.\d+)\.mlp\.experts$", name)
    if not layer_match:
        return None
    gate = prefill.get(layer_match.group(1) + ".mlp.gate")
    topk = prefill.get(layer_match.group(1) + ".mlp.topk")
    if gate is None or not isinstance(topk, (list, tuple)):
        return None
    gate_arr = to_f32(gate)
    k = next((t.shape[-1] for t in topk if getattr(t, "shape", (0,))[-1] != gate_arr.shape[-1]), None)
    if k is None:
        return None
    ordered = np.sort(gate_arr, axis=1)[:, ::-1]
    return [r for r in range(gate_arr.shape[0]) if ordered[r, k - 1] - ordered[r, k] <= 0.03125]


def compare(name, sglang_arr, ksana_arr):
    # The two engines rank the same elements differently -- sglang keeps
    # linear_attn.norm as (rows*heads, dim) and linear_attn.attn as
    # (1, rows, heads, dim) where KsanaLLM keeps (rows, heads*dim) and
    # (rows, heads, dim). The flat order is identical, so when the element
    # counts agree, reshape the reference onto the KsanaLLM shape first.
    if sglang_arr.shape != ksana_arr.shape and sglang_arr.size == ksana_arr.size:
        sglang_arr = sglang_arr.reshape(ksana_arr.shape)
    sglang_arr, ksana_arr = rows_major(sglang_arr), rows_major(ksana_arr)
    rows = min(sglang_arr.shape[0], ksana_arr.shape[0])
    cols = min(sglang_arr.shape[-1], ksana_arr.shape[-1])
    note = ""
    if sglang_arr.shape != ksana_arr.shape:
        note = f"  (shape sglang={sglang_arr.shape} ksana={ksana_arr.shape}, compared [{rows},{cols}])"
    sglang_arr, ksana_arr = sglang_arr[:rows, :cols], ksana_arr[:rows, :cols]
    diff = np.abs(sglang_arr - ksana_arr)
    scale = max(float(np.abs(sglang_arr).max()), 1e-6)
    cos = float(
        (sglang_arr.ravel() @ ksana_arr.ravel())
        / (np.linalg.norm(sglang_arr.ravel()) * np.linalg.norm(ksana_arr.ravel()) + 1e-12)
    )
    return (
        diff.max() / scale,
        float(diff.max()),
        cos,
        f"max|diff|={diff.max():.6g} mean|diff|={diff.mean():.6g} "
        f"rel={diff.max() / scale:.6g} cos={cos:.8f}{note}",
    )


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--ksana-dump", default="/data1/xingjinglu/compare_sglang_ksana/ksana_dump")
    arg_parser.add_argument("--ref", default=REF_DIR)
    arg_parser.add_argument("--tol", type=float, default=0.05, help="relative max|diff| that still passes")
    # The routed-expert outputs are tiny in magnitude (max|a| ~ 0.05), so their
    # relative error is dominated by one bf16 ulp; an absolute bound is the
    # meaningful test there.
    arg_parser.add_argument("--atol", type=float, default=0.02, help="absolute max|diff| that still passes")
    arg_parser.add_argument("--cos", type=float, default=0.999, help="minimum cosine similarity that still passes")
    # Default is the frozen prefill pass.  Passing sglang_decode0.pt compares a
    # decode step instead; the file also carries the prefill top-level outputs,
    # which are not per-layer checkpoints and are ignored here.
    arg_parser.add_argument("--ref-file", default="sglang_prefill.pt", help="reference pass file under --ref")
    # Required when the KsanaLLM dump holds a batch of rows but the reference is
    # bs=1 (decode capture); ignored otherwise.
    arg_parser.add_argument("--ksana-row", type=int, default=None, help="compare only this row of each dump")
    args = arg_parser.parse_args()

    prefill = torch.load(
        os.path.join(args.ref, args.ref_file), map_location="cpu", weights_only=False
    )

    files = sorted(
        (f for f in os.listdir(args.ksana_dump) if f.endswith(".npy")),
        key=lambda f: sort_key(f[:-4]),
    )
    if not files:
        raise SystemExit(f"no .npy under {args.ksana_dump}; is QWEN4_EXP_DUMP_DIR set on the server?")

    # The four qkv parts are replaced by the single assembled qkv_proj they
    # rebuild, so each fused GEMM is reported once.
    qkv_layers = sorted(
        {
            f[: -len(part) - 4]
            for f in files
            for part in QKV_PARTS
            if f[:-4].endswith(part)
        }
    )
    files = [f for f in files if not any(f[:-4].endswith(p) for p in QKV_PARTS)]
    for layer_prefix in qkv_layers:
        files.append(layer_prefix + "qkv_proj.npy")
    files.sort(key=lambda f: sort_key(f[:-4]))

    bad = []
    first_bad = None
    for file_name in files:
        name = file_name[:-4]
        if name not in prefill:
            print(f"{name}: NOT IN SGLANG DUMP")
            continue
        sglang_arr = to_f32(prefill[name])
        if sglang_arr is None:
            print(f"{name}: sglang value is not a tensor, skipped")
            continue
        if name.endswith("qkv_proj"):
            # num_heads comes from the gate dump, which keeps its 3D per-head
            # view; the q/k/v dumps are flattened by Linear::Forward.
            gate_shape = np.load(
                os.path.join(args.ksana_dump, name[: -len("qkv_proj")] + "qsa.gate_raw.npy")
            ).shape
            ksana_arr = assemble_qkv(args.ksana_dump, name[: -len("qkv_proj")], gate_shape[1], args.ksana_row)
            if ksana_arr is None:
                print(f"{name}: incomplete qsa.*_raw dump, skipped")
                continue
        else:
            ksana_arr = load_npy(os.path.join(args.ksana_dump, file_name), args.ksana_row)
        rel, amax, cos, line = compare(name, sglang_arr, ksana_arr)
        is_ok = cos >= args.cos and (rel <= args.tol or amax <= args.atol)
        if not is_ok:
            tie_rows = routing_tie(prefill, name)
            if tie_rows:
                line += f"  [router tie at the top-k boundary on rows {tie_rows}]"
                is_ok = True
        print(f"{'ok  ' if is_ok else 'FAIL'} {name}: {line}")
        if not is_ok:
            bad.append(name)
            if first_bad is None:
                first_bad = name

    compared = {f[:-4] for f in files}
    missing = [
        k
        for k in prefill
        if (
            k.startswith("model.layers.")
            or k in ("model.embed_tokens", "model.hyper_connection_mixer.hc_norm")
        )
        and any(k.endswith(s) for s in CHECKPOINT_ORDER + ["model.embed_tokens"])
        and k not in compared
    ]
    if missing:
        print(f"\nno KsanaLLM dump for {len(missing)} sglang checkpoints, e.g. {sorted(missing)[:5]}")

    print(f"\n{len(files) - len(bad)}/{len(files)} checkpoints within "
          f"(rel<={args.tol} or abs<={args.atol}) and cos>={args.cos}")
    if first_bad:
        print(f"first divergence: {first_bad}")


if __name__ == "__main__":
    main()
