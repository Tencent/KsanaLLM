#!/usr/bin/env python3
"""Compare KsanaLLM stage tensors against the frozen sglang reference.

sglang side: PassNNNNN.pt files produced by the built-in per-operator forward
hook. The prefill pass for the fixed 5-token prompt is frozen as
ref/sglang_prefill.pt; the top-level module's own output is appended after the
file is flushed, so the prefill hidden states land in ref/sglang_decode0.pt
under the key "model".

Note that Qwen4ExpModel deletes its final `norm` (qwen4_exp.py: delattr), so the
model output is the dense tensor produced by hyper_connection_mixer.mix, with no
trailing RMSNorm. KsanaLLM's "transformer" stage is the counterpart.

Tensors are compared in float32 after a bfloat16 round trip on both sides.
"""

import argparse
import json
import os

import numpy as np
import torch

REF_DIR = "/data1/xingjinglu/compare_sglang_ksana/ref"


def to_f32(tensor):
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().to(torch.float32).cpu().numpy()
    return np.asarray(tensor, dtype=np.float32)


def report(name, sglang_arr, ksana_arr):
    if sglang_arr.shape != ksana_arr.shape:
        print(f"{name}: SHAPE MISMATCH sglang={sglang_arr.shape} ksana={ksana_arr.shape}")
        num_cols = min(sglang_arr.shape[-1], ksana_arr.shape[-1])
        sglang_arr = sglang_arr.reshape(-1, sglang_arr.shape[-1])[:, :num_cols]
        ksana_arr = ksana_arr.reshape(-1, ksana_arr.shape[-1])[:, :num_cols]
        if sglang_arr.shape[0] != ksana_arr.shape[0]:
            rows = min(sglang_arr.shape[0], ksana_arr.shape[0])
            sglang_arr, ksana_arr = sglang_arr[-rows:], ksana_arr[-rows:]
    diff = np.abs(sglang_arr - ksana_arr)
    scale = max(float(np.abs(sglang_arr).max()), 1e-6)
    cos = float(
        (sglang_arr.ravel() @ ksana_arr.ravel())
        / (np.linalg.norm(sglang_arr.ravel()) * np.linalg.norm(ksana_arr.ravel()) + 1e-12)
    )
    print(
        f"{name}: shape={sglang_arr.shape} max|diff|={diff.max():.6g} "
        f"mean|diff|={diff.mean():.6g} rel={diff.max() / scale:.6g} cos={cos:.8f}"
    )
    return diff.max(), cos


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--ksana-out", default="/data1/xingjinglu/compare_sglang_ksana/ksana_out")
    args = arg_parser.parse_args()

    # The prefill dump itself is not consumed below (its hidden states are
    # re-exported into decode0), but keep the read so a REF_DIR without the
    # frozen prefill dump fails loudly instead of silently comparing nothing.
    torch.load(os.path.join(REF_DIR, "sglang_prefill.pt"), map_location="cpu", weights_only=False)
    decode0 = torch.load(os.path.join(REF_DIR, "sglang_decode0.pt"), map_location="cpu", weights_only=False)

    sgl_hidden = to_f32(decode0["model"])  # prefill hidden states, [5, 2560]
    # The top-level hook flushes the file before LogitsProcessor runs, so the
    # prefill logits are appended to the next pass as well.
    sgl_logits = to_f32(decode0["logits_processor"])  # last-token logits, [1, vocab]

    pairs = []
    transformer_path = os.path.join(args.ksana_out, "ksana_transformer.npy")
    layernorm_path = os.path.join(args.ksana_out, "ksana_layernorm.npy")
    logits_path = os.path.join(args.ksana_out, "ksana_logits.npy")
    if os.path.exists(transformer_path):
        pairs.append(("hidden(transformer)", sgl_hidden, np.load(transformer_path).astype(np.float32)))
    if os.path.exists(layernorm_path):
        pairs.append(("hidden(layernorm)", sgl_hidden, np.load(layernorm_path).astype(np.float32)))
    if os.path.exists(logits_path):
        k = np.load(logits_path).astype(np.float32)
        if k.ndim == 2 and k.shape[0] > 1:
            k = k[-1:]
        pairs.append(("logits", sgl_logits, k))

    if not pairs:
        raise SystemExit(f"no ksana tensors found under {args.ksana_out}")

    worst = 0.0
    for name, sglang_arr, ksana_arr in pairs:
        diff, _ = report(name, sglang_arr, ksana_arr)
        worst = max(worst, float(diff))

    # Top-5 agreement on the next token is the end-to-end signal.
    for name, sglang_arr, ksana_arr in pairs:
        if name != "logits":
            continue
        top_sglang = np.argsort(-sglang_arr[-1])[:5]
        top_ksana = np.argsort(-ksana_arr[-1])[:5]
        print(f"top5 sglang={top_sglang.tolist()}")
        print(f"top5 ksana ={top_ksana.tolist()}")
        print(f"top1 match={bool(top_sglang[0] == top_ksana[0])} top5 set match={set(top_sglang) == set(top_ksana)}")

    meta_path = os.path.join(args.ksana_out, "ksana_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as meta_handle:
            print("ksana meta:", json.dumps(json.load(meta_handle)["stages"], indent=2))
    print(f"WORST max|diff| = {worst:.6g}")


if __name__ == "__main__":
    main()
