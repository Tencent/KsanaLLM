#!/usr/bin/env python3
"""Oracle for the QSA AOT triton / tilelang wrappers (TritonQsaWrapper::InvokeQsa*).

Companion to csrc/kernels/nvidia/triton_qsa_wrapper_test.cpp (the producer, which runs
the AOT cubins through the C++ wrappers). This script loads the dumped inputs,
re-runs the SAME computation through the in-tree triton / tilelang / torch
reference sources, and compares.

    QSA_GOLDEN_DIR=/tmp/qsa_triton python tools/qsa_triton_golden_check.py

MQA prefill/decode use the torch references in qsa_mqa_tilelang.py; expand and
the FA2 packing helpers go through the triton JIT in qsa_expand_triton.py /
qsa_sparse_attn_triton.py; the MQA mask contract is a two-line numpy recompute.
The MQA comparisons use a relative tolerance (fp32 accumulation order differs
between tilelang and torch); the integer kernels are compared exactly.
"""

import os
import sys

import numpy as np

KDIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/qwen4_exp_qsa_triton",
)
sys.path.insert(0, KDIR)

import torch  # noqa: E402

DIR = os.environ.get("QSA_GOLDEN_DIR", "/tmp/qsa_triton")
FAILURES = []


def check(case, cond, detail=""):
    if not cond:
        FAILURES.append(f"{case}: {detail}")


def load(name, dtype):
    with open(os.path.join(DIR, name), "rb") as golden_handle:
        return torch.frombuffer(bytearray(golden_handle.read()), dtype=dtype)


def meta(name):
    with open(os.path.join(DIR, name)) as meta_handle:
        return [int(v) for v in meta_handle.read().split()]


def close(case, got, want, what, tol=2e-3):
    if got.shape != want.shape:
        check(case, False, f"{what}: shape {tuple(got.shape)} != {tuple(want.shape)}")
        return
    got_f32, want_f32 = got.float(), want.float()
    fin = torch.isfinite(want_f32)
    bad = fin & ((got_f32 - want_f32).abs() > tol * (1.0 + want_f32.abs()))
    pad_mismatch = (~fin) & (got_f32 != want_f32)  # -inf must stay -inf
    n_bad = int((bad | pad_mismatch).sum())
    if n_bad:
        idx = int((bad | pad_mismatch).float().argmax())
        FAILURES.append(
            f"{case}: {what}: {n_bad}/{got_f32.numel()} mismatched, first at "
            f"{np.unravel_index(idx, got_f32.shape)} got={got_f32.flatten()[idx]} want={want_f32.flatten()[idx]}"
        )


# ---------------------------------------------------------------------------
def case_mqa_prefill():
    from qsa_mqa_tilelang import torch_qsa_mqa_prefill

    rows, keys, heads, head_dim = meta("mqa_prefill.meta.txt")
    q_tensor = load("mqa_prefill.q.bin", torch.bfloat16).reshape(rows, heads, head_dim).cuda()
    k = load("mqa_prefill.k.bin", torch.bfloat16).reshape(keys, 1, head_dim).cuda()
    starts = load("mqa_prefill.starts.bin", torch.int32).cuda()
    ends = load("mqa_prefill.ends.bin", torch.int32).cuda()
    got = load("mqa_prefill.logits.bin", torch.float32).reshape(rows, keys).cpu()

    # The kernel receives 64-outward-rounded windows; this dump uses windows
    # that are already 64-aligned, so rounded == true and the torch reference
    # (which masks to the true window) applies directly. Compare only the
    # window columns: outside them the AOT kernel's content is the mask
    # kernel's job.
    # score_scale=1.0: the cubin (faithfully to the upstream tilelang kernel)
    # emits the RAW ReLU'd head sum — upstream applies 1/sqrt(head_dim) in its
    # python wrapper, and our module does the same via QsaScaleF32. The wrapper
    # under test therefore must NOT divide.
    want = torch_qsa_mqa_prefill(q_tensor, k, starts, ends, score_scale=1.0).cpu()
    cols = torch.arange(keys).unsqueeze(0)
    starts_c, ends_c = starts.cpu(), ends.cpu()
    inwin = (cols >= starts_c.reshape(-1, 1)) & (cols < ends_c.reshape(-1, 1))
    close("mqa_prefill", got[inwin], want[inwin], "logits(window)")


def case_mqa_mask():
    rows, keys = meta("mqa_mask.meta.txt")
    lin = load("mqa_mask.logits_in.bin", torch.float32).reshape(rows, keys)
    starts = load("mqa_mask.starts.bin", torch.int32).reshape(rows, 1)
    ends = load("mqa_mask.ends.bin", torch.int32).reshape(rows, 1)
    got = load("mqa_mask.logits_out.bin", torch.float32).reshape(rows, keys)

    cols = torch.arange(keys).unsqueeze(0)
    want = torch.where((cols >= starts) & (cols < ends), lin, torch.full_like(lin, -float("inf")))
    close("mqa_mask", got, want, "logits")


def case_mqa_decode():
    from qsa_mqa_tilelang import torch_qsa_mqa_decode

    batch, pages, max_pages, max_model_len, heads, head_dim, page_size = meta("mqa_decode.meta.txt")
    q_tensor = load("mqa_decode.q.bin", torch.bfloat16).reshape(batch, 1, heads, head_dim).cuda()
    k_cache = load("mqa_decode.k_cache.bin", torch.bfloat16).reshape(pages, page_size, 1, head_dim).cuda()
    page_table = load("mqa_decode.page_table.bin", torch.int32).reshape(batch, max_pages).cuda()
    context_lens = load("mqa_decode.context_lens.bin", torch.int32).cuda()
    got = load("mqa_decode.logits.bin", torch.float32).reshape(batch, max_model_len)

    want = torch_qsa_mqa_decode(
        q_tensor.reshape(batch, heads, head_dim), k_cache, page_table, context_lens, max_model_len
    ).cpu()
    close("mqa_decode", got, want, "logits")


def case_expand():
    from qsa_expand_triton import triton_expand_qsa_block_indices

    rows, block_topk, final_topk, ratio = meta("expand.meta.txt")
    blocks = load("expand.blocks.bin", torch.int32).reshape(rows, block_topk).cuda()
    qpos = load("expand.qpos.bin", torch.int32).cuda()
    seqlens = load("expand.seqlens.bin", torch.int32).cuda()
    got = load("expand.out.bin", torch.int32).reshape(rows, final_topk).cpu()

    out, _ = triton_expand_qsa_block_indices(blocks, qpos, seqlens, ratio, final_topk - ratio + 1, kernel=True)
    bad = (out.cpu() != got).sum()
    check("expand", bad == 0, f"{int(bad)}/{got.numel()} mismatched indices")


def case_fa2():
    import qsa_sparse_attn_triton as sat

    batch, final_topk, kv_heads, head_dim = meta("fa2.meta.txt")
    seq_lens = load("fa2.seq_lens.bin", torch.int32).cuda()
    indices = load("fa2.indices.bin", torch.int32).reshape(batch, final_topk).cuda()
    got_counts = load("fa2.counts.bin", torch.int32)
    got_cuk = load("fa2.cu_k.bin", torch.int32)
    r2t = load("fa2.req_to_token.bin", torch.int32).reshape(batch, -1).cuda()
    k_cache = load("fa2.k_cache.bin", torch.bfloat16).reshape(-1, kv_heads, head_dim).cuda()
    v_cache = load("fa2.v_cache.bin", torch.bfloat16).reshape(-1, kv_heads, head_dim).cuda()
    got_pk = load("fa2.packed_k.bin", torch.bfloat16).reshape(batch * final_topk, kv_heads, head_dim)
    got_pv = load("fa2.packed_v.bin", torch.bfloat16).reshape(batch * final_topk, kv_heads, head_dim)

    # counts: >=0 and < seq_len entries per row.
    want_counts = ((indices >= 0) & (indices < seq_lens.reshape(-1, 1))).sum(dim=1).cpu()
    check("fa2.counts", torch.equal(got_counts, want_counts),
          f"got {got_counts.tolist()} want {want_counts.tolist()}")

    counts = torch.zeros(batch, dtype=torch.int32, device="cuda")
    cu_k = torch.zeros(batch + 1, dtype=torch.int32, device="cuda")
    sat.qwen_sparse_fa2_cu_seqlens_triton(seq_lens, indices, counts, cu_k, batch, final_topk)
    check("fa2.cu_k", torch.equal(cu_k.cpu(), got_cuk),
          f"got {got_cuk.tolist()} want {cu_k.cpu().tolist()}")

    out_k = torch.zeros(batch * final_topk, kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    out_v = torch.zeros_like(out_k)
    sat.qwen_sparse_kv_extraction_compact_triton(k_cache, v_cache, r2t,
                                                 torch.arange(batch, dtype=torch.int32, device="cuda"),
                                                 indices, seq_lens, cu_k, out_k, out_v, batch, final_topk)
    total = int(cu_k[batch])
    close("fa2.packed_k", out_k[:total].cpu(), got_pk[:total], "packed_k", tol=0)
    close("fa2.packed_v", out_v[:total].cpu(), got_pv[:total], "packed_v", tol=0)


def case_sgqa_prefill():
    from qsa_sparse_attn_triton import sparse_gqa_fwd_interface_triton

    total_q, kv_rows, q_heads, kv_heads, head_dim, max_query_len = meta("sgqa.meta.txt")
    q_tensor = load("sgqa.q.bin", torch.bfloat16).reshape(total_q, q_heads, head_dim).cuda()
    k = load("sgqa.k.bin", torch.bfloat16).reshape(kv_rows, kv_heads, head_dim).cuda()
    v_tensor = load("sgqa.v.bin", torch.bfloat16).reshape(kv_rows, kv_heads, head_dim).cuda()
    indices = load("sgqa.indices.bin", torch.int32).reshape(total_q, -1).cuda()
    cu_seqlens = load("sgqa.cu.bin", torch.int32).cuda()
    got = load("sgqa.out.bin", torch.bfloat16).reshape(total_q, q_heads, head_dim).cpu()

    want, _ = sparse_gqa_fwd_interface_triton(q_tensor, k, v_tensor, max_query_len,
                                              indices, cu_seqlens, head_dim ** -0.5, kernel=True)
    close("sgqa_prefill", got, want.cpu(), "out", tol=0.03)


def case_sgqa_chunk_prefill():
    from qsa_sparse_attn_triton import sparse_gqa_fwd_interface_triton_ck

    total_q, kv_rows, q_heads, kv_heads, head_dim, _ = meta("sgqac.meta.txt")
    q_tensor = load("sgqac.q.bin", torch.bfloat16).reshape(total_q, q_heads, head_dim).cuda()
    k = load("sgqac.k.bin", torch.bfloat16).reshape(kv_rows, kv_heads, head_dim).cuda()
    v_tensor = load("sgqac.v.bin", torch.bfloat16).reshape(kv_rows, kv_heads, head_dim).cuda()
    indices = load("sgqac.indices.bin", torch.int32).reshape(total_q, -1).cuda()
    cu_q = load("sgqac.cu_q.bin", torch.int32).cuda()
    cu_k = load("sgqac.cu_k.bin", torch.int32).cuda()
    kv_lens = load("sgqac.kv_lens.bin", torch.int32).cuda()
    got = load("sgqac.out.bin", torch.bfloat16).reshape(total_q, q_heads, head_dim).cpu()

    want, _ = sparse_gqa_fwd_interface_triton_ck(q_tensor, k, v_tensor, indices, cu_q, cu_k, kv_lens,
                                                 head_dim ** -0.5, kernel=True)
    close("sgqac_prefill", got, want.cpu(), "out", tol=0.03)


def main():
    cases = [
        ("mqa_prefill", case_mqa_prefill),
        ("mqa_mask", case_mqa_mask),
        ("mqa_decode", case_mqa_decode),
        ("expand", case_expand),
        ("fa2", case_fa2),
        ("sgqa_prefill", case_sgqa_prefill),
        ("sgqac_prefill", case_sgqa_chunk_prefill),
    ]
    for name, case_fn in cases:
        before = len(FAILURES)
        try:
            case_fn()
        except Exception as exc:  # pylint: disable=broad-except
            FAILURES.append(f"{name}: raised {type(exc).__name__}: {exc}")
        print(f"[{'PASS' if len(FAILURES) == before else 'FAIL'}] {name}")

    if FAILURES:
        print()
        for failure in FAILURES:
            print("  " + failure)
        print(f"\n{len(FAILURES)} check(s) failed")
        return 1
    print("\nall QSA triton/tilelang wrapper goldens match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
