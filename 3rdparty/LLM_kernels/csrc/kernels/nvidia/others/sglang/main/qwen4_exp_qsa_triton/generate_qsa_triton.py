#!/usr/bin/env python3
"""Generate Triton cubin/json/ptx for the Qwen4-Exp QSA triton kernels.

Enumerates every (TP geometry x launch config) variant of the six QSA
kernels and dumps artifacts to <output_dir>, following the same pattern as
qwen4_exp_ple_triton/generate_ple_ngram_hash.py: wrap the JIT call in a fn()
that returns (output, kernel_handle) so `moe/common.performance_kernel` can
capture the compiled kernel.

Variant keys mirror the TritonWrapper registrations (kernel_key_map_ order):
  _expand_qsa_block_indices_kernel                      -> {} (fixed geometry)
  _sparse_gqa_prefill[_chunk_prefill]                   -> NUM_KV_HEADS,
       GROUP_SIZE, BLOCK_M, BLOCK_N, HEAD_DIM, NUM_WARPS
  _fa2_valid_counts                                     -> {} (fixed geometry)
  _fa2_prefix_sum                                       -> BLOCK_B
  _compact_kv                                           -> NUM_KV_HEADS

Qwen4-Exp main-attention geometry: 24 q heads / 2 kv heads / head_dim 256.
Per-rank GQA after TP: (q, kv, group) = TP1 (24,2,12), TP2 (12,1,12),
TP4 (6,1,6), TP8 (3,1,3); BLOCK_M = max(16, next_pow2(group)) = 16.
(NUM_KV_HEADS, GROUP_SIZE) uniquely fixes every constexpr stride baked into
the cubin for contiguous layouts. The (BLOCK_N, warps, stages) set is the
H20 launch-config table (_H20_CONFIGS); the C++ caller mirrors the table to
pick a variant.

Triton JIT specializes integer args on ==1 and %16==0, and pointer args on
16-byte alignment. Example values avoid both (batch = 2/3/7/.../511,
req_stride = 4100, topk = 2051) so the dumped cubins keep those args as
true runtime parameters; all example tensors are fresh allocations and
therefore 16-byte aligned, matching torch allocations at runtime.

AOT dtype contract (see qsa_sparse_attn_triton.py): q/k/v/out bf16,
indices int32 [rows, 2051], cu_seqlens/seq_lens/counts int32; the expand
kernel takes int32 query_positions / int32 sequence_lengths.

Usage:
    python generate_qsa_triton.py --output_dir /path/to/triton_kernels
"""

import argparse
import os
import sys

import torch
import triton

_here = os.path.dirname(os.path.abspath(__file__))
_moe_dir = os.path.normpath(os.path.join(_here, "..", "..", "..", "..", "moe"))
sys.path.insert(0, _moe_dir)
sys.path.insert(0, _here)

from common import dump_kernel, performance_kernel  # noqa: E402

import qsa_sparse_attn_triton as sparse_attn  # noqa: E402
import qsa_expand_triton  # noqa: E402

# Qwen4-Exp main attention: 24 q heads, 2 kv heads, head_dim 256.
# (tp_size, num_q_heads, num_kv_heads, group_size)
TP_GEOMETRIES = [
    (1, 24, 2, 12),
    (2, 12, 1, 12),
    (4, 6, 1, 6),
    (8, 3, 1, 3),
]
HEAD_DIM = 256
# H20 launch-config table rows (BLOCK_N, num_warps, num_stages).
H20_CONFIGS = [(32, 8, 2), (64, 8, 2), (32, 4, 2), (16, 1, 2)]
# QSA selection geometry (fixed by the model family).
TOKEN_TOPK = 2048
COMPRESS_RATIO = 4
BLOCK_TOPK = TOKEN_TOPK // COMPRESS_RATIO  # 512
FINAL_TOPK = TOKEN_TOPK + COMPRESS_RATIO - 1  # 2051
# _fa2_prefix_sum BLOCK_B variants; the C++ wrapper clamps batch 1 -> 2
# (a BLOCK_B=1 example would specialize `batch == 1` into the cubin).
PREFIX_SUM_BLOCK_B = [2, 4, 8, 16, 32, 64, 128, 256, 512]
# _compact_kv req_to_token row stride example: neither 1 nor a multiple of
# 16, so the runtime max-context length stays a true runtime argument.
COMPACT_REQ_STRIDE = 4100

torch.manual_seed(0)


def _gen_expand(output_dir: str) -> None:
    """_expand_qsa_block_indices_kernel — single fixed-geometry variant."""
    device = torch.device("cuda")
    rows = 4
    block_indices = torch.full((rows, BLOCK_TOPK), -1, dtype=torch.int32, device=device)
    block_indices[:, :10] = torch.randint(0, 50, (rows, 10), dtype=torch.int32, device=device)
    # AOT dtype contract: int32 query positions / int32 sequence lengths.
    query_positions = torch.randint(100, 200, (rows,), dtype=torch.int32, device=device)
    sequence_lengths = torch.full((rows,), 1000, dtype=torch.int32, device=device)

    def fn():
        return qsa_expand_triton.triton_expand_qsa_block_indices(
            block_indices, query_positions, sequence_lengths, COMPRESS_RATIO, TOKEN_TOPK, kernel=True
        )

    compiled_kernel, _, _ = performance_kernel(fn)
    # kernel=True: without it the wrapper returns the bare output tensor, which
    # unpacks row-wise instead of into (output, handle).
    out_check, _ = qsa_expand_triton.triton_expand_qsa_block_indices(
        block_indices, query_positions, sequence_lengths, COMPRESS_RATIO, TOKEN_TOPK, kernel=True
    )
    assert out_check.shape == (rows, FINAL_TOPK), tuple(out_check.shape)
    assert out_check.dtype == torch.int32

    kernel_name = "_expand_qsa_block_indices_kernel"
    dump_kernel(
        compiled_kernel,
        output_dir,
        kernel_name,
        {"config": {"num_warps": 8, "num_stages": 3}},
    )
    print(f"Generated {kernel_name}.cubin/json/ptx in {output_dir}")


def _gen_sparse_gqa(prefill_kernel: bool, output_dir: str) -> None:
    """_sparse_gqa_prefill / _sparse_gqa_chunk_prefill — TP x config variants."""
    device = torch.device("cuda")
    rows = 4
    kv_rows = 8
    scale = 1.0 / 16.0  # 1/sqrt(head_dim=256)
    # Grid K/V rows the example indices may reference.
    indices = torch.randint(0, kv_rows, (rows, FINAL_TOPK), dtype=torch.int32, device=device)
    indices[:, ::11] = -1  # exercise the masked path

    for _, num_q_heads, num_kv_heads, group_size in TP_GEOMETRIES:
        q = torch.randn(rows, num_q_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
        k = torch.randn(kv_rows, num_kv_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
        v = torch.randn(kv_rows, num_kv_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
        cu_seqlens = torch.tensor([0, rows], dtype=torch.int32, device=device)
        cu_q = cu_seqlens.clone()
        cu_k = torch.tensor([0, kv_rows], dtype=torch.int32, device=device)
        kv_lens = torch.tensor([kv_rows], dtype=torch.int32, device=device)
        block_m = max(16, triton.next_power_of_2(group_size))

        for block_n, warps, stages in H20_CONFIGS:
            # Pin the wrapper's config table to the variant being generated.
            # _get_best_config resolves the module globals at call time.
            sparse_attn._H20_CONFIGS = [(float("inf"), (block_n, warps, stages))]
            sparse_attn._L20_CONFIGS = sparse_attn._H20_CONFIGS

            if prefill_kernel:
                def fn():
                    return sparse_attn.sparse_gqa_fwd_interface_triton(
                        q, k, v, rows, indices, cu_seqlens, scale, kernel=True
                    )

                base = "_sparse_gqa_prefill"
            else:
                # max_q is passed explicitly: deriving it from cu_q needs a
                # host sync, which is not allowed inside performance_kernel's
                # CUDA-graph capture.
                def fn():
                    return sparse_attn.sparse_gqa_fwd_interface_triton_ck(
                        q, k, v, indices, cu_q, cu_k, kv_lens, scale,
                        max_q=rows, kernel=True,
                    )

                base = "_sparse_gqa_chunk_prefill"

            compiled_kernel, _, _ = performance_kernel(fn)
            kernel_name = (
                f"{base}_NUM_KV_HEADS_{num_kv_heads}_GROUP_SIZE_{group_size}"
                f"_BLOCK_M_{block_m}_BLOCK_N_{block_n}_HEAD_DIM_{HEAD_DIM}_NUM_WARPS_{warps}"
            )
            dump_kernel(
                compiled_kernel,
                output_dir,
                kernel_name,
                {"config": {"num_warps": warps, "num_stages": stages}},
            )
            print(f"Generated {kernel_name}.cubin/json/ptx in {output_dir}")


def _gen_fa2_pair(output_dir: str, block_b: int, dump_valid_counts: bool) -> None:
    """Run the fa2 pair once; dump the prefix-sum variant (and optionally
    the fixed-geometry valid-counts kernel).

    The pair wrapper launches both kernels and returns both handles, so a
    single fn() feeds two dump_kernel calls. `batch` example values avoid
    the ==1 and %16 integer specializations.
    """
    device = torch.device("cuda")
    # batch = 2 for BLOCK_B = 2, else BLOCK_B - 1: keeps `batch` a true
    # runtime argument of the prefix-sum cubin.
    batch = 2 if block_b == 2 else block_b - 1
    seq_lens = torch.full((batch,), 100, dtype=torch.int32, device=device)
    indices = torch.randint(0, 100, (batch, FINAL_TOPK), dtype=torch.int32, device=device)
    indices[:, ::7] = -1
    counts = torch.zeros(batch, dtype=torch.int32, device=device)
    cu_k = torch.zeros(batch + 1, dtype=torch.int32, device=device)

    def fn():
        return sparse_attn.qwen_sparse_fa2_cu_seqlens_triton(
            seq_lens, indices, counts, cu_k, batch, FINAL_TOPK,
            block_b=block_b, kernel=True,
        )

    handles, _, _ = performance_kernel(fn)
    handle_counts, handle_prefix = handles
    if dump_valid_counts:
        dump_kernel(
            handle_counts,
            output_dir,
            "_fa2_valid_counts",
            {"config": {"num_warps": 8, "num_stages": 3}},
        )
        print("Generated _fa2_valid_counts.cubin/json/ptx in " + output_dir)
    dump_kernel(
        handle_prefix,
        output_dir,
        f"_fa2_prefix_sum_BLOCK_B_{block_b}",
        {"config": {"num_warps": 8, "num_stages": 3}},
    )
    print(f"Generated _fa2_prefix_sum_BLOCK_B_{block_b}.cubin/json/ptx in {output_dir}")


def _gen_compact_kv(output_dir: str) -> None:
    """_compact_kv — one variant per distinct per-rank KV head count."""
    device = torch.device("cuda")
    batch = 2
    slots = 64
    for num_kv_heads in sorted({g[2] for g in TP_GEOMETRIES}):
        k = torch.randn(slots, num_kv_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
        v = torch.randn(slots, num_kv_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
        req_to_token = torch.randint(0, slots, (batch, COMPACT_REQ_STRIDE), dtype=torch.int32, device=device)
        req_indices = torch.arange(batch, dtype=torch.int32, device=device)
        indices = torch.randint(0, 200, (batch, FINAL_TOPK), dtype=torch.int32, device=device)
        indices[:, ::13] = -1
        seq_lens = torch.tensor([150, 200], dtype=torch.int32, device=device)
        packed = 3600
        cu_k = torch.tensor([0, packed // 2, packed], dtype=torch.int32, device=device)
        out_k = torch.empty(packed, num_kv_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
        out_v = torch.empty_like(out_k)

        def fn():
            return sparse_attn.qwen_sparse_kv_extraction_compact_triton(
                k, v, req_to_token, req_indices, indices, seq_lens, cu_k, out_k, out_v,
                batch, FINAL_TOPK, kernel=True,
            )

        compiled_kernel, _, _ = performance_kernel(fn)
        kernel_name = f"_compact_kv_NUM_KV_HEADS_{num_kv_heads}"
        dump_kernel(
            compiled_kernel,
            output_dir,
            kernel_name,
            {"config": {"num_warps": 8, "num_stages": 3}},
        )
        print(f"Generated {kernel_name}.cubin/json/ptx in {output_dir}")


def generate_kernel_variants(output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    _gen_expand(output_dir)
    _gen_sparse_gqa(prefill_kernel=True, output_dir=output_dir)
    _gen_sparse_gqa(prefill_kernel=False, output_dir=output_dir)
    # The first BLOCK_B iteration also dumps the fixed-geometry
    # _fa2_valid_counts cubin (batch-independent: batch is only the grid).
    _gen_fa2_pair(output_dir, block_b=PREFIX_SUM_BLOCK_B[0], dump_valid_counts=True)
    for block_b in PREFIX_SUM_BLOCK_B[1:]:
        _gen_fa2_pair(output_dir, block_b=block_b, dump_valid_counts=False)
    _gen_compact_kv(output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Generate Qwen4-Exp QSA triton kernel artifacts"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for .cubin / .json / .ptx files",
    )
    args = parser.parse_args()
    generate_kernel_variants(args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
