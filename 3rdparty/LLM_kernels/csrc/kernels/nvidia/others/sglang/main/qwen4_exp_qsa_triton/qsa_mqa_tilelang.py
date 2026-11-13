"""Qwen4-Exp QSA indexer TileLang MQA kernels — AOT port for KsanaLLM.

Source: sglang PR #36497
    python/sglang/srt/layers/attention/qsa/mqa.py

The three TileLang kernel bodies (`_tilelang_qsa_mqa_prefill_kernel`,
`_tilelang_qsa_mqa_mask_kernel`, `_tilelang_qsa_mqa_decode_kernel`) are kept
semantically identical to upstream. Adaptations for the KsanaLLM AOT
pipeline follow the mhc precedent (csrc/kernels/nvidia/mhc/mhc_kernel.py):

  * upstream decorates the factories with ``@tilelang.jit(pass_configs=...)``;
    for AOT the factories stay plain so ``qsa_mqa_compile.py`` can pass the
    prim_func to ``tilelang.compile(..., execution_backend="nvrtc")``. The
    exact upstream pass_configs are reproduced there (prefill/mask: fast
    math + no TMA lower + no warp specialization; decode: fast math + no
    TMA lower);
  * the inner ``@T.prim_func`` functions are renamed from the upstream
    ``kernel`` to ``qsa_mqa_prefill`` / ``qsa_mqa_mask`` / ``qsa_mqa_decode``
    so the compiled cubin symbols (tilelang appends ``_kernel``) and the
    shm-size json keys are distinct per kernel;
  * the sglang runtime wrappers (row padding to ``block_q``, decode q-head
    padding to a multiple of 8, dtype casts, score scaling) are tooling, not
    kernel bodies: they move to the C++ caller. The torch references are
    kept verbatim for numerical checks.

Prefill kernel: packed variable-length MQA over the forward's compressed
keys — Q is the flattened [rows*heads, head_dim] query, K the packed
[keys, head_dim] compressed keys; scores are ReLU'd, head-summed and divided
by the score scale, then the mask kernel zeroes logits outside each row's
[start, end) window. Decode kernel: paged MQA over the compressed KV cache
— 64-row GEMM tiles pack ``GROUP // page_size`` sub-pages; logits carry the
already-scaled ReLU head sum.

C++ caller contract (divergences forced by buffer-safety, values identical
to upstream wherever upstream is well-defined):
  * prefill: the kernel streams K and writes Logits in block_n (64) tiles
    over [start_min, start_min + n*64) where start_min/end_max come from the
    passed Starts/Ends — windows that are not 64-aligned read K / write
    Logits up to 63 rows/columns past `keys` (verbatim upstream property).
    The caller passes 64-outward-rounded windows (floor starts, ceil ends)
    to the prefill kernel and the TRUE windows to the mask kernel, which
    then -inf's everything outside the true window; the packed K and Logits
    buffers are sized to roundup(compressed_keys, 64) (and Logits to
    max(that, 4096), see below) so the rounded tiles stay in bounds. Extra
    tile columns hold real in-bounds scores, so results are well-defined.
  * mask: the kernel writes -inf over the full
    [block*block_k, (block+1)*block_k) column range per row and has no
    ``column < keys`` bound (verbatim upstream). The logits buffer must
    therefore be allocated with max(roundup(compressed_keys, 64),
    block_k=4096) columns, and the caller passes that padded width as the
    mask kernel's ``keys`` extent. Values in [0, compressed_keys) are
    identical to upstream; the tail is -inf.
  * prefill rows must be padded up to a multiple of block_q (upstream
    wrapper does this with torch.cat; the C++ caller allocates the padded
    buffer directly);
  * decode Q heads must be a multiple of 8 (the fused indexer prep kernel
    already writes the zero-padded [tokens, 8, head_dim] query for
    decode-like modes).



Qwen4-Exp indexer geometry: index_n_heads=4 (padded to 8 for the decode
kernel), indexer head_dim=128, block_q = max(1, 128 // 4) = 32,
compressed page size = page_size // compress_ratio = 64 // 4 = 16.
"""

import math
from typing import Optional

import tilelang
import torch
from tilelang import language as T


def _tilelang_qsa_mqa_prefill_kernel(
    heads: int,
    head_dim: int,
    block_n: int = 64,
    block_q: int = 32,
    num_stages: int = 3,
    threads: int = 512,
):
    rows = T.dynamic("rows")
    keys = T.dynamic("keys")

    @T.prim_func
    def qsa_mqa_prefill(
        Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
        K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
        Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
        Starts: T.Tensor([rows], T.int32),  # type: ignore
        Ends: T.Tensor([rows], T.int32),  # type: ignore
    ):
        with T.Kernel(T.ceildiv(rows, block_q), threads=threads) as bx:
            q_shared = T.alloc_shared([block_q * heads, head_dim], T.bfloat16)
            k_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
            scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
            scores_3d = T.reshape(scores, (block_n, block_q, heads))
            reduced = T.alloc_fragment([block_n, block_q], T.float32)
            row_base = bx * block_q
            start_min = T.alloc_var(T.int32)
            end_max = T.alloc_var(T.int32)
            start_min = 2147483647
            end_max = -2147483648
            for qi in T.serial(block_q):
                start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))

            T.copy(Q[row_base * heads, 0], q_shared)
            for ni in T.Pipelined(
                T.ceildiv(end_max - start_min, block_n), num_stages=num_stages
            ):
                T.copy(K[start_min + ni * block_n, 0], k_shared)
                T.gemm(
                    k_shared,
                    q_shared,
                    scores,
                    transpose_B=True,
                    clear_accum=True,
                    policy=T.GemmWarpPolicy.FullCol,
                )
                for n, qi, head in T.Parallel(block_n, block_q, heads):
                    scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                for qi, n in T.Parallel(block_q, block_n):
                    Logits[row_base + qi, start_min + ni * block_n + n] = reduced[
                        n, qi
                    ]

    return qsa_mqa_prefill


def _tilelang_qsa_mqa_mask_kernel(threads: int = 512, block_k: int = 4096):
    rows = T.dynamic("rows")
    keys = T.dynamic("keys")

    @T.prim_func
    def qsa_mqa_mask(
        Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
        Starts: T.Tensor([rows], T.int32),  # type: ignore
        Ends: T.Tensor([rows], T.int32),  # type: ignore
    ):
        with T.Kernel(rows, threads=threads) as bx:
            tx = T.thread_binding(0, threads, thread="threadIdx.x")
            for block in T.Pipelined(T.ceildiv(keys, block_k)):
                for item in T.serial(block_k // threads):
                    column = block * block_k + item * threads + tx
                    if column < Starts[bx] or column >= Ends[bx]:
                        Logits[bx, column] = -T.infinity(T.float32)

    return qsa_mqa_mask


def _tilelang_qsa_mqa_decode_kernel(
    heads: int,
    head_dim: int,
    page_size: int = 64,
    groups_per_cta: int = 1,
    num_stages: int = 3,
    threads: int = 128,
    score_scale: Optional[float] = None,
):
    # The validated MMA layout wants 64 GEMM rows; pages narrower than
    # that (full_page // ratio compressed views) are packed in sub-page
    # quadrants of one 64-row tile.
    GROUP = 64
    assert GROUP % page_size == 0, page_size
    sub_pages = GROUP // page_size
    # Upstream passes the 1/sqrt(head_dim) divisor as a scalar prim_func
    # argument (`Scale: T.float32`). Our AOT path compiles through tilelang's
    # nvrtc adapter, which requires every prim_func parameter to be a Buffer
    # (`_process_dynamic_symbolic` does `buffer_map[param]` unconditionally),
    # so the divisor is baked in as a compile-time constant instead. It is a
    # pure function of head_dim, which is already a factory argument, so the
    # numerics are unchanged.
    scale = float(score_scale) if score_scale is not None else math.sqrt(head_dim)
    batch = T.dynamic("batch")
    pages = T.dynamic("pages")
    max_pages = T.dynamic("max_pages")
    max_model_len = T.dynamic("max_model_len")

    @T.prim_func
    def qsa_mqa_decode(
        Q: T.Tensor([batch, 1, heads, head_dim], T.bfloat16),  # type: ignore
        KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
        PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
        ContextLens: T.Tensor([batch], T.int32),  # type: ignore
        Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
    ):
        with T.Kernel(
            batch,
            T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta),
            threads=threads,
        ) as (bx, group_block):
            q_shared = T.alloc_shared([heads, head_dim], T.bfloat16)
            k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
            scores = T.alloc_fragment([GROUP, heads], T.float32)
            reduced = T.alloc_fragment([GROUP], T.float32)
            T.copy(Q[bx, 0, :, :], q_shared)
            context_len = ContextLens[bx]

            for gi in T.Pipelined(groups_per_cta, num_stages=num_stages):
                group = group_block * groups_per_cta + gi
                if group * GROUP < context_len:
                    # Python-level unroll: sub_pages is a compile-time
                    # constant and TileLang's pipeliner rejects dynamic
                    # inner loops around shared-memory copies.
                    for sp in range(sub_pages):
                        if (group * sub_pages + sp) * page_size < context_len:
                            T.copy(
                                KCache[
                                    PageTable[bx, group * sub_pages + sp],
                                    :,
                                    0,
                                    :,
                                ],
                                k_shared[sp * page_size : (sp + 1) * page_size, :],
                            )
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for token, head in T.Parallel(GROUP, heads):
                        scores[token, head] = T.max(scores[token, head], 0.0)
                    T.reduce_sum(scores, reduced, dim=1, clear=True)
                    for token in T.Parallel(GROUP):
                        position = group * GROUP + token
                        if position < context_len:
                            Logits[bx, position] = reduced[token] / scale

    return qsa_mqa_decode


def _validate_q(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError(f"QSA requires q [tokens, heads, head_dim], got {q.shape}")


def _validate_k(k: torch.Tensor) -> None:
    if k.ndim != 3 or k.shape[1] != 1 or k.shape[2] <= 0:
        raise ValueError(f"QSA MQA requires k [tokens, 1, head_dim], got {k.shape}")


def torch_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for packed, variable-length prefill MQA."""

    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    scores = torch.einsum("mhd,nd->mnh", q.float(), k[:, 0].float())
    logits = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    columns = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
    valid = (columns >= row_starts.to(q.device).reshape(-1, 1)) & (
        columns < row_ends.to(q.device).reshape(-1, 1)
    )
    return logits.masked_fill(~valid, -float("inf"))


def _validate_decode_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
) -> None:
    _validate_q(q)
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError(
            "QSA decode cache must be [pages, page_size, 1, head_dim], "
            f"got {tuple(k_cache.shape)}"
        )
    if k_cache.shape[-1] != q.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if page_table.ndim != 2 or page_table.shape[0] != q.shape[0]:
        raise ValueError("QSA decode page table must have one row per query")
    if context_lens.numel() != q.shape[0]:
        raise ValueError("QSA decode context lengths must have one entry per query")


def torch_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for variable-length paged decode MQA."""

    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    batch = q.shape[0]
    page_size = k_cache.shape[1]
    total = page_table.shape[1] * page_size
    gathered = k_cache[page_table.long().clamp_min(0).reshape(-1), :, 0].reshape(
        batch, total, q.shape[2]
    )
    scores = torch.einsum("bhd,bnd->bnh", q.float(), gathered.float())
    scores = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    positions = torch.arange(total, device=q.device).unsqueeze(0)
    scores.masked_fill_(
        positions >= context_lens.to(q.device).reshape(-1, 1), -float("inf")
    )
    logits = torch.full(
        (batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
    )
    copy_len = min(total, max_model_len)
    if copy_len:
        logits[:, :copy_len] = scores[:, :copy_len]
    return logits


__all__ = [
    "_tilelang_qsa_mqa_prefill_kernel",
    "_tilelang_qsa_mqa_mask_kernel",
    "_tilelang_qsa_mqa_decode_kernel",
    "torch_qsa_mqa_prefill",
    "torch_qsa_mqa_decode",
]
