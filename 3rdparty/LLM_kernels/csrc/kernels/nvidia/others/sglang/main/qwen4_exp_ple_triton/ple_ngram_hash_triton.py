"""Qwen4-Exp PLE ngram-hash triton kernel — AOT port for KsanaLLM.

Source: https://github.com/sgl-project/sglang PR #36497 @ 9b2aee2283
    python/sglang/kernels/ops/qwen4_ple.py::_qwen4_ngram_hash_kernel

One deliberate divergence from the upstream fused kernel:
  * upstream stores `mixed % vocab_size`, and Triton's signed-int64 `%`
    lowers to LLVM `srem` (truncated toward zero);
  * the eager reference (`torch.remainder`) — and the HF-trained model —
    floors instead.  With the model's multipliers and ~200M-row vocab sizes,
    ~50% of hashes are negative, so the two disagree on ~half of the rows.
  * this port emulates the floor so KsanaLLM matches the eager golden in
    every phase.  Golden reference runs must therefore pin
    `SGLANG_ENABLE_QWEN4_PLE_FUSION=0` (the upstream fused kernel keeps the
    truncated semantics; there is no single hash that matches both).

Everything else (window reset at EOS, per-op int64 math) is unchanged and
bitwise-exact.  Modifications for KsanaLLM AOT:
  * `fused_ple_ngram_hash` is exported for `generate_ple_ngram_hash.py` to
    capture the compiled JITFunction handle; production inference loads the
    pre-compiled cubin through `TritonWrapper::InvokePleNgramHash`.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_PLE_NGRAM_SIZE = 3
_PLE_HEADS_PER_NGRAM = 8
_PLE_NGRAM_HEADS = 16
_BLOCK_SIZE = 256


@triton.jit
def _qwen4_ngram_hash_kernel(
    contexts_ptr,
    multipliers_ptr,
    vocab_sizes_ptr,
    offsets_ptr,
    output_ptr,
    num_outputs,
    eos_token_id,
    NGRAM_SIZE: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
    NGRAM_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    output_idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = output_idx < num_outputs
    token_idx = output_idx // NGRAM_HEADS
    head_idx = output_idx % NGRAM_HEADS
    context_base = token_idx * NGRAM_SIZE

    token_0 = tl.load(contexts_ptr + context_base, mask=mask, other=0)
    token_1 = tl.load(contexts_ptr + context_base + 1, mask=mask, other=0)
    token_2 = tl.load(contexts_ptr + context_base + 2, mask=mask, other=0)
    multiplier_0 = tl.load(multipliers_ptr)
    multiplier_1 = tl.load(multipliers_ptr + 1)
    multiplier_2 = tl.load(multipliers_ptr + 2)

    # Only the final position of each three-token context is materialized. Its
    # shift-1 source is valid unless the immediately preceding token is EOS;
    # its shift-2 source is valid only if neither preceding token is EOS.
    previous_1 = tl.where(token_1 == eos_token_id, eos_token_id, token_1)
    previous_2 = tl.where(
        (token_0 == eos_token_id) | (token_1 == eos_token_id),
        eos_token_id,
        token_0,
    )
    mixed = (token_2 * multiplier_0) ^ (previous_1 * multiplier_1)
    mixed_3 = mixed ^ (previous_2 * multiplier_2)
    mixed = tl.where(head_idx < HEADS_PER_NGRAM, mixed, mixed_3)

    vocab_size = tl.load(vocab_sizes_ptr + head_idx, mask=mask, other=1)
    offset = tl.load(offsets_ptr + head_idx, mask=mask, other=0)
    # Triton int64 `%` truncates toward zero (LLVM srem); the eager golden
    # floors (`torch.remainder`).  Emulate floor: for a negative mixed value
    # with a nonzero remainder, add one vocab_size.  vocab_size is positive
    # (masked lanes load other=1), so the int64 correction cannot overflow.
    mixed_mod = mixed % vocab_size
    mixed_mod = tl.where((mixed < 0) & (mixed_mod != 0), mixed_mod + vocab_size, mixed_mod)
    tl.store(output_ptr + output_idx, mixed_mod + offset, mask=mask)


def fused_ple_ngram_hash(
    contexts: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_token_id: int,
) -> tuple:
    """Run the hash kernel and return (output, kernel_handle).

    Only used by the AOT generator (`generate_ple_ngram_hash.py`) to capture
    the compiled kernel handle. Production inference goes through the C++
    `TritonWrapper::InvokePleNgramHash` which loads the pre-compiled cubin.
    """
    output = torch.empty(
        (contexts.shape[0], _PLE_NGRAM_HEADS),
        dtype=torch.long,
        device=contexts.device,
    )
    num_outputs = output.numel()
    if num_outputs == 0:
        return output, None
    kernel = _qwen4_ngram_hash_kernel[(triton.cdiv(num_outputs, _BLOCK_SIZE),)](
        contexts,
        multipliers,
        vocab_sizes,
        offsets,
        output,
        num_outputs,
        eos_token_id,
        NGRAM_SIZE=_PLE_NGRAM_SIZE,
        HEADS_PER_NGRAM=_PLE_HEADS_PER_NGRAM,
        NGRAM_HEADS=_PLE_NGRAM_HEADS,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=4,
    )
    return output, kernel
