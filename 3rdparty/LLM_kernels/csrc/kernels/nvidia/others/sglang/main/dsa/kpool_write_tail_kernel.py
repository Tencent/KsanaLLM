# Adapted from SGLang's _kpool_write_tail_and_maybe_compress_kernel:
# https://github.com/sgl-project/sglang/blob/95140a7b0c9fc2f87a2a6cf6f6f0df8640a73174/python/sglang/srt/layers/attention/dsa/kpool_fp8_index.py
# Copyright 2026 Tencent Inc.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import triton
import triton.language as tl

from kpool_assemble_scatter_kernel import _quantize_fp8


# Keep every scalar in the AOT runtime ABI, including strides equal to one.
@triton.jit(do_not_specialize=[
    "chunk_stride_0", "tail_stride_0", "tail_stride_1", "ape_stride_0",
    "write_loc_stride_0", "buf_numel_per_page",
])
def _kpool_write_tail_and_maybe_compress_kernel(
    buf_fp8_ptr,
    buf_fp32_ptr,
    chunk_k_ptr,
    chunk_score_ptr,
    tail_k_ptr,
    tail_score_ptr,
    req_ptr,
    write_start_ptr,
    write_loc_ptr,
    ape_ptr,
    chunk_stride_0,
    tail_stride_0,
    tail_stride_1,
    ape_stride_0,
    write_loc_stride_0,
    buf_numel_per_page,
    N: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    SLOTS_PER_PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tl.static_assert(N > 0 and TAIL_SIZE >= POOL_SIZE - 1 + N)
    b = tl.program_id(0)
    req = tl.load(req_ptr + b).to(tl.int64)
    start = tl.load(write_start_ptr + b)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < HEAD_DIM

    # At most POOL_SIZE-1 old rows plus N new rows fit without overlap. Keep
    # every raw candidate for rejection replay, including rows in closed pools.
    for i in tl.static_range(N):
        src = (b * N + i).to(tl.int64) * chunk_stride_0 + cols
        dst = req * tail_stride_0 + ((start + i) % TAIL_SIZE) * tail_stride_1 + cols
        tl.store(tail_k_ptr + dst, tl.load(chunk_k_ptr + src, mask=mask), mask=mask)
        tl.store(tail_score_ptr + dst, tl.load(chunk_score_ptr + src, mask=mask), mask=mask)

    base_pool = start // POOL_SIZE
    n_pool = (start + N) // POOL_SIZE - base_pool
    for p in tl.static_range((N + POOL_SIZE - 1) // POOL_SIZE):
        if p < n_pool:
            base = (base_pool + p) * POOL_SIZE
            m = tl.full((BLOCK_D,), -float("inf"), tl.float32)
            acc = tl.full((BLOCK_D,), 0.0, tl.float32)
            denom = tl.full((BLOCK_D,), 0.0, tl.float32)
            for slot in tl.static_range(POOL_SIZE):
                off = req * tail_stride_0 + ((base + slot) % TAIL_SIZE) * tail_stride_1 + cols
                k = tl.load(tail_k_ptr + off, mask=mask, other=0.0).to(tl.float32)
                score = tl.load(tail_score_ptr + off, mask=mask, other=0.0).to(tl.float32)
                score += tl.load(ape_ptr + slot * ape_stride_0 + cols, mask=mask, other=0.0)
                new_m = tl.maximum(m, score)
                rescale = tl.exp(m - new_m)
                prob = tl.exp(score - new_m)
                denom = denom * rescale + prob
                acc = acc * rescale + k * prob
                m = new_m

            # Match Ksana's existing assemble/decode quantization (no Hadamard).
            quantized, scale = _quantize_fp8(acc, denom, ROUND_SCALE)
            loc = tl.load(write_loc_ptr + b * write_loc_stride_0 + p).to(tl.int64)
            page = loc // SLOTS_PER_PAGE
            slot = loc % SLOTS_PER_PAGE
            key_off = page * buf_numel_per_page + slot * HEAD_DIM + cols
            scale_off = page * buf_numel_per_page // 4 + SLOTS_PER_PAGE * HEAD_DIM // 4 + slot
            tl.store(buf_fp8_ptr + key_off, quantized, mask=mask)
            tl.store(buf_fp32_ptr + scale_off, scale)
