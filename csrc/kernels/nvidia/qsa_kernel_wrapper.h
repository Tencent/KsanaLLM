/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Host-side orchestration for the Qwen4-Exp QSA (sparse attention) pipeline:
// the steps that need more than one kernel launch or carry a non-obvious
// buffer contract. Ported from sglang PR #36497
// (python/sglang/srt/layers/attention/qsa/kernel.py +
//  qwen_sparse_attn_backend.py decode path).
//
// The single-kernel steps are NOT duplicated here — the attention module
// calls them directly:
//   * indexer Q prep / K compress : llm_kernels::nvidia::qsa
//     (launch_qsa_index_q_prep / launch_qsa_index_k_compress, qsa_indexer.h)
//   * TileLang indexer MQA + window mask, sparse GQA (prefill / chunked
//     prefill), block-index expansion, decode FA2 packing helpers:
//     TritonQsaWrapper::InvokeQsa* (triton_qsa_wrapper.h)

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ksana_llm {

// -----------------------------------------------------------------------------
// QsaFastTopk
// -----------------------------------------------------------------------------
// QSA indexer block selection: per row w, the top-512 values in
// logits[w, row_starts[w] : row_ends[w]], emitted as indices RELATIVE to
// row_starts[w], ascending, with -1 in the slots past the row length. When the
// window holds more than 512 entries all 512 slots are filled. Valid entries
// always precede the -1 padding (the expand kernel relies on this), and their
// ascending order is canonical so the sparse-attention summation order does
// not depend on topk_v2's atomic write order.
//
// Matches SGLang's `fast_topk` / `FastTopKKernel<kTopK=512>` (the kernel
// sglang's QSA path calls via `qsa_fast_topk`). Implemented on top of
// llm_kernels' `TopKWrapper::TransformV2` (topk_v2, the kernel that replaced
// the retired launch_topk512/1024/2048 family) in raw-index mode, plus a
// window fixup (QsaTopkCompact) that reproduces the retired kernel's layout:
//
//   * topk_v2 always searches [0, seq_lens[w]) — it has no per-row window
//     start. The QSA prefill tile packs the whole batch's compressed-K rows,
//     so a row's window really is [row_starts[w], row_ends[w]) with a
//     non-zero start. Everything outside the window is -inf (InvokeQsaMqaMask
//     for prefill, QsaFillF32 for decode), so raising the search domain to
//     [0, row_ends[w]) selects the same entries; the indices it can add are
//     all from [0, row_starts[w]).
//   * QsaTopkCompact then drops those (< row_starts[w], the old kernel's -1
//     padding) and relabels the survivors to be window-relative, closing the
//     gaps so valid slots still precede the padding.
//
// The decode path has row_starts == 0, where topk_v2's domain already equals
// the window and the fixup is the identity.
//
//   logits        : [rows, logits_stride] fp32 (the MQA logits buffer;
//                   logits_stride is the buffer's row stride, e.g. the
//                   mask kernel's padded width)
//   row_starts    : [rows] int32  packed compressed-K window start
//   row_ends      : [rows] int32  packed compressed-K window end
//   block_indices : [rows, 512] int32 (output; rows are exactly 512 apart)
//   metadata      : topk_v2 plan scratch, device memory, >= (rows + 1) * 2
//                   int32 (a QsaBuffers tensor; only the cluster-level paths
//                   read it back, but the launch contract always requires it)
void QsaFastTopk(const void* logits, int64_t logits_stride, const void* row_starts, const void* row_ends,
                 void* block_indices, void* metadata, size_t rows, cudaStream_t stream);

// -----------------------------------------------------------------------------
// QsaDecodeVarlenAttention
// -----------------------------------------------------------------------------
// QSA decode: sparse attention over each row's gathered top-K K/V, i.e. the
// sglang chain `qwen_sparse_fa2_cu_seqlens_triton` →
// `qwen_sparse_kv_extraction_compact_triton` → `flash_attn_varlen_func`
// (qwen_sparse_attn_backend.py). Runs the FA2 packing pair, gathers the
// selected K/V rows through req_to_token into the packed buffers, then the
// varlen flash-attention call with cu_seqlens_q = arange(batch+1),
// max_seqlen_q = 1, causal.
//
// All buffers are caller-owned (pre-allocated; CUDA-graph safe). Shapes:
//   q            : [batch, num_q_heads, head_dim] bf16 (one token per row)
//   k_cache/v_cache : [slots, num_kv_heads, head_dim] bf16, this layer's
//                  K/V cache (the current token must already be stored)
//   req_to_token : [req_cap, req_stride] int32 — the token cache manager's
//                  mapping, row-selected by req_indices
//   req_indices  : [batch] int32 request pool index per decode row
//   topk_indices : [batch, final_topk] int32 — the expanded block indices
//                  (logical token positions; -1 padded)
//   seq_lens     : [batch] int32 sequence lengths including the new token
//   valid_counts : [batch] int32 scratch
//   cu_q / cu_k  : [batch+1] int32 scratch (cu_q is refilled with arange)
//   packed_k/packed_v : [batch*final_topk, num_kv_heads, head_dim] bf16
//                  scratch (only the first cu_k[batch] rows are written)
//   out          : [batch, num_q_heads * head_dim] bf16
void QsaDecodeVarlenAttention(const void* q, const void* k_cache, const void* v_cache, const void* req_to_token,
                              const void* req_indices, const void* topk_indices, const void* seq_lens,
                              void* valid_counts, void* cu_q, void* cu_k, void* packed_k, void* packed_v, void* out,
                              size_t batch, size_t num_q_heads, size_t num_kv_heads, size_t head_dim,
                              size_t final_topk, size_t req_stride, double softmax_scale, int rank,
                              cudaStream_t stream);

}  // namespace ksana_llm
