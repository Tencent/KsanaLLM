/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * PLE (Predictive Lookup Embedding) kernels for Qwen4-Exp — math-equivalent
 * CUDA ports of the eager torch path of sglang `Qwen4ExpPLELayer` /
 * `Qwen4ExpNGramEmbedding` (PR #36497 @ 9b2aee2283), aligned with the B4v2
 * spec (spec/models/TAPD-1070131059137943216 §B).
 *
 * The four eager stages below run per forward:
 *   (1) ngram context rows [prev2, prev1, cur] per token from request
 *       histories + token ids  -> fed to the triton ngram-hash cubin
 *       (`qwen4_exp_ple_triton`, not this file);
 *   (2) fp8 ngram table row gather x weight_scale  -> [T, 16, 160] bf16
 *       (flattened to [T, 2560] by the caller);
 *   (3) grouped Gemma-style RMSNorm (group = 2560, scale = 1 + w) — matches
 *       sglang `Qwen4ExpPLEGroupedNorm` eager fallback (fp32 compute, bf16
 *       store; group 2560 is not a multiple of 512 so sglang never hits its
 *       JIT kernel for this shape);
 *   (4) PLE gate chain:  g = sum_hc(key_normed * query_normed) / sqrt(hs),
 *       act = sigmoid(sqrt(|g|) * sign(g)) with per-op bf16 rounding
 *       boundaries (sglang eager torch op sequence), then
 *       gated_value[t, h, :] = act[t, h] * value[t, :];
 *   (5) short (dilated) causal conv over the conv branch — eager sglang runs
 *       `F.conv1d(groups=10240, dilation=3, padding=0)` on
 *       `[state(9 cols) | x]` followed by `F.silu`; this file fuses the
 *       per-request state gather, the dilated depthwise conv and the state
 *       advance into one continuous-batching kernel (state semantics equal
 *       `conv_input[:, :, row_width:]` slicing in sglang).
 */

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace llm_kernels {
namespace nvidia {
namespace qwen4_exp {

// PLE geometry — Qwen3.8-Flash-Next-FP8 (model_type qwen4_exp).
constexpr int kPleHeadsPerNgram = 8;
constexpr int kPleNgramHeads = 16;
constexpr int kPleNgramSize = 3;           // conv context / hash window size
constexpr int kPleEmbedDim = 2560;         // 16 heads * 160 cols per row
constexpr int kPleEmbedCols = 160;         // fp8 table row width
constexpr int kPleHiddenSize = 2560;
constexpr int kPleHcCount = 4;             // hyper-connection branches
constexpr int kPleConvChannels = 10240;    // hc_count * hidden_size
constexpr int kPleConvKernel = 4;          // conv1d kernel width
constexpr int kPleConvDilation = kPleNgramSize;
constexpr int kPleConvStateLen = (kPleConvKernel - 1) * kPleConvDilation;  // 9

/**
 * \brief Materialize per-token ngram context rows and advance request histories.
 *
 * For request r covering contiguous token rows [starts[r], starts[r+1]),
 * window p (0-based within the request) is:
 *   p == 0   -> [hist[r,0], hist[r,1], tokens[base + p]]
 *   p == 1   -> [hist[r,1], tokens[base], tokens[base + 1]]
 *   p >= 2   -> [tokens[base+p-2], tokens[base+p-1], tokens[base+p]]
 * i.e. sglang `batch.ngram_context.unfold(1, 3, 1)[req_indices, token_offsets]`
 * with an implicit [hist|tokens] row.  History semantics mirror sglang's
 * commit: after the chunk, hist[r] := last two tokens of the chunk (an empty
 * request leaves the history untouched).  EOS-segment resetting is NOT applied
 * here — the ngram-hash kernel owns that (it replaces shift sources that
 * crossed an EOS boundary with eos_token_id).
 *
 * Raw token ids only; all ids are int64 like the sglang pool.
 *
 * Params:
 *   tokens        : [total_tokens] token ids, row-major continuous batching
 *   req_starts    : [reqs + 1] token row start offsets
 *   history       : [reqs, 2] (in/out) request ngram histories
 *   out_contexts  : [total_tokens, 3] window rows
 */
void ple_build_contexts(const int64_t* tokens, const int32_t* req_starts, int64_t* history,
                        int64_t* out_contexts, int reqs, int64_t total_tokens, cudaStream_t stream);

/**
 * \brief Elementwise int32 -> int64 cast for token ids (ModelInput ids are i32,
 * the ngram pipeline is i64 like the sglang pool).
 */
void ple_cast_token_i64(const int32_t* in, int64_t* out, int n, cudaStream_t stream);

/**
 * \brief Per-request history gather/scatter between the persistent slot pool
 * and the per-forward [reqs, 2] view used by ple_build_contexts.
 *
 *   gather : out[r*2 + i] = pool[slot[r] * 2 + i]
 *   scatter: pool[slot[r] * 2 + i] = in[r*2 + i]
 *
 * slot values are the 1-based GDN slot ids (slot_indices_buf verbatim); pool
 * row 0 is the unused NULL sentinel.
 */
void ple_history_gather(const int64_t* pool, const int32_t* slots, int64_t* out, int reqs,
                        cudaStream_t stream);
void ple_history_scatter(const int64_t* in, const int32_t* slots, int64_t* pool, int reqs,
                         cudaStream_t stream);

/**
 * \brief Row gather from the fp8 ngram table with per-tensor bf16 scale.
 *
 * out[row, c] = bf16(fp32(table[id[row], c]) * fp32(scale)) — sglang's
 * `_gather_ple_embedding_from_pinned_kernel` dequant path (table fp8,
 * scale bf16 scalar).  IDs outside [0, rows) yield zero rows.
 *
 *   table       : [num_rows, kPleEmbedCols] fp8 e4m3 (row-major)
 *   ids         : [num_ids] int64 global row ids
 *   row_base    : global id of table row 0 (TP table partition start)
 *   scale       : [1] per-tensor scale (device FP32 or BF16 scalar; see scale_is_fp32)
 *   output      : [num_ids, kPleEmbedCols] T (bf16/fp16)
 */
template <typename T>
void ple_gather_rows_fp8(const void* table, const int64_t* ids, int64_t row_base, const void* scale,
                         bool scale_is_fp32, T* output, int num_ids, int64_t num_rows, cudaStream_t stream);

/**
 * \brief Grouped Gemma-style RMSNorm with (1 + w) scale.
 *
 * Input x is [rows, cols] with cols == hc * group (10240 = 4 * 2560); each of
 * the hc contiguous group slices of a row is normalized with its own variance
 * over the group's `group` elements.  Matches sglang `Qwen4ExpPLEGroupedNorm`
 * with group_size=2560 applied on the flattened [T, 10240] tensor (fp32
 * variance, weight w loaded raw from checkpoint, out = x_hat * (1 + w)).
 *
 *   x       : [rows, cols] bf16/fp16
 *   weight  : [cols] bf16/fp16  (raw checkpoint w, NOT pre-incremented)
 *   output  : [rows, cols]
 */
template <typename T>
void ple_grouped_rmsnorm_one_plus_w(const T* x, const T* weight, T* output, int rows, int cols, int group,
                                    float eps, cudaStream_t stream, bool broadcast_weight = false);

/**
 * \brief PLE gate reduction: per (token, hc head) dot over the head group.
 *
 * sglang eager: gate = (key_normed * query_normed).sum(dim=-1) / sqrt(hidden),
 * with per-op bf16 boundaries (bf16 products, fp32 sum, bf16 store, bf16
 * division by sqrt(group) — group == hidden_size here).
 *
 *   key_normed / query_normed : [tokens, hc * group] bf16/fp16
 *   gate_out                  : [tokens * hc] bf16/fp16 (contiguous [T, hc, 1])
 *   group                     : norm group (== hidden_size, 2560)
 */
template <typename T>
void ple_gate_dot(const T* key_normed, const T* query_normed, T* gate_out, int tokens, int hc, int group,
                  cudaStream_t stream);

/**
 * \brief PLE gate chain and broadcast multiply (eager sglang op sequence).
 *
 * gate is [tokens, hc, 1] bf16, value is [tokens, hidden] bf16:
 *   act = sigmoid(sqrt(|g|.clamp_min(1e-6)) * sign(g))      (per-op bf16
 *         rounding: sglang eager ops gate.abs().clamp_min(...).sqrt() then
 *         `* gate.sign()` then torch.sigmoid, each storing bf16)
 *   out[t, h, c] = act[t, h] * value[t, c]
 *
 *   gate  : [tokens, hc] bf16 (contiguous [T, hc, 1])
 *   value : [tokens, hidden] bf16 (value_proj output)
 *   out   : [tokens, hc * hidden] bf16  (flattened [T, hc, hidden])
 */
template <typename T>
void ple_gate_value(const T* gate, const T* value, T* output, int tokens, int hc, int hidden,
                    cudaStream_t stream);

/**
 * \brief Dilated depthwise causal short conv with per-request state advance.
 *
 * Math per request r with `len = starts[r+1] - starts[r]` tokens at
 * [starts[r], starts[r+1]): out row for token position p:
 *   y[r, p, c] = silu( sum_k w[c, k] * tap(p - (state_len - k*dil)) )   (dil=3)
 * where a tap index < 0 reads state[slot_r, state_len + tap, c] and a tap
 * index >= 0 reads x row (starts[r] + tap).  Conv result is rounded to bf16
 * before silu (F.conv1d store boundary), silu input is that rounded value —
 * identical to sglang `F.conv1d(...)` + `F.silu(conv_output)` on the
 * [state | x] concatenation.  After the chunk the last `state_len` input
 * columns (state_len - len old columns + len new tokens) become the new state
 * row — sglang's `conv_state[...] = next_state` slice.
 *
 * output = gated_value + silu(conv) — the eager `output = gated_value +
 * conv_output` add, folded into the conv store (bf16 elementwise add).
 *
 *   state      : [slots, state_len, channels] T, in-place advance
 *   state_slot : [reqs] slot id per request
 *   x          : [total_tokens, channels] bf16/fp16 row-major (conv input,
 *                gated_value after norm_conv)
 *   gated      : [total_tokens, channels] bf16/fp16 (un-normed gated_value,
 *                added to the silu output)
 *   output     : [total_tokens, channels] bf16/fp16
 *   w          : [channels, kernel] bf16/fp16 (conv1d weight, groups == channels)
 */
template <typename T>
void ple_short_conv(const T* x, const T* gated, const int32_t* req_starts, const int32_t* state_slot, T* state,
                    const T* w, T* output, int reqs, int64_t total_tokens, cudaStream_t stream);

}  // namespace qwen4_exp
}  // namespace nvidia
}  // namespace llm_kernels
