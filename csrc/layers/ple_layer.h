/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "layers/base_layer.h"

namespace ksana_llm {

// PLE (Predictive Lookup Embedding) layer for Qwen4-Exp / Qwen3.8-Flash-Next.
//
// Mirrors sglang's `Qwen4ExpPLELayer` eager (prefill/decode-non-fused) math
// from python/sglang/srt/models/qwen4_exp.py:
//   (1) ngram context rows  [prev2, prev1, cur] per token from request
//       histories + token ids (`ple_build_contexts`);   history commit: the
//       chunk tail-2 becomes the next request history;
//   (2) triton AOT ngram hash -> [T, ngram_heads] int64 table row ids
//       (`TritonWrapper::InvokePleNgramHash`, `qwen4_exp_ple_triton`);
//   (3) fp8 ngram-table row gather x weight_scale -> [T, 16, 160] bf16,
//       flattened to [T, 2560] (= key/value projection input).  The table is
//       TP row-sliced: ids are global and the gather maps them through
//       `table_row_base`; rows outside this rank's slice read zero, so a
//       caller-side TP all-reduce of the partial gathers (between
//       ForwardEmbedding and ForwardProjection) reconstructs the sglang
//       embedding `reduce()` (all-reduce sits inside
//       Qwen4ExpNGramEmbedding.forward = reduce(gather(ids)), i.e. BEFORE the
//       replicated key/value projections);
//   (4) key_proj -> [T, hc*hs], value_proj -> [T, hs]  (cublas GEMM on T;
//       both projections are ReplicatedLinear in sglang — full input, no TP
//       split);
//   (5) grouped Gemma-style RMSNorm (group = hs, scale = 1 + w) on key and on
//       the hc-concat hidden (query), then
//       gate[t,h] = sum_hs(key_normed * query_normed) / sqrt(hs)  (bf16 ops);
//   (6) act = sigmoid(sqrt(|g|.clamp_min(1e-6)) * sign(g)),  per-op bf16
//       rounding (sglang eager);  gated_value[t,h,:] = act[t,h] * value[t,:];
//   (7) norm_conv on gated_value (grouped RMSNorm, same shape), then the
//       dilated depthwise causal short conv over [state(9 cols) | x] with
//       per-request state advance; output = gated_value + silu(conv)  — the
//       conv kernel folds the add and the state commit.
//
// Conv geometry constants live in
// 3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/qwen4_exp_ple/
// (kPle*: channels == hc*hs == 10240, kernel 4, dilation 3, state 9).
//
// LOCKSTEP: those kPle* constants are baked into the kernels (the kernel entry
// points take no geometry arguments), while this layer sizes every tensor from
// config.  A config whose geometry disagrees therefore produces silently wrong
// results, so Init() compares each config-derived value against the matching
// kPle* constant and fails loud (CheckKernelGeometry).  Supporting a different
// PLE geometry means rebuilding the kernels, not just editing the config.
//
// The forward is split in two so the model can interpose the TP all-reduce
// of the gathered embeddings (step 3/4 boundary, sglang parity).  All scratch
// buffers are caller-owned (the model layer pre-allocates them at its max
// token budget); this layer only chains the kernels.  rows = token count of
// the request chunk; each request r covers contiguous token rows
// [req_starts[r], req_starts[r+1]).

// Checkpoint tensors bound once by the model (original checkpoint names; the
// Qwen4Exp weight loader keeps PLE weights replicated under those names).
struct PleWeights {
  Tensor ngram_table;        // fp8 [local_table_rows, 160] (this rank's slice)
  Tensor weight_scale;       // bf16 [1] (per-tensor scale)
  Tensor key_proj;           // T [embed_dim, hc*hs]   (GEMM [k, n], loader-transposed)
  Tensor value_proj;         // T [embed_dim, hs]
  Tensor norm_key;           // T [hc*hs]
  Tensor norm_query;         // T [hc*hs]
  Tensor norm_conv;          // T [hc*hs]
  Tensor conv1d;             // T [hc*hs, kernel] depthwise weight
  Tensor ngram_multipliers;  // int64 [ngram_size]
  Tensor ngram_vocab_sizes;  // int64 [ngram_heads]
  Tensor ngram_offsets;      // int64 [ngram_heads]
};

// Per-forward batch metadata (device tensors; layout [prefill|decode], same
// request order as the hidden tokens / GDN slot_indices_buf).
struct PleBatch {
  Tensor token_ids;   // int32 [rows] — raw ModelInput ids (cast to i64 inside)
  Tensor token_ids_i64;  // int64 [rows] scratch
  Tensor req_starts;     // int32 [reqs+1] — token row boundaries per request
  Tensor state_slot;     // int32 [reqs] — 1-based slot ids (slot_indices_buf view)
  Tensor req_history;    // int64 [reqs, 2] scratch (gathered from / scattered to pool)
};

// Per-forward compute scratch (caller-allocated at max rows budget).
struct PleScratch {
  Tensor contexts;      // int64 [rows, 3]
  Tensor ngram_ids;     // int64 [rows * ngram_heads]
  Tensor embeddings;    // T [rows, embed_dim] (= [rows*16, 160]) — gather output
  Tensor key;           // T [rows, hc*hs]
  Tensor value;         // T [rows, hs]
  Tensor key_normed;    // T [rows, hc*hs]
  Tensor query_normed;  // T [rows, hc*hs]
  Tensor gate;          // T [rows * hc]
  Tensor gated;         // T [rows, hc*hs]
  Tensor gated_normed;  // T [rows, hc*hs]
};

class PleLayer : public BaseLayer {
 public:
  // parameters (in order):
  //   0: hc_count         (uint32_t) — hyper-connection branches (4)
  //   1: hidden_size      (uint32_t) — per-branch hidden size / norm group (2560)
  //   2: embed_dim        (uint32_t) — proj input width (ngram_heads * 160, 2560)
  //   3: ngram_heads      (uint32_t) — ids per token (16)
  //   4: rms_norm_eps     (float)    — matches config rms_norm_eps
  //   5: eos_token_id     (int64_t)
  //   6: ngram_size       (uint32_t) — hash window (= conv dilation, 3)
  //   7: heads_per_ngram  (uint32_t) — hash heads per window slot (8)
  //   8: conv_kernel_size (uint32_t) — short-conv kernel width (4)
  // 6/7/8 are only used for the lockstep check (the kernels bake them).
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;

  size_t GetWorkspaceSize() override;

  // Stage A: history gather -> context rows -> ngram hash -> fp8 table gather.
  //   hidden_concat [rows, hc*hs] T   — query source (only shape-checked here;
  //                                      the query norm itself runs in stage B)
  //   history_pool  [slots, 2] int64  — persistent per-slot ngram histories
  //                                      (row 0 = NULL sentinel, unused)
  //   table_row_base / table_rows     — this rank's global table slice bounds
  //   embeddings_out (scratch.embeddings) [rows, embed_dim] T — PARTIAL gather
  //                                      (zeros outside the local slice); the
  //                                      caller all-reduces it at TP > 1.
  Status ForwardEmbedding(const Tensor* hidden_concat, const PleWeights& weights, const PleBatch& batch,
                          const Tensor* history_pool, int64_t table_row_base, int64_t table_rows,
                          PleScratch* scratch, const LayerExecContext& exec_ctx = {});

  // Stage B: key/value projections -> grouped norms -> gate chain -> short
  // conv (+ state advance).  `embeddings` is the (reduced) stage-A output.
  //   conv_state [slots, state_len, hc*hs] T — persistent conv state pool
  //                                             (in-place advance)
  //   ple_output [rows, hc*hs] T              — gated_value + silu(conv)
  Status ForwardProjection(const Tensor* hidden_concat, const PleWeights& weights, const PleBatch& batch,
                           const Tensor* embeddings, const Tensor* conv_state, PleScratch* scratch,
                           Tensor* ple_output, const LayerExecContext& exec_ctx = {});

 private:
  template <typename T>
  Status ForwardEmbeddingT(const Tensor& hidden_concat, const PleWeights& weights, const PleBatch& batch,
                           const Tensor& history_pool, int64_t table_row_base, int64_t table_rows,
                           PleScratch& scratch, const LayerExecContext& exec_ctx);

  template <typename T>
  Status ForwardProjectionT(const Tensor& hidden_concat, const PleWeights& weights, const PleBatch& batch,
                            const Tensor& embeddings, const Tensor& conv_state, PleScratch& scratch,
                            Tensor& ple_output, const LayerExecContext& exec_ctx);

  // Compare every config-derived geometry value against the kernels' baked
  // kPle* constants; throws (KLLM_CHECK_WITH_INFO) on the first mismatch.
  void CheckKernelGeometry() const;

  // Params captured from Init().
  uint32_t hc_count_{0u};
  uint32_t hidden_size_{0u};
  uint32_t embed_dim_{0u};
  uint32_t ngram_heads_{0u};
  float rms_norm_eps_{1e-6f};
  int64_t eos_token_id_{0};
  uint32_t ngram_size_{0u};
  uint32_t heads_per_ngram_{0u};
  uint32_t conv_kernel_size_{0u};
};

}  // namespace ksana_llm
