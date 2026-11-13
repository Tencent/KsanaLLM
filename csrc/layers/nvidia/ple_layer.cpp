/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/ple_layer.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <memory>
#include <vector>

#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_ple/ple_kernels.h"
#include "kernels/nvidia/basic_kernel_wrapper.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "utils/singleton.h"

namespace ksana_llm {

Status PleLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);

  KLLM_CHECK_WITH_INFO(parameters.size() == 9,
                       "PleLayer::Init expects exactly 9 parameters (hc, hs, embed_dim, ngram_heads, eps, eos, "
                       "ngram_size, heads_per_ngram, conv_kernel_size).");
  size_t idx = 0;
  hc_count_ = std::any_cast<const uint32_t>(parameters[idx++]);
  hidden_size_ = std::any_cast<const uint32_t>(parameters[idx++]);
  embed_dim_ = std::any_cast<const uint32_t>(parameters[idx++]);
  ngram_heads_ = std::any_cast<const uint32_t>(parameters[idx++]);
  rms_norm_eps_ = std::any_cast<const float>(parameters[idx++]);
  eos_token_id_ = std::any_cast<const int64_t>(parameters[idx++]);
  ngram_size_ = std::any_cast<const uint32_t>(parameters[idx++]);
  heads_per_ngram_ = std::any_cast<const uint32_t>(parameters[idx++]);
  conv_kernel_size_ = std::any_cast<const uint32_t>(parameters[idx++]);

  KLLM_CHECK_WITH_INFO(ngram_heads_ > 0 && embed_dim_ % ngram_heads_ == 0,
                       fmt::format("PleLayer embed_dim {} must be divisible by ngram_heads {}", embed_dim_,
                                   ngram_heads_));
  CheckKernelGeometry();
  KLLM_LOG_INFO << fmt::format(
      "PleLayer init: hc={}, hs={}, embed_dim={}, ngram_heads={}, eps={}, eos={}, ngram_size={}, "
      "heads_per_ngram={}, conv_kernel={}",
      hc_count_, hidden_size_, embed_dim_, ngram_heads_, rms_norm_eps_, eos_token_id_, ngram_size_, heads_per_ngram_,
      conv_kernel_size_);
  return Status();
}

// The PLE kernels bake their geometry as compile-time constants (kPle* in
// ple_kernels.h) and take no geometry argument, so nothing downstream can
// notice that this layer's config-derived sizes disagree with them — it would
// simply compute wrong numbers (or index the conv state out of bounds).  Check
// every derived value against its constant here and fail loud instead: a truly
// different geometry needs rebuilt kernels, not a different config.
void PleLayer::CheckKernelGeometry() const {
  namespace qwen4_exp = llm_kernels::nvidia::qwen4_exp;
  const uint64_t embed_cols = embed_dim_ / ngram_heads_;  // ngram_heads_ > 0 checked by the caller
  const uint64_t conv_channels = static_cast<uint64_t>(hc_count_) * hidden_size_;
  const uint64_t conv_state_len =
      static_cast<uint64_t>(conv_kernel_size_ > 0 ? conv_kernel_size_ - 1 : 0) * ngram_size_;

  auto expect = [](uint64_t got, uint64_t want, const char* field, const char* constant) {
    KLLM_CHECK_WITH_INFO(got == want,
                         fmt::format("PleLayer geometry mismatch: config {} = {}, but the PLE kernels bake {} = {} "
                                     "(ple_kernels.h). The kernels take no geometry argument, so this config would "
                                     "compute wrong results silently; a new geometry needs rebuilt kernels.",
                                     field, got, constant, want));
  };

  expect(hc_count_, qwen4_exp::kPleHcCount, "hc_count", "kPleHcCount");
  expect(hidden_size_, qwen4_exp::kPleHiddenSize, "hidden_size", "kPleHiddenSize");
  expect(embed_dim_, qwen4_exp::kPleEmbedDim, "ple_embed_dim", "kPleEmbedDim");
  expect(ngram_heads_, qwen4_exp::kPleNgramHeads, "ngram_heads", "kPleNgramHeads");
  expect(embed_cols, qwen4_exp::kPleEmbedCols, "ple_embed_dim / ngram_heads", "kPleEmbedCols");
  // ngram_size drives the hash window and kPleConvDilation (== kPleNgramSize).
  expect(ngram_size_, qwen4_exp::kPleNgramSize, "ngram_size", "kPleNgramSize (== kPleConvDilation)");
  expect(heads_per_ngram_, qwen4_exp::kPleHeadsPerNgram, "heads_per_ngram", "kPleHeadsPerNgram");
  expect(conv_kernel_size_, qwen4_exp::kPleConvKernel, "ple_conv_kernel_size", "kPleConvKernel");
  expect(conv_channels, qwen4_exp::kPleConvChannels, "hc_count * hidden_size", "kPleConvChannels");
  expect(conv_state_len, qwen4_exp::kPleConvStateLen, "(conv_kernel - 1) * ngram_size", "kPleConvStateLen");
}

size_t PleLayer::GetWorkspaceSize() {
  // The layer keeps no persistent scratch: every intermediate is caller-owned.
  // The projections run plain cublas (no algorithm-search workspace needed).
  return 0;
}

namespace {

void CheckRank2(const Tensor& t, int64_t expected_cols, const char* name) {
  KLLM_CHECK_WITH_INFO(t.shape.size() == 2 && static_cast<int64_t>(t.shape[1]) == expected_cols,
                       fmt::format("PleLayer {} must be rank-2 with {} cols (got {} )", name, expected_cols,
                                   (t.shape.size() == 2) ? static_cast<int64_t>(t.shape[1]) : -1));
}

}  // namespace

// ---------------------------------------------------------------------------
// Stage A: contexts -> ngram hash -> fp8 table gather (partial under TP)
// ---------------------------------------------------------------------------

template <typename T>
Status PleLayer::ForwardEmbeddingT(const Tensor& hidden_concat, const PleWeights& weights, const PleBatch& batch,
                                   const Tensor& history_pool, int64_t table_row_base, int64_t table_rows,
                                   PleScratch& scratch, const LayerExecContext& exec_ctx) {
  const int64_t rows = static_cast<int64_t>(hidden_concat.shape[0]);
  const int64_t row_size = static_cast<int64_t>(hc_count_) * hidden_size_;
  const int64_t reqs = static_cast<int64_t>(batch.req_starts.shape[0]) - 1;
  KLLM_CHECK_WITH_INFO(rows > 0 && reqs > 0, "PleLayer requires rows > 0 and reqs > 0");
  CheckRank2(hidden_concat, row_size, "hidden_concat");

  cudaStream_t stream = GetComputeStream(exec_ctx);
  namespace qwen4_exp = llm_kernels::nvidia::qwen4_exp;

  const int64_t total_ids = rows * static_cast<int64_t>(ngram_heads_);

  // (0) ModelInput ids are int32; the ngram pipeline is int64 (sglang pool).
  qwen4_exp::ple_cast_token_i64(batch.token_ids.GetPtr<const int32_t>(),
                                batch.token_ids_i64.GetPtr<int64_t>(), static_cast<int>(rows), stream);

  // (1) per-request history gather (slot pool -> [reqs, 2] view), then ngram
  // window rows [prev2, prev1, cur] per token + history commit, then scatter
  // the committed history back into the slot pool.
  const int32_t* req_starts_ptr = batch.req_starts.GetPtr<const int32_t>();
  qwen4_exp::ple_history_gather(history_pool.GetPtr<const int64_t>(), batch.state_slot.GetPtr<const int32_t>(),
                                batch.req_history.GetPtr<int64_t>(), static_cast<int>(reqs), stream);
  qwen4_exp::ple_build_contexts(batch.token_ids_i64.GetPtr<const int64_t>(), req_starts_ptr,
                                batch.req_history.GetPtr<int64_t>(), scratch.contexts.GetPtr<int64_t>(),
                                static_cast<int>(reqs), rows, stream);
  qwen4_exp::ple_history_scatter(batch.req_history.GetPtr<const int64_t>(), batch.state_slot.GetPtr<const int32_t>(),
                                 history_pool.GetPtr<int64_t>(), static_cast<int>(reqs), stream);

  // (2) triton AOT ngram hash -> table row ids (EOS segment reset inside).
  Singleton<TritonWrapper>::GetInstance()->InvokePleNgramHash(
      scratch.contexts.GetPtr<const int64_t>(), weights.ngram_multipliers.GetPtr<const int64_t>(),
      weights.ngram_vocab_sizes.GetPtr<const int64_t>(), weights.ngram_offsets.GetPtr<const int64_t>(),
      scratch.ngram_ids.GetPtr<int64_t>(), static_cast<int>(total_ids), static_cast<int32_t>(eos_token_id_),
      stream);

  // (3) fp8 table gather x per-tensor scale -> [rows * ngram_heads, 160] bf16,
  // viewed as [rows, embed_dim].  Ids outside this rank's slice read zero —
  // the caller all-reduces the partials at TP > 1 (sglang embedding reduce()).
  qwen4_exp::ple_gather_rows_fp8<T>(weights.ngram_table.GetPtr<void>(), scratch.ngram_ids.GetPtr<const int64_t>(),
                                    table_row_base, weights.weight_scale.GetPtr<void>(),
                                    weights.weight_scale.dtype == DataType::TYPE_FP32,
                                    scratch.embeddings.GetPtr<T>(), static_cast<int>(total_ids), table_rows,
                                    stream);
  scratch.embeddings.shape = {static_cast<size_t>(rows), embed_dim_};
  scratch.embeddings.dtype = hidden_concat.dtype;
  return Status();
}

Status PleLayer::ForwardEmbedding(const Tensor* hidden_concat, const PleWeights& weights, const PleBatch& batch,
                                  const Tensor* history_pool, int64_t table_row_base, int64_t table_rows,
                                  PleScratch* scratch, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_2_DTYPE(inter_data_type_, ForwardEmbeddingT, *hidden_concat, weights, batch, *history_pool,
                      table_row_base, table_rows, *scratch, exec_ctx);
}

// ---------------------------------------------------------------------------
// Stage B: projections -> grouped norms -> gate chain -> short conv
// ---------------------------------------------------------------------------

template <typename T>
Status PleLayer::ForwardProjectionT(const Tensor& hidden_concat, const PleWeights& weights, const PleBatch& batch,
                                    const Tensor& embeddings, const Tensor& conv_state, PleScratch& scratch,
                                    Tensor& ple_output, const LayerExecContext& exec_ctx) {
  const int64_t rows = static_cast<int64_t>(hidden_concat.shape[0]);
  const int64_t row_size = static_cast<int64_t>(hc_count_) * hidden_size_;
  const int64_t reqs = static_cast<int64_t>(batch.req_starts.shape[0]) - 1;
  KLLM_CHECK_WITH_INFO(rows > 0 && reqs > 0, "PleLayer requires rows > 0 and reqs > 0");
  CheckRank2(hidden_concat, row_size, "hidden_concat");
  CheckRank2(embeddings, embed_dim_, "embeddings");
  CheckRank2(weights.key_proj, row_size, "key_proj_w");
  CheckRank2(weights.value_proj, hidden_size_, "value_proj_w");

  cudaStream_t stream = GetComputeStream(exec_ctx);
  namespace qwen4_exp = llm_kernels::nvidia::qwen4_exp;

  // ple_short_conv walks the state pool with the baked kPleConvStateLen and
  // assumes channels == hc*hs, but the pool is allocated by the model from its
  // own constant.  Check the tensor we are actually handed, so the two cannot
  // drift apart silently.
  KLLM_CHECK_WITH_INFO(conv_state.shape.size() == 3 &&
                           static_cast<int64_t>(conv_state.shape[1]) == qwen4_exp::kPleConvStateLen &&
                           static_cast<int64_t>(conv_state.shape[2]) == row_size,
                       fmt::format("PleLayer conv_state must be [slots, {}, {}] (got rank {} / {} cols); the PLE "
                                   "conv kernel indexes it with kPleConvStateLen = {}",
                                   qwen4_exp::kPleConvStateLen, row_size, conv_state.shape.size(),
                                   (conv_state.shape.size() == 3) ? static_cast<int64_t>(conv_state.shape[2]) : -1,
                                   qwen4_exp::kPleConvStateLen));

  const int32_t* req_starts_ptr = batch.req_starts.GetPtr<const int32_t>();

  // (4) key/value projections.  Weights are [k, n] row-major (loader
  // transposed from checkpoint [n, k]); output rows x n.  Both projections
  // are replicated (sglang ReplicatedLinear) — no TP split.
  const int64_t key_cols = row_size;
  const int64_t value_cols = static_cast<int64_t>(hidden_size_);
  {
    const void* emb = embeddings.GetPtr<void>();
    InvokeMatMul<T>(context_->device->ext->GetCublasHandle(), context_->device->ext->GetCublasLtHandle(),
                    static_cast<int>(rows), static_cast<int>(key_cols), static_cast<int>(embed_dim_), emb,
                    weights.key_proj.GetPtr<void>(), scratch.key.GetPtr<void>(), stream, nullptr, nullptr, 0);
    InvokeMatMul<T>(context_->device->ext->GetCublasHandle(), context_->device->ext->GetCublasLtHandle(),
                    static_cast<int>(rows), static_cast<int>(value_cols), static_cast<int>(embed_dim_), emb,
                    weights.value_proj.GetPtr<void>(), scratch.value.GetPtr<void>(), stream, nullptr, nullptr, 0);
  }

  // (5) grouped Gemma RMSNorm (group = hs, scale 1 + w) on key and query
  // (query == the hc-concat hidden); then gate dot + act multiply.
  T* key_ptr = scratch.key.GetPtr<T>();
  T* value_ptr = scratch.value.GetPtr<T>();
  T* key_normed_ptr = scratch.key_normed.GetPtr<T>();
  T* query_normed_ptr = scratch.query_normed.GetPtr<T>();
  qwen4_exp::ple_grouped_rmsnorm_one_plus_w<T>(key_ptr, weights.norm_key.GetPtr<T>(), key_normed_ptr, rows, key_cols,
                                               hidden_size_, rms_norm_eps_, stream);
  qwen4_exp::ple_grouped_rmsnorm_one_plus_w<T>(hidden_concat.GetPtr<T>(), weights.norm_query.GetPtr<T>(),
                                               query_normed_ptr, rows, key_cols, hidden_size_, rms_norm_eps_,
                                               stream);
  T* gate_ptr = scratch.gate.GetPtr<T>();
  qwen4_exp::ple_gate_dot<T>(key_normed_ptr, query_normed_ptr, gate_ptr, static_cast<int>(rows),
                             static_cast<int>(hc_count_), static_cast<int>(hidden_size_), stream);
  T* gated_ptr = scratch.gated.GetPtr<T>();
  qwen4_exp::ple_gate_value<T>(gate_ptr, value_ptr, gated_ptr, static_cast<int>(rows), static_cast<int>(hc_count_),
                               static_cast<int>(hidden_size_), stream);

  // (6) conv-branch norm, then the dilated depthwise short conv folds
  // output = gated_value + silu(conv) and advances the per-request state.
  T* gated_normed_ptr = scratch.gated_normed.GetPtr<T>();
  qwen4_exp::ple_grouped_rmsnorm_one_plus_w<T>(gated_ptr, weights.norm_conv.GetPtr<T>(), gated_normed_ptr, rows,
                                               key_cols, hidden_size_, rms_norm_eps_, stream);
  T* out_ptr = ple_output.GetPtr<T>();
  qwen4_exp::ple_short_conv<T>(gated_normed_ptr, gated_ptr, req_starts_ptr, batch.state_slot.GetPtr<const int32_t>(),
                               conv_state.GetPtr<T>(), weights.conv1d.GetPtr<T>(), out_ptr, static_cast<int>(reqs),
                               rows, stream);

  ple_output.shape = hidden_concat.shape;
  ple_output.dtype = hidden_concat.dtype;
  return Status();
}

Status PleLayer::ForwardProjection(const Tensor* hidden_concat, const PleWeights& weights, const PleBatch& batch,
                                   const Tensor* embeddings, const Tensor* conv_state, PleScratch* scratch,
                                   Tensor* ple_output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_2_DTYPE(inter_data_type_, ForwardProjectionT, *hidden_concat, weights, batch, *embeddings, *conv_state,
                      *scratch, *ple_output, exec_ctx);
}

}  // namespace ksana_llm
