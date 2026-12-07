/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_candidate_selector.h"

#include <fmt/format.h>

#ifdef ENABLE_DCU
#  include "kernels/hygon/dflash_selector.h"
#endif
#include "utils/ret_code.h"

namespace ksana_llm {
namespace {

bool HasShape(const Tensor& tensor, std::initializer_list<size_t> shape) {
  return tensor.shape == std::vector<size_t>(shape);
}

}  // namespace

DFlashCandidateSelector::DFlashCandidateSelector(const DFlashConfig& config,
                                                 const LayerCreationContext& creation_context)
    : context_(creation_context.context),
      hidden_size_(config.hidden_size),
      vocab_size_(config.vocab_size),
      state_rank_(config.selector_rank),
      top_k_(config.selector_top_k) {
  hidden_projection_ = std::make_unique<Linear>("candidate_selector.hidden_projection.weight", creation_context,
                                                DEFAULT_LINEAR_BACKEND, /*skip_quant=*/true);
  predecessor_codebook_ = creation_context.base_weight->GetModelWeights("candidate_selector.predecessor_codebook");
  successor_codebook_ = creation_context.base_weight->GetModelWeights("candidate_selector.successor_codebook");
}

Status DFlashCandidateSelector::ComputeCandidates(const Tensor& logits, Tensor& candidate_ids, Tensor& unary_logits) {
  if (logits.dtype != TYPE_FP32 || logits.shape.size() != 2 || logits.shape[1] < vocab_size_) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("DFlash2 candidate logits must be FP32 [rows, >= {}]", vocab_size_));
  }
  const size_t rows = logits.shape[0];
  if (candidate_ids.dtype != TYPE_UINT32 || unary_logits.dtype != TYPE_FP32 ||
      !HasShape(candidate_ids, {rows, top_k_}) || !HasShape(unary_logits, {rows, top_k_})) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 top-k outputs must be UINT32 ids and FP32 logits [rows, top_k]");
  }
#ifdef ENABLE_DCU
  const hipError_t error =
      InvokeDFlashLogitsTopK(logits.GetPtr<float>(), unary_logits.GetPtr<float>(), candidate_ids.GetPtr<uint32_t>(),
                             static_cast<int>(rows), static_cast<int>(vocab_size_), static_cast<int>(logits.shape[1]),
                             static_cast<int>(top_k_), context_->device->GetPrimaryComputeStream().Get());
  if (error != hipSuccess) {
    return Status(RET_RUNTIME_FAILED, fmt::format("DFlash2 logits top-k launch failed: {}", hipGetErrorString(error)));
  }
  return Status();
#else
  return Status(RET_RUNTIME_FAILED, "DFlash2 candidate selector is currently implemented only for DCU");
#endif
}

Status DFlashCandidateSelector::BuildLattice(const Tensor& hidden_states, const Tensor& candidate_ids,
                                             const Tensor& unary_logits, const Tensor& anchor_token_ids,
                                             Tensor& projected_hidden, Tensor& scores) {
  if (hidden_states.dtype != TYPE_BF16 || hidden_states.shape.size() != 3 || hidden_states.shape[2] != hidden_size_) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("DFlash2 selector hidden states must be BF16 [batch, slots, {}]", hidden_size_));
  }
  const size_t batch = hidden_states.shape[0];
  const size_t slots = hidden_states.shape[1];
  if (candidate_ids.dtype != TYPE_UINT32 || unary_logits.dtype != TYPE_FP32 || anchor_token_ids.dtype != TYPE_UINT32 ||
      projected_hidden.dtype != TYPE_BF16 || scores.dtype != TYPE_FP32 ||
      !HasShape(candidate_ids, {batch, slots, top_k_}) || !HasShape(unary_logits, {batch, slots, top_k_}) ||
      !HasShape(anchor_token_ids, {batch}) || !HasShape(projected_hidden, {batch, slots, state_rank_}) ||
      !HasShape(scores, {batch, slots, top_k_, top_k_})) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 selector lattice tensor shape or dtype mismatch");
  }

  Tensor hidden_2d = hidden_states;
  hidden_2d.shape = {batch * slots, hidden_size_};
  Tensor projected_2d = projected_hidden;
  projected_2d.shape = {batch * slots, state_rank_};
  STATUS_CHECK_RETURN(hidden_projection_->Forward(hidden_2d, projected_2d));
#ifdef ENABLE_DCU
  const hipError_t error = InvokeDFlashSelectorLatticeBf16(
      predecessor_codebook_.GetPtr<void>(), successor_codebook_.GetPtr<void>(), projected_hidden.GetPtr<void>(),
      candidate_ids.GetPtr<uint32_t>(), unary_logits.GetPtr<float>(), anchor_token_ids.GetPtr<uint32_t>(),
      scores.GetPtr<float>(), static_cast<int>(batch), static_cast<int>(slots), static_cast<int>(top_k_),
      static_cast<int>(state_rank_), static_cast<int>(vocab_size_), context_->device->GetPrimaryComputeStream().Get());
  if (error != hipSuccess) {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("DFlash2 selector lattice launch failed: {}", hipGetErrorString(error)));
  }
  return Status();
#else
  return Status(RET_RUNTIME_FAILED, "DFlash2 candidate selector is currently implemented only for DCU");
#endif
}

Status DFlashCandidateSelector::SamplePath(const Tensor& scores, const Tensor& candidate_ids, const Tensor& uniforms,
                                           const Tensor& temperatures, const Tensor& greedy, Tensor& tokens,
                                           Tensor& q_rows) {
  if (candidate_ids.shape.size() != 3 || candidate_ids.shape[2] != top_k_) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 selector candidate ids must be [batch, slots, top_k]");
  }
  const size_t batch = candidate_ids.shape[0];
  const size_t slots = candidate_ids.shape[1];
  if (candidate_ids.dtype != TYPE_UINT32 || scores.dtype != TYPE_FP32 || uniforms.dtype != TYPE_FP32 ||
      temperatures.dtype != TYPE_FP32 || greedy.dtype != TYPE_BOOL || tokens.dtype != TYPE_UINT32 ||
      q_rows.dtype != TYPE_FP32 || !HasShape(scores, {batch, slots, top_k_, top_k_}) ||
      !HasShape(uniforms, {batch, slots}) || !HasShape(temperatures, {batch}) || !HasShape(greedy, {batch}) ||
      !HasShape(tokens, {batch, slots}) || !HasShape(q_rows, {batch, slots, top_k_})) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 selector path tensor shape or dtype mismatch");
  }
#ifdef ENABLE_DCU
  const hipError_t error = InvokeDFlashSelectorWalk(
      scores.GetPtr<float>(), candidate_ids.GetPtr<uint32_t>(), uniforms.GetPtr<float>(), temperatures.GetPtr<float>(),
      greedy.GetPtr<bool>(), tokens.GetPtr<uint32_t>(), q_rows.GetPtr<float>(), static_cast<int>(batch),
      static_cast<int>(slots), static_cast<int>(top_k_), context_->device->GetPrimaryComputeStream().Get());
  if (error != hipSuccess) {
    return Status(RET_RUNTIME_FAILED, fmt::format("DFlash2 selector path launch failed: {}", hipGetErrorString(error)));
  }
  return Status();
#else
  return Status(RET_RUNTIME_FAILED, "DFlash2 candidate selector is currently implemented only for DCU");
#endif
}

}  // namespace ksana_llm
