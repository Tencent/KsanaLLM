/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/assemble_tokens_hidden_layer.h"

#include <limits>

#include "kernels/hygon/kernel_wrapper.h"

namespace ksana_llm {

Status AssembleTokensHiddenLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                       std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  return Status();
}

template <typename T>
Status AssembleTokensHiddenLayer::ForwardT(const Tensor& hidden_states, const Tensor& accepted_token_indices,
                                           Tensor& output) {
  if (hidden_states.shape.size() != 2 || hidden_states.dtype != inter_data_type_ ||
      accepted_token_indices.shape.size() != 1 || accepted_token_indices.dtype != TYPE_UINT64 ||
      accepted_token_indices.shape[0] > std::numeric_limits<int32_t>::max() ||
      hidden_states.shape[1] > std::numeric_limits<int>::max() ||
      (hidden_states.shape[0] == 0 && accepted_token_indices.shape[0] != 0)) {
    return Status(RET_INVALID_ARGUMENT, "DCU AssembleTokensHidden expects matrix data and uint64 row indices.");
  }
  const int accepted_tokens_size = static_cast<int>(accepted_token_indices.shape[0]);
  output.shape = {accepted_token_indices.shape[0], hidden_states.shape[1]};
  output.dtype = hidden_states.dtype;
  if (accepted_tokens_size == 0 || hidden_states.shape[1] == 0) return Status();
  AssembleTokensHidden<T>(hidden_states.GetPtr<void>(), accepted_token_indices.GetPtr<void>(), accepted_tokens_size,
                          hidden_states.shape[1], output.GetPtr<void>(),
                          context_->device->GetPrimaryComputeStream().Get());
  output.shape = hidden_states.shape;
  output.shape[0] = accepted_tokens_size;
  output.dtype = hidden_states.dtype;
  return Status();
}

Status AssembleTokensHiddenLayer::Forward(const Tensor* hidden_states, const Tensor* accepted_token_indices,
                                          Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *hidden_states, *accepted_token_indices, *output);
}

}  // namespace ksana_llm
