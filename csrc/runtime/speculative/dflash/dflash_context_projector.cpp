/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_context_projector.h"

#include <fmt/format.h>

#include "utils/ret_code.h"

namespace ksana_llm {
namespace {

Status CheckMatrix(const Tensor& tensor, size_t columns, const char* name) {
  if (tensor.shape.size() != 2 || tensor.shape[1] != columns) {
    return Status(RET_INVALID_ARGUMENT, fmt::format("DFlash2 {} must have shape [tokens, {}]", name, columns));
  }
  return Status();
}

}  // namespace

DFlashContextProjector::DFlashContextProjector(const DFlashConfig& config, const LayerCreationContext& creation_context)
    : input_feature_size_(config.target_layer_ids.size() * config.hidden_size), hidden_size_(config.hidden_size) {
  fc_ = std::make_unique<Linear>("fc.weight", creation_context, DEFAULT_LINEAR_BACKEND, /*skip_quant=*/true);
  hidden_norm_ = std::make_unique<Layernorm>("hidden_norm.weight", config.rms_norm_eps, creation_context);
}

Status DFlashContextProjector::Forward(const Tensor& input, Tensor& projected, Tensor& output) {
  STATUS_CHECK_RETURN(CheckMatrix(input, input_feature_size_, "target hidden input"));
  STATUS_CHECK_RETURN(CheckMatrix(projected, hidden_size_, "projection scratch"));
  STATUS_CHECK_RETURN(CheckMatrix(output, hidden_size_, "projection output"));
  if (projected.shape[0] != input.shape[0] || output.shape[0] != input.shape[0]) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 context projection token counts do not match");
  }
  STATUS_CHECK_RETURN(fc_->Forward(input, projected));
  return hidden_norm_->Forward(projected, output);
}

}  // namespace ksana_llm
