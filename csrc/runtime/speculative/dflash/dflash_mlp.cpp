/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_mlp.h"

#include <fmt/format.h>

#include "utils/ret_code.h"

namespace ksana_llm {
namespace {

Status CheckMatrix(const Tensor& tensor, size_t columns, const char* name) {
  if (tensor.shape.size() != 2 || tensor.shape[1] != columns) {
    return Status(RET_INVALID_ARGUMENT, fmt::format("DFlash2 MLP {} must have shape [tokens, {}]", name, columns));
  }
  return Status();
}

}  // namespace

DFlashMlp::DFlashMlp(size_t layer_idx, const DFlashConfig& config, const LayerCreationContext& creation_context)
    : hidden_size_(config.hidden_size),
      local_intermediate_size_(config.intermediate_size / creation_context.context->global->GetTensorParallelSize()) {
  const std::string prefix = fmt::format("layers.{}.mlp.", layer_idx);
  gate_up_proj_ = std::make_unique<Linear>(prefix + "gate_up_proj.weight", creation_context, DEFAULT_LINEAR_BACKEND);
  down_proj_ = std::make_unique<Linear>(prefix + "down_proj.weight", creation_context, DEFAULT_LINEAR_BACKEND);
  silu_mul_ = std::make_unique<SiluMul>(creation_context);
}

Status DFlashMlp::Forward(const Tensor& input, Tensor& gate_up, Tensor& activated, Tensor& partial_output) {
  STATUS_CHECK_RETURN(CheckMatrix(input, hidden_size_, "input"));
  STATUS_CHECK_RETURN(CheckMatrix(gate_up, 2 * local_intermediate_size_, "gate/up scratch"));
  STATUS_CHECK_RETURN(CheckMatrix(activated, local_intermediate_size_, "activation scratch"));
  STATUS_CHECK_RETURN(CheckMatrix(partial_output, hidden_size_, "partial output"));
  const size_t tokens = input.shape[0];
  if (gate_up.shape[0] != tokens || activated.shape[0] != tokens || partial_output.shape[0] != tokens) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 MLP token counts do not match");
  }
  STATUS_CHECK_RETURN(gate_up_proj_->Forward(input, gate_up));
  std::vector<Tensor> activation_output{activated};
  STATUS_CHECK_RETURN(silu_mul_->Forward(gate_up, activation_output));
  activated = activation_output[0];
  return down_proj_->Forward(activated, partial_output);
}

}  // namespace ksana_llm
