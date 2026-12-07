/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_grouped_conv_module.h"

#include <fmt/format.h>

#ifdef ENABLE_DCU
#  include "kernels/hygon/dflash_grouped_conv.h"
#endif
#include "utils/ret_code.h"

namespace ksana_llm {
namespace {

Status CheckMatrix(const Tensor& tensor, size_t columns, const char* name) {
  if (tensor.dtype != TYPE_BF16 || tensor.shape.size() != 2 || tensor.shape[1] != columns) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("DFlash2 grouped-conv {} must be BF16 [tokens, {}]", name, columns));
  }
  return Status();
}

}  // namespace

DFlashGroupedConvModule::DFlashGroupedConvModule(std::string prefix, const DFlashConfig& config,
                                                 const LayerCreationContext& creation_context)
    : context_(creation_context.context),
      hidden_size_(config.hidden_size),
      delta_size_(2 * config.conv_kernel_size * (config.hidden_size / config.conv_group_size)),
      block_size_(config.block_size),
      group_size_(config.conv_group_size),
      taps_(config.conv_kernel_size) {
  kernel_projection_ = std::make_unique<Linear>(prefix + ".kernel_projection.weight", creation_context,
                                                DEFAULT_LINEAR_BACKEND, /*skip_quant=*/true);
  base_kernel_ = creation_context.base_weight->GetModelWeights(prefix + ".base_kernel");
}

Status DFlashGroupedConvModule::Prepare(const Tensor& input, Tensor& delta, Tensor& output) {
  STATUS_CHECK_RETURN(CheckMatrix(input, hidden_size_, "input"));
  STATUS_CHECK_RETURN(CheckMatrix(delta, delta_size_, "delta"));
  STATUS_CHECK_RETURN(CheckMatrix(output, hidden_size_, "output"));
  if (input.shape[0] != delta.shape[0] || input.shape[0] != output.shape[0]) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 grouped-conv token counts do not match");
  }
  STATUS_CHECK_RETURN(kernel_projection_->Forward(input, delta));
  return Convolve(input, delta, 0, output);
}

Status DFlashGroupedConvModule::Finish(const Tensor& input, const Tensor& delta, Tensor& output) {
  STATUS_CHECK_RETURN(CheckMatrix(input, hidden_size_, "input"));
  STATUS_CHECK_RETURN(CheckMatrix(delta, delta_size_, "delta"));
  STATUS_CHECK_RETURN(CheckMatrix(output, hidden_size_, "output"));
  if (input.shape[0] != delta.shape[0] || input.shape[0] != output.shape[0]) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 grouped-conv token counts do not match");
  }
  return Convolve(input, delta, 1, output);
}

Status DFlashGroupedConvModule::Convolve(const Tensor& input, const Tensor& delta, int side, Tensor& output) {
#ifdef ENABLE_DCU
  const hipError_t error = InvokeDFlashGroupedConvBf16(
      input.GetPtr<void>(), delta.GetPtr<void>(), base_kernel_.GetPtr<void>(), output.GetPtr<void>(),
      static_cast<int>(input.shape[0]), static_cast<int>(hidden_size_), static_cast<int>(block_size_),
      static_cast<int>(group_size_), static_cast<int>(taps_), side, context_->device->GetPrimaryComputeStream().Get());
  if (error != hipSuccess) {
    return Status(RET_RUNTIME_FAILED, fmt::format("DFlash2 grouped-conv launch failed: {}", hipGetErrorString(error)));
  }
  return Status();
#else
  return Status(RET_RUNTIME_FAILED, "DFlash2 grouped-conv is currently implemented only for DCU");
#endif
}

}  // namespace ksana_llm
