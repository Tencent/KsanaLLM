/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/mla_output_gate_layer.h"

#include <fmt/core.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include "3rdparty/LLM_kernels/csrc/kernels/hygon/activation/activation.h"
#include "utils/string_utils.h"

namespace ksana_llm {

Status MlaOutputGateLayer::Forward(const Tensor* x, const Tensor* gate, Tensor* output,
                                   const LayerExecContext& exec_ctx) {
  if (x == nullptr || gate == nullptr || output == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "MlaOutputGateLayer requires non-null tensors.");
  }
  if (x->shape != gate->shape || x->dtype != gate->dtype) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("MlaOutputGateLayer: x shape {} and dtype {} must match gate shape {} and dtype {}",
                              Vector2Str(std::vector<size_t>(x->shape)), x->dtype,
                              Vector2Str(std::vector<size_t>(gate->shape)), gate->dtype));
  }

  const size_t num_elements = x->GetElementNumber();
  const auto stream = GetComputeStream(exec_ctx);
  switch (x->dtype) {
    case TYPE_BF16:
      llm_kernels::hygon::InvokeSigmoidGate(output->GetPtr<hip_bfloat16>(), x->GetPtr<hip_bfloat16>(),
                                            gate->GetPtr<hip_bfloat16>(), num_elements, stream);
      break;
    case TYPE_FP16:
      llm_kernels::hygon::InvokeSigmoidGate(output->GetPtr<__half>(), x->GetPtr<__half>(), gate->GetPtr<__half>(),
                                            num_elements, stream);
      break;
    case TYPE_FP32:
      llm_kernels::hygon::InvokeSigmoidGate(output->GetPtr<float>(), x->GetPtr<float>(), gate->GetPtr<float>(),
                                            num_elements, stream);
      break;
    default:
      return Status(RET_INVALID_ARGUMENT, "MlaOutputGateLayer supports bf16, fp16 and fp32 on DCU.");
  }

  output->shape = x->shape;
  output->dtype = x->dtype;
  return Status();
}

}  // namespace ksana_llm
