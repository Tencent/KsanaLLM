/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU port of csrc/layers/nvidia/all_reduce_residual_add_norm_layer.cpp. NVIDIA
fuses the three ops via NVLS mcast / TRT custom-AR. DCU has neither, so we
decompose the fused op into three sequential calls:
  1. ncclAllReduce(input -> hidden)          [RCCL]
  2. residual = residual + hidden             [InvokeAddBiasResidual]
  3. norm_out = RMSNorm(residual, weight)     [InvokeRMSNorm]
Inputs:
  input_tensors[0]: pre-AR hidden [token_num, hidden_dim]
  input_tensors[1]: residual_in   [token_num, hidden_dim] (in-place updated)
Output:
  output_tensors[0]: norm_out     [token_num, hidden_dim]
==============================================================================*/

#include "layers/all_reduce_residual_add_norm_layer.h"

#include "device/hygon/hip_utils.h"
#include "device/hygon/rccl_utils.h"
#include "kernels/hygon/kernel_wrapper.h"

namespace ksana_llm {

Status AllReduceResidualAddNormLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                           std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  int parameter_index = 0;
  rms_norm_eps_ = std::any_cast<const float>(parameters[parameter_index++]);
  rms_norm_weight_ = std::any_cast<Tensor>(parameters[parameter_index++]);
  return Status();
}

template <typename T>
Status AllReduceResidualAddNormLayer::ForwardT(const Tensor& input, const Tensor* residual_in, Tensor& output) {
  const int token_num = static_cast<int>(input.shape[0]);
  const int hidden_dim = static_cast<int>(input.shape[1]);
  void* input_ptr = input.GetPtr<void>();
  void* residual_in_ptr = residual_in ? residual_in->GetPtr<void>() : nullptr;
  void* layernorm_weight_ptr = rms_norm_weight_.GetPtr<void>();
  void* norm_out_ptr = output.GetPtr<void>();

  hipStream_t stream = context_->device->GetPrimaryComputeStream().Get();

  // Step 1: AllReduce sum across TP ranks. Writes into `norm_out_ptr` as scratch for the reduced
  // result; if TP==1 the output is just memcpy'd.
  if (context_->global->GetTensorParallelSize() > 1) {
    ncclResult_t ncclError =
        ncclAllReduce(input_ptr, norm_out_ptr, input.GetElementNumber(), GetNcclDataType(inter_data_type_), ncclSum,
                      context_->device->ext->GetNCCLParam().nccl_comm, stream);
    if (ncclError != ncclSuccess) {
      KLLM_LOG_ERROR << fmt::format("RCCL error: {}\n", ncclGetErrorString(ncclError));
      return Status(RetCode::RET_INFER_FAILED, "RCCL error");
    }
  } else if (norm_out_ptr != input_ptr) {
    HIP_CHECK(hipMemcpyAsync(norm_out_ptr, input_ptr, input.GetTotalBytes(), hipMemcpyDeviceToDevice, stream));
  }

  // Step 2: residual = residual + allreduced_hidden. If no residual provided, skip.
  if (residual_in_ptr != nullptr) {
    InvokeAddBiasResidual<T>(norm_out_ptr, residual_in_ptr, /*bias=*/nullptr, token_num, hidden_dim, residual_in_ptr,
                             stream);

    // Step 3: norm_out = RMSNorm(residual, weight).
    InvokeRMSNorm<T>(residual_in_ptr, layernorm_weight_ptr, rms_norm_eps_, token_num, hidden_dim, norm_out_ptr, stream);
  }

  output.shape = input.shape;
  output.dtype = input.dtype;
  return Status();
}

Status AllReduceResidualAddNormLayer::Forward(const Tensor* input, Tensor* residual_inout,
                                              const LayerExecContext& exec_ctx) {
  return Status(RET_UNDEFINED_REFERENCE, "DCU AllReduceResidualAddNorm single-input overload is not supported.");
}

Status AllReduceResidualAddNormLayer::Forward(const Tensor* input, const Tensor* residual, Tensor* output,
                                              const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *input, residual, *output);
}

}  // namespace ksana_llm
