/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/matmul_layer.h"

#include <type_traits>

#include <limits>
#include "3rdparty/LLM_kernels/csrc/kernels/hygon/gemm_wrapper/gemm_wrapper.h"
#include "3rdparty/LLM_kernels/csrc/utils/hygon/env_utils.h"

#include "kernels/hygon/kernel_wrapper.h"

namespace ksana_llm {

namespace {

// Ksana keeps FP16 tensors as the storage-only float16/uint16_t alias on DCU,
// while the device GEMM libraries use __half as their FP16 element type.  The
// regular InvokeMatMul wrapper performs the same conversion through DcuT; keep
// the direct rocBLAS path consistent so it references the exported __half
// template instantiation rather than InvokeRocBlasGemm<uint16_t>.
template <typename T>
using DcuGemmElementT = typename std::conditional<std::is_same<T, float16>::value, __half, T>::type;

static_assert(std::is_same<DcuGemmElementT<float16>, __half>::value,
              "DCU float16 storage must map to the __half GEMM element type");

bool UseHipBlasLtForLargeN() {
  static const bool enabled = llm_kernels::hygon::ReadEnumFromEnv("KSANA_DCU_GEMM_LARGE_N_BACKEND", "none",
                                                                  {"none", "hipblaslt"}) == "hipblaslt";
  return enabled;
}

}  // namespace

Status MatMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                         std::shared_ptr<Context> context, int rank) {
  context_ = context;
  rank_ = rank;
  inter_data_type_ = runtime_config.inter_data_type;
  use_rocblas_ = llm_kernels::hygon::GetDenseGemmBackend() == llm_kernels::hygon::DenseGemmBackend::kRocBlas;
  use_hipblaslt_large_n_ = use_rocblas_ && UseHipBlasLtForLargeN();
  return Status();
}

size_t MatMulLayer::GetWorkspaceSize() {
  if (use_rocblas_ && !use_hipblaslt_large_n_) return 0;
  hipblaslt_workspace_size_ = llm_kernels::hygon::GetHipBlasLtGemmWorkspaceSize();
  return hipblaslt_workspace_size_;
}

template <typename T>
Status MatMulLayer::ForwardT(const Tensor& input, const Tensor& weight, Tensor& output,
                             const LayerExecContext& exec_ctx) {
  if (input.shape.size() != 2 || weight.shape.size() != 2 || input.shape[1] != weight.shape[0] ||
      input.dtype != inter_data_type_ || weight.dtype != input.dtype ||
      (output.dtype != TYPE_INVALID && output.dtype != input.dtype) ||
      input.shape[0] > std::numeric_limits<int>::max() || input.shape[1] > std::numeric_limits<int>::max() ||
      weight.shape[1] > std::numeric_limits<int>::max()) {
    return Status(RET_INVALID_ARGUMENT, "DCU MatMul requires compatible matrices with matching input/output dtype.");
  }
  // C[m x n] = A[m x k] * B[k x n] (row-major) — hipBLASLt handles the column-major swap internally.
  const int m = static_cast<int>(input.shape[0]);
  const int k = static_cast<int>(input.shape[1]);
  const int n = static_cast<int>(weight.shape[1]);
  void* workspace = nullptr;
  size_t workspace_size = 0;
  if (hipblaslt_workspace_size_ > 0 && workspace_buffer_ != nullptr &&
      workspace_buffer_->GetTotalBytes() >= hipblaslt_workspace_size_) {
    workspace = workspace_buffer_->GetPtr<void>();
    workspace_size = hipblaslt_workspace_size_;
  }
  const hipStream_t stream = GetComputeStream(exec_ctx);
  constexpr int kLargeNThreshold = 65536;
  if (use_rocblas_ && !(use_hipblaslt_large_n_ && n >= kLargeNThreshold)) {
    const hipblasStatus_t status = llm_kernels::hygon::InvokeRocBlasGemm<DcuGemmElementT<T>>(
        context_->device->ext->GetHipblasHandle(), m, n, k, reinterpret_cast<const void*>(input.GetPtr<void>()),
        reinterpret_cast<const void*>(weight.GetPtr<void>()), output.GetPtr<void>(), stream);
    if (status != HIPBLAS_STATUS_SUCCESS) {
      return Status(RET_UNDEFINED_REFERENCE,
                    fmt::format("rocBLAS GEMM failed with hipBLAS status {} for m={}, n={}, k={}",
                                static_cast<int>(status), m, n, k));
    }
  } else {
    const hipblasStatus_t status = InvokeMatMul<T>(
        context_->device->ext->GetHipblasLtHandle(), m, n, k, reinterpret_cast<const void*>(input.GetPtr<void>()),
        reinterpret_cast<const void*>(weight.GetPtr<void>()), output.GetPtr<void>(), stream, workspace, workspace_size);
    if (status != HIPBLAS_STATUS_SUCCESS) {
      return Status(RET_UNDEFINED_REFERENCE,
                    fmt::format("hipBLASLt GEMM failed with hipBLAS status {} for m={}, n={}, k={}",
                                static_cast<int>(status), m, n, k));
    }
  }
  output.shape = {input.shape[0], weight.shape[1]};
  output.dtype = input.dtype;
  return Status();
}

Status MatMulLayer::Forward(const Tensor* input, const Tensor* weight, Tensor* output,
                            const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *input, *weight, *output, exec_ctx);
}

}  // namespace ksana_llm
