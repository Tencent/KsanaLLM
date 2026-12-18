/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cstdlib>
#include <string>

#include "layers/matmul_layer.h"

#include "3rdparty/LLM_kernels/csrc/kernels/nvidia/gemm_wrapper/gemm_wrapper.h"
#include "3rdparty/LLM_kernels/csrc/kernels/nvidia/gemm_wrapper/tiny_bf16_gemm.h"
#include "kernels/nvidia/kernel_wrapper.h"

namespace ksana_llm {

Status MatMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                         std::shared_ptr<Context> context, int rank) {
  context_ = context;
  rank_ = rank;
  cublas_workspace_ptr_ = nullptr;
  cublaslt_algo_ptr_ = nullptr;
  inter_data_type_ = runtime_config.inter_data_type;
  // The factory appends a trailing bool for weights the loader kept in their loaded [n, k] layout.
  if (parameters.size() > 2 && parameters[2].type() == typeid(bool)) {
    untransposed_weight_ = std::any_cast<bool>(parameters[2]);
  }
  // Factory opts in only the measured V4.1 projections kept in [N,K].
  if (untransposed_weight_ && inter_data_type_ == TYPE_BF16 && parameters.size() > 3) {
    const auto [n, k] = std::any_cast<std::pair<int, int>>(parameters[3]);
    const cudaError_t result = llm_kernels::nvidia::InitTinyBf16Gemm(n, k);
    if (result != cudaErrorNotSupported) CUDA_CHECK(result);
    use_tiny_bf16_gemm_ = result == cudaSuccess;
  }

  return Status();
}

size_t MatMulLayer::GetWorkspaceSize() {
  // cuBLASLt workspace lets the decode-shaped GEMMs pick better algorithms (measured -7.6% p50 TPOT
  // on Qwen3-VL-8B/L20). It also changes the algorithm cuBLASLt selects, which moves the GEMM
  // result by about 1 ULP, and that default was only validated on L20 (sm_89). Keep the historical
  // workspace-less path on every other architecture. MATMUL_LAYER_USE_WORKSPACE forces the
  // workspace on (1/true/on) or off (0/false/off) regardless of the device.
  // A deployment with tuned algorithms (GPUGemmAlgoHelper loaded from yaml) also keeps the
  // workspace: the search tool walks cuBLASLt heuristics with GetCublasWorkspaceSize() bytes of
  // workspace, so a tuned algorithm may require one and must not be run with workspace_size = 0.
  // TODO(zezhao): 开启 Matmul Workspace 会导致 GEMM 精度变化，仅在 L20 验证，后续放开至所有卡型。
  const bool tuned = context_ != nullptr && context_->device->ext->GetGPUGemmAlgoHelper().IsInit();
  const char* env = std::getenv("MATMUL_LAYER_USE_WORKSPACE");
  bool enabled;
  if (env == nullptr) {
    const uint32_t sm = context_ != nullptr ? context_->device->ext->GetComputeCapacity() : 0;
    enabled = sm == 89 || tuned;
  } else {
    const std::string value(env);
    enabled = value != "0" && value != "false" && value != "off";
  }
  if (enabled) {
    cublas_workspace_size_ = llm_kernels::nvidia::GetCublasWorkspaceSize();
  }
  return cublas_workspace_size_;
}

template <typename T>
Status MatMulLayer::ForwardT(const Tensor& input, const Tensor& weight, Tensor& output,
                             const LayerExecContext& exec_ctx) {
  if (cublas_workspace_size_ > 0) {
    cublas_workspace_ptr_ = workspace_buffer_->GetPtr<void>();
  }
  const bool fp32_out = output.dtype == DataType::TYPE_FP32;
  // untransposed weight: it stays [n, k], so n is dim 0 and it is read with CUBLAS_OP_T.
  // Otherwise the historical [k, n] layout applies and n is dim 1.
  const int n = static_cast<int>(untransposed_weight_ ? weight.shape[0] : weight.shape[1]);
  const int k = static_cast<int>(input.shape[1]);
  cudaStream_t compute_stream = GetComputeStream(exec_ctx);
  if constexpr (std::is_same<T, __nv_bfloat16>::value) {
    if (use_tiny_bf16_gemm_) {
      const cudaError_t result = llm_kernels::nvidia::InvokeTinyBf16Gemm(
          compute_stream, static_cast<int>(input.shape[0]), n, k, input.GetPtr<void>(), weight.GetPtr<void>(),
          output.GetPtr<void>(), fp32_out);
      if (result == cudaSuccess) {
        output.shape = {input.shape[0], static_cast<size_t>(n)};
        output.dtype = fp32_out ? TYPE_FP32 : input.dtype;
        return Status();
      }
      if (result != cudaErrorNotSupported) CUDA_CHECK(result);
    }
  }
  const cublasOperation_t weight_op = untransposed_weight_ ? CUBLAS_OP_T : CUBLAS_OP_N;
  // Tuned algorithms were searched with a cuBLASLt workspace, so only use them when this layer
  // actually provides one (MATMUL_LAYER_USE_WORKSPACE=0 turns it off even on a tuned deployment).
  if (cublas_workspace_size_ > 0 && context_->device->ext->GetGPUGemmAlgoHelper().IsInit()) {
    uint32_t sm = context_->device->ext->GetComputeCapacity();
    uint32_t cuda_ver = context_->device->ext->GetCudaVersion();
    // NOTE(karlluo): for continue batching, there is not batch size here.
    constexpr uint64_t BATCH_SIZE = 1ull;
    // NOTE(karlluo): using an impossible type to make sure no algo can be search for an unregistered type.
    cudaDataType_t dtype = CUDA_R_64F;
    if (std::is_same<T, float>::value) {
      dtype = CUDA_R_32F;
    } else if (std::is_same<T, half>::value) {
      dtype = CUDA_R_16F;
    } else if (std::is_same<T, __nv_bfloat16>::value) {
      dtype = CUDA_R_16BF;
    }
    cudaDataType_t out_dtype = fp32_out ? CUDA_R_32F : dtype;
    llm_kernels::nvidia::GemmAlgoInfo gemm_algo_info = context_->device->ext->GetGPUGemmAlgoHelper().GetGemmAlgo(
        sm, cuda_ver, BATCH_SIZE, input.shape[0], n, k, dtype, dtype, out_dtype, CUDA_R_32F, weight_op, CUBLAS_OP_N);
    if (gemm_algo_info.gemm_op_type != llm_kernels::nvidia::DEFAULT_GEMM_ALGO) {
      cublaslt_algo_ptr_ = &(gemm_algo_info.cublaslt_algo);
    }
  }

  if (fp32_out) {
    InvokeMatMulFp32Out<T>(context_->device->ext->GetCublasHandle(), context_->device->ext->GetCublasLtHandle(),
                           static_cast<int>(input.shape[0]), n, k, reinterpret_cast<const void*>(input.GetPtr<void>()),
                           reinterpret_cast<const void*>(weight.GetPtr<void>()), output.GetPtr<void>(), compute_stream,
                           cublas_workspace_ptr_, cublaslt_algo_ptr_, cublas_workspace_size_, untransposed_weight_);
    output.shape = {input.shape[0], static_cast<size_t>(n)};
    // output.dtype already FP32 — preserve it.
  } else {
    InvokeMatMul<T>(context_->device->ext->GetCublasHandle(), context_->device->ext->GetCublasLtHandle(),
                    static_cast<int>(input.shape[0]), n, k, reinterpret_cast<const void*>(input.GetPtr<void>()),
                    reinterpret_cast<const void*>(weight.GetPtr<void>()), output.GetPtr<void>(), compute_stream,
                    cublas_workspace_ptr_, cublaslt_algo_ptr_, cublas_workspace_size_, untransposed_weight_);
    output.shape = {input.shape[0], static_cast<size_t>(n)};
    output.dtype = input.dtype;
  }
  cublaslt_algo_ptr_ = nullptr;
  return Status();
}

Status MatMulLayer::Forward(const Tensor* input, const Tensor* weight, Tensor* output,
                            const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *input, *weight, *output, exec_ctx);
}

}  // namespace ksana_llm
