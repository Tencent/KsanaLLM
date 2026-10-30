/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/matmul_base_layer.h"
#ifdef ENABLE_ACL
#  include "3rdparty/LLM_kernels/csrc/utils/ascend/atb_executor.h"
#  include "3rdparty/LLM_kernels/csrc/utils/ascend/common.h"
#endif

namespace ksana_llm {

class MatMulLayer : public MatMulBaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  virtual Status Forward(const Tensor* input, const Tensor* weight, Tensor* output,
                         const LayerExecContext& exec_ctx = {}) override;

  virtual size_t GetWorkspaceSize() override;

 private:
  template <typename T>
  Status ForwardT(const Tensor& input, const Tensor& weight, Tensor& output, const LayerExecContext& exec_ctx);

 private:
#ifdef ENABLE_CUDA
  size_t cublas_workspace_size_{0};
  void* cublas_workspace_ptr_{nullptr};
  cublasLtMatmulAlgo_t* cublaslt_algo_ptr_{nullptr};
#endif

#ifdef ENABLE_ACL
  llm_kernels::utils::ATBOperationExecutor atb_op_executor_;
#endif  // ENABLE_ACL

#ifdef ENABLE_KUNLUN
  // xsglang USE_FAST_BFP16_FC: Linear GEMM uses xbfloat16 + scale instead of IEEE bf16 fc_fusion.
  // weight_converted_: first Forward rewrites the weight buffer in place; not concurrent.
  bool use_fast_bfp16_fc_{false};
  bool weight_converted_{false};
  size_t workspace_bytes_{0};
  Tensor weight_scale_;
  Tensor findmax_ws_;
  // Persistent GEMM output for FP32 requests after fast BF16 FC converted the weight.
  Tensor fp32_out_bf16_;
#endif
};

}  // namespace ksana_llm
