/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#ifdef ENABLE_CUDA
#  include <memory>
#endif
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

  bool ConsumesUntransposedWeight() const override { return untransposed_weight_; }

  virtual size_t GetWorkspaceSize() override;

#ifdef ENABLE_KUNLUN
  // 让 GEMM epilogue 顺带做 SwiGLU。
  // 只有 fused gate_up 这一个 Linear 会被打开；输出形状随之从 [m, n] 变为 [m, n/2]。
  // 其它后端继承 MatMulBaseLayer 的默认实现（返回 false）。
  //
  // ⚠ **只在 fast-bfp16（xbfloat16 + NdScaleTensor + FcFusionEpilogueV3）路径上可用。**
  //   IEEE bf16 / fp16 的 SWISH_GLU epilogue **本平台不支持** —— 两版独立实现
  //   （废弃重载 V1、现代重载 V3）在设备上都产出错误结果。SDK 自己的 dense FFN block
  //   （xft_blocks/.../ffn_block.cc:33）也只对 bfp16 开这个融合：
  //     enable_fuse_fast_siwiglu_bfp16 = fast_swish_glu && is_same<TY,bfloat16>
  //   不满足时它把 act 降回 LINEAR、另跑一个独立的 fast_swiglu —— 与本函数的回退一致。
  //   所以这里必须按路径拒绝，调用方（TwoLayeredFFN）会保留独立激活。
  // use_fast_bfp16_fc_ 在 Init 里定好（factory 的 BuildLayer 会调 Init，早于本调用）。
  bool SetSwigluEpilogue(bool on) override {
    swiglu_epilogue_ = on && use_fast_bfp16_fc_;
    return swiglu_epilogue_;
  }

  void DisableFastBfp16Fc() override {
    if (!weight_converted_ && !swiglu_epilogue_) {
      use_fast_bfp16_fc_ = false;
    }
  }
#endif

#ifdef ENABLE_CUDA
  // Test hook to exercise the !small_n_gemm_semaphores_ capture-guard fallback path in ForwardT.
  void ResetSmallNSemaphoresForTesting() { small_n_gemm_semaphores_.reset(); }
#endif

 private:
#ifdef ENABLE_CUDA
  void EnsureSmallNGemmSemaphores(cudaStream_t stream, bool async_memset);
#endif
  template <typename T>
  Status ForwardT(const Tensor& input, const Tensor& weight, Tensor& output, const LayerExecContext& exec_ctx);

 private:
  // Weight keeps its loaded [n, k] layout: n = weight.shape[0] and cuBLASLt gets (CUBLAS_OP_T, N).
  // Set by MatMulLayerFactory when the weight loader recorded the weight in
  // UntransposedWeightRegistry.
  bool untransposed_weight_{false};

#ifdef ENABLE_CUDA
  bool enable_small_n_bf16_gemm_{false};
  uint32_t compute_capacity_{0};
  size_t cublas_workspace_size_{0};
  void* cublas_workspace_ptr_{nullptr};
  cublasLtMatmulAlgo_t* cublaslt_algo_ptr_{nullptr};
  std::shared_ptr<int> small_n_gemm_semaphores_{nullptr};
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
  // SwiGLU 折进 epilogue（仅 fused gate_up）：见 SetSwigluEpilogue。
  bool swiglu_epilogue_{false};
#endif

#ifdef ENABLE_DCU
  size_t hipblaslt_workspace_size_{0};
  bool use_rocblas_{false};
  bool use_hipblaslt_large_n_{false};
#endif
};

}  // namespace ksana_llm
