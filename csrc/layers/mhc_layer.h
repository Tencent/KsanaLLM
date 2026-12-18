/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <limits>

#include "layers/base_layer.h"

namespace ksana_llm {

class MhcLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  // PreForwardWithNorm: hidden + 4 weights -> 5 outputs (out, mix_h, norm, h_post, h_res);
  // the RMSNorm on the sublayer input is fused into the collapse kernel.
  Status ForwardPreWithNorm(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w, const Tensor* base_w,
                            const Tensor* norm_w, Tensor* out, Tensor* mix_h, Tensor* norm_buf, Tensor* h_post,
                            Tensor* h_res, const LayerExecContext& exec_ctx = {});
  // PostForward: hidden + h_post + h_res -> output
  Status ForwardPost(const Tensor* hidden, const Tensor* h_post, const Tensor* h_res, Tensor* output,
                     const LayerExecContext& exec_ctx = {});
  // InitialForward: hidden -> output (up-project after embedding)
  Status ForwardInitial(const Tensor* hidden, Tensor* output, const LayerExecContext& exec_ctx = {});
  // FinalForward: hidden + 3 weights -> 3 outputs (out, mix_h, norm)
  Status ForwardFinal(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w, const Tensor* base_w,
                      Tensor* out, Tensor* mix_h, Tensor* norm_buf, const LayerExecContext& exec_ctx = {});
  // ForwardPreShift: residual + 3 weights -> 3 outputs (h_pre, h_post, h_res);
  // h_pre must be passed as prev_pre to the next sublayer's apply call.
  Status ForwardPreShift(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w, const Tensor* base_w,
                         Tensor* h_pre, Tensor* h_post, Tensor* h_res, Tensor* mix_h, Tensor* norm_buf,
                         const LayerExecContext& exec_ctx = {});
  // ForwardApplyWithNormShift: residual + prev_pre + norm weight -> normed
  // sublayer input (RMSNorm fused into the collapse).
  Status ForwardApplyWithNormShift(const Tensor* residual, const Tensor* prev_pre, const Tensor* norm_w, Tensor* out,
                                   const LayerExecContext& exec_ctx = {});
  // ForwardApplyShift: residual + prev_pre -> collapsed output.
  Status ForwardApplyShift(const Tensor* residual, const Tensor* prev_pre, Tensor* out,
                           const LayerExecContext& exec_ctx = {});
#if defined(ENABLE_KUNLUN) || defined(ENABLE_CUDA)
  // Updates residual in place; hidden and out may alias.
  Status ForwardPostApplyWithNormShift(const Tensor* hidden, const Tensor* prev_pre, const Tensor* h_post,
                                       const Tensor* h_res, const Tensor* norm_w, Tensor* residual, Tensor* out,
                                       const LayerExecContext& exec_ctx = {});
#endif

#ifdef ENABLE_CUDA
  // The split-K partition count used by the CUDA mHC pre GEMM.
  size_t GetMhcPreNumSplits(size_t token_num, size_t hc_hidden_dim);
  static size_t SelectMhcPreNumSplits(int token_num, int hc_hidden_dim, int sm_count, int sm_version);
  static size_t GetPreScratchRows(size_t max_tokens, size_t hc_hidden_dim,
                                 const std::shared_ptr<Context>& context, int rank);
#else
  static size_t GetPreScratchRows(size_t max_tokens, size_t, const std::shared_ptr<Context>&, int) {
    KLLM_CHECK(max_tokens <= std::numeric_limits<size_t>::max() / kMaxNumSplits);
    return kMaxNumSplits * max_tokens;
  }
#endif

  void SetPreScratchCapacity(size_t partial_rows, size_t mix_width) {
    partial_rows_capacity_ = partial_rows;
    mix_width_capacity_ = mix_width;
  }

#ifdef ENABLE_KUNLUN
  // Kunlun GEMM has no split-K partials; module buffers need only one slice.
  static constexpr size_t kMaxNumSplits = 1;
#else
  static constexpr size_t kMaxNumSplits = 64;
#endif

 private:
  template <typename T>
  Status PreForwardWithNormT(const Tensor& hidden, const Tensor& fn_w, const Tensor& scale_w, const Tensor& base_w,
                             const Tensor& norm_w, Tensor& out, Tensor& mix_h, Tensor& norm_buf, Tensor& h_post,
                             Tensor& h_res);
  template <typename T>
  Status PostForwardT(const Tensor& hidden, const Tensor& h_post, const Tensor& h_res, Tensor& output);
  template <typename T>
  Status InitialForwardT(const Tensor& hidden, Tensor& output);
  template <typename T>
  Status FinalForwardT(const Tensor& hidden, const Tensor& fn_w, const Tensor& scale_w, const Tensor& base_w,
                       Tensor& out, Tensor& mix_h, Tensor& norm_buf, const LayerExecContext& exec_ctx = {});
  template <typename T>
  Status PreShiftForwardT(const Tensor& hidden, const Tensor& fn_w, const Tensor& scale_w, const Tensor& base_w,
                          Tensor& h_pre, Tensor& h_post, Tensor& h_res, Tensor& mix_h, Tensor& norm_buf);
  template <typename T>
  Status ApplyWithNormShiftForwardT(const Tensor& residual, const Tensor& prev_pre, const Tensor& norm_w, Tensor& out);
  template <typename T>
  Status ApplyShiftForwardT(const Tensor& residual, const Tensor& prev_pre, Tensor& out);
#ifdef ENABLE_KUNLUN
  template <typename T>
  Status PostApplyWithNormShiftForwardT(const Tensor& hidden, const Tensor& prev_pre, const Tensor& h_post,
                                        const Tensor& h_res, const Tensor& norm_w, Tensor& residual, Tensor& out,
                                        const LayerExecContext& exec_ctx);
#endif

 private:
  float rms_norm_eps_;
  uint32_t hc_mult_;
  uint32_t hc_sinkhorn_iters_;
  float hc_eps_;
  size_t hidden_dim_;
  size_t max_token_num_;
  size_t partial_rows_capacity_{0};
  size_t mix_width_capacity_{0};

#ifdef ENABLE_CUDA
  void CheckPreScratchCapacity(size_t tokens, size_t splits, size_t mix_width) const;
#endif

#ifdef ENABLE_KUNLUN
  // Scratch for the Kunlun mHC pre epilogue.
  void* kunlun_pre_scratch_{nullptr};
  size_t kunlun_pre_scratch_bytes_{0};
#endif

#ifdef ENABLE_ACL
  llm_kernels::utils::ATBOperationExecutor atb_op_executor_;
#endif  // ENABLE_ACL
};

}  // namespace ksana_llm
