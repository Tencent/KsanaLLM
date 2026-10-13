/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/mhc_layer.h"

#include <memory>
#include <vector>

#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/mhc_kernel_wrapper.h"
#include "utils/logger.h"

namespace ksana_llm {

// Kunlun mHC. Each method mirrors its nvidia counterpart in layers/nvidia/mhc_layer.cpp; the stage kernels are
// composed from infer_ops primitives in kernels/kunlun/mhc_kernel_wrapper.cpp. The shifted path (V4.1) uses
// ForwardPreShift / ForwardApplyWithNormShift / ForwardApplyShift; the non-shifted path uses the others.

// Returns the XDNN context bound to the primary compute stream.
static xdnn::Context* GetXdnnCtx(const std::shared_ptr<Context>& context) {
  return static_cast<xdnn::Context*>(
      context->device->ext->GetXdnnContext(context->device->GetPrimaryComputeStream().Get()));
}

// Returns the XPU kernel context (strided copy / constant fill helpers) on the primary compute stream.
static xpytorch::xpu::api::Context* GetXpuKernelCtx(const std::shared_ptr<Context>& context) {
  return static_cast<xpytorch::xpu::api::Context*>(
      context->device->ext->GetXpuKernelContext(context->device->GetPrimaryComputeStream().Get()));
}

Status MhcLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  int parameter_index = 0;
  rms_norm_eps_ = std::any_cast<const float>(parameters[parameter_index++]);
  hc_mult_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  KLLM_CHECK_WITH_INFO(hc_mult_ == 4, "MhcLayer requires hc_mult == 4");
  hc_sinkhorn_iters_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  hc_eps_ = std::any_cast<const float>(parameters[parameter_index++]);
  hidden_dim_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  max_token_num_ = runtime_config.max_step_token_num;
  return Status();
}

// The Kunlun GEMM is a single fp32 pass over the residual, so no split-K partitions are needed. Both parameters are
// therefore deliberately ignored: the CUDA implementation derives num_splits from them (a split-K heuristic over
// token_num and hc_hidden_dim), but that heuristic answers a question this backend does not ask, so returning 1 is
// the correct constant rather than a placeholder. It is not a silent loss of parallelism -- the Kunlun kernel has no
// split axis to partition. Callers use it only to size the scratch buffers, which then hold one slice.
size_t MhcLayer::GetMhcPreNumSplits(int token_num, int hc_hidden_dim) { return 1; }

template <typename T>
Status MhcLayer::PreForwardWithNormT(const Tensor& hidden, const Tensor& fn_w, const Tensor& scale_w,
                                     const Tensor& base_w, const Tensor& norm_w, Tensor& out, Tensor& mix_h,
                                     Tensor& norm_buf, Tensor& h_post, Tensor& h_res) {
  KLLM_CHECK(hidden.shape.size() == 2);
  KLLM_CHECK(fn_w.shape.size() == 2);
  KLLM_CHECK(hidden.shape[1] == fn_w.shape[1]);

  const size_t token_num = hidden.shape[0];
  mix_h.shape = {1, token_num, fn_w.shape[0]};
  norm_buf.shape = {1, token_num};
  int ret = XpuMhcPreWithNorm<T>(GetXdnnCtx(context_), hidden.GetPtr<T>(), fn_w.GetPtr<float>(),
                                 scale_w.GetPtr<float>(), base_w.GetPtr<float>(), norm_w.GetPtr<T>(),
                                 mix_h.GetPtr<float>(), norm_buf.GetPtr<float>(), h_post.GetPtr<float>(),
                                 h_res.GetPtr<float>(), out.GetPtr<T>(), token_num, hidden.shape[1], hc_mult_,
                                 hc_sinkhorn_iters_, rms_norm_eps_, hc_eps_);
  KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::PreForwardWithNormT failed");

  h_post.shape = {token_num, hc_mult_};
  h_res.shape = {token_num, hc_mult_ * hc_mult_};
  out.shape = {token_num, hidden_dim_};
  out.dtype = hidden.dtype;
  return Status();
}

template <typename T>
Status MhcLayer::PostForwardT(const Tensor& hidden, const Tensor& h_post, const Tensor& h_res, Tensor& output) {
  KLLM_CHECK(hidden.shape.size() == 2);

  const size_t token_num = hidden.shape[0];
  int ret = XpuMhcPostFusion<T, float>(GetXdnnCtx(context_), hidden.GetPtr<T>(), output.GetPtr<T>(),
                                       h_post.GetPtr<float>(), h_res.GetPtr<float>(), output.GetPtr<T>(), token_num,
                                       hidden_dim_, hc_mult_);
  KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::PostForwardT failed");

  output.shape = {token_num, hc_mult_ * hidden_dim_};
  output.dtype = hidden.dtype;
  return Status();
}

// Replicates the hidden state into each of the hc_mult residual copies.
template <typename T>
Status MhcLayer::InitialForwardT(const Tensor& hidden, Tensor& output) {
  KLLM_CHECK(hidden.shape.size() == 2);

  const size_t token_num = hidden.shape[0];
  const size_t hidden_size = hidden.shape[1];
  xpytorch::xpu::api::Context* xpuctx = GetXpuKernelCtx(context_);
  for (uint32_t i = 0; i < hc_mult_; ++i) {
    int ret = XpuCopy2d<T>(xpuctx, hidden.GetPtr<T>(), output.GetPtr<T>() + i * hidden_size,
                           static_cast<int64_t>(token_num), static_cast<int64_t>(hidden_size),
                           static_cast<int64_t>(hc_mult_ * hidden_size), static_cast<int64_t>(hidden_size));
    KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::InitialForwardT copy failed");
  }

  output.shape = {token_num, hc_mult_ * hidden_size};
  output.dtype = hidden.dtype;
  return Status();
}

// Down-projects the expanded residual before the lm head.
template <typename T>
Status MhcLayer::FinalForwardT(const Tensor& hidden, const Tensor& fn_w, const Tensor& scale_w, const Tensor& base_w,
                               Tensor& out, Tensor& mix_h, Tensor& norm_buf) {
  KLLM_CHECK(hidden.shape.size() == 2);

  const size_t token_num = hidden.shape[0];
  xdnn::Context* ctx = GetXdnnCtx(context_);
  if (fn_w.shape.empty()) {
    // Models without hc_head weights (e.g. GLM5-next) average the expanded hidden states over the hc axis.
    KLLM_CHECK(hidden.shape[1] == hc_mult_ * hidden_dim_);
    xdnn::ctx_guard guard(ctx);
    float* pre = guard.alloc_l3_or_gm<float>(token_num * hc_mult_);
    KLLM_CHECK_WITH_INFO(pre != nullptr, "MhcLayer::FinalForwardT scratch alloc failed");
    int ret = XpuConstant<float>(GetXpuKernelCtx(context_), pre, static_cast<int64_t>(token_num * hc_mult_),
                                 1.0f / static_cast<float>(hc_mult_));
    KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::FinalForwardT fill failed");
    ret = XpuMhcPreWeightedSum<T>(ctx, hidden.GetPtr<T>(), pre, out.GetPtr<T>(), token_num, hidden_dim_, hc_mult_,
                                  /*scale=*/nullptr, rms_norm_eps_);
    KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::FinalForwardT mean reduce failed");
  } else {
    KLLM_CHECK(fn_w.shape.size() == 2);
    KLLM_CHECK(hidden.shape[1] == fn_w.shape[1]);
    KLLM_CHECK(fn_w.shape[0] == 2 * hc_mult_);
    mix_h.shape = {1, token_num, hc_mult_};
    norm_buf.shape = {1, token_num};
    // The head consumes only the first hc_mult rows of fn (the pre mixes).
    int ret = XpuMhcMixesGemm<T>(ctx, hidden.GetPtr<T>(), fn_w.GetPtr<float>(), mix_h.GetPtr<float>(),
                                 norm_buf.GetPtr<float>(), token_num, hidden.shape[1], hc_mult_);
    KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::FinalForwardT gemm failed");
    ret = XpuMhcHeadBigFuse<T>(ctx, hidden.GetPtr<T>(), mix_h.GetPtr<float>(), scale_w.GetPtr<float>(),
                               base_w.GetPtr<float>(), out.GetPtr<T>(), token_num, hidden_dim_, hc_mult_, rms_norm_eps_,
                               hc_eps_);
    KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::FinalForwardT head failed");
  }

  out.shape = {token_num, hidden_dim_};
  out.dtype = hidden.dtype;
  return Status();
}

Status MhcLayer::ForwardPreWithNorm(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w,
                                    const Tensor* base_w, const Tensor* norm_w, Tensor* out, Tensor* mix_h,
                                    Tensor* norm_buf, Tensor* h_post, Tensor* h_res, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, PreForwardWithNormT, *hidden, *fn_w, *scale_w, *base_w, *norm_w, *out, *mix_h,
                      *norm_buf, *h_post, *h_res);
}

Status MhcLayer::ForwardPost(const Tensor* hidden, const Tensor* h_post, const Tensor* h_res, Tensor* output,
                             const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, PostForwardT, *hidden, *h_post, *h_res, *output);
}

Status MhcLayer::ForwardInitial(const Tensor* hidden, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, InitialForwardT, *hidden, *output);
}

Status MhcLayer::ForwardFinal(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w, const Tensor* base_w,
                              Tensor* out, Tensor* mix_h, Tensor* norm_buf, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, FinalForwardT, *hidden, *fn_w, *scale_w, *base_w, *out, *mix_h, *norm_buf);
}

// ===================== Shifted version =====================

// PreShiftForwardT: GEMM + mixes into h_pre / h_post / h_res. h_pre is stored, not applied.
template <typename T>
Status MhcLayer::PreShiftForwardT(const Tensor& hidden, const Tensor& fn_w, const Tensor& scale_w, const Tensor& base_w,
                                  Tensor& h_pre, Tensor& h_post, Tensor& h_res, Tensor& mix_h, Tensor& norm_buf) {
  KLLM_CHECK(hidden.shape.size() == 2);
  KLLM_CHECK(fn_w.shape.size() == 2);
  KLLM_CHECK(hidden.shape[1] == fn_w.shape[1]);

  const size_t token_num = hidden.shape[0];
  mix_h.shape = {1, token_num, fn_w.shape[0]};
  norm_buf.shape = {1, token_num};
  int ret = XpuMhcPreShift<T>(GetXdnnCtx(context_), hidden.GetPtr<T>(), fn_w.GetPtr<float>(), scale_w.GetPtr<float>(),
                              base_w.GetPtr<float>(), mix_h.GetPtr<float>(), norm_buf.GetPtr<float>(),
                              h_pre.GetPtr<float>(), h_post.GetPtr<float>(), h_res.GetPtr<float>(), token_num,
                              hidden.shape[1], hc_mult_, hc_sinkhorn_iters_, rms_norm_eps_, hc_eps_);
  KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::PreShiftForwardT failed");

  h_pre.shape = {token_num, hc_mult_};
  h_post.shape = {token_num, hc_mult_};
  h_res.shape = {token_num, hc_mult_ * hc_mult_};
  return Status();
}

// ApplyWithNormShiftForwardT: collapse with the previous sublayer's pre, sublayer RMSNorm fused in.
template <typename T>
Status MhcLayer::ApplyWithNormShiftForwardT(const Tensor& residual, const Tensor& prev_pre, const Tensor& norm_w,
                                            Tensor& out) {
  KLLM_CHECK(residual.shape.size() == 2);
  KLLM_CHECK(residual.shape[1] == hc_mult_ * hidden_dim_);
  KLLM_CHECK(prev_pre.shape.size() == 2);
  KLLM_CHECK(prev_pre.shape[0] == residual.shape[0]);
  KLLM_CHECK(prev_pre.shape[1] == hc_mult_);

  const size_t token_num = residual.shape[0];
  int ret = XpuMhcPreWeightedSum<T>(GetXdnnCtx(context_), residual.GetPtr<T>(), prev_pre.GetPtr<float>(),
                                    out.GetPtr<T>(), token_num, hidden_dim_, hc_mult_, norm_w.GetPtr<T>(),
                                    rms_norm_eps_);
  KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::ApplyWithNormShiftForwardT failed");

  out.shape = {token_num, hidden_dim_};
  out.dtype = residual.dtype;
  return Status();
}

// ApplyShiftForwardT: collapse without norm, used by the shifted-scheme head.
template <typename T>
Status MhcLayer::ApplyShiftForwardT(const Tensor& residual, const Tensor& prev_pre, Tensor& out) {
  KLLM_CHECK(residual.shape.size() == 2);
  KLLM_CHECK(residual.shape[1] == hc_mult_ * hidden_dim_);
  KLLM_CHECK(prev_pre.shape.size() == 2);
  KLLM_CHECK(prev_pre.shape[0] == residual.shape[0]);
  KLLM_CHECK(prev_pre.shape[1] == hc_mult_);

  const size_t token_num = residual.shape[0];
  int ret = XpuMhcPreWeightedSum<T>(GetXdnnCtx(context_), residual.GetPtr<T>(), prev_pre.GetPtr<float>(),
                                    out.GetPtr<T>(), token_num, hidden_dim_, hc_mult_, /*scale=*/nullptr);
  KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::ApplyShiftForwardT failed");

  out.shape = {token_num, hidden_dim_};
  out.dtype = residual.dtype;
  return Status();
}

Status MhcLayer::ForwardPreShift(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w, const Tensor* base_w,
                                 Tensor* h_pre, Tensor* h_post, Tensor* h_res, Tensor* mix_h, Tensor* norm_buf,
                                 const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, PreShiftForwardT, *hidden, *fn_w, *scale_w, *base_w, *h_pre, *h_post, *h_res,
                      *mix_h, *norm_buf);
}

Status MhcLayer::ForwardApplyWithNormShift(const Tensor* residual, const Tensor* prev_pre, const Tensor* norm_w,
                                           Tensor* out, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ApplyWithNormShiftForwardT, *residual, *prev_pre, *norm_w, *out);
}

Status MhcLayer::ForwardApplyShift(const Tensor* residual, const Tensor* prev_pre, Tensor* out,
                                   const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ApplyShiftForwardT, *residual, *prev_pre, *out);
}

}  // namespace ksana_llm
