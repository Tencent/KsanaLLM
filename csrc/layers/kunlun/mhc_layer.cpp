/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/mhc_layer.h"

#include <infer_ops.h>
#include <xblas_legacy_api.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <string>
#include <vector>

#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/mhc_kernel_wrapper.h"
#include "utils/logger.h"

namespace ksana_llm {

static xdnn::Context* GetXdnnCtx(const std::shared_ptr<Context>& context, const LayerExecContext& exec_ctx = {}) {
  auto stream =
      exec_ctx.HasStreamOverride() ? exec_ctx.stream->Get() : context->device->GetPrimaryComputeStream().Get();
  return static_cast<xdnn::Context*>(context->device->ext->GetXdnnContext(stream));
}

static xpytorch::xpu::api::Context* GetXpuKernelCtx(const std::shared_ptr<Context>& context,
                                                    const LayerExecContext& exec_ctx = {}) {
  auto stream =
      exec_ctx.HasStreamOverride() ? exec_ctx.stream->Get() : context->device->GetPrimaryComputeStream().Get();
  return static_cast<xpytorch::xpu::api::Context*>(context->device->ext->GetXpuKernelContext(stream));
}

namespace {

using Xbf16 = ::bfloat16;

}  // namespace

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

// Replicates the hidden state into each of the hc_mult residual copies.
template <typename T>
Status MhcLayer::InitialForwardT(const Tensor& hidden, Tensor& output) {
  KLLM_CHECK(hidden.shape.size() == 2);

  const size_t token_num = hidden.shape[0];
  const size_t hidden_size = hidden.shape[1];
  if (token_num > 0) {
    // Match unsqueeze(1).repeat(1, hc_mult, 1): the singleton HC dimension
    // broadcasts into the existing contiguous output.
    int ret = XpuBroadcast<T>(
        GetXpuKernelCtx(context_), hidden.GetPtr<T>(), output.GetPtr<T>(),
        {static_cast<int64_t>(token_num), 1, static_cast<int64_t>(hidden_size)},
        {static_cast<int64_t>(token_num), static_cast<int64_t>(hc_mult_), static_cast<int64_t>(hidden_size)});
    KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::InitialForwardT broadcast failed");
  }

  output.shape = {token_num, hc_mult_ * hidden_size};
  output.dtype = hidden.dtype;
  return Status();
}

Status MhcLayer::ForwardInitial(const Tensor* hidden, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, InitialForwardT, *hidden, *output);
}

Status MhcLayer::ForwardPreWithNorm(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale, const Tensor* base,
                                    const Tensor* norm_w, Tensor* output, Tensor* mix_h, Tensor* norm_buf,
                                    Tensor* h_post, Tensor* h_res, const LayerExecContext& exec_ctx) {
  if (hidden->dtype != TYPE_BF16 || output->dtype != TYPE_BF16 || norm_w->dtype != TYPE_BF16 ||
      fn_w->dtype != TYPE_FP32 || scale->dtype != TYPE_FP32 || base->dtype != TYPE_FP32) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC pre dtype mismatch");
  }
  const size_t tokens = hidden->shape[0];
  const size_t width = hidden->shape[1];
  if (width != hc_mult_ * hidden_dim_ || norm_w->GetElementNumber() != hidden_dim_) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC pre shape mismatch");
  }
  const size_t mixes_n = hc_mult_ * (2 + hc_mult_);
  if (fn_w->shape.size() != 2 || fn_w->shape[0] != mixes_n || fn_w->shape[1] != width ||
      scale->GetElementNumber() != 3 || base->GetElementNumber() != mixes_n) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC pre weight shape mismatch");
  }
  if (h_post->GetElementNumber() < tokens * hc_mult_ || h_res->GetElementNumber() < tokens * hc_mult_ * hc_mult_) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC pre mix buffers are too small");
  }
  if (tokens <= max_token_num_ && mix_h->GetElementNumber() >= tokens * mixes_n &&
      norm_buf->GetElementNumber() >= tokens) {
    output->shape = {tokens, hidden_dim_};
    // mix_h / norm_buf are shared and sized to max_step_token_num. Only
    // PreShiftForwardWithNorm shrinks their shape, and the models that call it do not
    // call this function, so the else branch below is a contract error, not a path.
    if (tokens == 0) {
      return Status();
    }
    const size_t pre_bytes = max_token_num_ * hc_mult_ * sizeof(float);
    if (kunlun_pre_scratch_bytes_ < pre_bytes) {
      // R-3 class: the previous step's kernel may still be writing this scratch and
      // the Kunlun runtime has no stream-ordered free, so drain first.
      if (kunlun_pre_scratch_ != nullptr) {
        if (xpu_wait(static_cast<XPUStream>(GetComputeStream(exec_ctx))) != 0) {
          return Status(RET_RUNTIME_FAILED, "Kunlun mHC pre scratch grow could not drain its stream");
        }
        xpu_free(kunlun_pre_scratch_);
        kunlun_pre_scratch_ = nullptr;
      }
      if (xpu_malloc(&kunlun_pre_scratch_, pre_bytes) != 0 || kunlun_pre_scratch_ == nullptr) {
        return Status(RET_RUNTIME_FAILED, "Kunlun mHC pre scratch alloc failed");
      }
      kunlun_pre_scratch_bytes_ = pre_bytes;
    }
    auto* ctx = GetXdnnCtx(context_, exec_ctx);
    const int64_t m = static_cast<int64_t>(tokens);
    const int64_t k = static_cast<int64_t>(width);
    const int64_t n = static_cast<int64_t>(mixes_n);
    auto* gemm = mix_h->GetPtr<float>();
    auto* mean = norm_buf->GetPtr<float>();
    baidu::xpu::xblas::NdScaleTensor<2, const Xbf16, const float> a;
    a.ptr = reinterpret_cast<const Xbf16*>(hidden->GetPtr<void>());
    a.shape = {m, k};
    a.stride = {k, 1};
    a.scale_block_shape = {m, k};
    a.scale_shape = {1, 1};
    a.scale_stride = {1, 1};
    baidu::xpu::xblas::NdScaleTensor<2, const float, const float> b;
    b.ptr = fn_w->GetPtr<float>();
    b.shape = {n, k};
    b.stride = {k, 1};
    b.scale_block_shape = {n, k};
    b.scale_shape = {1, 1};
    b.scale_stride = {1, 1};
    baidu::xpu::xblas::FcFusionTensor<const float> c{nullptr, nullptr, m, n, n, false};
    baidu::xpu::xblas::FcFusionTensor<float> d{gemm, nullptr, m, n, n, false};
    baidu::xpu::xblas::FcFusionDescV2<float, float, float> desc{false, true, 1.f, 0.f, nullptr};
    baidu::xpu::xblas::FcFusionEpilogueV3<float> epilogue{xdnn::Activation_t::MEAN_SQUARE_A_AUX, nullptr, nullptr,
                                                          mean};
    int rc = 0;
    {
      // One guard per kernel, the shape xsglang uses in fc_fusion_mhc.cc:129: the
      // guard covers this single fc_fusion call. The two infer_ops kernels below do
      // not read its workspace, so they run outside it.
      xdnn::ctx_guard guard(ctx);
      rc = baidu::xpu::xblas::fc_fusion(ctx, a, b, c, d, desc, epilogue);
    }
    auto* pre = static_cast<float*>(kunlun_pre_scratch_);
    if (rc == 0) {
      rc = infer_ops::fused_deepseek_v4_hc_mixes(ctx, gemm, mean, scale->GetPtr<float>(), base->GetPtr<float>(), pre,
                                                 h_post->GetPtr<float>(), h_res->GetPtr<float>(), m,
                                                 static_cast<int64_t>(hc_mult_),
                                                 static_cast<int64_t>(hc_sinkhorn_iters_), rms_norm_eps_, hc_eps_);
    }
    if (rc == 0) {
      rc = infer_ops::mhc_pre_weighted_sum<Xbf16>(
          ctx, reinterpret_cast<const Xbf16*>(hidden->GetPtr<void>()), pre,
          reinterpret_cast<Xbf16*>(output->GetPtr<void>()), m, static_cast<int64_t>(hidden_dim_),
          static_cast<int64_t>(hc_mult_), reinterpret_cast<const Xbf16*>(norm_w->GetPtr<void>()), rms_norm_eps_);
    }
    if (rc != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun mHC pre kernels failed, rc=" + std::to_string(rc));
    }
    return Status();
  }
  // Unreachable by construction: the CPU sinkhorn fallback that used to live here
  // was only reachable if a model both shrank the shared mix_h/norm_buf shape (which
  // only PreShiftForwardWithNorm does, and only for DeepSeek-V4.1) and then called
  // PreForwardWithNorm with a longer step (which V4.1 never does). The buffers are
  // per model instance, so the two never meet. Reject loudly instead of silently
  // running the whole pre on the host.
  return Status(RET_INVALID_ARGUMENT, "Kunlun mHC pre mix buffers are too small for this step");
}

template <typename T>
Status MhcLayer::PostForwardT(const Tensor& hidden, const Tensor& h_post, const Tensor& h_res, Tensor& output) {
  KLLM_CHECK(hidden.shape.size() == 2);

  const size_t token_num = hidden.shape[0];
  int ret =
      XpuMhcPostFusion<T, float>(GetXdnnCtx(context_), hidden.GetPtr<T>(), output.GetPtr<T>(), h_post.GetPtr<float>(),
                                 h_res.GetPtr<float>(), output.GetPtr<T>(), token_num, hidden_dim_, hc_mult_);
  KLLM_CHECK_WITH_INFO(ret == 0, fmt::format("MhcLayer::PostForwardT failed, ret={}, tokens={}", ret, token_num));

  output.shape = {token_num, hc_mult_ * hidden_dim_};
  output.dtype = hidden.dtype;
  return Status();
}

Status MhcLayer::ForwardPost(const Tensor* hidden, const Tensor* h_post, const Tensor* h_res, Tensor* output,
                             const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, PostForwardT, *hidden, *h_post, *h_res, *output);
}

// Down-projects the expanded residual before the lm head.
template <typename T>
Status MhcLayer::FinalForwardT(const Tensor& hidden, const Tensor& fn_w, const Tensor& scale_w, const Tensor& base_w,
                               Tensor& out, Tensor& mix_h, Tensor& norm_buf, const LayerExecContext& exec_ctx) {
  KLLM_CHECK(hidden.shape.size() == 2);

  const size_t token_num = hidden.shape[0];
  if (fn_w.shape.empty()) {
    // Models without hc_head weights average the expanded hidden states over the hc axis.
    KLLM_CHECK(hidden.shape[1] == hc_mult_ * hidden_dim_);
    int ret = XpuMhcMeanReduce<T>(GetXpuKernelCtx(context_, exec_ctx), hidden.GetPtr<T>(), out.GetPtr<T>(), token_num,
                                  hidden_dim_, hc_mult_);
    KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::FinalForwardT mean reduce failed");
  } else {
    xdnn::Context* ctx = GetXdnnCtx(context_, exec_ctx);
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

Status MhcLayer::ForwardFinal(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale, const Tensor* base,
                              Tensor* output, Tensor* mix_h, Tensor* norm_buf, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, FinalForwardT, *hidden, *fn_w, *scale, *base, *output, *mix_h, *norm_buf,
                      exec_ctx);
}

// ===================== Shifted version (DeepSeek-V4.1) =====================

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
  int ret =
      XpuMhcPreWeightedSum<T>(GetXdnnCtx(context_), residual.GetPtr<T>(), prev_pre.GetPtr<float>(), out.GetPtr<T>(),
                              token_num, hidden_dim_, hc_mult_, norm_w.GetPtr<T>(), rms_norm_eps_);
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

template <typename T>
Status MhcLayer::PostApplyWithNormShiftForwardT(const Tensor& hidden, const Tensor& prev_pre, const Tensor& h_post,
                                                const Tensor& h_res, const Tensor& norm_w, Tensor& residual,
                                                Tensor& out, const LayerExecContext& exec_ctx) {
  KLLM_CHECK(hidden.shape.size() == 2);
  const size_t token_num = hidden.shape[0];
  KLLM_CHECK(hidden.shape[1] == hidden_dim_);
  KLLM_CHECK(residual.shape.size() == 2);
  KLLM_CHECK(residual.shape[1] == hc_mult_ * hidden_dim_);
  KLLM_CHECK(prev_pre.shape.size() == 2);
  KLLM_CHECK(prev_pre.shape[1] == hc_mult_);
  KLLM_CHECK(hidden.GetPtr<void>() != residual.GetPtr<void>() && out.GetPtr<void>() != residual.GetPtr<void>());

  int ret = XpuMhcPostPreWithNorm<T>(GetXdnnCtx(context_, exec_ctx), hidden.GetPtr<T>(), residual.GetPtr<T>(),
                                     h_post.GetPtr<float>(), h_res.GetPtr<float>(), prev_pre.GetPtr<float>(),
                                     norm_w.GetPtr<T>(), out.GetPtr<T>(), token_num, hidden_dim_, rms_norm_eps_);
  KLLM_CHECK_WITH_INFO(ret == 0, "MhcLayer::PostApplyWithNormShiftForwardT failed");

  residual.shape = {token_num, hc_mult_ * hidden_dim_};
  residual.dtype = hidden.dtype;
  out.shape = {token_num, hidden_dim_};
  out.dtype = hidden.dtype;
  return Status();
}

Status MhcLayer::ForwardPostApplyWithNormShift(const Tensor* hidden, const Tensor* prev_pre, const Tensor* h_post,
                                               const Tensor* h_res, const Tensor* norm_w, Tensor* residual, Tensor* out,
                                               const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, PostApplyWithNormShiftForwardT, *hidden, *prev_pre, *h_post, *h_res, *norm_w,
                      *residual, *out, exec_ctx);
}

}  // namespace ksana_llm
