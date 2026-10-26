/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// GLM-5.3-Flash mHC on Kunlun. The model uses the non-shift path:
//   Initial  tiles the embedding across hc streams
//   Pre      RMS-scaled projection, sigmoid pre/post, sinkhorn residual mix, then RMSNorm
//   Post     hidden * post + residual @ comb
//   Final    mean over the hc axis (no hc_head weights)
// hc_mult is 4. The projection, sinkhorn and the weighted sum match
// 3rdparty/LLM_kernels/csrc/kernels/nvidia/mhc/mhc_kernel.py. The weighted sum is
// rounded to bf16 before RMSNorm, which is the rounding the fused NVIDIA kernel does.

// The shifted path (ForwardPreShift / ForwardApplyWithNormShift / ForwardApplyShift) belongs to
// DeepSeek-V4.1, not GLM. It keeps master's infer_ops-based implementation at the bottom of this
// file; GLM never reaches it.
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <xblas_legacy_api.h>

#include <infer_ops.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "utils/utils.h"

#include "device/kunlun/kunlun_device_context_impl.h"
#include "layers/mhc_layer.h"
#include "layers/kunlun/host_fp_helpers.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/mhc_kernel_wrapper.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

using kunlun_host::Fp32ToBf16Rounded;
using kunlun_host::HalfToFp32;

// xsglang's klx_mhc_pre/post is stream-ordered and does not host-sync. The two
// drains below cover infer_ops' own workspace, which this layer cannot scope; the
// pre path dropped its drain by giving each kernel its own guard. Remove one only
// with a repeated-request stability check: a missing drain shows up as token drift
// within a few hundred requests, not as a fixed wrong value. KSANA_MHC_SKIP_WAIT=1
// turns them off for latency experiments only.

Status WaitComputeStream(XPUStream stream, const char* what) {
  if (IsEnvEnabled("KSANA_MHC_SKIP_WAIT")) {
    return Status();
  }
  if (xpu_wait(stream) != 0) {
    return Status(RET_RUNTIME_FAILED, std::string(what) + " failed");
  }
  return Status();
}



using Xbf16 = ::bfloat16;

xdnn::Context* XdnnCtx(Context* context, void* stream) {
  return static_cast<xdnn::Context*>(context->device->ext->GetXdnnContext(stream));
}

}  // namespace

Status MhcLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) {
  if (parameters.size() != 5) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun MhcLayer expects 5 init parameters");
  }
  rms_norm_eps_ = std::any_cast<const float>(parameters[0]);
  hc_mult_ = std::any_cast<const uint32_t>(parameters[1]);
  hc_sinkhorn_iters_ = std::any_cast<const uint32_t>(parameters[2]);
  hc_eps_ = std::any_cast<const float>(parameters[3]);
  hidden_dim_ = std::any_cast<const uint32_t>(parameters[4]);
  max_token_num_ = runtime_config.max_step_token_num;
  if (hc_mult_ != 4) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC requires hc_mult == 4");
  }
  if (hc_sinkhorn_iters_ < 1) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC requires at least one sinkhorn iteration");
  }
  return BaseLayer::Init(parameters, runtime_config, context, rank);
}

size_t MhcLayer::GetMhcPreNumSplits(int /*token_num*/, int /*hc_hidden_dim*/) { return 1; }

Status MhcLayer::ForwardInitial(const Tensor* hidden, Tensor* output, const LayerExecContext& exec_ctx) {
  if (hidden->shape.size() != 2 || hidden->dtype != TYPE_BF16 || output->dtype != TYPE_BF16) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC initial expects bf16 [tokens, hidden]");
  }
  const size_t tokens = hidden->shape[0];
  const size_t hidden_dim = hidden->shape[1];
  if (hidden_dim != hidden_dim_) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC initial hidden width does not match init");
  }
  output->shape = {tokens, hc_mult_ * hidden_dim};
  if (tokens == 0) {
    return Status();
  }
  const int rc = xdnn::broadcast<Xbf16>(
      XdnnCtx(context_.get(), GetComputeStream(exec_ctx)), reinterpret_cast<const Xbf16*>(hidden->GetPtr<void>()),
      reinterpret_cast<Xbf16*>(output->GetPtr<void>()),
      {static_cast<int64_t>(tokens), static_cast<int64_t>(1), static_cast<int64_t>(hidden_dim)},
      {static_cast<int64_t>(tokens), static_cast<int64_t>(hc_mult_), static_cast<int64_t>(hidden_dim)});
  if (rc != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun mHC initial broadcast failed, rc=" + std::to_string(rc));
  }
  return Status();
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
  if (tokens <= max_token_num_ &&
      mix_h->GetElementNumber() >= tokens * mixes_n && norm_buf->GetElementNumber() >= tokens) {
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
    auto* ctx = XdnnCtx(context_.get(), GetComputeStream(exec_ctx));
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
      rc = infer_ops::fused_deepseek_v4_hc_mixes(
          ctx, gemm, mean, scale->GetPtr<float>(), base->GetPtr<float>(), pre, h_post->GetPtr<float>(),
          h_res->GetPtr<float>(), m, static_cast<int64_t>(hc_mult_), static_cast<int64_t>(hc_sinkhorn_iters_),
          rms_norm_eps_, hc_eps_);
    }
    if (rc == 0) {
      rc = infer_ops::mhc_pre_weighted_sum<Xbf16>(ctx, reinterpret_cast<const Xbf16*>(hidden->GetPtr<void>()), pre,
                   reinterpret_cast<Xbf16*>(output->GetPtr<void>()), m, static_cast<int64_t>(hidden_dim_),
                   static_cast<int64_t>(hc_mult_), reinterpret_cast<const Xbf16*>(norm_w->GetPtr<void>()),
                   rms_norm_eps_);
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

Status MhcLayer::ForwardPost(const Tensor* hidden, const Tensor* h_post, const Tensor* h_res, Tensor* output,
                             const LayerExecContext& exec_ctx) {
  if (hidden->dtype != TYPE_BF16 || output->dtype != TYPE_BF16 || h_post->dtype != TYPE_FP32 ||
      h_res->dtype != TYPE_FP32) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC post dtype mismatch");
  }
  const size_t tokens = hidden->shape[0];
  const size_t hidden_dim = hidden->shape[1];
  if (hidden_dim != hidden_dim_ || h_post->GetElementNumber() < tokens * hc_mult_ ||
      h_res->GetElementNumber() < tokens * hc_mult_ * hc_mult_) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC post shape mismatch");
  }
  // output is also the residual stream and may alias the destination.
  const size_t stream_elems = tokens * hc_mult_ * hidden_dim;
  if (output->GetElementNumber() < stream_elems) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC post residual buffer is too small");
  }
  {  // The linked library provides the bf16 post kernel.
    output->shape = {tokens, hc_mult_ * hidden_dim};
    if (tokens == 0) {
      return Status();
    }
    auto* ctx = XdnnCtx(context_.get(), GetComputeStream(exec_ctx));
    const int rc = infer_ops::mhc_post_fusion<Xbf16, float>(
        ctx, reinterpret_cast<const Xbf16*>(hidden->GetPtr<void>()),
        reinterpret_cast<const Xbf16*>(output->GetPtr<void>()), h_post->GetPtr<float>(), h_res->GetPtr<float>(),
        reinterpret_cast<Xbf16*>(output->GetPtr<void>()), static_cast<int64_t>(tokens),
        static_cast<int64_t>(hidden_dim), static_cast<int64_t>(hc_mult_));
    if (rc != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun mHC post fusion failed, rc=" + std::to_string(rc));
    }
    // The post kernel can still be using the context workspace after this call
    // returns. Wait before the next layer allocates from the same pool.
    {
      Status wait_status = WaitComputeStream(ctx->xpu_stream, "Kunlun mHC post xpu_wait");
      if (!wait_status.OK()) {
        return wait_status;
      }
    }
    return Status();
  }
}

Status MhcLayer::ForwardFinal(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale, const Tensor* base,
                              Tensor* output, Tensor* mix_h, Tensor* norm_buf, const LayerExecContext& exec_ctx) {
  if (hidden->dtype != TYPE_BF16 || output->dtype != TYPE_BF16) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC final expects bf16");
  }
  const size_t tokens = hidden->shape[0];
  const size_t width = hidden->shape[1];
  if (width != hc_mult_ * hidden_dim_) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun mHC final width does not match init");
  }
  // GLM constructs the final layer without hc_head weights and reduces by the mean.
  if (fn_w->shape.empty() || fn_w->GetElementNumber() == 0) {
    output->shape = {tokens, hidden_dim_};
    (void)mix_h;
    (void)norm_buf;
    if (tokens == 0) {
      return Status();
    }
    auto* ctx = XdnnCtx(context_.get(), GetComputeStream(exec_ctx));
    const int rc = xdnn::reduce_mean<Xbf16>(
        ctx, reinterpret_cast<const Xbf16*>(hidden->GetPtr<void>()),
        reinterpret_cast<Xbf16*>(output->GetPtr<void>()),
        {static_cast<int64_t>(tokens), static_cast<int64_t>(hc_mult_), static_cast<int64_t>(hidden_dim_)},
        {static_cast<int64_t>(1)});
    if (rc != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun mHC final reduce_mean failed, rc=" + std::to_string(rc));
    }
    {
      Status wait_status = WaitComputeStream(ctx->xpu_stream, "Kunlun mHC final xpu_wait");
      if (!wait_status.OK()) {
        return wait_status;
      }
    }
    return Status();
  }
  (void)scale;
  (void)base;
  return Status(RET_INVALID_ARGUMENT, "Kunlun mHC final with hc_head weights is not the GLM path");
}

// ===================== Shifted version (DeepSeek-V4.1, not GLM) =====================
//
// Composed from the infer_ops primitives in kernels/kunlun/mhc_kernel_wrapper.cpp, mirroring the
// nvidia counterpart in layers/nvidia/mhc_layer.cpp. GLM-5.3-Flash uses only the non-shift methods
// above, so nothing below is on the GLM numerical path.

// Returns the XDNN context bound to the primary compute stream.
static xdnn::Context* GetXdnnCtx(const std::shared_ptr<Context>& context) {
  return static_cast<xdnn::Context*>(
      context->device->ext->GetXdnnContext(context->device->GetPrimaryComputeStream().Get()));
}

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
