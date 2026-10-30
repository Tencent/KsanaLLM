/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/matmul_layer.h"

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "configure/environment.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "utils/logger.h"
#include "utils/singleton.h"
#include "utils/utils.h"

namespace ksana_llm {

namespace {

bool UseFastBfp16Fc() { return IsEnvEnabled("USE_FAST_BFP16_FC") || IsEnvEnabled("KSANA_USE_FAST_BFP16_FC"); }

}  // namespace

Status MatMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                         std::shared_ptr<Context> context, int rank) {
  context_ = context;
  rank_ = rank;
  inter_data_type_ = runtime_config.inter_data_type;
  use_fast_bfp16_fc_ = (runtime_config.use_fast_bfp16_fc || UseFastBfp16Fc()) && inter_data_type_ == TYPE_BF16;
  if (use_fast_bfp16_fc_) {
    size_t max_k = 32768;
    auto base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
    if (base_cfg != nullptr) {
      max_k = std::max(static_cast<size_t>(base_cfg->hidden_units), static_cast<size_t>(base_cfg->inter_size));
      if (max_k == 0) {
        max_k = 32768;
      }
    }
    const size_t max_m = std::max(runtime_config.max_step_token_num, static_cast<size_t>(1));
    workspace_bytes_ = max_m * max_k * sizeof(uint16_t) + max_m * sizeof(float);
    static bool logged = false;
    if (!logged) {
      logged = true;
      KLLM_LOG_INFO << "MatMulLayer USE_FAST_BFP16_FC: xbfloat16 + init_te_per_token GEMM, workspace="
                    << workspace_bytes_ << " max_m=" << max_m << " max_k=" << max_k;
    }
  }
  return Status();
}

size_t MatMulLayer::GetWorkspaceSize() { return workspace_bytes_; }

Status MatMulLayer::Forward(const Tensor* input, const Tensor* weight, Tensor* output,
                            const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *input, *weight, *output, exec_ctx);
}

template <typename T>
Status MatMulLayer::ForwardT(const Tensor& input, const Tensor& weight, Tensor& output,
                             const LayerExecContext& exec_ctx) {
  // Kunlun XPU: weight 保持原始 [n, k] 布局（跳过 Permute2D），通过 w_trans=true
  // 告诉 xBLAS 内层 k 维归约时 weight 访问 stride=1。这与 xSGLang I28Args 的
  // weight 转置优化对齐——xSGLang 在 process_weights_after_loading 中做
  // layer.weight = layer.weight.t() 后，xBLAS 以 trans_b=true 方式访问 weight。
  //
  // input: x [m, k]
  // weight: w [n, k] (HF 原始布局，未经 Permute2D)
  // output: y [m, n]
  xdnn::Context* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));

  int64_t m = static_cast<int64_t>(input.shape[0]);
  int64_t k = static_cast<int64_t>(input.shape[1]);
  int64_t n = static_cast<int64_t>(weight.shape[0]);  // w is [n, k], so n = dim 0

  // SwiGLU 折进 epilogue 时输出只写一半（见 MatMulBaseLayer::SetSwigluEpilogue）。
  if (swiglu_epilogue_ && (n % 2) != 0) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("MatMulLayer swiglu epilogue requires even n, got n={}", n));
  }
  const int64_t n_out = swiglu_epilogue_ ? (n / 2) : n;

  const T* x = input.GetPtr<T>();
  const T* w = weight.GetPtr<T>();

  // Unconverted weights can produce FP32 directly. Rewritten XB weights must
  // keep using the fast BF16 GEMM and cast its result back to FP32 below.
  if (output.dtype == TYPE_FP32 && !weight_converted_) {
    int ret = XpuFcFusion<T, T, float>(xctx, x, w, output.GetPtr<float>(), m, n, k,
                                       /*x_trans=*/false, /*w_trans=*/true,
                                       /*x_maxptr=*/nullptr, /*w_maxptr=*/nullptr, /*y_maxptr=*/nullptr);
    if (ret != 0) {
      return Status(RET_RUNTIME_FAILED, fmt::format("XpuFcFusion FP32 output failed ret={}", ret));
    }
    output.shape = {static_cast<size_t>(m), static_cast<size_t>(n)};
    return Status();
  }

  const bool fp32_out = std::is_same_v<T, bfloat16> && output.dtype == TYPE_FP32;
  T* y = output.GetPtr<T>();
  if (fp32_out) {
    const size_t count = static_cast<size_t>(m) * static_cast<size_t>(n);
    if (fp32_out_bf16_.GetElementNumber() < count) {
      // A previous asynchronous GEMM/cast may still use the old scratch buffer.
      if (fp32_out_bf16_.GetElementNumber() > 0) {
        StreamSynchronize(context_->device->GetPrimaryComputeStream());
      }
      fp32_out_bf16_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {count});
    }
    y = fp32_out_bf16_.GetPtr<T>();
  }
  auto finish = [&]() -> Status {
    output.shape = {static_cast<size_t>(m), static_cast<size_t>(n_out)};
    if (fp32_out) {
      auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(
          context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));
      const int ret = XpuCast<T, float>(xpuctx, y, output.GetPtr<float>(), m * n_out);
      if (ret != 0) {
        return Status(RET_RUNTIME_FAILED, fmt::format("XpuCast bf16->fp32 failed ret={}", ret));
      }
    } else {
      output.dtype = input.dtype;
    }
    return Status();
  };

  if constexpr (std::is_same_v<T, bfloat16>) {
    if (use_fast_bfp16_fc_) {
      if (!weight_converted_) {
        // In-place TE rewrite, same as xsglang. Init has no weight pointer; 14B Linear is not tied.
        const int64_t ncluster = std::max(xctx->ncluster(), 1);
        findmax_ws_.ReallocateMemory(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(ncluster)});
        weight_scale_.ReallocateMemory(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1});
        int cret = XpuInitTeWeight(xctx, w, const_cast<void*>(static_cast<const void*>(w)),
                                   weight_scale_.GetPtr<float>(), findmax_ws_.GetPtr<float>(), ncluster, n * k);
        if (cret != 0) {
          return Status(RET_RUNTIME_FAILED, fmt::format("XpuInitTeWeight failed ret={}", cret));
        }
        weight_converted_ = true;
      }
      const size_t need_ws =
          static_cast<size_t>(m) * static_cast<size_t>(k) * 2 + static_cast<size_t>(m) * sizeof(float);
      if (workspace_buffer_ == nullptr || workspace_buffer_->GetTotalBytes() < need_ws) {
        return Status(RET_RUNTIME_FAILED, "fast bfp16 fc workspace too small");
      }
      uint8_t* ws = workspace_buffer_->GetPtr<uint8_t>();
      void* a_xbf16 = ws;
      float* a_scale = reinterpret_cast<float*>(ws + static_cast<size_t>(m) * k * sizeof(uint16_t));
      int pret = XpuInitTePerToken(xctx, x, a_xbf16, a_scale, m, k);
      if (pret != 0) {
        return Status(RET_RUNTIME_FAILED, fmt::format("XpuInitTePerToken failed ret={}", pret));
      }
      int ret = swiglu_epilogue_
                    ? XpuFcFusionXbf16Swiglu(xctx, a_xbf16, a_scale, w, weight_scale_.GetPtr<float>(), y, m, n, k)
                    : XpuFcFusionXbf16(xctx, a_xbf16, a_scale, w, weight_scale_.GetPtr<float>(), y, m, n, k);
      if (ret != 0) {
        return Status(RET_RUNTIME_FAILED, fmt::format("XpuFcFusionXbf16 failed ret={}", ret));
      }
      return finish();
    }
  }

  // w_trans=true: xBLAS 将 weight 视为 [n,k] 的转置 → 逻辑 [k,n]，
  // 内层沿 k 维归约时 weight 的访存 stride=1（因为 weight 在内存中是 [n,k] 行主序，k 维是内层维）。
  // 这与 xSGLang 的 I28Args 优化一致。
  //
  // ⚠ swiglu_epilogue_ 只可能在 fast-bfp16 分支成立（见 MatMulLayer::SetSwigluEpilogue）：
  //   IEEE bf16/fp16 的 SWISH_GLU epilogue 本平台不支持。若该不变量被打破，这里必须
  //   报错 —— n_out 已按半宽算过，继续下去会静默产出错误形状。
  if (swiglu_epilogue_) {
    return Status(RET_RUNTIME_FAILED,
                  "MatMulLayer: the SwiGLU epilogue is only supported on the fast-bfp16 (xbf16) path.");
  }
  int ret = XpuFcFusion<T, T, T>(xctx, x, w, y, m, n, k,
                                 /*x_trans=*/false, /*w_trans=*/true,
                                 /*x_maxptr=*/nullptr, /*w_maxptr=*/nullptr, /*y_maxptr=*/nullptr);
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED, "XpuFcFusion failed in MatMulLayer.");
  }
  return finish();
}

}  // namespace ksana_llm
