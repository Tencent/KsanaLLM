/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/silu_mul_layer.h"

#include <cstring>
#include <limits>
#include <type_traits>

#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/moe_kernel_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"

namespace ksana_llm {
namespace {

using kunlun_host::Fp32ToBf16Rounded;
using kunlun_host::MakeSwigluLimits;

}  // namespace

Status SiluMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                          std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  swiglu_limit_ = parameters.empty() ? 0.f : std::any_cast<float>(parameters[0]);
  return Status();
}

template <typename T>
Status SiluMulLayer::ForwardFusedT(const Tensor& fused_gate_up, Tensor& output, const LayerExecContext& exec_ctx) {
  void* stream = context_->device->GetPrimaryComputeStream().Get();
  xdnn::Context* xctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream));

  // Row-based split: fused_gate_up [m, 2*n] -> output [m, n]
  // Splits input into left/right halves, output = silu(left) * right
  int64_t m = static_cast<int64_t>(fused_gate_up.shape[0]);
  int64_t n = static_cast<int64_t>(fused_gate_up.shape[1]) / 2;

  T* input = fused_gate_up.GetPtr<T>();
  T* out = output.GetPtr<T>();

  // swiglu_limit is the reference activation limit: silu(min(gate, limit)) *
  // clamp(up, -limit, limit) (xsglang activation.py::forward_native, and the
  // limit_mode=1 contract documented in the library header). Clamping the whole
  // [m, 2*n] block to [-limit, limit] would also raise gate from below, which is
  // a different function. The library entry applies the reference form directly.
  int ret = 0;
  if (swiglu_limit_ > 0.f) {
    ret = XpuSwiglu<T>(xctx, input, out, m, n, swiglu_limit_, /*limit_mode=*/1);
  } else {
    ret = XpuRowBasedSiluMul<T>(xctx, input, out, m, n);
  }
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED, "SiluMul kernel failed in SiluMulLayer.");
  }

  output.shape = fused_gate_up.shape;
  output.shape[1] = static_cast<size_t>(n);
  output.dtype = fused_gate_up.dtype;
  return Status();
}

template <typename T>
Status SiluMulLayer::ForwardSplitT(const Tensor& gate, const Tensor& up, Tensor& output,
                                   const LayerExecContext& exec_ctx) {
  namespace xpukernel = xpytorch::xpu::api;
  void* stream = context_->device->GetPrimaryComputeStream().Get();
  auto* xpuctx = static_cast<xpukernel::Context*>(context_->device->ext->GetXpuKernelContext(stream));

  // Two-input mode: output = silu(gate) * up
  int64_t m = static_cast<int64_t>(gate.shape[0]);
  int64_t n = static_cast<int64_t>(gate.shape[1]);

  T* input = gate.GetPtr<T>();
  T* up_ptr = up.GetPtr<T>();
  T* out = output.GetPtr<T>();

  if (swiglu_limit_ > 0.f) {
    T lim{};
    T nlim{};
    if (MakeSwigluLimits<T>(swiglu_limit_, &lim, &nlim)) {
      // Same contract as the fused path: gate is clamped with a max only, so an
      // unbounded lower bound keeps its sign, while up is clamped on both sides.
      T lowest{};
      if constexpr (std::is_same_v<T, float>) {
        lowest = -std::numeric_limits<float>::infinity();
      } else if constexpr (std::is_same_v<T, bfloat16>) {
        lowest = Fp32ToBf16Rounded(-std::numeric_limits<float>::infinity());
      }
      if (XpuClamp<T>(xpuctx, input, input, m * n, lowest, lim) != 0 ||
          XpuClamp<T>(xpuctx, up_ptr, up_ptr, m * n, nlim, lim) != 0) {
        return Status(RET_RUNTIME_FAILED, "SiluMul swiglu_limit clamp failed in SiluMulLayer.");
      }
    }
  }

  int ret = XpuSiluMul<T>(xpuctx, input, up_ptr, out, m, n);
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED, "SiluMul kernel failed in SiluMulLayer.");
  }

  output.shape = gate.shape;
  output.dtype = gate.dtype;
  return Status();
}

Status SiluMulLayer::Forward(const Tensor* fused_gate_up, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardFusedT, *fused_gate_up, *output, exec_ctx);
}

Status SiluMulLayer::Forward(const Tensor* gate, const Tensor* up, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardSplitT, *gate, *up, *output, exec_ctx);
}

}  // namespace ksana_llm
