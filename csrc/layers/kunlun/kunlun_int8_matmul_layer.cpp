/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/kunlun_int8_matmul_layer.h"

#include <algorithm>
#include <cstdint>

#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/moe_kernel_wrapper.h"
#include "kernels/kunlun/quant_gemm_wrapper.h"
#include "layers/layer_workspace_manager.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

template <typename T>
int QuantizeActivation(xdnn::Context* ctx, const Tensor& input, int8_t* output, float* scales, int64_t m, int64_t k,
                       float swiglu_limit) {
  return input.shape[1] == 2 * static_cast<size_t>(k)
             ? XpuSiluAndMulQuantUnt<T>(ctx, input.GetPtr<T>(), output, scales, m, 2 * k, m,
                                        /*recv_counts=*/nullptr, swiglu_limit)
             : XpuPerTokenQuantInt8<T>(ctx, input.GetPtr<T>(), output, scales, m, k);
}

}  // namespace

Status KunlunInt8MatMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                   std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(BaseLayer::Init(parameters, runtime_config, context, rank));
  // The factory prepends the weight's K to Linear's [skip_quant, swiglu_limit].
  KLLM_CHECK_WITH_INFO(!parameters.empty(), "KunlunInt8MatMulLayer requires the weight's input dimension");
  k_ = std::any_cast<size_t>(parameters[0]);
  KLLM_CHECK_WITH_INFO(k_ > 0, "KunlunInt8MatMulLayer requires a positive input dimension");
  max_m_ = std::max(runtime_config.max_step_token_num, size_t{1});
  skip_quant_ = parameters.size() > 1 && std::any_cast<bool>(parameters[1]);
  swiglu_limit_ = parameters.size() > 2 ? std::any_cast<float>(parameters[2]) : 0.f;
  // A fixed aligned offset keeps the shared layout stable as token counts change.
  constexpr size_t kAlignment = 64;
  scale_offset_ = (max_m_ * k_ + kAlignment - 1) / kAlignment * kAlignment;
  KLLM_LOG_INFO << "KunlunInt8MatMulLayer initialized.";
  return Status();
}

size_t KunlunInt8MatMulLayer::GetWorkspaceSize() { return scale_offset_ + max_m_ * sizeof(float); }

std::shared_ptr<Tensor> KunlunInt8MatMulLayer::GetQuantWorkspace(const LayerExecContext& exec_ctx) {
  return exec_ctx.HasWorkspaceOverride() ? exec_ctx.workspace_mgr->GetWorkspace(GetWorkspaceSize()) : workspace_buffer_;
}

Status KunlunInt8MatMulLayer::GetQuantizedInput(size_t rows, Tensor& quantized, Tensor& scales,
                                                const LayerExecContext& exec_ctx) {
  if (rows > max_m_) return Status(RET_INVALID_ARGUMENT, "Quantized input exceeds the configured token capacity");
  auto workspace = GetQuantWorkspace(exec_ctx);
  if (!workspace || workspace->GetTotalBytes() < GetWorkspaceSize()) {
    return Status(RET_INVALID_ARGUMENT, "Quantized input workspace is not bound or is too small");
  }
  quantized = workspace->GetView({rows, k_});
  quantized.dtype = TYPE_INT8;
  scales = workspace->GetView({rows, 1}, scale_offset_);
  scales.dtype = TYPE_FP32;
  return Status();
}

Status KunlunInt8MatMulLayer::QuantizeInput(const Tensor& input, Tensor& quantized, Tensor& scales,
                                            const LayerExecContext& exec_ctx) {
  if (input.dtype != TYPE_BF16 && input.dtype != TYPE_FP16) {
    return Status(RET_INVALID_ARGUMENT, "KunlunInt8MatMulLayer: input must be bf16 or fp16");
  }
  KLLM_CHECK_WITH_INFO(
      input.shape.size() == 2 && (input.shape[1] == k_ || input.shape[1] == 2 * k_) && input.shape[0] <= max_m_,
      "KunlunInt8MatMulLayer: quantization input exceeds the configured workspace");
  const size_t m = input.shape[0];
  STATUS_CHECK_RETURN(GetQuantizedInput(m, quantized, scales, exec_ctx));
  if (m == 0) return Status();
  auto* ctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(GetComputeStream(exec_ctx)));
  const int ret = input.dtype == TYPE_FP16 ? QuantizeActivation<float16>(ctx, input, quantized.GetPtr<int8_t>(),
                                                                         scales.GetPtr<float>(), m, k_, swiglu_limit_)
                                           : QuantizeActivation<bfloat16>(ctx, input, quantized.GetPtr<int8_t>(),
                                                                          scales.GetPtr<float>(), m, k_, swiglu_limit_);
  return ret != 0 ? Status(RET_RUNTIME_FAILED, fmt::format("Activation quantization failed: {}", ret)) : Status();
}

Status KunlunInt8MatMulLayer::Forward(const Tensor* input, const Tensor* weight, Tensor* output,
                                      const LayerExecContext& exec_ctx) {
  if (input->dtype != TYPE_BF16 && input->dtype != TYPE_FP16 && !(skip_quant_ && input->dtype == TYPE_INT8)) {
    return Status(RET_INVALID_ARGUMENT,
                  "KunlunInt8MatMulLayer: input must be bf16 or fp16, or int8 when skip_quant is enabled");
  }
  // The model dtype selects the GEMM output; quantization reads the actual input dtype.
  DISPATCH_BY_2_DTYPE(inter_data_type_, ForwardT, *input, *weight, *output, exec_ctx);
}

template <typename T>
Status KunlunInt8MatMulLayer::ForwardT(const Tensor& input, const Tensor& weight, Tensor& output,
                                       const LayerExecContext& exec_ctx) {
  // Input convention (from Linear::Forward):
  //   input: x [m, k], or fused gate/up [m, 2*k] before SwiGLU quantization.
  //   weight: w [n, k] (int8) — weight (trans_b=true, 物理 shape [N, K])
  //           weight.weight_scales → Tensor* pointing to scale [n] (fp32, per-channel)
  // Output:
  //   output: y [m, n] (bf16/fp16)

  KLLM_CHECK_WITH_INFO(weight.weight_scales != nullptr,
                       "KunlunInt8MatMulLayer: weight tensor must have weight_scales bound");
  KLLM_CHECK_WITH_INFO(input.shape.size() == 2 && weight.shape.size() == 2 &&
                           (input.shape[1] == k_ || (!skip_quant_ && input.shape[1] == 2 * k_)) &&
                           weight.shape[1] == k_ && input.shape[0] <= max_m_,
                       "KunlunInt8MatMulLayer: input/weight dimensions exceed the configured workspace");

  xdnn::Context* xctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(GetComputeStream(exec_ctx)));

  int64_t m = static_cast<int64_t>(input.shape[0]);
  int64_t k = static_cast<int64_t>(k_);
  int64_t n = static_cast<int64_t>(weight.shape[0]);

  // weight_scales 是**借用指针**（Linear 持有权重时会自持一份拷贝，见 modules/basic/linear.cpp）。
  // 这里再校验一次 dtype / 长度：scale 与输出通道数不一致时，XpuInt8ScaledMM 仍会按 n 个
  // scale 去读，读到的东西无意义且不会报错。
  KLLM_CHECK_WITH_INFO(
      weight.weight_scales->dtype == TYPE_FP32 && weight.weight_scales->GetElementNumber() == static_cast<size_t>(n),
      fmt::format("KunlunInt8MatMulLayer: weight_scales must be fp32 with one value per output channel; "
                  "got dtype={} elems={} for n={}",
                  static_cast<int>(weight.weight_scales->dtype), weight.weight_scales->GetElementNumber(), n));

  if (m == 0) {
    output.shape = {0, static_cast<size_t>(n)};
    output.dtype = inter_data_type_;
    return Status();
  }

  auto workspace = GetQuantWorkspace(exec_ctx);
  if (!workspace || workspace->GetTotalBytes() < GetWorkspaceSize()) {
    return Status(RET_INVALID_ARGUMENT, "Quantized input workspace is not bound or is too small");
  }
  int8_t* x_int8 = workspace->GetPtr<int8_t>();
  float* scale_x = reinterpret_cast<float*>(workspace->GetPtr<uint8_t>() + scale_offset_);
  if (skip_quant_ && input.dtype == TYPE_INT8) {
    // Explicit quantized views can start at a decode tail. Consume that view,
    // and advance activation scales by the SAME token offset. A mismatched
    // workspace must fail instead of silently consuming another layer's data.
    const uintptr_t base = reinterpret_cast<uintptr_t>(x_int8);
    const uintptr_t address = reinterpret_cast<uintptr_t>(input.GetPtr<int8_t>());
    if (address < base) return Status(RET_INVALID_ARGUMENT, "INT8 input is outside the quantization workspace");
    const size_t byte_offset = address - base;
    if (byte_offset % k_ != 0 || byte_offset / k_ > max_m_ - static_cast<size_t>(m)) {
      return Status(RET_INVALID_ARGUMENT, "INT8 input view exceeds the quantization workspace row range");
    }
    x_int8 = input.GetPtr<int8_t>();
    scale_x += byte_offset / k_;
  }
  if (!skip_quant_) {
    const int ret = input.dtype == TYPE_FP16
                        ? QuantizeActivation<float16>(xctx, input, x_int8, scale_x, m, k, swiglu_limit_)
                        : QuantizeActivation<bfloat16>(xctx, input, x_int8, scale_x, m, k, swiglu_limit_);
    if (ret != 0) {
      return Status(RET_RUNTIME_FAILED,
                    fmt::format("KunlunInt8MatMulLayer: activation quantization failed, ret={}", ret));
    }
  }
  const int ret = XpuInt8ScaledMMPreQuantized<T>(xctx, x_int8, weight.GetPtr<int8_t>(), scale_x,
                                                 weight.weight_scales->GetPtr<float>(), output.GetPtr<T>(), m, n, k,
                                                 /*bias=*/nullptr);
  if (ret != 0) {
    return Status(
        RET_RUNTIME_FAILED,
        fmt::format("KunlunInt8MatMulLayer: pre-quantized GEMM failed, ret={} (m={}, n={}, k={})", ret, m, n, k));
  }

  output.shape = {static_cast<size_t>(m), static_cast<size_t>(n)};
  output.dtype = inter_data_type_;
  return Status();
}

}  // namespace ksana_llm
