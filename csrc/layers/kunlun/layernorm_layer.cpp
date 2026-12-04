/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/layernorm_layer.h"
#include "device/kunlun/kunlun_device_context_impl.h"

#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/rms_norm_quant_launcher.h"

namespace ksana_llm {

Status LayernormLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                            std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  size_t parameter_index = 0;
  rms_norm_eps_ = std::any_cast<const float>(parameters[parameter_index++]);
  KLLM_LOG_DEBUG << fmt::format("rms_norm_eps {}", rms_norm_eps_);

  if (parameter_index + 2 == parameters.size()) {
    // Optional: num_heads and head_dim for per-head no-weight RMSNorm
    num_heads_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
    head_dim_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  } else if (parameter_index + 1 == parameters.size()) {
    // Optional: norm_type. Must be honored so a weight-only (bias-less) LayerNorm is still centered
    // (mean-subtracted); otherwise it silently degrades to RMSNorm. Presence of bias is NOT a valid
    // proxy for the norm type — GPT-style LayerNorm has weight but no bias yet still subtracts mean.
    norm_type_ = std::any_cast<const NormType>(parameters[parameter_index++]);
  }

  return Status();
}

template <typename T>
Status LayernormLayer::ForwardNoWeightT(const Tensor& input, Tensor& output) {
  // No-weight per-head RMSNorm is not implemented on the Kunlun XPU backend.
  return Status(RET_RUNTIME_FAILED, "No-weight per-head RMSNorm not supported in LayernormLayer on Kunlun.");
}

template <typename T>
Status LayernormLayer::ForwardWeightT(const Tensor& input, const Tensor& weight, Tensor& output, const Tensor* bias) {
  // input:  [token_num, hidden_size]
  // weight: [hidden_size]
  // bias:   [hidden_size] (optional; nullptr for RMSNorm)
  // output: [token_num, hidden_size]
  namespace xpukernel = xpytorch::xpu::api;
  void* stream = context_->device->GetPrimaryComputeStream().Get();
  xdnn::Context* xctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream));
  auto* xpuctx = static_cast<xpukernel::Context*>(context_->device->ext->GetXpuKernelContext(stream));

  const T* input_ptr = input.GetPtr<T>();
  T* output_ptr = output.GetPtr<T>();
  // Norm affine weights are stored in native 16-bit (TW=T) after the 16-bit-norm optimization;
  // the kernel reads them as T directly — no fp32 cast on load, no GetPtr<float>() here.
  const T* scale = weight.GetPtr<T>();
  int64_t m = static_cast<int64_t>(input.shape[0]);
  int64_t n = static_cast<int64_t>(input.shape[1]);

  if (norm_type_ == NormType::LAYERNORM) {
    // LayerNorm (mean-subtracted). bias is optional: GPT-style LayerNorm has weight but no bias.
    const T* bias_ptr = (bias != nullptr) ? bias->GetPtr<T>() : nullptr;
    int ret = XpuLayerNorm<T, T>(xpuctx, input_ptr, output_ptr, m, n, rms_norm_eps_, scale, bias_ptr,
                                 /*mean=*/nullptr, /*var=*/nullptr);
    if (ret != 0) {
      return Status(RET_RUNTIME_FAILED, "XpuLayerNorm failed in LayernormLayer.");
    }
  } else if (norm_type_ == NormType::RMSNORM) {
    // RMS Norm (no mean subtraction, no bias)
    int ret = XpuRmsLayerNorm<T, T, T>(xctx, input_ptr, output_ptr, m, n, rms_norm_eps_, scale,
                                       /*bias=*/nullptr, /*var=*/nullptr);
    if (ret != 0) {
      return Status(RET_RUNTIME_FAILED, "XpuRmsLayerNorm failed in LayernormLayer.");
    }
  } else {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("Unsupported norm_type in LayernormLayer: {}", static_cast<int>(norm_type_)));
  }

  output.shape = input.shape;
  output.dtype = input.dtype;
  return Status();
}

template <typename T>
Status LayernormLayer::ForwardParallelT(const Tensor& in1, const Tensor& w1, const Tensor& in2, const Tensor& w2,
                                        Tensor& out1, Tensor& out2, int stride1, int stride2) {
  // Two RMSNorms over the two halves of one fused projection - each input row starts inside
  // a wider row (`stride` elements) while both outputs are written contiguously.
  if (norm_type_ != NormType::RMSNORM) {
    return Status(RET_RUNTIME_FAILED, "Parallel LayerNorm is not supported in LayernormLayer on Kunlun.");
  }
  void* stream = context_->device->GetPrimaryComputeStream().Get();
  xdnn::Context* xctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream));

  const int64_t m = static_cast<int64_t>(in1.shape[0]);
  const int64_t n1 = static_cast<int64_t>(in1.shape[1]);
  const int64_t n2 = static_cast<int64_t>(in2.shape[1]);
  const int64_t in_stride1 = stride1 > 0 ? stride1 : n1;
  const int64_t in_stride2 = stride2 > 0 ? stride2 : n2;

  int ret =
      XpuFusedQKvRmsNorm<T, T>(xctx, in1.GetPtr<T>(), in_stride1, out1.GetPtr<T>(), n1, in2.GetPtr<T>(), in_stride2,
                               out2.GetPtr<T>(), n2, m, n1, n2, rms_norm_eps_, w1.GetPtr<T>(), w2.GetPtr<T>());
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED, "XpuFusedQKvRmsNorm failed in LayernormLayer.");
  }

  out1.shape = in1.shape;
  out1.dtype = in1.dtype;
  out2.shape = in2.shape;
  out2.dtype = in2.dtype;
  return Status();
}

Status LayernormLayer::Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardNoWeightT, *input, *output);
}

Status LayernormLayer::Forward(const Tensor* input, const Tensor* weight, Tensor* output, const Tensor* bias,
                               const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardWeightT, *input, *weight, *output, bias);
}

Status LayernormLayer::Forward(const Tensor* input1, const Tensor* weight1, const Tensor* input2, const Tensor* weight2,
                               Tensor* output1, Tensor* output2, int stride1, int stride2,
                               const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardParallelT, *input1, *weight1, *input2, *weight2, *output1, *output2,
                      stride1, stride2);
}

Status LayernormLayer::ForwardQuantized(const Tensor* input, const Tensor* weight, Tensor* quantized, Tensor* scales,
                                        const LayerExecContext& exec_ctx) {
  if (norm_type_ != NormType::RMSNORM) {
    return Status(RET_RUNTIME_FAILED, "Quantized fusion requires RMSNorm in LayernormLayer on Kunlun.");
  }
  auto* ctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(GetComputeStream(exec_ctx)));
  const int ret = launch_rms_norm_quant(input->GetPtr<bfloat16>(), weight->GetPtr<bfloat16>(),
                                        quantized->GetPtr<int8_t>(), scales->GetPtr<float>(), input->shape[0],
                                        input->shape[1], rms_norm_eps_, ctx->ncluster(), ctx->xpu_stream);
  return ret == 0 ? Status() : Status(RET_RUNTIME_FAILED, fmt::format("launch_rms_norm_quant failed: {}", ret));
}

}  // namespace ksana_llm
