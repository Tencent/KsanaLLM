/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

// 载入期的权重 INT8 量化（W8A8 的 W 侧）。**昆仑专用**（全部内容在 `ENABLE_KUNLUN` 内，
// 走 xblas/infer_ops 的 quant2d）。header-only：只有模板与 inline 分发，无新增 TU。
//
// 把 fp16/bf16 权重**原地**换成 INT8 形式，并把 `weight_scales` 绑到一个新建的 fp32 张量
// （每个输出通道一个 scale）。权重按 [rows, cols] 看待（rows = 所有前导维的乘积，cols = 最后一维），
// 所以 3D 的融合专家权重 [E, n, k] 与 2D 的投影权重 [n, k] 都覆盖。
//
// 为什么是「每输出行一个 scale」：xblas scale_b_mode=2（MoE）与 XpuInt8ScaledMM 的 scale_w
// 都要求这个形状，而通过 `weight_scales` 绑定也是 KunlunInt8MatMulLayer 既有的输入契约
// （见 csrc/layers/kunlun/kunlun_int8_matmul_layer.cpp 顶部的 Input convention）。
//
// 消费方无需改动：MatMulLayerFactory::AutoCreateLayer 只要看到权重张量是
// (TYPE_INT8 且 weight_scales != nullptr) 就把该 Linear 路由到 KunlunInt8MatMulLayer
// （csrc/layers/matmul_layer_factory.cpp:135-140），激活侧由 kernel 内做 per-token 动态量化。

#include <fmt/format.h>

#include <memory>
#include <string>
#include <unordered_map>

#include "configure/context.h"    // ksana_llm::Context
#include "device/device_types.h"  // float16 / bfloat16
#include "utils/status.h"
#include "utils/tensor.h"

#ifdef ENABLE_KUNLUN
#  include "device/kunlun/kunlun_device_context_impl.h"
#  include "kernels/kunlun/quant_gemm_wrapper.h"
#  include "models/base/host_weight_utils.h"
#endif

namespace ksana_llm {

#ifdef ENABLE_KUNLUN

// 取 xdnn context（op 入队用的 stream 由它携带；权重加载统一走 memory-manage stream）。
// 逐环校验再解引用，任何一环为空都返回 Status，不继续进量化 kernel。
inline Status GetInt8QuantXdnnContext(const std::shared_ptr<Context>& context, xdnn::Context** out_ctx) {
  if (context == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "int8 quant: context is null.");
  }
  if (context->device == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "int8 quant: context->device is null.");
  }
  if (context->device->ext == nullptr) {
    return Status(RET_RUNTIME_FAILED, "int8 quant: device extension (context->device->ext) is not initialized.");
  }
  auto* ctx =
      static_cast<xdnn::Context*>(context->device->ext->GetXdnnContext(context->device->GetMemoryManageStream().Get()));
  if (ctx == nullptr) {
    return Status(RET_RUNTIME_FAILED, "int8 quant: device extension returned a null xdnn context.");
  }
  *out_ctx = ctx;
  return Status();
}

// 单权重量化。`weight_name` 不存在时是 no-op（调用方可以无条件按层遍历）。
// scale 张量以 `{weight_name}.int8_scale` 存回 map，`weight.weight_scales` 指向该节点 ——
// 这是**借用指针**，只保证"到取权重为止"有效：消费端（Linear::Linear）在拷出权重时会再拷
// 一份自持的 scale（见 modules/basic/linear.cpp），此后不再依赖这个 map 的存活。
// 直接按 Tensor 值传递权重而不经过 Linear 的路径，仍需自行保证 scale 的生命周期。
template <typename T>
Status QuantizeWeightToInt8(std::shared_ptr<Context> context, std::unordered_map<std::string, Tensor>& weights,
                            const std::string& weight_name) {
  auto it = weights.find(weight_name);
  if (it == weights.end()) {
    return Status();
  }
  Tensor& weight = it->second;
  if (weight.shape.size() < 2) {
    return Status(RET_INVALID_ARGUMENT, fmt::format("int8 quant: weight {} is not at least 2D", weight_name));
  }

  int64_t rows = 1;
  for (size_t i = 0; i + 1 < weight.shape.size(); ++i) {
    rows *= static_cast<int64_t>(weight.shape[i]);
  }
  const int64_t cols = static_cast<int64_t>(weight.shape.back());  // k: contraction dim

  // 先取并校验 ctx，再建张量：失败时不把半成品（`{name}.int8_scale`）留在 weights 里。
  xdnn::Context* ctx = nullptr;
  STATUS_CHECK_RETURN(GetInt8QuantXdnnContext(context, &ctx));

  Tensor int8_weight(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, weight.shape);
  const std::string scale_name = weight_name + ".int8_scale";
  weights[scale_name] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(rows)});

  // Load host weights after the persistent destinations, leaving the source at the top of the XPU stack.
  auto& stream = context->device->GetMemoryManageStream();
  Tensor source = weight;
  if (weight.location == MemoryLocation::LOCATION_HOST) {
    STATUS_CHECK_RETURN(LoadHostWeight(weight, source, stream));
  }
  const int ret = XpuPerTokenQuantInt8<T>(ctx, source.GetPtr<T>(), int8_weight.GetPtr<int8_t>(),
                                          weights[scale_name].GetPtr<float>(), rows, cols);
  StreamSynchronize(stream);
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("int8 quant of {} failed (ret={}, rows={}, cols={})", weight_name, ret, rows, cols));
  }

  weight = int8_weight;
  weight.weight_scales = &weights[scale_name];
  KLLM_LOG_INFO << "int8 quant: quantized " << weight_name << " [" << rows << ", " << cols
                << "] with per-channel scales at " << scale_name;
  return Status();
}

// 按存储 dtype 分发；不支持的 dtype 报错（不要静默跳过 —— 调用方以为量化成功了）。
inline Status QuantizeWeightToInt8(std::shared_ptr<Context> context, std::unordered_map<std::string, Tensor>& weights,
                                   const std::string& weight_name) {
  auto it = weights.find(weight_name);
  if (it == weights.end()) return Status();
  if (it->second.dtype == TYPE_FP16) {
    return QuantizeWeightToInt8<float16>(context, weights, weight_name);
  }
  if (it->second.dtype == TYPE_BF16) {
    return QuantizeWeightToInt8<bfloat16>(context, weights, weight_name);
  }
  return Status(RET_INVALID_ARGUMENT, fmt::format("int8 quant: cannot quantize {} of dtype {} to int8", weight_name,
                                                  static_cast<int>(it->second.dtype)));
}

#endif  // ENABLE_KUNLUN

}  // namespace ksana_llm
