/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <any>
#include <memory>
#include <vector>

#include "layers/layer_exec_context.h"
#include "layers/matmul_base_layer.h"
#include "models/base/layer_creation_context.h"

namespace ksana_llm {

class Linear {
 public:
  // Disable a default constructor
  Linear(const std::string& weight_name, const LayerCreationContext& creation_context,
         const LinearComputeBackend& linear_compute_backend, const bool skip_quant = false);

  ~Linear() = default;

  Status Forward(const Tensor& input, Tensor& output, const LayerExecContext& exec_ctx = {});

  // Convenience overload for callers holding output in a vector; delegates to the typed Forward above.
  Status Forward(Tensor input_tensor, std::vector<Tensor>& output_tensors, const LayerExecContext& exec_ctx = {});

  bool SupportsGroupMajorInput() const;

#if defined(ENABLE_KUNLUN) || defined(ENABLE_CUDA)
  // Fused producers write these workspace views before a Linear constructed with skip_quant=true.
  // Producer and consumer must use the same exec_ctx and run before any workspace overwrite.
  Status GetQuantizedInput(size_t rows, Tensor& quantized, Tensor& scales, const LayerExecContext& exec_ctx = {});
  Status QuantizeInput(const Tensor& input, Tensor& quantized, Tensor& scales, const LayerExecContext& exec_ctx = {});
#endif

  // 让底层 GEMM 的 epilogue 顺带做 SwiGLU（y = silu(gate) * up，gate/up 为输出前后两半）。
  // 只有 Kunlun 的 MatMulLayer 支持；返回 true 表示已生效 —— 此时调用方**必须**跳过独立
  // 激活算子，且 GEMM 输出宽度从 [m, n] 变为 [m, n/2]。返回 false 表示本后端不支持。
  bool SetSwigluEpilogue(bool on) { return proj_layer_ ? proj_layer_->SetSwigluEpilogue(on) : false; }

#ifdef ENABLE_KUNLUN
  void DisableFastBfp16Fc() {
    if (proj_layer_) {
      proj_layer_->DisableFastBfp16Fc();
    }
  }
#endif

 protected:
  std::shared_ptr<MatMulBaseLayer> proj_layer_;
  Tensor weight_;
  // INT8（W8A8）权重的 per-channel scale 自持副本。`Tensor::weight_scales` 是**借用指针**，
  // 原本指向权重 map 里的 {name}.int8_scale 节点；把张量拷一份到这里（Tensor 是引用计数，
  // 拷贝即共享底层显存），weight_ 的生命周期就不再依赖那个 map。
  // 用 shared_ptr 持有点本身而不是成员对象：weight_ 里存的是裸 Tensor*，Linear 被移动/拷贝时
  // shared_ptr 会跟着走、但指向的 Tensor 地址不变，指针不会悬空。
  std::shared_ptr<Tensor> weight_scale_holder_;
};

}  // namespace ksana_llm
