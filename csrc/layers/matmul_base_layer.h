/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/base_layer.h"

namespace ksana_llm {

// Common interface for all matmul-style layers that operate on a single (input, weight) pair.
// Callers (e.g. Linear, Bmm) hold a MatMulBaseLayer* so they can use the pointer-based
// Forward without constructing temporary std::vector<Tensor>.
class MatMulBaseLayer : public BaseLayer {
 public:
  virtual Status Forward(const Tensor* input, const Tensor* weight, Tensor* output,
                         const LayerExecContext& exec_ctx = {}) = 0;

  // 可选能力：让 GEMM 的 epilogue 顺带做 SwiGLU（y = silu(gate) * up，gate/up 为输出的
  // 前后两半），从而省掉独立的激活算子与 2 倍宽中间结果的写回。
  // 返回 true 表示本后端接受该设置；返回 false 时调用方**必须**保留独立的激活算子。
  // 默认不支持（CUDA/ACL 等后端未实现），只有 Kunlun 的 MatMulLayer 覆盖。
  virtual bool SetSwigluEpilogue(bool /*on*/) { return false; }
};

}  // namespace ksana_llm
