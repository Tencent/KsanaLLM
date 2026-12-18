/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
//
// 昆仑后端 MlaOutputGateLayer —— Qwen3.5 full-attention 层的 attn_output_gate
// （out = attn_out * sigmoid(gate_proj(x))，见 modules/attention/common_attention.cpp）。
//
// 用 infer_ops::sigmoid_gate（y = x1 * sigmoid(x2)，elementwise）一个融合算子完成，
// 算子调用封装在 kernels/kunlun/basic_kernel_wrapper.h 的 XpuSigmoidGate 里（层不直接调 SDK），
// 对齐 xSGL 的 xflashinfer_ops.sigmoid_gate(attn_output, gate, attn_output)。
// 该算子文档明确 **支持 in-place（y == x1）** —— 这正是调用点形态：common_attention
// 把 hidden_buffer_0 同时当 x 和 output 传进来。
// （曾用 xdnn::sigmoid + xdnn::mul 两步实现：mul 的 out==x 别名不受支持，结果错。）

#include "layers/mla_output_gate_layer.h"

#include <xpu/xdnn.h>

#include "device/device_utils.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"  // XpuSigmoidGate
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {

Status MlaOutputGateLayer::Forward(const Tensor* x, const Tensor* gate, Tensor* output,
                                   const LayerExecContext& exec_ctx) {
  KLLM_CHECK_WITH_INFO(inter_data_type_ == DataType::TYPE_BF16 || inter_data_type_ == DataType::TYPE_FP16,
                       "Kunlun MlaOutputGateLayer only supports BF16/FP16.");
  // 模板实参由 inter_data_type_ 决定，而 GetPtr<T> 只是裸 reinterpret_cast：dtype 不一致时
  // 不会报错，只会按错误的元素宽度读，产出垃圾且照样返回成功。先钉住实际张量 dtype。
  KLLM_CHECK_WITH_INFO(x->dtype == inter_data_type_ && gate->dtype == inter_data_type_,
                       fmt::format("Kunlun MlaOutputGateLayer dtype mismatch: x={}, gate={}, layer={}",
                                   static_cast<int>(x->dtype), static_cast<int>(gate->dtype),
                                   static_cast<int>(inter_data_type_)));
  KLLM_CHECK_WITH_INFO(x->shape == gate->shape, "MlaOutputGateLayer: x shape must match gate shape.");

  const int64_t len = static_cast<int64_t>(x->GetElementNumber());
  void* stream = GetComputeStream(exec_ctx);
  auto* ctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream));

  // x1_len == x2_len ⇒ elementwise 门控：y[i] = x1[i] * sigmoid(x2[i])，支持 y == x1。
  // gate 缓冲不再被原地改写（调用方每步都会用 attn_gate_proj 重算它，但不再依赖这一点）。
  int ret = 0;
  if (inter_data_type_ == DataType::TYPE_BF16) {
    ret = XpuSigmoidGate<bfloat16>(ctx, x->GetPtr<bfloat16>(), gate->GetPtr<bfloat16>(),
                                   output->GetPtr<bfloat16>(), len);
  } else {
    ret = XpuSigmoidGate<float16>(ctx, x->GetPtr<float16>(), gate->GetPtr<float16>(), output->GetPtr<float16>(), len);
  }
  KLLM_CHECK_WITH_INFO(ret == 0, fmt::format("Kunlun MlaOutputGateLayer sigmoid_gate failed, ret={}", ret));

  // kernel 是按 inter_data_type_ 写的，元数据必须同源（照抄 x->dtype 会让两者可能不一致）。
  output->shape = x->shape;
  output->dtype = inter_data_type_;
  return Status();
}

}  // namespace ksana_llm
