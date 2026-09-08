/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "layers/gated_deltanet_layer.h"
#include "models/base/layer_creation_context.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta.h"
#include "modules/basic/linear.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

class ForwardingContext;

/*
 * GatedDeltaNet attention module：模型侧投影壳。
 * 四个投影（in_proj_qkv / in_proj_z / in_proj_ba / out_proj）走 Linear；
 * core 交给 GatedDeltaNetLayer（kernel 调度）。
 * 每 forward 的 slot/cu_seqlens/spec 元数据由 Qwen3_5FlashAttentionMetaBuilder
 * 构建，经 Qwen3_5Shared/FlashAttentionMeta 传递；本 module 只消费。
 * GEMM 输出切在自身 workspace（conv_dim > hidden_size，不能复用 hidden buffer）。
 */
class GatedDeltaNetAttention {
 public:
  GatedDeltaNetAttention(int layer_idx, LayerCreationContext& creation_context,
                         ModelCreationConfig& model_creation_config);
  ~GatedDeltaNetAttention() = default;

  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                 ForwardingContext& forwarding_context, Qwen3_5SharedAttentionMeta& shared,
                 Qwen3_5FlashAttentionMeta& flash);

  GatedDeltaNetLayer* GetLayer() { return layer_.get(); }

 private:
  // 全局层号（GdnLayerIndexOf 查 state 池序号用）。
  int layer_idx_ = 0;

  // ── 输入投影 ──────────────────────────────────────────────────────────────
  std::unique_ptr<Linear> in_proj_qkv_;
  std::unique_ptr<Linear> in_proj_z_;
  std::unique_ptr<Linear> in_proj_ba_;

  // ── GDN core（kernel 调度）────────────────────────────────────────────────
  std::unique_ptr<GatedDeltaNetLayer> layer_;
  Tensor conv1d_weight_;
  Tensor A_log_;
  Tensor dt_bias_;
  Tensor norm_weight_;

  // ── 输出投影 ──────────────────────────────────────────────────────────────
  std::unique_ptr<Linear> out_proj_;

  // GEMM 输出 workspace：[num_tokens, conv_dim + value_dim + 2*HV]，切在
  // hidden_buffer_1 上（KimiK3 同款，Forward 内 GetView，无独立显存分配）。
  Tensor proj_ws_;

  // ── 几何 ──────────────────────────────────────────────────────────────────
  int max_step_token_num_ = 0;
  int conv_dim_ = 0;
  int value_dim_ = 0;
  int num_value_heads_ = 0;
  size_t elem_size_ = 2;
};

}  // namespace ksana_llm
