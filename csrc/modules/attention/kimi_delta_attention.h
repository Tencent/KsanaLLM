/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "layers/kda_attention_layer.h"
#include "models/base/layer_creation_context.h"
#include "modules/basic/linear.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

class ForwardingContext;

/*
 * KimiDeltaAttention：模型侧投影壳。
 * 投影成员对齐 Kimi-K3 模块；core 交给 KdaAttentionLayer。
 * inflight state 和请求元数据仍由 KimiK3 Shared/Flash/Paged Meta 持有。
 * 当前只支持 attn_data_para_size=1 且 pipeline_para_size=1。
 * 投影 workspace 切在 decoder 的 hidden_buffer_0/1 上，不再单独申请一块。
 */
class KimiDeltaAttention {
 public:
  KimiDeltaAttention(int layer_idx, LayerCreationContext& creation_context,
                     ModelCreationConfig& model_creation_config);
  ~KimiDeltaAttention() = default;

  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                 ForwardingContext& forwarding_context);

 private:
  // ── 输入投影 ──────────────────────────────────────────────────────────────
  // 融合 [q | k | v | g]，Kimi-K3 full-rank output gate。
  std::unique_ptr<Linear> fused_qkvg_proj_;
  // 融合 [q | k | v]，standalone Kimi-Linear 的 low-rank gate。
  std::unique_ptr<Linear> fused_qkv_proj_;
  std::unique_ptr<Linear> f_a_proj_;
  std::unique_ptr<Linear> f_b_proj_;
  std::unique_ptr<Linear> b_proj_;
  std::unique_ptr<Linear> g_a_proj_;
  std::unique_ptr<Linear> g_b_proj_;

  // ── KDA core ──────────────────────────────────────────────────────────────
  std::unique_ptr<KdaAttentionLayer> kda_attention_layer_;
  Tensor conv_weight_;
  Tensor a_log_;
  Tensor dt_bias_;
  Tensor output_norm_weight_;
  KdaAttentionInputs common_inputs_;

  // ── 输出投影 ──────────────────────────────────────────────────────────────
  std::unique_ptr<Linear> o_proj_;

  // ── 标志与维度 ────────────────────────────────────────────────────────────
  int layer_idx_ = 0;
  size_t head_dim_ = 0;
  size_t n_local_heads_ = 0;
  size_t local_proj_size_ = 0;
  bool use_full_rank_gate_ = false;
};

}  // namespace ksana_llm
