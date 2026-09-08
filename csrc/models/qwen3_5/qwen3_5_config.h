/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "models/qwen/qwen_config.h"
#include "nlohmann/json.hpp"

namespace ksana_llm {

// Qwen3.5/3.6 共用配置（Qwen3.6 仅后训练不同），text_config 已由 pytorch parser 展平。
// 混合层调度表（layer_types）由 GdnConfig 持有（Qwen3_5ConfigParser），消费方见
// GdnConfig::IsFullAttentionLayer。
struct Qwen3_5Config : public QwenConfig {
  virtual ~Qwen3_5Config() {}

  // GDN (GatedDeltaNet / linear-attention) value member, bound to BaseModelConfig::gdn.
  GdnConfig gdn_config;

  // ---- Qwen3.5 / Qwen3.6 specific ----

  // FA 层额外参数。
  // 参与 RoPE 的 head_dim 比例（Qwen3.6 为 0.25，即前 25% 维）。
  float partial_rotary_factor = 0.25f;
  // attn_output_gate=true 时输出乘 output_gate_type(gate_proj(x))；Qwen3.6 为 "swish"。
  bool attn_output_gate = true;
  std::string output_gate_type{"swish"};
  // MRoPE（多模态旋转位置编码）配置。
  bool mrope_interleaved = true;
  std::vector<int> mrope_section;  // 例如 {11, 11, 10}

  // DeltaNet（linear attention）层参数。
  uint32_t linear_num_key_heads = 16;
  uint32_t linear_num_value_heads = 48;
  uint32_t linear_key_head_dim = 128;
  uint32_t linear_value_head_dim = 128;
  uint32_t linear_conv_kernel_dim = 4;
  // 循环 SSM state 的 dtype：Qwen3.6 强制 FP32（即使激活是 BF16/FP16）。
  std::string mamba_ssm_dtype{"float32"};

  // num_nextn_predict_layers (MTP 头层数, HF 键名 mtp_num_hidden_layers) 继承自
  // BaseModelConfig；dense loader 将 mtp.layers.0.* 重映射为 model.layers.{num_layer}.*。
};

}  // namespace ksana_llm
