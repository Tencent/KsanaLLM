/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/model_structures.h"
#include "device/device_types.h"
#include "utils/status.h"

namespace ksana_llm {

// Resolved DFlash2 draft-model contract. Checkpoint values come from
// config.json; deployment-only overrides come from speculative_config.
struct DFlashConfig {
  // Root directory of the DFlash2 draft-model checkpoint.
  std::string model_dir;

  // Total token slots in one DFlash2 draft step. Slot 0 is the token produced
  // by the target model and used as the selector anchor (the speculative
  // "bonus" token); the remaining block_size - 1 slots are draft proposals.
  size_t block_size = 0;

  // Candidate-selector geometry. selector_top_k candidates are retained for
  // each draft slot, and selector_rank is the codebook/projection width.
  size_t selector_top_k = 0;
  // Placeholder inserted into draft slots before the draft-model forward.
  int32_t mask_token_id = -1;
  size_t selector_rank = 0;

  // Dynamic grouped-convolution geometry. conv_group_size is the number of
  // hidden channels per group; conv_kernel_size is the number of kernel taps.
  size_t conv_group_size = 0;
  size_t conv_kernel_size = 0;

  // Draft-transformer checkpoint geometry.
  size_t hidden_size = 0;
  size_t intermediate_size = 0;
  size_t num_hidden_layers = 0;
  size_t num_attention_heads = 0;
  size_t num_key_value_heads = 0;
  size_t head_dim = 0;
  size_t vocab_size = 0;

  // Attention and normalization parameters of the draft backbone.
  // sliding_window applies to entries marked "sliding_attention" below.
  size_t sliding_window = 0;
  float rms_norm_eps = 0.0f;
  float rope_theta = 0.0f;

  // Draft checkpoint storage/quantization metadata.
  DataType weight_data_type = TYPE_INVALID;
  QuantConfig quant_config;
  bool is_w8a8_int8 = false;

  // Maximum sequence length supported by the draft checkpoint.
  size_t max_position_embeddings = 0;
  // Checkpoint activation identifier; DFlash2 currently requires "silu".
  std::string hidden_act;
  // One attention mode ("sliding_attention" or "full_attention") per draft
  // transformer layer.
  std::vector<std::string> layer_types;
  // Zero-based target-model decoder layers whose hidden states are captured
  // and concatenated as the draft model's context input.
  std::vector<size_t> target_layer_ids;

  // Number of speculative tokens proposed per verify step. The target-model
  // anchor in slot 0 is deliberately excluded.
  size_t DraftTokenNum() const { return block_size > 0 ? block_size - 1 : 0; }
};

// Parse and validate a DFlash2 checkpoint. This intentionally fails closed:
// accepting an incompatible architecture can silently corrupt draft KV state.
Status ParseDFlashConfig(const std::unordered_map<std::string, std::string>& speculative_config, DFlashConfig* config);

}  // namespace ksana_llm
