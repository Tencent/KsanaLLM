/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include "device/device_types.h"
#include "models/base/base_model_config.h"
#include "nlohmann/json.hpp"

namespace ksana_llm {

// Model config for bge-reranker-minicpm architecture.
// Fields inherited from BaseModelConfig: weight_data_type, head_num, inter_size, hidden_units,
// num_layer, rotary_embedding, rope_theta, layernorm_eps, vocab_size, start_id,
// max_position_embeddings, and others.
struct BgeRerankerMinicpmConfig : public BaseModelConfig {
  virtual ~BgeRerankerMinicpmConfig() = default;

  // Model-specific fields (NOT in BaseModelConfig)
  uint32_t end_id;           // Single end token ID (base has end_ids vector)
  int start_layer = 0;       // First layer to load (reranker models may skip encoder layers).
  float emb_scale = 1.0f;    // embedding scale
  float scale_depth = 1.0f;  // residual depth scale

  QuantConfig quant_config;
};

}  // namespace ksana_llm
