/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/base/base_model_config.h"

namespace ksana_llm {

// Model config for arc_hunyuan_video-dense architecture.
struct ArcHunyuanVideoConfig : public BaseModelConfig {
  ArcHunyuanVideoConfig() {
    use_qk_norm = true;  // ArcHunyuanVideo architecture constant.
    is_visual = true;    // ArcHunyuanVideo is a visual model.
  }
  virtual ~ArcHunyuanVideoConfig() {}

  // The max number of (input + output tokens)
  size_t max_token_num = 0;

  size_t max_step_token_num = 0;

  size_t tensor_para_size = 0;

  size_t head_groups = 0;
  uint32_t end_id = 0;
  int max_batch_size = 0;
  size_t block_token_num = 0;

  // Text config specific parameters
  bool attention_bias = false;
  float attention_dropout = 0.0f;
  uint32_t eod_token_id = 0;
  uint32_t im_end_id = 0;
  uint32_t im_newline_id = 0;
  uint32_t im_start_id = 0;
  uint32_t image_token_id = 0;
  float initializer_range = 0.02f;
  bool is_causal = true;
  bool mlp_bias = false;
  std::string norm_type = "hf_rms";
  uint32_t num_media_embeds = 0;
  bool position_embedding_xdrope = false;
  bool use_rotary_pos_emb = true;

  QuantConfig quant_config;
};

}  // namespace ksana_llm
