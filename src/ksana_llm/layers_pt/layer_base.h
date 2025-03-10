/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/layers/attention_layer.h"  // Only for PositionEncoding, try to remove later
#include "ksana_llm/layers/matmul_layer_factory.h"
#include "ksana_llm/models/base/model_input.h"

namespace ksana_llm {

template <typename T>
struct LayerCreationContext {
  std::shared_ptr<BaseWeight> base_weight;
  std::shared_ptr<MatMulLayerFactory<T>> matmul_layer_factory;
  std::shared_ptr<Context> context;

  int rank;
  PipelineConfig pipeline_config;

  DataType weight_type;
  DataType input_type;
  DataType output_type;
};

// TODO(robertyuan): clear useless params
struct AttentionCreationConfig {
  int layer_num_on_node;  // TODO(robertyuan): this param is strange, try to remove later
  ModelConfig model_config;
  int max_position_embeddings;
  int head_num_per_tp;
  int num_kv_heads_per_tp;
  int size_per_head;
  int stride_size;
  int tensor_para_size;
  DataType data_type;
  int rotary_embedding;
  float rope_theta;
  PositionEncoding position_encoding;
  std::any cos_sin_cache_ptr;
  size_t max_batch_size;
  int idx;  // TODO(robertyuan): this param is strange, try to remove later

  // Only for flash attention. need to remove later
  std::shared_ptr<ModelInput> model_input;
  bool reuse_prefix_caching;

  // only for paged attention
  bool is_cudagraph_enabled;

  // For MLA
  uint32_t qk_nope_head_dim;
  uint32_t v_head_dim;
  uint32_t qk_rope_head_dim;
  uint32_t q_lora_rank;
  uint32_t kv_lora_rank;
};

struct LayernormCreationConfig {
  float layernorm_eps;
};

// Temp, remove later
struct ModelCreationConfig {
  AttentionCreationConfig attn_config;
  LayernormCreationConfig layernorm_config;
};

// Temp, remove later
struct AttentionForwardContext {
  Tensor query_layernorm_weight;  // Not inited, any body using it?
  Tensor key_layernorm_weight;    // Not inited, any body using it?
  Tensor forward_shape;
  Tensor flag_tensor;
};

}  // namespace ksana_llm
