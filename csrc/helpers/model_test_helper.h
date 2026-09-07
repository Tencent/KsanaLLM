/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "cache_manager/block_allocator/block_allocator_interface.h"
#include "configure/environment.h"
#include "configure/schedule_config_parser.h"
#include "models/base/base_model_config.h"
#include "models/deepseek_v3/deepseek_v3_config.h"
#include "utils/singleton.h"

namespace ksana_llm {

// Copy every value member of DeepSeekV3Config (BaseModelConfig fields included).
// The sub-config raw pointers (moe/mla/dsa/quant/...) are deliberately NOT copied:
// callers rebind them to the destination's own value members. BaseModelConfig's
// copy ctor/assignment are deleted to prevent dangling/aliased sub-config pointers,
// so tests that rebuild a config must copy fields explicitly.
inline void CopyDeepSeekV3ConfigFields(const DeepSeekV3Config& src, DeepSeekV3Config& dst) {
  dst.model_arch = src.model_arch;
  dst.model_dir = src.model_dir;
  dst.model_format = src.model_format;
  dst.is_embedding_model = src.is_embedding_model;
  dst.type = src.type;
  dst.path = src.path;
  dst.tokenizer_path = src.tokenizer_path;
  dst.model_file_format = src.model_file_format;

  dst.weight_data_type = src.weight_data_type;
  dst.head_num = src.head_num;
  dst.num_key_value_heads = src.num_key_value_heads;
  dst.size_per_head = src.size_per_head;
  dst.inter_size = src.inter_size;
  dst.hidden_units = src.hidden_units;
  dst.num_layer = src.num_layer;
  dst.num_nextn_predict_layers = src.num_nextn_predict_layers;
  dst.use_linear_attn = src.use_linear_attn;
  dst.enable_add_qkv_bias = src.enable_add_qkv_bias;
  dst.enable_qk_pre_norm_before_rotary_pos = src.enable_qk_pre_norm_before_rotary_pos;
  dst.use_qk_norm = src.use_qk_norm;
  dst.cla_share_factor = src.cla_share_factor;
  dst.num_deepstack_layers = src.num_deepstack_layers;
  dst.pooling_type = src.pooling_type;
  dst.normalize_embedding = src.normalize_embedding;

  dst.vocab_size = src.vocab_size;
  dst.start_id = src.start_id;
  dst.end_ids = src.end_ids;
  dst.pad_id = src.pad_id;
  dst.max_position_embeddings = src.max_position_embeddings;
  dst.max_training_seq_len = src.max_training_seq_len;
  dst.ptp_step_num = src.ptp_step_num;
  dst.ptp_token_id = src.ptp_token_id;

  dst.rotary_embedding = src.rotary_embedding;
  dst.rope_theta = src.rope_theta;
  dst.rope_scaling_factor_config = src.rope_scaling_factor_config;

  dst.layernorm_eps = src.layernorm_eps;
  dst.activation_function = src.activation_function;

  dst.tie_word_embeddings = src.tie_word_embeddings;
  dst.exist_tie_embeddings_param = src.exist_tie_embeddings_param;

  dst.k_scales = src.k_scales;
  dst.v_scales = src.v_scales;

  dst.sub_quant_configs = src.sub_quant_configs;
  dst.swiglu_limit = src.swiglu_limit;
  dst.num_hash_layers = src.num_hash_layers;
  dst.is_visual = src.is_visual;

  dst.max_token_num = src.max_token_num;
  dst.max_scheduler_token_num = src.max_scheduler_token_num;
  dst.tensor_para_size = src.tensor_para_size;
  dst.attn_data_para_size = src.attn_data_para_size;
  dst.expert_para_size = src.expert_para_size;
  dst.moe_tensor_para_size = src.moe_tensor_para_size;
  dst.max_batch_size = src.max_batch_size;
  dst.block_token_num = src.block_token_num;
  dst.quant_config = src.quant_config;
  dst.has_shared_experts = src.has_shared_experts;
  dst.moe_config = src.moe_config;
  dst.expert_parallel_config = src.expert_parallel_config;
  dst.mla_config = src.mla_config;
  dst.dsa_config = src.dsa_config;
  dst.load_bias = src.load_bias;
  dst.is_compressed_tensors = src.is_compressed_tensors;
  dst.w4a8_patterns_ = src.w4a8_patterns_;
}

// Initialize the pipeline config before creating the cache layout, so the layout
// is built with the correct number of layers (upper_layer_idx - lower_layer_idx + 1).
inline void InitPipelineConfigForTest(const std::shared_ptr<Environment>& env, const BaseModelConfig& model_config,
                                      bool enable_mtp = true) {
  PipelineConfig pipeline_config;
  env->GetPipelineConfig(pipeline_config);
  if (pipeline_config.lower_layer_idx < 0 || pipeline_config.upper_layer_idx < 0) {
    int16_t num_layer = model_config.num_layer;
    pipeline_config.lower_layer_idx = 0;
    pipeline_config.upper_layer_idx = static_cast<int16_t>(model_config.num_layer - 1);
    if (enable_mtp && model_config.num_nextn_predict_layers != 0) {
      pipeline_config.lower_nextn_layer_idx = num_layer;
      pipeline_config.upper_nextn_layer_idx = num_layer + model_config.num_nextn_predict_layers - 1;
    }
    env->SetPipelineConfig(pipeline_config);
  }
}

inline void BuildFlatKVCacheBlockIds(uint32_t layer_num, const std::vector<int>& device_block_ids,
                                     std::vector<std::vector<int32_t>>& atb_block_ids,
                                     std::shared_ptr<BlockAllocatorInterface> block_allocator) {
  size_t base_id = block_allocator->GetBlocksBaseId();
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();
  atb_block_ids.resize(1);
  atb_block_ids[0].clear();
  atb_block_ids[0].reserve(device_block_ids.size());
  std::transform(device_block_ids.begin(), device_block_ids.end(), std::back_inserter(atb_block_ids[0]),
                 [base_id, layer_num, base_cfg](int block_id) {
                   size_t original_block_id = block_id - base_id;
                   if (base_cfg->dsa != nullptr) {
                     return original_block_id;
                   } else if (base_cfg->mla != nullptr) {
                     return original_block_id * layer_num;
                   } else {
                     return original_block_id * layer_num * 2;
                   }
                 });
}

inline uint32_t GetTotalLayerNum(const BaseModelConfig& model_config, const PipelineConfig& pipeline_config) {
  uint32_t layer_num = pipeline_config.upper_layer_idx - pipeline_config.lower_layer_idx + 1;
  if (pipeline_config.lower_nextn_layer_idx >= static_cast<int>(model_config.num_layer)) {
    layer_num += pipeline_config.upper_nextn_layer_idx - pipeline_config.lower_nextn_layer_idx + 1;
  }
  return layer_num;
}

}  // namespace ksana_llm
