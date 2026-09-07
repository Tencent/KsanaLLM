/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/layer_creation_context.h"

#include "utils/singleton.h"

namespace ksana_llm {

void LayerCreationContext::Init(std::shared_ptr<BaseWeight> base_weight_, std::shared_ptr<Context> context_, int rank_,
                                PipelineConfig& pipeline_config_, const RuntimeConfig& runtime_config,
                                BufferManager* buffer_mgr) {
  auto base_cfg_ptr = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  this->base_cfg = base_cfg_ptr.get();
  // Update runtime config, because runtime_config maybe changed.
  Singleton<Environment>::GetInstance()->GetRuntimeConfig(this->runtime_config);

  base_weight = base_weight_;
  matmul_layer_factory = std::make_shared<MatMulLayerFactory>(this->runtime_config, rank_, context_);
  if (base_cfg_ptr->moe != nullptr) {
    moe_layer_factory = std::make_shared<MoeLayerFactory>(this->runtime_config, rank_, context_);
  }
  workspace_mgr = std::make_shared<LayerWorkspaceManager>(rank_);
  secondary_workspace_mgr = std::make_shared<LayerWorkspaceManager>(rank_);

  context = context_;
  rank = rank_;
  weight_type = base_cfg_ptr->weight_data_type;
  input_type = runtime_config.inter_data_type;  // Same to model_config_.weight_data_type rightnow, may different later
  output_type = runtime_config.inter_data_type;
  pipeline_config = pipeline_config_;
  buffer_mgr_ = buffer_mgr;
}

void ModelCreationConfig::Init(const RuntimeConfig& runtime_config, const Tensor& cos_sin_cache_tensor_,
                               const Tensor& compress_cos_sin_cache_tensor_, PositionEncoding position_encoding,
                               bool reuse_prefix_caching, int layer_num_on_node, const int* mrope_section_ptr,
                               const int* xdrope_section_ptr) {
  auto env = Singleton<Environment>::GetInstance();
  auto base_cfg = env->GetBaseModelConfig();
  const int size_per_head = base_cfg->size_per_head;
  const int head_num_per_tp = base_cfg->head_num / runtime_config.parallel_basic_config.attn_tensor_parallel_size;
  const int num_kv_heads_per_tp =
      DivRoundUp(base_cfg->num_key_value_heads, runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  BatchSchedulerConfig batch_scheduler_config;
  env->GetBatchSchedulerConfig(batch_scheduler_config);

  layernorm_config.layernorm_eps = base_cfg->layernorm_eps;

  attn_config.layer_info = ConvertModelConfigToLayerCreateInfo(*base_cfg);
  attn_config.layer_info.layer_num_on_node = layer_num_on_node;
  attn_config.layer_info.head_num_per_tp = head_num_per_tp;
  attn_config.layer_info.num_kv_heads_per_tp = num_kv_heads_per_tp;
  attn_config.layer_info.stride_size = (head_num_per_tp + num_kv_heads_per_tp * 2) * size_per_head;
  attn_config.layer_info.tensor_para_size = runtime_config.parallel_basic_config.attn_tensor_parallel_size;
  attn_config.layer_info.data_para_size = runtime_config.parallel_basic_config.attn_data_parallel_size;
  attn_config.layer_info.kv_cache_dtype = runtime_config.attn_backend_config.kv_cache_dtype;
  attn_config.layer_info.position_encoding = position_encoding;
  attn_config.layer_info.cos_sin_cache_ptr = std::any(cos_sin_cache_tensor_.GetPtr<void>());
  attn_config.layer_info.compress_cos_sin_cache_ptr = std::any(compress_cos_sin_cache_tensor_.GetPtr<void>());
  attn_config.layer_info.max_batch_size = runtime_config.max_batch_size;
  attn_config.layer_info.max_decode_tokens_per_req = batch_scheduler_config.max_decode_tokens_per_req;
  attn_config.layer_info.mrope_section_ptr = mrope_section_ptr;
  attn_config.layer_info.xdrope_section_ptr = xdrope_section_ptr;
  attn_config.layer_info.reuse_prefix_caching = reuse_prefix_caching;
  attn_config.layer_info.k_scales_ptr = base_cfg->k_scales.data();
  attn_config.layer_info.k_scales_size = base_cfg->k_scales.size();
  attn_config.layer_info.v_scales_ptr = base_cfg->v_scales.data();
  attn_config.layer_info.v_scales_size = base_cfg->v_scales.size();
  attn_config.compress_rope_theta = base_cfg->dsv4_attn ? base_cfg->dsv4_attn->compress_rope_theta : 160000.0f;
}

}  // namespace ksana_llm
