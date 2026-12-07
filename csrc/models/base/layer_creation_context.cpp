/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/layer_creation_context.h"

#include "configure/environment.h"
// ComputeCpGroupTopology is plain rank arithmetic with no CUDA dependency, so the generic layer
// path reuses it instead of keeping a second copy of the CP grouping formula.
#include "device/cp_comm_group.h"
#include "utils/singleton.h"
#include "utils/utils.h"

namespace ksana_llm {
namespace {

void InitModelCreationConfig(ModelCreationConfig* output, const BaseModelConfig& base_cfg,
                             const RuntimeConfig& runtime_config, const Tensor& cos_sin_cache_tensor,
                             const Tensor* compress_cos_sin_cache_tensor, PositionEncoding position_encoding,
                             bool reuse_prefix_caching, int layer_num_on_node, const int* mrope_section_ptr,
                             const int* xdrope_section_ptr) {
  const size_t attention_tp = runtime_config.parallel_basic_config.attn_tensor_parallel_size;
  KLLM_CHECK_WITH_INFO(attention_tp > 0, "attention tensor parallel size must be positive");
  BatchSchedulerConfig batch_scheduler_config;
  Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config);

  output->layernorm_config.layernorm_eps = base_cfg.layernorm_eps;
  output->attn_config.layer_info = ConvertModelConfigToLayerCreateInfo(base_cfg);
  auto& info = output->attn_config.layer_info;
  info.layer_num_on_node = layer_num_on_node;
  info.head_num_per_tp = base_cfg.head_num / attention_tp;
  info.num_kv_heads_per_tp = DivRoundUp(base_cfg.num_key_value_heads, attention_tp);
  info.stride_size = (info.head_num_per_tp + info.num_kv_heads_per_tp * 2) * base_cfg.size_per_head;
  info.tensor_para_size = attention_tp;
  info.data_para_size = runtime_config.parallel_basic_config.attn_data_parallel_size;
  info.kv_cache_dtype = runtime_config.attn_backend_config.kv_cache_dtype;
  info.position_encoding = position_encoding;
  info.cos_sin_cache_ptr = std::any(cos_sin_cache_tensor.GetPtr<void>());
  if (compress_cos_sin_cache_tensor != nullptr) {
    info.compress_cos_sin_cache_ptr = std::any(compress_cos_sin_cache_tensor->GetPtr<void>());
  }
  info.max_batch_size = runtime_config.max_batch_size;
  info.max_decode_tokens_per_req = batch_scheduler_config.max_decode_tokens_per_req;
  info.mrope_section_ptr = mrope_section_ptr;
  info.xdrope_section_ptr = xdrope_section_ptr;
  info.reuse_prefix_caching = reuse_prefix_caching;
  info.k_scales_ptr = base_cfg.k_scales.data();
  info.k_scales_size = base_cfg.k_scales.size();
  info.v_scales_ptr = base_cfg.v_scales.data();
  info.v_scales_size = base_cfg.v_scales.size();
  output->attn_config.compress_rope_theta = base_cfg.dsv4_attn ? base_cfg.dsv4_attn->compress_rope_theta : 160000.0f;
}

}  // namespace

LayerCpPlacement ComputeLayerCpPlacement(int device_rank, size_t attn_tp_size_for_cp, size_t cp_size) {
  const CpGroupTopology topo =
      ComputeCpGroupTopology(device_rank, static_cast<int>(attn_tp_size_for_cp), static_cast<int>(cp_size));
  LayerCpPlacement placement;
  placement.cp_size = topo.cp_size;
  placement.cp_rank = topo.cp_rank;
  return placement;
}

void LayerCreationContext::Init(std::shared_ptr<BaseWeight> base_weight_, std::shared_ptr<Context> context_, int rank_,
                                PipelineConfig& pipeline_config_, const RuntimeConfig& runtime_config,
                                BufferManager* buffer_mgr) {
  Init(base_weight_, context_, rank_, pipeline_config_, *Singleton<Environment>::GetInstance()->GetBaseModelConfig(),
       runtime_config, buffer_mgr);
}

void LayerCreationContext::Init(std::shared_ptr<BaseWeight> base_weight_, std::shared_ptr<Context> context_, int rank_,
                                PipelineConfig& pipeline_config_, const BaseModelConfig& model_config,
                                const RuntimeConfig& runtime_config, BufferManager* buffer_mgr) {
  this->base_cfg = &model_config;
  // Update runtime config, because runtime_config maybe changed.
  Singleton<Environment>::GetInstance()->GetRuntimeConfig(this->runtime_config);

  base_weight = base_weight_;
  matmul_layer_factory = std::make_shared<MatMulLayerFactory>(this->runtime_config, rank_, context_);
  if (model_config.moe != nullptr) {
    moe_layer_factory = std::make_shared<MoeLayerFactory>(this->runtime_config, rank_, context_);
  }
  workspace_mgr = std::make_shared<LayerWorkspaceManager>(rank_);
  secondary_workspace_mgr = std::make_shared<LayerWorkspaceManager>(rank_);

  context = context_;
  rank = rank_;
  weight_type = model_config.weight_data_type;
  input_type = runtime_config.inter_data_type;  // Same to model_config_.weight_data_type rightnow, may different later
  output_type = runtime_config.inter_data_type;
  pipeline_config = pipeline_config_;
  buffer_mgr_ = buffer_mgr;
}

void LayerCreationContext::InitStandalone(std::shared_ptr<BaseWeight> base_weight_, const BaseModelConfig* base_cfg_,
                                          std::shared_ptr<Context> context_, int rank_,
                                          PipelineConfig& pipeline_config_, const RuntimeConfig& runtime_config_,
                                          BufferManager* buffer_mgr) {
  base_cfg = base_cfg_;
  runtime_config = runtime_config_;
  base_weight = std::move(base_weight_);
  context = std::move(context_);
  rank = rank_;
  pipeline_config = pipeline_config_;
  buffer_mgr_ = buffer_mgr;
  weight_type = base_cfg->weight_data_type;
  input_type = runtime_config.inter_data_type;
  output_type = runtime_config.inter_data_type;
  matmul_layer_factory = std::make_shared<MatMulLayerFactory>(runtime_config, rank, context);
  if (base_cfg->moe != nullptr) moe_layer_factory = std::make_shared<MoeLayerFactory>(runtime_config, rank, context);
  workspace_mgr = std::make_shared<LayerWorkspaceManager>(rank);
  secondary_workspace_mgr = std::make_shared<LayerWorkspaceManager>(rank);
}

void ModelCreationConfig::Init(const RuntimeConfig& runtime_config, std::shared_ptr<Context> context,
                               const Tensor& cos_sin_cache_tensor_, const Tensor& compress_cos_sin_cache_tensor_,
                               PositionEncoding position_encoding, bool reuse_prefix_caching, int layer_num_on_node,
                               const int* mrope_section_ptr, const int* xdrope_section_ptr) {
  Init(*Singleton<Environment>::GetInstance()->GetBaseModelConfig(), runtime_config, context, cos_sin_cache_tensor_,
       compress_cos_sin_cache_tensor_, position_encoding, reuse_prefix_caching, layer_num_on_node, mrope_section_ptr,
       xdrope_section_ptr);
}

void ModelCreationConfig::Init(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config,
                               std::shared_ptr<Context> context, const Tensor& cos_sin_cache_tensor_,
                               const Tensor& compress_cos_sin_cache_tensor_, PositionEncoding position_encoding,
                               bool reuse_prefix_caching, int layer_num_on_node, const int* mrope_section_ptr,
                               const int* xdrope_section_ptr) {
  auto env = Singleton<Environment>::GetInstance();
  auto base_cfg = env->GetBaseModelConfig();
  const int size_per_head = base_cfg->size_per_head;
  // Attention weights (heads, o_proj, kv_b_proj) must shard on tp/cp under CP, not tp/dp -- CP and
  // attn-dp are mutually exclusive (enforced at config-parse time), so this is exactly the width the
  // CP topology (ComputeLayerCpPlacement below) already uses. See GlobalContext::GetAttentionWeightShardSize.
  const int attn_weight_shard_size = static_cast<int>(context->global->GetAttentionWeightShardSize());
  const int head_num_per_tp = base_cfg->head_num / attn_weight_shard_size;
  const int num_kv_heads_per_tp = DivRoundUp(model_config.num_key_value_heads, attn_weight_shard_size);
  BatchSchedulerConfig batch_scheduler_config;
  Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config);

  layernorm_config.layernorm_eps = model_config.layernorm_eps;

  attn_config.layer_info = ConvertModelConfigToLayerCreateInfo(model_config);
  attn_config.layer_info.layer_num_on_node = layer_num_on_node;
  attn_config.layer_info.head_num_per_tp = head_num_per_tp;
  attn_config.layer_info.num_kv_heads_per_tp = num_kv_heads_per_tp;
  attn_config.layer_info.stride_size = (head_num_per_tp + num_kv_heads_per_tp * 2) * size_per_head;
  attn_config.layer_info.tensor_para_size = attn_weight_shard_size;
  attn_config.layer_info.data_para_size = runtime_config.parallel_basic_config.attn_data_parallel_size;

  // CP ranks are grouped on tp/cp, so the placement has to come from the CP-specific attn_tp_size.
  const LayerCpPlacement placement =
      ComputeLayerCpPlacement(context->device->GetDeviceId(), context->global->GetAttentionTensorParallelSizeForCp(),
                              context->global->GetContextParallelSize());
  attn_config.layer_info.cp_size = placement.cp_size;
  attn_config.layer_info.cp_rank = placement.cp_rank;

  attn_config.layer_info.kv_cache_dtype = runtime_config.attn_backend_config.kv_cache_dtype;
  attn_config.layer_info.position_encoding = position_encoding;
  attn_config.layer_info.cos_sin_cache_ptr = std::any(cos_sin_cache_tensor_.GetPtr<void>());
  attn_config.layer_info.compress_cos_sin_cache_ptr = std::any(compress_cos_sin_cache_tensor_.GetPtr<void>());
  attn_config.layer_info.max_batch_size = runtime_config.max_batch_size;
  attn_config.layer_info.max_decode_tokens_per_req = batch_scheduler_config.max_decode_tokens_per_req;
  attn_config.layer_info.mrope_section_ptr = mrope_section_ptr;
  attn_config.layer_info.xdrope_section_ptr = xdrope_section_ptr;
  attn_config.layer_info.reuse_prefix_caching = reuse_prefix_caching;
  attn_config.layer_info.k_scales_ptr = model_config.k_scales.data();
  attn_config.layer_info.k_scales_size = model_config.k_scales.size();
  attn_config.layer_info.v_scales_ptr = model_config.v_scales.data();
  attn_config.layer_info.v_scales_size = model_config.v_scales.size();
  attn_config.compress_rope_theta = model_config.dsv4_attn ? model_config.dsv4_attn->compress_rope_theta : 160000.0f;
}

void ModelCreationConfig::InitStandalone(const BaseModelConfig& base_cfg, const RuntimeConfig& runtime_config,
                                         const Tensor& cos_sin_cache_tensor_, PositionEncoding position_encoding,
                                         bool reuse_prefix_caching, int layer_num_on_node) {
  InitModelCreationConfig(this, base_cfg, runtime_config, cos_sin_cache_tensor_, nullptr, position_encoding,
                          reuse_prefix_caching, layer_num_on_node, nullptr, nullptr);
}

}  // namespace ksana_llm
