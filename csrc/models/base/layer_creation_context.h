/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <any>
#include <cstddef>
#include <memory>
#include <string>

#include "layers/attention_layer.h"
#include "layers/layer_workspace_manager.h"
#include "layers/matmul_layer_factory.h"
#include "layers/moe_layer_factory.h"
#include "models/base/base_model_config.h"
#include "models/base/model_input.h"

namespace ksana_llm {

// Flattened layer creation parameters extracted from BaseModelConfig + RuntimeConfig.
// This is a permanent interface that decouples Layer code from the Config object.
struct LayerCreateInfo {
  // Back-reference to the source config. Common value fields (rotary_embedding,
  // rope_theta, layernorm_eps, num_layer, hidden_units, ...) are read through this
  // pointer instead of being mirrored into LayerCreateInfo, keeping BaseModelConfig
  // the single source of truth. Only runtime-derived fields and sub-config pointers
  // live here.
  const BaseModelConfig* base_cfg = nullptr;

  // === Runtime-derived fields (computed from RuntimeConfig) ===
  DataType kv_cache_dtype;
  int head_num_per_tp = 0;
  int num_kv_heads_per_tp = 0;
  int stride_size = 0;
  size_t tensor_para_size = 0;
  size_t data_para_size = 0;
  // Context parallelism. A CP group spans ATTN_TP groups, so cp_rank is derived from the
  // CP-specific attn_tp_size (tp/cp) rather than from tensor_para_size (tp/dp).
  int cp_size = 1;
  int cp_rank = 0;
  int layer_num_on_node = 0;
  PositionEncoding position_encoding;
  std::any cos_sin_cache_ptr;
  size_t max_batch_size = 0;
  size_t max_decode_tokens_per_req = 0;
  bool reuse_prefix_caching = false;

  // === Derived values (computed from sub-config pointers, kept to avoid repeated derivation) ===
  QuantMode quant_method = QUANT_NONE;
  LinearComputeBackend quant_backend;

  // === Model-specific sub-config pointers (nullptr = feature not applicable) ===
  const MlaConfig* mla = nullptr;
  const DsaConfig* dsa = nullptr;
  const Dsv4AttnConfig* dsv4_attn = nullptr;  // also provides compress_rope_theta
  const MoeConfig* moe = nullptr;
  const MhcConfig* mhc = nullptr;
  const AttnResConfig* attn_res = nullptr;  // also provides attn_res_block_size

  const int* mrope_section_ptr = nullptr;
  const int* xdrope_section_ptr = nullptr;
  // Per-layer scale arrays (DeepSeekV3, pointer into Config-owned vector)
  const float* k_scales_ptr = nullptr;
  size_t k_scales_size = 0;
  const float* v_scales_ptr = nullptr;
  size_t v_scales_size = 0;
  // DSV4 runtime data
  std::any compress_cos_sin_cache_ptr;
  const std::vector<uint32_t>* dsv4_compress_ratios_ptr = nullptr;
  // llama4 attn tuning (no sub-struct, kept as direct fields)
  size_t attn_temperature_tuning = 0;
  float attn_scale = 0.0f;
  size_t floor_scale = 0;
};

// Where a device sits inside its CP group.
struct LayerCpPlacement {
  int cp_size{1};
  int cp_rank{0};
};

// Derives the placement of device_rank. attn_tp_size must be the CP-specific tp/cp value; passing
// tp/dp puts every device in a group of its own.
LayerCpPlacement ComputeLayerCpPlacement(int device_rank, size_t attn_tp_size_for_cp, size_t cp_size);

// Bridge function: converts BaseModelConfig to LayerCreateInfo.
// Overload for const BaseModelConfig& (production code path).
inline LayerCreateInfo ConvertModelConfigToLayerCreateInfo(const BaseModelConfig& mc) {
  LayerCreateInfo info;
  info.base_cfg = &mc;
  info.quant_method = mc.quant ? mc.quant->method : QUANT_NONE;
  info.quant_backend = mc.quant ? mc.quant->backend : DEFAULT_LINEAR_BACKEND;
  if (mc.mla) info.mla = mc.mla;
  info.dsa = mc.dsa;
  if (mc.dsv4_attn && (mc.num_hash_layers > 0 || (mc.mla && mc.mla->kv_lora_rank > 0))) info.dsv4_attn = mc.dsv4_attn;
  if (mc.moe) info.moe = mc.moe;
  if (mc.mhc && mc.mhc->hc_mult > 1) info.mhc = mc.mhc;
  if (mc.attn_res && mc.attn_res->attn_res_block_size > 0) info.attn_res = mc.attn_res;
  info.dsv4_compress_ratios_ptr = mc.dsv4_attn ? &mc.dsv4_attn->compress_ratios : nullptr;
  return info;
}

struct LayerCreationContext {
  LayerCreationContext() = default;
  LayerCreationContext(const LayerCreationContext& other)
      : base_weight(other.base_weight),
        matmul_layer_factory(other.matmul_layer_factory),
        moe_layer_factory(other.moe_layer_factory),
        workspace_mgr(other.workspace_mgr),
        secondary_workspace_mgr(other.secondary_workspace_mgr),
        context(other.context),
        base_cfg(other.base_cfg),
        runtime_config(other.runtime_config),
        buffer_mgr_(other.buffer_mgr_),
        rank(other.rank),
        pipeline_config(other.pipeline_config),
        weight_type(other.weight_type),
        input_type(other.input_type),
        output_type(other.output_type) {}

  std::shared_ptr<BaseWeight> base_weight;
  std::shared_ptr<MatMulLayerFactory> matmul_layer_factory;
  std::shared_ptr<MoeLayerFactory> moe_layer_factory;
  std::shared_ptr<LayerWorkspaceManager> workspace_mgr;

  // Secondary stream workspace for layers that execute in parallel on SecondaryComputeStream.
  // Symmetric with workspace_mgr: same type, same grow-only strategy, independent buffer.
  std::shared_ptr<LayerWorkspaceManager> secondary_workspace_mgr;

  std::shared_ptr<Context> context;
  const BaseModelConfig* base_cfg = nullptr;
  RuntimeConfig runtime_config;

  BufferManager* buffer_mgr_;

  int rank;
  PipelineConfig pipeline_config;

  DataType weight_type;
  DataType input_type;
  DataType output_type;

  void Init(std::shared_ptr<BaseWeight> base_weight_, std::shared_ptr<Context> context_, int rank_,
            PipelineConfig& pipeline_config_, const RuntimeConfig& runtime_config, BufferManager* buffer_mgr);
  void Init(std::shared_ptr<BaseWeight> base_weight_, std::shared_ptr<Context> context_, int rank_,
            PipelineConfig& pipeline_config_, const BaseModelConfig& model_config, const RuntimeConfig& runtime_config,
            BufferManager* buffer_mgr);

  // Initialize layers for a standalone auxiliary model (for example DFlash)
  // whose dimensions and weights differ from the process-wide target model.
  void InitStandalone(std::shared_ptr<BaseWeight> base_weight_, const BaseModelConfig* base_cfg_,
                      std::shared_ptr<Context> context_, int rank_, PipelineConfig& pipeline_config_,
                      const RuntimeConfig& runtime_config_, BufferManager* buffer_mgr);
};

// Attention layer creation parameters: a LayerCreateInfo view plus the two
// attention-specific fields (compress_rope_theta and the per-layer idx).
struct AttentionCreationConfig {
  LayerCreateInfo layer_info;  // Flattened layer creation params (replaces model_config)

  float compress_rope_theta;  // DSv4 compress rope theta (attention-specific)

  // Caution: idx is an offset of total layer num in current node, not same as layer_id in distributed mode.
  int idx;  // TODO(robertyuan): this param is strange, try to remove later
  // Set by Eagle3DraftRuntime: this attention instance owns the split Draft KV pool.
  bool use_draft_kv_pool = false;

  // Negative means an unbounded window. Auxiliary models such as DFlash may
  // override the window and causality per layer without changing the target model.
  int sliding_window = -1;
  bool is_causal = true;
};

struct LayernormCreationConfig {
  float layernorm_eps;
};

// Temp, remove later
struct ModelCreationConfig {
  AttentionCreationConfig attn_config;
  LayernormCreationConfig layernorm_config;

  void Init(const RuntimeConfig& runtime_config, std::shared_ptr<Context> context, const Tensor& cos_sin_cache_tensor_,
            const Tensor& compress_cos_sin_cache_tensor_, PositionEncoding position_encoding, bool reuse_prefix_caching,
            int layer_num_on_node, const int* mrope_section_ptr, const int* xdrope_section_ptr);
  void Init(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config, std::shared_ptr<Context> context,
            const Tensor& cos_sin_cache_tensor_, const Tensor& compress_cos_sin_cache_tensor_,
            PositionEncoding position_encoding, bool reuse_prefix_caching, int layer_num_on_node,
            const int* mrope_section_ptr, const int* xdrope_section_ptr);

  void InitStandalone(const BaseModelConfig& base_cfg, const RuntimeConfig& runtime_config,
                      const Tensor& cos_sin_cache_tensor_, PositionEncoding position_encoding,
                      bool reuse_prefix_caching, int layer_num_on_node);
};

}  // namespace ksana_llm
