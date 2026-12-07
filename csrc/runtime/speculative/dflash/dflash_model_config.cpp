/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_model_config.h"

#include <fmt/format.h>

#include "utils/ret_code.h"

namespace ksana_llm {
namespace {

struct DFlashBaseModelConfig final : BaseModelConfig {
  QuantConfig owned_quant_config;
};

}  // namespace

std::shared_ptr<BaseModelConfig> CreateDFlashBaseModelConfig(const DFlashConfig& config) {
  auto model = std::make_shared<DFlashBaseModelConfig>();
  model->model_dir = config.model_dir;
  model->model_format = ModelFormat::PYTORCH_SAFETENSOR;
  model->type = "dflash2";
  model->weight_data_type = config.weight_data_type;
  model->head_num = config.num_attention_heads;
  model->num_key_value_heads = config.num_key_value_heads;
  model->size_per_head = config.head_dim;
  model->inter_size = config.intermediate_size;
  model->hidden_units = config.hidden_size;
  model->num_layer = config.num_hidden_layers;
  model->vocab_size = config.vocab_size;
  model->max_position_embeddings = static_cast<int>(config.max_position_embeddings);
  model->max_training_seq_len = config.max_position_embeddings;
  model->rotary_embedding = config.head_dim;
  model->rope_theta = config.rope_theta;
  model->layernorm_eps = config.rms_norm_eps;
  model->activation_function = "swiglu";
  model->enable_qk_pre_norm_before_rotary_pos = true;
  model->use_qk_norm = true;
  model->k_scales.assign(config.num_hidden_layers, 1.0f);
  model->v_scales.assign(config.num_hidden_layers, 1.0f);
  if (config.is_w8a8_int8) {
    model->owned_quant_config = config.quant_config;
    model->quant = &model->owned_quant_config;
  }
  return model;
}

RuntimeConfig CreateDFlashRuntimeConfig(const RuntimeConfig& target_runtime) {
  RuntimeConfig draft = target_runtime;
  draft.inter_data_type = TYPE_BF16;
  draft.attn_backend_config.kv_cache_dtype = TYPE_BF16;
  draft.attn_backend_config.kv_cache_dtype_str = "bfloat16";
  // The appended storage has already been materialized in the target layout.
  // Keeping this pointer would make any independently initialized MHA layout
  // append the six layers a second time.
  draft.dflash_config.reset();
  return draft;
}

PipelineConfig CreateDFlashPipelineConfig(const DFlashConfig& config, const PipelineConfig& target_pipeline) {
  PipelineConfig draft = target_pipeline;
  draft.lower_layer_idx = 0;
  draft.upper_layer_idx = static_cast<int16_t>(config.num_hidden_layers - 1);
  draft.lower_nextn_layer_idx = -1;
  draft.upper_nextn_layer_idx = -1;
  return draft;
}

Status ConfigureDFlashAttentionLayer(const DFlashConfig& config, size_t layer_idx,
                                     ModelCreationConfig* creation_config) {
  if (creation_config == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 model creation config is null");
  }
  if (layer_idx >= config.num_hidden_layers || layer_idx >= config.layer_types.size()) {
    return Status(RET_INVALID_ARGUMENT, fmt::format("DFlash2 attention layer {} is outside {} configured layers",
                                                    layer_idx, config.num_hidden_layers));
  }
  creation_config->attn_config.idx = static_cast<int>(layer_idx);
  const std::string& layer_type = config.layer_types[layer_idx];
  if (layer_type == "full_attention") {
    creation_config->attn_config.sliding_window = -1;
    // Match SGLang's DFlash contract: when the checkpoint has no explicit
    // is_causal field, full-attention draft layers are encoder-style.
    creation_config->attn_config.is_causal = false;
  } else if (layer_type == "sliding_attention") {
    creation_config->attn_config.sliding_window = static_cast<int>(config.sliding_window);
    creation_config->attn_config.is_causal = true;
  } else {
    return Status(RET_INVALID_ARGUMENT, "Unsupported DFlash2 attention type: " + layer_type);
  }
  return Status();
}

}  // namespace ksana_llm
