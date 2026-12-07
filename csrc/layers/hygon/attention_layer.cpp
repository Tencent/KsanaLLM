/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU attention initialization using the shared parameter pack.
Supports default RoPE, text mRoPE, NO_ROPE and LEARNED_ABSOLUTE positions. Learned absolute
embeddings are applied by EmbLookupLayer, so attention uses its no-RoPE path.
Other position encodings and custom attention scale/temperature are unsupported.
==============================================================================*/
#include "layers/attention_layer.h"
#include "utils/singleton.h"

namespace ksana_llm {

Status AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                            std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  DISPATCH_BY_3_DTYPE(inter_data_type_, InitT, parameters, runtime_config, context, rank);
}

template <typename T>
Status AttentionLayer::InitT(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                             std::shared_ptr<Context> context, int rank) {
  if (parameters.size() < 32) {
    return Status(RET_INVALID_ARGUMENT, "DCU attention requires the complete initialization parameter pack.");
  }
  int parameter_index = 0;
  mm_quant_mode_ = std::any_cast<const QuantMode>(parameters[parameter_index++]);
  layernorm_eps_ = std::any_cast<const float>(parameters[parameter_index++]);
  use_qk_norm_ = std::any_cast<const bool>(parameters[parameter_index++]);
  layer_index_ = std::any_cast<const int>(parameters[parameter_index++]);
  layer_num_ = std::any_cast<const int>(parameters[parameter_index++]);
  int max_position_embeddings = std::any_cast<const int>(parameters[parameter_index++]);
  num_heads_ = std::any_cast<const int>(parameters[parameter_index++]);
  num_kv_heads_ = std::any_cast<const int>(parameters[parameter_index++]);
  head_size_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  stride_size_ = std::any_cast<const int>(parameters[parameter_index++]);
  tensor_para_size_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  kv_cache_dtype_ = std::any_cast<DataType>(parameters[parameter_index++]);
  k_scale_ = std::any_cast<const float>(parameters[parameter_index++]);
  v_scale_ = std::any_cast<const float>(parameters[parameter_index++]);
  uint32_t rotary_dim = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  float base = std::any_cast<const float>(parameters[parameter_index++]);
  qk_rope_head_dim_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  qk_nope_head_dim_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  q_lora_rank_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  kv_lora_rank_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  v_head_dim_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  bool is_neox = std::any_cast<const bool>(parameters[parameter_index++]);
  PositionEncoding position_encoding = std::any_cast<const PositionEncoding>(parameters[parameter_index++]);
  void* cos_sin_cache_ptr = std::any_cast<void*>(parameters[parameter_index++]);

  block_size_ = runtime_config.attn_backend_config.block_size;
  block_token_num_ = runtime_config.attn_backend_config.block_token_num;
  enable_qk_pre_norm_before_rotary_pos_ = std::any_cast<const bool>(parameters[parameter_index + 7]);
  if (parameters.size() > parameter_index + 8) {
    sliding_window_ = std::any_cast<const int>(parameters[parameter_index + 8]);
  }
  if (parameters.size() > parameter_index + 9) {
    is_causal_ = std::any_cast<const bool>(parameters[parameter_index + 9]);
  }
  use_qk_norm_ = use_qk_norm_ || enable_qk_pre_norm_before_rotary_pos_;

  if (num_heads_ <= 0 || num_kv_heads_ <= 0 || num_heads_ % num_kv_heads_ != 0 || head_size_ == 0) {
    return Status(RET_INVALID_ARGUMENT, "DCU attention requires positive compatible head geometry.");
  }
  const bool bf16_e5m2 = inter_data_type_ == TYPE_BF16 && kv_cache_dtype_ == TYPE_FP8_E5M2;
  if ((kv_cache_dtype_ != inter_data_type_ && !bf16_e5m2) || k_scale_ != 1.0f || v_scale_ != 1.0f) {
    return Status(RET_INVALID_ARGUMENT, "DCU attention requires unscaled activation KV or BF16/E5M2 KV.");
  }
  attn_scale_ = 1.0f / std::sqrt(static_cast<float>(head_size_));
  if (position_encoding == PositionEncoding::ROPE) {
    RoPEScalingFactor rope_scaling_factor_config = std::any_cast<const RoPEScalingFactor>(parameters[parameter_index]);
    // Text mRoPE repeats the scalar position on all three axes. The current
    // text-only attention metadata therefore uses the ordinary rotary kernel.
    const bool text_mrope = rope_scaling_factor_config.type == "mrope";
    if ((rope_scaling_factor_config.type != "default" && !text_mrope) || rope_scaling_factor_config.use_deepseek_rope ||
        rope_scaling_factor_config.use_deepseek_v4_rope) {
      return Status(RET_NOT_IMPLEMENTED,
                    fmt::format("DCU AttentionLayer supports default RoPE or text mRoPE (got '{}').",
                                rope_scaling_factor_config.type));
    }
    if (rotary_dim == 0 || rotary_dim % 2 != 0 || rotary_dim > head_size_ || max_position_embeddings <= 0 ||
        cos_sin_cache_ptr == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "DCU RoPE requires a valid cache and a positive even rotary dimension.");
    }
    rotary_embedding_cuda_.emplace();
    hipStream_t stream = context_->device->GetPrimaryComputeStream().Get();
    rotary_embedding_cuda_->SetConfig<T>(
        cos_sin_cache_ptr, rotary_dim, max_position_embeddings, base, head_size_, head_size_, num_heads_, num_kv_heads_,
        stride_size_, is_neox, stream, llm_kernels::hygon::RotaryEmbeddingType::DEFAULT,
        /*scaling_factor=*/1.0f, /*low_freq_factor=*/1.0f, /*high_freq_factor=*/4.0f,
        /*original_max_position_embeddings=*/8192, /*scaling_alpha=*/1.0f, /*mrope_section=*/nullptr,
        /*xdrope_section=*/nullptr, /*beta_fast=*/32.0f, /*beta_slow=*/1.0f, /*mscale=*/1.0f,
        /*mscale_all_dim=*/1.0f, /*use_deepseek_rope=*/false);
  } else if (position_encoding == PositionEncoding::NO_ROPE ||
             position_encoding == PositionEncoding::LEARNED_ABSOLUTE) {
    // Learned absolute positions are added by EmbLookupLayer; attention itself
    // is therefore identical to the no-RoPE path.
    no_rope_ = true;
    attn_temperature_tuning_ = std::any_cast<const size_t>(parameters[parameter_index + 2]) > 0;
    if (position_encoding == PositionEncoding::NO_ROPE) {
      attn_scale_ = std::any_cast<const float>(parameters[parameter_index + 3]);
    }
    floor_scale_ = std::any_cast<const size_t>(parameters[parameter_index + 4]);
    const float requested_scale = std::any_cast<const float>(parameters[parameter_index + 3]);
    const float default_scale = 1.0f / std::sqrt(static_cast<float>(head_size_));
    if (attn_temperature_tuning_ || floor_scale_ != 0 ||
        (requested_scale != 0.0f && requested_scale != default_scale)) {
      return Status(RET_NOT_IMPLEMENTED, "DCU attention does not support custom scale or temperature tuning.");
    }
    attn_scale_ = default_scale;
  } else {
    return Status(RET_NOT_IMPLEMENTED, "DCU attention position encoding is not supported.");
  }

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  return Status();
}

}  // namespace ksana_llm
