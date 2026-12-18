/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/attention_layer.h"

#include <cmath>
#include <cstdlib>
#include <string>

#include "configure/environment.h"
#include "device/device_utils.h"
#include "kernels/kunlun/rotary_embedding/rotary_embedding.h"
#include "utils/logger.h"

namespace ksana_llm {

bool AttentionLayer::IsSplitRopeFusionEnabled() {
  // Evaluated once per process. Set KLLM_KUNLUN_FUSE_SPLIT_ROPE=0 to fall back
  // to the legacy 3x copy2d + rotary_embedding_neox sequence.
  static const bool enabled = []() {
    const char* env = std::getenv("KLLM_KUNLUN_FUSE_SPLIT_ROPE");
    bool on = !(env != nullptr && std::string(env) == "0");
    KLLM_LOG_INFO << "AttentionLayer: fused split+rope (no QK-Norm) " << (on ? "enabled" : "disabled");
    return on;
  }();
  return enabled;
}

Status AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                            std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(BaseLayer::Init(parameters, runtime_config, context, rank));
  int parameter_index = 0;
  mm_quant_mode_ = std::any_cast<const QuantMode>(parameters[parameter_index++]);
  layernorm_eps_ = std::any_cast<const float>(parameters[parameter_index++]);
  use_qk_norm_ = std::any_cast<const bool>(parameters[parameter_index++]);
  layer_index_ = std::any_cast<const int>(parameters[parameter_index++]);
  layer_num_ = std::any_cast<const int>(parameters[parameter_index++]);
  max_position_embeddings_ = std::any_cast<const int>(parameters[parameter_index++]);
  num_heads_ = std::any_cast<const int>(parameters[parameter_index++]);
  num_kv_heads_ = std::any_cast<const int>(parameters[parameter_index++]);
  head_size_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  stride_size_ = std::any_cast<const int>(parameters[parameter_index++]);
  tensor_para_size_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  kv_cache_dtype_ = std::any_cast<DataType>(parameters[parameter_index++]);
  k_scale_ = std::any_cast<const float>(parameters[parameter_index++]);
  v_scale_ = std::any_cast<const float>(parameters[parameter_index++]);
  uint32_t rotary_dim = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  base_ = std::any_cast<const float>(parameters[parameter_index++]);
  qk_rope_head_dim_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  qk_nope_head_dim_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  q_lora_rank_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  kv_lora_rank_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  v_head_dim_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);

  bool is_neox = std::any_cast<const bool>(parameters[parameter_index++]);
  PositionEncoding position_encoding = std::any_cast<const PositionEncoding>(parameters[parameter_index++]);
  void* cos_sin_cache_ptr = std::any_cast<void*>(parameters[parameter_index++]);
  RoPEScalingFactor rope_scaling_factor_config = std::any_cast<const RoPEScalingFactor>(parameters[parameter_index++]);
  // max_batch_size (Ascend ATB 用，Kunlun 不需要但必须消费参数)
  (void)std::any_cast<const size_t>(parameters[parameter_index++]);

  attn_scale_ = 1.0f / std::sqrt(static_cast<float>(head_size_));
  attn_temperature_tuning_ = std::any_cast<const size_t>(parameters[parameter_index++]) > 0;
  const float attn_scale = std::any_cast<const float>(parameters[parameter_index++]);
  if (attn_scale > 0.0f) {
    attn_scale_ = attn_scale;
  }
  floor_scale_ = std::any_cast<const size_t>(parameters[parameter_index++]);

  // is_multi_token_forward (Ascend ATB flag, consume but unused on Kunlun)
  if (parameter_index < static_cast<int>(parameters.size())) {
    (void)std::any_cast<const bool>(parameters[parameter_index++]);
  }

  // mrope/xdrope section ptr (consume but unused on Kunlun)
  if (parameter_index < static_cast<int>(parameters.size())) {
    (void)parameters[parameter_index++];
  }

  // enable_qk_pre_norm_before_rotary_pos (Qwen3, GLM4-MoE: pre-RoPE QK norm)
  if (parameter_index < static_cast<int>(parameters.size())) {
    enable_qk_pre_norm_before_rotary_pos_ = std::any_cast<const bool>(parameters[parameter_index++]);
  }

  // LEARNED_ABSOLUTE (GPT-2 style, e.g. gpt_moe) carries position information via the
  // learned position embedding added at emb-lookup time, so attention must NOT apply RoPE.
  // Unlike NVIDIA (which gates RoPE on position_encoding==ROPE and thus skips it naturally),
  // the Kunlun forward paths gate RoPE on the configured rotary embedding, and
  // cos_sin_cache is allocated unconditionally for non-MLA models — so LEARNED_ABSOLUTE must
  // be folded into no_rope_ here or Q/K would be wrongly rotated.
  no_rope_ =
      (position_encoding == PositionEncoding::NO_ROPE || position_encoding == PositionEncoding::LEARNED_ABSOLUTE);

  block_size_ = runtime_config.attn_backend_config.block_size;
  block_token_num_ = runtime_config.attn_backend_config.block_token_num;

  // Fast bf16 (xbfloat16) MLA attention path switch, sourced from YAML
  // (setting.global.enable_fast_xbfp16_attn). Consumed by the Kunlun MLA layers only.
  enable_fast_xbfp16_attn_ = runtime_config.enable_fast_xbfp16_attn;

  if (rope_scaling_factor_config.use_deepseek_rope) {
    KLLM_CHECK(head_size_ == qk_nope_head_dim_ + qk_rope_head_dim_);
    rotary_dim = qk_rope_head_dim_;  // mla rope dim
  }
  if (rope_scaling_factor_config.type == "yarn" && rope_scaling_factor_config.use_deepseek_rope) {
    // Compute attn_scale_ for MLA attention kernels.
    // Formula: scale = 1/sqrt(qk_nope_head_dim + qk_rope_head_dim) * mscale * mscale
    float scaling_factor = rope_scaling_factor_config.factor;
    float mscale_all_dim = rope_scaling_factor_config.mscale_all_dim;
    float mscale = deepseek_yarn_get_mscale(scaling_factor, mscale_all_dim);
    if (rope_scaling_factor_config.use_deepseek_v4_rope) {
      mscale = 1.0f;
    }
    float qk_head_dim_scale = 1.0f / std::sqrt(static_cast<float>(qk_nope_head_dim_ + qk_rope_head_dim_));
    attn_scale_ = qk_head_dim_scale * mscale * mscale;
  }

  // Store the effective rotary width for the forward paths: the RoPE kernels take
  // (head_dim, rot_dim) separately and use rot_dim as the cos/sin-cache stride. For
  // partial-rotary models (e.g. Qwen3.5, rotary_dim = head_dim * 0.25) rot_dim != head_size_,
  // so the forward layers must not hard-code head_size_. Set AFTER the yarn override above.
  // Fall back to head_size_ if a model left rotary_embedding unset (0), preserving the
  // previous full-width behavior instead of rotating nothing.
  rotary_dim_ = (rotary_dim != 0) ? rotary_dim : head_size_;

  // DeepSeek YARN and V4.1's default RoPE both consume FP32 tables.
  const bool is_yarn = (rope_scaling_factor_config.type == "yarn");
  const bool is_deepseek_yarn = is_yarn && rope_scaling_factor_config.use_deepseek_rope;
  const auto& model_config = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  const bool is_dsv41 = model_config != nullptr && model_config->dsv41_attn != nullptr;
  const DataType cos_sin_cache_dtype = (is_deepseek_yarn || is_dsv41) ? DataType::TYPE_FP32 : inter_data_type_;

  rotary_embedding_klx_.reset();

  // Initialize the caller-owned table in the layout consumed by this attention path.
  // Other position encodings and null buffers leave the optional empty, so forward skips RoPE.
  if (position_encoding == PositionEncoding::ROPE && cos_sin_cache_ptr != nullptr) {
    kunlun::RotaryEmbeddingParam rope_params;
    rope_params.rotary_dim = rotary_dim;
    rope_params.max_position_embeddings = max_position_embeddings_;
    rope_params.base = base_;
    rope_params.is_neox = is_neox;
    // ModelBuffers allocated this layout using the same selection rule.
    rope_params.cache_layout = kunlun::GetCosSinCacheLayout(use_qk_norm_ || enable_qk_pre_norm_before_rotary_pos_,
                                                            rope_scaling_factor_config.use_deepseek_rope);
    if (is_yarn) {
      rope_params.rotary_embedding_type = kunlun::RotaryEmbeddingType::kYarnScaling;
      rope_params.scaling_factor = rope_scaling_factor_config.factor;
      rope_params.original_max_position_embeddings = rope_scaling_factor_config.original_max_position_embeddings;
      rope_params.beta_fast = rope_scaling_factor_config.beta_fast;
      rope_params.beta_slow = rope_scaling_factor_config.beta_slow;
      if (is_deepseek_yarn) {
        rope_params.mscale =
            deepseek_yarn_get_mscale(rope_params.scaling_factor, rope_scaling_factor_config.mscale) /
            deepseek_yarn_get_mscale(rope_params.scaling_factor, rope_scaling_factor_config.mscale_all_dim);
      } else {
        // Honor the EAGLE3 draft's precomputed attention factor, matching NVIDIA's initialization.
        rope_params.mscale = rope_scaling_factor_config.yarn_attention_factor >= 0.0f
                                 ? rope_scaling_factor_config.yarn_attention_factor
                                 : common_yarn_get_mscale(rope_params.scaling_factor);
      }
    }
    rotary_embedding_klx_.emplace();
    rotary_embedding_klx_->SetConfig(cos_sin_cache_ptr, rope_params);

    STATUS_CHECK_RETURN(
        rotary_embedding_klx_->InitCosSinCache(cos_sin_cache_dtype, context_->device->GetMemoryManageStream()));
    KLLM_LOG_DEBUG << "AttentionLayer: filled cos_sin_cache, rotary_dim=" << rotary_dim
                   << " max_pos=" << max_position_embeddings_ << " theta=" << base_ << " dtype=" << cos_sin_cache_dtype
                   << " mscale=" << rope_params.mscale << " is_yarn=" << is_yarn << " neox_layout="
                   << (rotary_embedding_klx_->GetCosSinCacheLayout() == kunlun::CosSinCacheLayout::kNeox);
  }

  return Status();
}

Status InitYarnRotaryEmbedding(std::optional<kunlun::RotaryEmbedding>& rotary_embedding_klx,
                               const RoPEScalingFactor& rope_scaling_factor_config, void* cos_sin_cache_ptr,
                               float rope_theta, int rope_head_dim, int max_seq_len, int head_dim, int n_heads,
                               bool is_neox, Stream& stream, DataType cache_dtype,
                               xpytorch::xpu::api::Context* cast_context) {
  KLLM_CHECK(rope_head_dim <= head_dim && n_heads > 0);
  if (cos_sin_cache_ptr == nullptr) {
    return Status(RET_RUNTIME_FAILED, "Kunlun YaRN rotary embedding requires a model-owned cos/sin buffer");
  }
  kunlun::RotaryEmbeddingParam rope_params;
  rope_params.rotary_dim = rope_head_dim;
  rope_params.max_position_embeddings = max_seq_len;
  rope_params.base = rope_theta;
  rope_params.is_neox = is_neox;
  rope_params.cache_layout = kunlun::CosSinCacheLayout::kCosSin;
  if (rope_scaling_factor_config.type == "yarn") {
    rope_params.rotary_embedding_type = kunlun::RotaryEmbeddingType::kYarnScaling;
    rope_params.scaling_factor = rope_scaling_factor_config.factor;
    rope_params.original_max_position_embeddings = rope_scaling_factor_config.original_max_position_embeddings;
    if (rope_scaling_factor_config.use_deepseek_rope) {
      rope_params.beta_fast = rope_scaling_factor_config.beta_fast;
      rope_params.beta_slow = rope_scaling_factor_config.beta_slow;
      if (rope_scaling_factor_config.use_deepseek_v4_rope) {
        rope_params.mscale =
            AttentionLayer::deepseek_yarn_get_mscale(rope_params.scaling_factor, rope_scaling_factor_config.mscale) /
            AttentionLayer::deepseek_yarn_get_mscale(rope_params.scaling_factor,
                                                     rope_scaling_factor_config.mscale_all_dim);
      }
    } else {
      rope_params.mscale = rope_scaling_factor_config.yarn_attention_factor >= 0.0f
                               ? rope_scaling_factor_config.yarn_attention_factor
                               : AttentionLayer::common_yarn_get_mscale(rope_params.scaling_factor);
    }
  } else if (rope_scaling_factor_config.type != "default") {
    return Status(RET_RUNTIME_FAILED,
                  "Kunlun rotary embedding: unsupported rope scaling type " + rope_scaling_factor_config.type);
  }
  rotary_embedding_klx.emplace();
  rotary_embedding_klx->SetConfig(cos_sin_cache_ptr, rope_params);
  return rotary_embedding_klx->InitCosSinCache(cache_dtype, stream, cast_context);
}

}  // namespace ksana_llm
