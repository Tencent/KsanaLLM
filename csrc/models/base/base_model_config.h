/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>
#include <vector>

#include "configure/model_structures.h"
#include "device/device_types.h"
#include "models/base/model_arch.h"
#include "models/base/model_format.h"
#include "utils/search_path.h"

namespace ksana_llm {

// Forward declarations for LayerCreateInfo parameter types.
class RuntimeConfig;
struct Tensor;
struct LayerCreateInfo;

// The base class of all model configs.
// Holds ~50 fields (value members + sub-config pointers) shared across the supported
// architectures. Model-specific sub-configs (MoE/MLA/DSA/quantization details, etc.) belong
// in each model's own Config subclass (e.g. DeepSeekV3Config, LlamaModelConfig).
struct BaseModelConfig {
  BaseModelConfig() = default;
  // The sub-config members are owned by subclasses and referenced by raw pointers
  // below; copying would silently alias them across objects. Forbid copies to
  // prevent dangling/aliased sub-config pointers.
  BaseModelConfig(const BaseModelConfig&) = delete;
  BaseModelConfig& operator=(const BaseModelConfig&) = delete;

  virtual ~BaseModelConfig();

  // === Identity & paths (8 fields) ===
  ModelArchitecture model_arch = ModelArchitecture::ARCH_LLAMA;
  std::string model_dir;
  ModelFormat model_format = ModelFormat::PYTORCH_BIN;
  bool is_embedding_model = false;
  std::string type;
  std::string path;
  std::string tokenizer_path;
  ModelFileFormat model_file_format = BIN;

  // === Architecture parameters (19 fields; several are architecture-specific with safe defaults) ===
  DataType weight_data_type = TYPE_INVALID;
  size_t head_num = 0;
  size_t num_key_value_heads = 0;  // GQA: defaults to 0 (maps to head_num when 0)
  uint32_t size_per_head = 0;
  uint32_t inter_size = 0;
  uint32_t hidden_units = 0;
  uint32_t num_layer = 0;
  uint32_t num_nextn_predict_layers = 0;              // MTP layers, defaults to 0 for non-MTP models
  bool use_linear_attn = false;                       // Mamba/linear attention
  bool enable_add_qkv_bias = false;                   // QKV bias (ChatGLM, Qwen, Llama)
  bool enable_qk_pre_norm_before_rotary_pos = false;  // pre-RoPE QK Norm (Qwen3)
  bool use_qk_norm = false;                           // QK Norm (HunyuanTurbo, ArcHunyuanVideo)
  int cla_share_factor = 0;                           // CLA sharing factor (HunyuanTurbo)
  int num_deepstack_layers = 0;                       // DeepStack layers (Qwen)
  PoolingType pooling_type = PoolingType::LAST;       // pooling type (QwenEmbedding)
  bool normalize_embedding = true;                    // normalize embedding (QwenEmbedding)

  // === Token & sequence (8 fields, all models) ===
  uint32_t vocab_size = 0;
  uint32_t start_id = 0;
  std::vector<uint32_t> end_ids;
  uint32_t pad_id = 0;
  int max_position_embeddings = 0;
  size_t max_training_seq_len = 0;
  size_t ptp_step_num = 0;
  uint32_t ptp_token_id = 0;

  // === RoPE / position encoding (3 fields, all models) ===
  uint32_t rotary_embedding = 0;
  float rope_theta = 0.0f;
  RoPEScalingFactor rope_scaling_factor_config;

  // === Normalization & activation (2 fields, all models) ===
  float layernorm_eps = 0.0f;
  std::string activation_function{"swiglu"};

  // === Embedding (2 fields, all models) ===
  bool tie_word_embeddings = false;
  bool exist_tie_embeddings_param = true;

  // === Model-specific sub-config pointers (nullptr = feature not applicable) ===
  const MoeConfig* moe = nullptr;
  const DsparkConfig* dspark = nullptr;
  const Eagle3DraftConfig* eagle3 = nullptr;
  const MhcConfig* mhc = nullptr;
  const AttnResConfig* attn_res = nullptr;
  const MlaConfig* mla = nullptr;
  const DsaConfig* dsa = nullptr;
  const Dsv4AttnConfig* dsv4_attn = nullptr;
  const Dsv41AttnConfig* dsv41_attn = nullptr;
  const GdnConfig* gdn = nullptr;
  const KimiLinearAttnConfig* kimi_linear = nullptr;
  const QuantConfig* quant = nullptr;

  // Config-owned EAGLE3 draft descriptor (DeepSeekV3 family, Qwen); nullptr rejects eagle3_step_num > 0.
  // The schedule parser resolves the target-dependent draft geometry through this hook.
  virtual Eagle3DraftConfig* MutableEagle3DraftConfig() { return nullptr; }

  // Whether the given global (model-wide, 0-based) layer index runs full attention.
  bool IsFullLayer(uint32_t layer_idx) const {
    if (kimi_linear != nullptr) {
      return !kimi_linear->IsKdaLayer(static_cast<int>(layer_idx));
    }
    if (gdn != nullptr) {
      return gdn->IsFullAttentionLayer(layer_idx);
    }
    return true;
  }

  // Routed experts the given layer routes over: the backbone's `moe->num_experts` everywhere except
  // V4.1's DSpark draft stages, which run a smaller MoE (128 vs 384); `layer_idx` is the absolute
  // decoder layer index (loading rewrites the stages from `mtp.<k>` to `layers.<num_layer + k>`).
  size_t NumRoutedExpertsForLayer(int layer_idx) const {
    const size_t backbone = moe != nullptr ? moe->num_experts : 0;
    if (dspark == nullptr || layer_idx < 0 || static_cast<size_t>(layer_idx) < num_layer) {
      return backbone;
    }
    return dspark->RoutedExperts(backbone);
  }

  // Experts per token for the given layer: the backbone's `moe->experts_topk` everywhere except
  // V4.1's DSpark draft stages, which route to fewer experts per token (3 vs 6). Same layer-index
  // convention and fallback semantics as NumRoutedExpertsForLayer.
  size_t NumExpertsPerTokForLayer(int layer_idx) const {
    const size_t backbone = moe != nullptr ? moe->experts_topk : 0;
    if (dspark == nullptr || layer_idx < 0 || static_cast<size_t>(layer_idx) < num_layer) {
      return backbone;
    }
    return dspark->ExpertsPerTok(backbone);
  }

  // KV scales are required by every model (unconditionally dereferenced during
  // layer creation), so they are value members instead of optional pointers.
  std::vector<float> k_scales;
  std::vector<float> v_scales;

  // === Shared value fields with safe defaults (some models leave them at default) ===
  std::vector<QuantConfig> sub_quant_configs;
  float swiglu_limit = 0.0f;
  uint32_t num_hash_layers = 0;
  bool is_visual = false;
  // 词表外的多模态 pad 在查表副本里夹回这个占位。-1 表示夹到 vocab_size-1。
  // DeepSeek-V4.1 的 MoE 用 input_ids == image_token_id 选择视觉 bias，不能夹成词表末位。
  int mm_prefix_image_token_id = -1;
};

}  // namespace ksana_llm
