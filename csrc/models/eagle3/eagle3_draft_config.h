/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "configure/json_config_utils.h"
#include "configure/model_structures.h"
#include "models/llama/llama_model_config.h"
#include "nlohmann/json.hpp"
#include "utils/logger.h"
#include "utils/string_utils.h"

namespace ksana_llm {

namespace eagle3_internal {

// The draft FC consumes the concatenation of exactly three target hidden states: [T, 3 * H].
constexpr size_t AUX_LAYER_INPUT_NUM = 3;

inline std::vector<uint32_t> ResolveAuxLayerInputs(const nlohmann::json& config_json, uint32_t target_num_layer) {
  std::vector<uint32_t> aux_layer_inputs;
  bool from_explicit_config = false;
  // The key may sit at the draft config top level or nested under "eagle_config" (Kimi-K2.6 style).
  // EAGLE3 training scripts also name it inconsistently; accept both spellings before falling back.
  std::vector<const nlohmann::json*> scopes = {&config_json};
  if (config_json.contains("eagle_config") && config_json.at("eagle_config").is_object()) {
    scopes.push_back(&config_json.at("eagle_config"));
  }
  for (const nlohmann::json* scope : scopes) {
    for (const char* const key : {"eagle_aux_hidden_state_layer_ids", "aux_hidden_state_layer_ids"}) {
      if (!scope->contains(key)) {
        continue;
      }
      KLLM_CHECK_WITH_INFO(scope->at(key).is_array() && !scope->at(key).empty(),
                           fmt::format("EAGLE3 '{}' must be a non-empty array of target layer ids.", key));
      aux_layer_inputs = scope->at(key).get<std::vector<uint32_t>>();
      from_explicit_config = true;
      KLLM_LOG_INFO << fmt::format("EAGLE3 aux layer inputs taken from draft config key '{}'.", key);
      break;
    }
    if (from_explicit_config) {
      break;
    }
  }
  if (aux_layer_inputs.empty()) {
    // The default {2, N/2, N-3} first becomes three distinct in-range ids at N=7. Check before
    // evaluating N-3 so a small unsigned layer count cannot wrap to UINT32_MAX.
    KLLM_CHECK_WITH_INFO(
        target_num_layer >= 7,
        fmt::format("Target model has only {} layers; at least 7 layers are required to derive the default EAGLE3 "
                    "aux layer inputs. Configure three explicit aux layer ids for a smaller target.",
                    target_num_layer));
    aux_layer_inputs = {2u, target_num_layer / 2u, target_num_layer - 3u};
    KLLM_LOG_INFO << "EAGLE3 aux layer inputs not declared in draft config, using the default low/mid/high split.";
  }
  KLLM_CHECK_WITH_INFO(aux_layer_inputs.size() == eagle3_internal::AUX_LAYER_INPUT_NUM,
                       fmt::format("EAGLE3 requires exactly {} aux layer inputs, got {}.",
                                   eagle3_internal::AUX_LAYER_INPUT_NUM, aux_layer_inputs.size()));
  // Decoder-input semantics: capture runs after layer k-1, so 0 is unreachable and k > num_layer is
  // never produced. Duplicates would leave later fc slots unwritten while the weight width still matches.
  for (size_t i = 0; i < aux_layer_inputs.size(); ++i) {
    const uint32_t id = aux_layer_inputs[i];
    KLLM_CHECK_WITH_INFO(id >= 1 && id <= target_num_layer,
                         fmt::format("EAGLE3 aux layer id {} is outside [1, {}].", id, target_num_layer));
    for (size_t j = 0; j < i; ++j) {
      KLLM_CHECK_WITH_INFO(id != aux_layer_inputs[j], fmt::format("EAGLE3 aux layer id {} is duplicated.", id));
    }
  }
  return aux_layer_inputs;
}

}  // namespace eagle3_internal

inline const char* GetEagle3ArchitectureName(Eagle3Architecture architecture) {
  switch (architecture) {
    case Eagle3Architecture::kLlamaForCausalLMEagle3:
      return "LlamaForCausalLMEagle3";
    case Eagle3Architecture::kEagle3DeepseekV2ForCausalLM:
      return "Eagle3DeepseekV2ForCausalLM";
    case Eagle3Architecture::kNone:
      return "";
  }
  return "";
}

// Discover an EAGLE3 capability from <model_dir>/draft_model/config.json. Unknown architectures
// share that directory with MTP/NextN and stay disabled. Target-dependent parsing is deferred
// until the runtime enables EAGLE3.
inline void DiscoverEagle3DraftConfig(const std::string& model_dir, Eagle3DraftConfig& eagle3_config) {
  eagle3_config = {};
  const std::string draft_model_path = model_dir + "/draft_model";
  const nlohmann::json config_json = ReadJsonFromFile(draft_model_path + "/config.json");
  if (!config_json.contains("architectures") || !config_json["architectures"].is_array() ||
      config_json["architectures"].empty() || !config_json["architectures"][0].is_string()) {
    return;
  }
  const std::string architecture_name = config_json["architectures"][0].get<std::string>();
  if (architecture_name == GetEagle3ArchitectureName(Eagle3Architecture::kLlamaForCausalLMEagle3)) {
    eagle3_config.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;
  } else if (architecture_name == GetEagle3ArchitectureName(Eagle3Architecture::kEagle3DeepseekV2ForCausalLM)) {
    eagle3_config.architecture = Eagle3Architecture::kEagle3DeepseekV2ForCausalLM;
  } else {
    KLLM_LOG_INFO << fmt::format(
        "Found draft model at {} with architecture '{}', which is not a known EAGLE3 draft; EAGLE3 stays disabled.",
        draft_model_path, architecture_name);
    return;
  }
  eagle3_config.draft_model_path = draft_model_path;
  KLLM_LOG_INFO << fmt::format(
      "Discovered EAGLE3 draft at {} with architecture '{}'; full config parsing is deferred until EAGLE3 is enabled.",
      draft_model_path, architecture_name);
}

// Fully parse and validate a previously discovered EAGLE3 draft.
//
// Target geometry comes from the already-parsed target config and is used for the aux-layer defaults
// and for compatibility checks required by the shared embedding/vocabulary path. Architecture identity
// is re-read from config.json; this function parses LlamaForCausalLMEagle3 geometry only.
inline void ParseEagle3DraftConfig(const std::string& model_dir, uint32_t target_num_layer,
                                   uint32_t target_hidden_units, uint32_t target_vocab_size,
                                   Eagle3DraftConfig& eagle3_config) {
  const std::string draft_model_path = model_dir + "/draft_model";
  const nlohmann::json config_json = ReadJsonFromFile(draft_model_path + "/config.json");
  KLLM_CHECK_WITH_INFO(!config_json.empty(),
                       fmt::format("EAGLE3 draft config is missing or empty: {}/config.json.", draft_model_path));
  const std::string architecture_name = config_json.at("architectures").at(0).get<std::string>();
  KLLM_CHECK_WITH_INFO(architecture_name == GetEagle3ArchitectureName(Eagle3Architecture::kLlamaForCausalLMEagle3),
                       fmt::format("EAGLE3 draft architecture '{}' is not implemented.", architecture_name));

  Eagle3DraftConfig parsed_config;
  parsed_config.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;

  parsed_config.hidden_size = config_json.value("hidden_size", 0u);
  KLLM_CHECK_WITH_INFO(parsed_config.hidden_size == target_hidden_units,
                       fmt::format("EAGLE3 draft hidden_size {} does not match target hidden_size {}.",
                                   parsed_config.hidden_size, target_hidden_units));

  parsed_config.vocab_size = config_json.value("vocab_size", 0u);
  KLLM_CHECK_WITH_INFO(parsed_config.vocab_size == target_vocab_size,
                       fmt::format("EAGLE3 draft vocab_size {} does not match target vocab_size {}. The current "
                                   "integration reuses the target embedding and has no vocabulary remapping path.",
                                   parsed_config.vocab_size, target_vocab_size));

  // Hot-token pruned drafts keep the target embedding but ship a narrow lm_head plus a d2t diff map.
  // Equal (or absent) means a full-vocab draft that needs no mapping.
  parsed_config.draft_vocab_size = config_json.value("draft_vocab_size", parsed_config.vocab_size);
  KLLM_CHECK_WITH_INFO(parsed_config.draft_vocab_size <= parsed_config.vocab_size,
                       fmt::format("EAGLE3 draft draft_vocab_size {} exceeds vocab_size {}.",
                                   parsed_config.draft_vocab_size, parsed_config.vocab_size));

  parsed_config.intermediate_size = config_json.value("intermediate_size", 0u);
  parsed_config.head_num = config_json.value("num_attention_heads", 0u);
  parsed_config.kv_head_num = config_json.value("num_key_value_heads", parsed_config.head_num);
  parsed_config.size_per_head = config_json.value(
      "head_dim", parsed_config.head_num > 0 ? parsed_config.hidden_size / parsed_config.head_num : 0);
  parsed_config.max_position_embeddings = config_json.value("max_position_embeddings", 0);
  parsed_config.rms_norm_eps = config_json.value("rms_norm_eps", 1e-6f);
  parsed_config.rope_theta = config_json.value("rope_theta", 50000.0f);

  RoPEScalingFactor& rope = parsed_config.rope_scaling_factor_config;
  if (config_json.contains("rope_scaling") && config_json.at("rope_scaling").is_object()) {
    const auto& rope_json = config_json.at("rope_scaling");
    rope.type = rope_json.value("type", rope_json.value("rope_type", std::string("default")));
    rope.factor = rope_json.value("factor", 1.0f);
    rope.original_max_position_embeddings =
        rope_json.value("original_max_position_embeddings", parsed_config.max_position_embeddings);
    rope.beta_fast = rope_json.value("beta_fast", 32.0f);
    rope.beta_slow = rope_json.value("beta_slow", 1.0f);
    rope.mscale = rope_json.value("mscale", 1.0f);
    rope.mscale_all_dim = rope_json.value("mscale_all_dim", 1.0f);
    // A multimodal target (Qwen3-VL) trains its draft with the same M-RoPE layout; mirror
    // ParseRopeScaling's mrope branch (type rewrite + prefix sum for the MRotaryEmbedding kernel).
    if (rope_json.contains("mrope_section")) {
      KLLM_CHECK_WITH_INFO(rope.type == "default" || rope.type == "mrope",
                           fmt::format("EAGLE3 draft declares mrope_section together with rope type '{}'; only the "
                                       "unscaled default layout is supported.",
                                       rope.type));
      rope.type = "mrope";
      auto& mrope_section = rope.mrope_section;
      mrope_section = rope_json["mrope_section"].get<std::vector<int>>();
      KLLM_CHECK_WITH_INFO(mrope_section.size() == 3,
                           fmt::format("EAGLE3 draft mrope_section must hold 3 entries, got {}.",
                                       mrope_section.size()));
      for (int i = 1; i < 3; i++) {
        mrope_section[i] += mrope_section[i - 1];
      }
      rope.mrope_interleaved = rope_json.value("mrope_interleaved", false);
    }
    // Match HF transformers _compute_yarn_parameters (transformers>=4.51 produced this checkpoint):
    // when BOTH mscale and mscale_all_dim are present the YaRN attention_factor is
    // get_mscale(f,mscale)/get_mscale(f,mscale_all_dim) -- which cancels to 1.0 for this draft --
    // rather than the plain-YaRN 0.1*ln(f)+1 (~1.416 at factor=64). Capturing *presence* here (not
    // just the defaulted value) is what stops AttentionLayer::InitT over-scaling the draft's cos/sin,
    // which over-sharpens attention and makes acceptance decay as the sequence grows. Absent fields
    // leave yarn_attention_factor unset (<0), preserving the plain-YaRN default for other drafts.
    if (rope_json.contains("mscale") && rope_json.contains("mscale_all_dim")) {
      auto yarn_get_mscale = [](float scale, float m) {
        return scale <= 1.0f ? 1.0f : 0.1f * m * std::log(scale) + 1.0f;
      };
      rope.yarn_attention_factor =
          yarn_get_mscale(rope.factor, rope.mscale) / yarn_get_mscale(rope.factor, rope.mscale_all_dim);
    }
  }
  // The draft is a plain Llama-style MHA head: it applies RoPE over the full head_dim and follows the
  // standard YaRN convention, unlike the MLA target which uses DeepSeek-YaRN over qk_rope_head_dim only.
  rope.use_deepseek_rope = false;
  rope.use_deepseek_v4_rope = false;

  parsed_config.aux_layer_inputs = eagle3_internal::ResolveAuxLayerInputs(config_json, target_num_layer);
  parsed_config.draft_model_path = draft_model_path;
  parsed_config.draft_layer_idx = static_cast<int32_t>(target_num_layer);
  eagle3_config = parsed_config;

  KLLM_LOG_INFO << fmt::format(
      "Detected EAGLE3 draft at {}: hidden_size={}, intermediate_size={}, head_num={}, kv_head_num={}, "
      "head_dim={}, vocab_size={}, draft_vocab_size={}, rms_norm_eps={}, rope_theta={}, rope_type={}, "
      "rope_factor={}, rope_attention_factor={}, aux_layer_inputs={}, draft_layer_idx={}",
      draft_model_path, parsed_config.hidden_size, parsed_config.intermediate_size, parsed_config.head_num,
      parsed_config.kv_head_num, parsed_config.size_per_head, parsed_config.vocab_size,
      parsed_config.draft_vocab_size, parsed_config.rms_norm_eps, parsed_config.rope_theta, rope.type,
      rope.factor, rope.yarn_attention_factor, Vector2Str(parsed_config.aux_layer_inputs),
      parsed_config.draft_layer_idx);
}

inline bool HasEagle3Draft(const Eagle3DraftConfig& eagle3_config) { return !eagle3_config.draft_model_path.empty(); }

inline bool HasEagle3Draft(const Eagle3DraftConfig* eagle3) { return eagle3 && HasEagle3Draft(*eagle3); }

inline bool IsEagle3Active(const Eagle3DraftConfig& eagle3_config, size_t eagle3_step_num) {
  return HasEagle3Draft(eagle3_config) && eagle3_step_num > 0;
}

inline bool IsEagle3Active(const Eagle3DraftConfig* eagle3, size_t eagle3_step_num) {
  return HasEagle3Draft(eagle3) && eagle3_step_num > 0;
}

// Draft-local layer index in its own 1-layer model and KV pool (SGLang: layers.0 / midlayer).
inline constexpr int kEagle3DraftLocalLayerIdx = 0;

// MhaBlockCacheLayout / ModelCreationConfig need a BaseModelConfig, not Eagle3DraftConfig. Overlay
// draft geometry onto a Llama config and drop MLA/MoE/DSA pointers so the draft cannot inherit the
// target's attention layout.
inline void FillEagle3DraftModelConfig(const BaseModelConfig& target, LlamaModelConfig& draft) {
  const Eagle3DraftConfig& eagle3_config = *target.eagle3;
  KLLM_CHECK_WITH_INFO(eagle3_config.architecture == Eagle3Architecture::kLlamaForCausalLMEagle3,
                       fmt::format("EAGLE3 draft architecture '{}' is not implemented.",
                                   GetEagle3ArchitectureName(eagle3_config.architecture)));
  const std::string& rope_type = eagle3_config.rope_scaling_factor_config.type;
  // 'mrope' is the multimodal layout a Qwen3-VL draft inherits from its target; it needs no scaling factor.
  KLLM_CHECK_WITH_INFO(rope_type == "yarn" || rope_type == "default" || rope_type == "mrope",
                       fmt::format("EAGLE3 draft expects rope_scaling.type 'yarn', 'default' or 'mrope', got '{}'.",
                                   rope_type));
  draft.weight_data_type = target.weight_data_type;
  draft.model_format = target.model_format;
  draft.model_dir = target.model_dir;
  draft.path = target.path;
  draft.type = "llama";
  draft.mla = nullptr;
  draft.dsa = nullptr;
  draft.dsv4_attn = nullptr;
  draft.moe = nullptr;
  draft.dspark = nullptr;
  draft.eagle3 = target.eagle3;
  draft.quant = target.quant;
  draft.hidden_units = eagle3_config.hidden_size;
  draft.inter_size = eagle3_config.intermediate_size;
  draft.head_num = eagle3_config.head_num;
  draft.num_key_value_heads = eagle3_config.kv_head_num;
  draft.size_per_head = eagle3_config.size_per_head;
  draft.rotary_embedding = eagle3_config.size_per_head;
  draft.rope_theta = eagle3_config.rope_theta;
  draft.layernorm_eps = eagle3_config.rms_norm_eps;
  draft.max_position_embeddings = eagle3_config.max_position_embeddings;
  draft.rope_scaling_factor_config = eagle3_config.rope_scaling_factor_config;
  draft.vocab_size = eagle3_config.vocab_size;
  // One-layer draft model. Physical KV and attn_config.idx are local (layer 0);
  // draft_layer_idx remains the Target-side logical slot for aux capture / logging.
  draft.num_layer = 1;
  draft.k_scales.assign(1, 1.0f);
  draft.v_scales.assign(1, 1.0f);
}

}  // namespace ksana_llm
