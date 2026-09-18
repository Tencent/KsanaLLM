/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "device/device_types.h"

namespace ksana_llm {

// ============================================================================
// Model sub-structures shared across the codebase (RoPE scaling, MoE/MLA/DSA
// attention configs, quantization configs, etc.).
// ============================================================================

struct RoPEScalingFactor {
  std::string type{"default"};
  float factor{1.0f};
  float low_freq_factor{1.0f};
  float high_freq_factor{4.0f};
  int original_max_position_embeddings{8192};
  bool has_alpha{false};
  float scaling_alpha{1.0f};          // for dynamic alpha rope
  std::vector<int> mrope_section{};   // for multimodal rope
  bool mrope_interleaved{false};      // for qwen3-vl: interleaved rotary embedding
  std::vector<int> xdrope_section{};  // for arc-hunyuan-video

  // deepseek-yarn config params
  bool use_deepseek_rope{false};
  float beta_fast{32.0f};
  float beta_slow{1.0f};
  float mscale{1.0f};
  float mscale_all_dim{1.0f};
  bool use_deepseek_v4_rope{false};
  // <0 means unset; EAGLE3 draft writes HF get_mscale(mscale)/get_mscale(mscale_all_dim) here.
  float yarn_attention_factor{-1.0f};
};

enum QuantMode {
  QUANT_NONE,
  QUANT_GPTQ,
  QUANT_AWQ,
  QUANT_FP8_E4M3,
  QUANT_BLOCK_FP8_E4M3,
  QUANT_W4A8_AWQ,
  QUANT_W4A8_KLX,  // Kunlun W4A8 format: INT8 per-channel (no input_scale), dynamic per-token activation quant
  MOE_QUANT_NONE,
  MOE_QUANT_BLOCK_FP8_E4M3,
  MOE_QUANT_FP8_E4M3,
  MOE_QUANT_GPTQ
};

inline std::string GetQuantModeString(QuantMode quant_mode) {
  static const std::unordered_map<QuantMode, std::string> quant_mode_map{
      {QUANT_NONE, "None"},
      {QUANT_GPTQ, "GPTQ"},
      {QUANT_AWQ, "AWQ"},
      {QUANT_FP8_E4M3, "FP8_E4M3"},
      {QUANT_BLOCK_FP8_E4M3, "BLOCK_FP8_E4M3"},
      {QUANT_W4A8_AWQ, "W4A8_AWQ"},
      {QUANT_W4A8_KLX, "W4A8_KLX"},
      {MOE_QUANT_NONE, "MOE_QUANT None"},
      {MOE_QUANT_BLOCK_FP8_E4M3, "MOE_QUANT BLOCK_FP8_E4M3"},
      {MOE_QUANT_FP8_E4M3, "MOE_QUANT FP8_E4M3"},
      {MOE_QUANT_GPTQ, "MOE_QUANT GPTQ"}};
  return quant_mode_map.count(quant_mode) ? quant_mode_map.at(quant_mode) : "Unknown";
}

enum LinearComputeBackend {
  DEFAULT_LINEAR_BACKEND,
  CUTLASS_LINEAR_BACKEND,
  MARLIN_LINEAR_BACKEND,
  MACHETE_LINEAR_BACKEND
};

inline std::string GetLinearComputeBackendString(LinearComputeBackend linear_compute_backend) {
  static const std::unordered_map<LinearComputeBackend, std::string> linear_compute_backend_map{
      {DEFAULT_LINEAR_BACKEND, "default_linear"},
      {CUTLASS_LINEAR_BACKEND, "cutlass_linear"},
      {MARLIN_LINEAR_BACKEND, "marlin_linear"},
      {MACHETE_LINEAR_BACKEND, "machete_linear"}};
  return linear_compute_backend_map.count(linear_compute_backend)
             ? linear_compute_backend_map.at(linear_compute_backend)
             : "Unknown";
}

enum MoeComputeBackend {
  DEFAULT_MOE_BACKEND,
  CUTLASS_MOE_BACKEND,
  MARLIN_MOE_BACKEND,
  TRITON_MOE_BACKEND,
  HUMMING_W4A16_MOE_BACKEND,
  HUMMING_W4A8_MOE_BACKEND,
  HPC_MOE_BACKEND
};

inline std::string GetMoeComputeBackendString(MoeComputeBackend moe_compute_backend) {
  static const std::unordered_map<MoeComputeBackend, std::string> moe_compute_backend_map{
      {DEFAULT_MOE_BACKEND, "default_moe"},
      {CUTLASS_MOE_BACKEND, "cutlass_moe"},
      {MARLIN_MOE_BACKEND, "marlin_moe"},
      {TRITON_MOE_BACKEND, "triton_moe"},
      {HUMMING_W4A16_MOE_BACKEND, "humming_w4a16_moe"},
      {HUMMING_W4A8_MOE_BACKEND, "humming_w4a8_moe"},
      {HPC_MOE_BACKEND, "hpc_moe"}};
  return moe_compute_backend_map.count(moe_compute_backend) ? moe_compute_backend_map.at(moe_compute_backend)
                                                            : "Unknown";
}

enum class DistributedCommunicationType {
  DEFAULT = 0,
  SCATTER = 1,
  ALLTOALL = 2,
};

enum class PoolingType {
  LAST = 0,
  CLS = 1,
  MEAN = 2,
};

inline std::string GetPoolingTypeString(PoolingType pooling_type) {
  static const std::unordered_map<PoolingType, std::string> pooling_type_map{
      {PoolingType::LAST, "last"}, {PoolingType::CLS, "cls"}, {PoolingType::MEAN, "mean"}};
  return pooling_type_map.count(pooling_type) ? pooling_type_map.at(pooling_type) : "Unknown";
}

struct QuantConfig {
  QuantMode method = QUANT_NONE;
  size_t bits = 4;
  size_t group_size = 128;
  std::vector<size_t> weight_block_size;
  bool desc_act = false;
  bool input_scale = false;
  LinearComputeBackend backend = DEFAULT_LINEAR_BACKEND;
  bool is_fp8_blockwise = false;
  bool is_checkpoint_fp8_serialized = false;
  bool is_activation_scheme_static = false;
  bool enable_moe_int4 = false;
  std::string scale_fmt{"none"};
  bool is_compressed_tensors = false;
  std::vector<std::string> pattern_layers;
  std::vector<std::string> ignored_layers;
  std::string expert_dtype{"none"};
};

struct MoeConfig {
  size_t num_experts{1};
  size_t num_shared_experts{0};
  size_t experts_topk{0};
  size_t moe_inter_size{0};
  size_t first_k_dense_replace = 0;
  size_t shared_expert_inter_size = 0;
  uint32_t num_expert_group = 1;
  uint32_t expert_groups_topk = 1;
  std::string scoring_func = "softmax";
  std::string topk_method = "greedy";
  bool norm_topk_prob = false;
  bool use_e_score_correction_bias = false;
  float routed_scaling_factor = 1.0f;
  size_t routed_expert_hidden_size = 0;
  bool latent_moe_use_norm = false;
  // SiTU activation params (Kimi K3): situ_beta > 0 enables SiTU in place of SwiGLU.
  float situ_beta = 0.0f;
  float situ_linear_beta = 0.0f;
  bool use_vllm_moe = false;
  size_t interleave_moe_layer_step = 1;
  std::vector<size_t> moe_layers;
  bool output_router_logits = true;
  float router_aux_loss_coef = 0;
  float router_jitter_noise = 0;
  bool apply_weight = false;
};

struct MlaConfig {
  uint32_t q_lora_rank = 0;
  uint32_t kv_lora_rank = 0;
  uint32_t qk_nope_head_dim = 0;
  uint32_t qk_rope_head_dim = 0;
  uint32_t v_head_dim = 0;
  bool mla_use_nope = false;
  bool mla_use_output_gate = false;
};

struct DsaConfig {
  uint32_t index_head_dim = 0;
  uint32_t index_n_heads = 0;
  uint32_t index_topk = 0;
  bool indexer_rope_interleave = false;
  bool index_share_for_mtp_iteration = false;
  uint32_t index_skip_topk_offset = 1;
  uint32_t index_topk_freq = 1;
  // K-pool compression size (tokens per pool); 1 = disabled (plain DSA).
  uint32_t index_kpool = 1;
};

struct MhcConfig {
  uint32_t hc_mult = 1;
  uint32_t hc_sinkhorn_iters = 0;
  float hc_eps = 0.0f;
};

struct AttnResConfig {
  uint32_t attn_res_block_size = 0;
};

struct Dsv4AttnConfig {
  uint32_t o_groups = 0;
  uint32_t o_lora_rank = 0;
  uint32_t q_lora_rank = 0;
  uint32_t qk_rope_head_dim = 0;
  uint32_t sliding_window = 0;
  float compress_rope_theta{160000.0f};
  std::vector<uint32_t> compress_ratios;
};

struct DsparkConfig {
  uint32_t dspark_block_size = 0;
  uint32_t dspark_noise_token_id = 0;
  std::unordered_set<uint32_t> dspark_target_layer_ids;
  uint32_t dspark_markov_rank = 256;
};

// EAGLE3 draft head, shipped as <model_dir>/draft_model.
// Identity is draft_model/config.json architectures[0]. Geometry comes from the draft's own
// config.json and must not be inherited from the target.
enum class Eagle3Architecture {
  kNone,
  kLlamaForCausalLMEagle3,
  kEagle3DeepseekV2ForCausalLM,
};

struct Eagle3DraftConfig {
  std::string draft_model_path;
  Eagle3Architecture architecture = Eagle3Architecture::kNone;
  std::vector<uint32_t> aux_layer_inputs;
  int32_t draft_layer_idx = -1;
  uint32_t hidden_size = 0;
  uint32_t intermediate_size = 0;
  uint32_t head_num = 0;
  uint32_t kv_head_num = 0;
  uint32_t size_per_head = 0;
  uint32_t vocab_size = 0;
  int max_position_embeddings = 0;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 50000.0f;
  RoPEScalingFactor rope_scaling_factor_config;
};

// Kimi-K3 Kimi Linear (KDA) hybrid attention config.
// Kimi Linear interleaves KDA linear-attention layers with a few full (MLA)
// attention layers. `kda_layers` lists the 1-based layer ids using KDA linear
// attention; all other layers use full MLA attention.
struct KimiLinearAttnConfig {
  uint32_t head_dim = 0;
  uint32_t short_conv_kernel_size = 0;
  // Kimi-K3 supplies a safe-gate lower bound, while Kimi-Linear omits the
  // field and uses the standard softplus gate. Preserve that distinction:
  // an absent bound is not equivalent to a bound of zero.
  std::optional<float> gate_lower_bound = std::nullopt;
  bool use_full_rank_gate = true;

  // config.json kda_layers are 1-based.
  // layer_idx is 0-based; convert via (layer_idx + 1) for the lookup.
  std::unordered_set<uint32_t> kda_layers;

  // Check whether the given 0-based layer index uses linear (KDA) attention.
  bool IsKdaLayer(int layer_idx) const { return kda_layers.count(static_cast<uint32_t>(layer_idx) + 1) > 0; }
};

// Kimi-K3 vision tower config (multimodal).
struct KimiK3VisionConfig {
  uint32_t patch_size = 0;
  uint32_t mm_hidden_size = 0;
  uint32_t vt_hidden_size = 0;
  uint32_t vt_intermediate_size = 0;
  uint32_t vt_num_attention_heads = 0;
  uint32_t vt_num_hidden_layers = 0;
  uint32_t text_hidden_size = 0;
  uint32_t qkv_hidden_size = 0;
  std::string mm_projector_type;
  std::string merge_type;
  std::vector<uint32_t> merge_kernel_size;
  std::string activation_func;
  std::string norm_type;
  float projector_ln_eps = 1e-5f;
};

// GDN (GatedDeltaNet / linear-attention) geometry, shared by every
// linear-attention family (Qwen3.5/3.6 hybrid, future K3). Parsed from HF
// config.json; consumers read BaseModelConfig::gdn directly.
struct GdnConfig {
  int num_key_heads = 16;             // linear_num_key_heads
  int num_value_heads = 48;           // linear_num_value_heads
  int head_k_dim = 128;               // linear_key_head_dim
  int head_v_dim = 128;               // linear_value_head_dim
  int conv_kernel_dim = 4;            // linear_conv_kernel_dim
  std::string ssm_dtype = "float32";  // mamba_ssm_dtype
  int full_attention_interval = 4;
  float partial_rotary_factor = 0.25f;
  bool attn_output_gate = true;
  // Full-attention layer indices (0-based; unlisted layers use GDN linear attention).
  std::unordered_set<uint32_t> full_attention_layers;
  bool IsFullAttentionLayer(uint32_t layer_idx) const { return full_attention_layers.count(layer_idx) > 0; }
};

}  // namespace ksana_llm
