/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cmath>
#include <optional>

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/alibi/alibi.h"
#  include "csrc/kernels/nvidia/rotary_embedding/rotary_embedding.h"
#endif

#ifdef ENABLE_DCU
#  include "csrc/kernels/hygon/rotary_embedding/rotary_embedding.h"
#endif

#ifdef ENABLE_ACL
#  include "csrc/kernels/ascend/attention/attention.h"
#elif ENABLE_KUNLUN
#  include "kernels/kunlun/rotary_embedding/rotary_embedding.h"
#endif

#include "csrc/utils/quant_type.h"
#include "layers/base_layer.h"
#include "layers/position_encoding.h"

namespace ksana_llm {

class AttentionLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  // YaRN scaling helpers shared by all attention backends.
  static float deepseek_yarn_get_mscale(const float scale, const float mscale) {
    if (scale <= 1.0f) {
      return 1.0f;
    }
    return 0.1f * mscale * std::log(scale) + 1.0f;
  }

  static float common_yarn_get_mscale(const float scale) { return deepseek_yarn_get_mscale(scale, 1.0f); }

 private:
  template <typename T>
  Status InitT(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
               std::shared_ptr<Context> context, int rank);

 protected:
  int layer_num_;
  int layer_index_;
  int block_size_;
  int block_token_num_;
  int num_heads_;
  int num_kv_heads_;
  uint32_t head_size_;
  int stride_size_;
  size_t tensor_para_size_;
  int max_position_embeddings_;
  // Number of dimensions actually rotated by RoPE (may be < head_size_ for partial-rotary
  // models such as Qwen3.5, where rotary_dim = head_dim * partial_rotary_factor). The RoPE
  // kernels take head_dim and rot_dim as SEPARATE args and use rot_dim as the cos/sin-cache
  // stride, so callers must pass this — passing head_size_ instead over-reads the cache.
  uint32_t rotary_dim_ = 0;
  // Effective rot_dim handed to the RoPE kernels: falls back to head_size_ when Init did not set
  // rotary_dim_ (0). Some construction paths (unit-test fixtures, layer stubs) never run the base
  // Init, and passing 0 makes the fused split/norm/rope op reject the call.
  int EffRotaryDim() const { return rotary_dim_ != 0 ? static_cast<int>(rotary_dim_) : static_cast<int>(head_size_); }
  float base_;
  bool use_qk_norm_;                           // Check if normlize the attention out q and k.
  float layernorm_eps_;                        // The epsilon value used in layer normalization layers.
  bool enable_qk_pre_norm_before_rotary_pos_;  // Whether to normalize q and k before rotary position
  int sliding_window_ = -1;                    // Negative means full causal attention.
  // kv_cache storage type and kv scale
  DataType kv_cache_dtype_;
  float k_scale_;
  float v_scale_;

  bool is_causal_{true};
  // mla config params
  uint32_t q_lora_rank_;
  uint32_t kv_lora_rank_;
  uint32_t qk_nope_head_dim_;
  uint32_t qk_rope_head_dim_;
  uint32_t v_head_dim_;
  // Softmax scale applied to q*k. Defaults to the vanilla 1/sqrt(head_size) baseline in InitT and is
  // overridden only by conventions that deviate from it (DeepSeek YaRN, NO_ROPE temperature tuning).
  float attn_scale_ = 0.0f;
  // TODO(winminkong): the matmul op will be removed from mla attn in the subsequent steps.
  QuantMode mm_quant_mode_;

#ifdef ENABLE_KUNLUN
  // Fast bf16 (xbfloat16 / "InITTE") MLA attention path switch. Wired from
  // RuntimeConfig::enable_fast_xbfp16_attn (YAML setting.global.enable_fast_xbfp16_attn) in the
  // Kunlun AttentionLayer::Init. Kunlun-only: xbfloat16 is a Kunlun SDK type, so no other backend
  // references this member. Fixed at model init (governs KV cache storage dtype).
  bool enable_fast_xbfp16_attn_ = false;
#endif

#ifdef ENABLE_CUDA
  std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda> rotary_embedding_cuda_;
  std::optional<void*> alibi_slopes_;
#endif

#ifdef ENABLE_DCU
  // Sharing the `_cuda_` suffix is intentional — downstream DCU layer code matches nvidia's.
  std::optional<llm_kernels::hygon::RotaryEmbeddingHip> rotary_embedding_cuda_;
  std::optional<void*> alibi_slopes_;
#endif

#ifdef ENABLE_ACL
  size_t max_batch_size_;
  bool is_multi_token_forward_;
#endif

#ifdef ENABLE_KUNLUN
  std::optional<kunlun::RotaryEmbedding> rotary_embedding_klx_;

  // Fused split(QKV)+RoPE for models WITHOUT QK-Norm (infer_ops::split_rotary_embedding).
  // Reads KLLM_KUNLUN_FUSE_SPLIT_ROPE once; enabled unless explicitly set to "0".
  static bool IsSplitRopeFusionEnabled();
  // Latched off for this layer once the kernel reports failure, so we do not
  // pay the failed-launch cost (and log spam) on every subsequent token.
  bool split_rope_fusion_failed_ = false;
#endif

  bool no_rope_ = false;
  size_t attn_temperature_tuning_;
  size_t floor_scale_;
};

// Dispatch function by kv cache type
#ifdef ENABLE_CUDA
#  define DISPATCH_BY_KVTYPE(dtype, kv_cache_dtype, func, ...)                               \
    switch (kv_cache_dtype) {                                                                \
      case TYPE_FP8_E5M2:                                                                    \
        return func<dtype, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2>(__VA_ARGS__); \
      case TYPE_FP8_E4M3:                                                                    \
        return func<dtype, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3>(__VA_ARGS__); \
      default:                                                                               \
        return func<dtype, dtype, llm_kernels::utils::KVCacheType::kAuto>(__VA_ARGS__);      \
    }
#else
#  define DISPATCH_BY_KVTYPE(dtype, kv_cache_dtype, func, ...) \
    return func<dtype, dtype, llm_kernels::utils::KVCacheType::kAuto>(__VA_ARGS__);
#endif

// Dispatch function by dtype(float16/bfloat16/float) and kv cache dtype(dtype/fp8)
#define DISPATCH_BY_DTYPE_AND_KVTYPE(dtype, kv_cache_dtype, func, ...)                        \
  switch (dtype) {                                                                            \
    case DataType::TYPE_FP16:                                                                 \
      DISPATCH_BY_KVTYPE(float16, kv_cache_dtype, func, __VA_ARGS__);                         \
    case DataType::TYPE_BF16:                                                                 \
      DISPATCH_BY_KVTYPE(bfloat16, kv_cache_dtype, func, __VA_ARGS__);                        \
    case DataType::TYPE_FP32:                                                                 \
      DISPATCH_BY_KVTYPE(float, kv_cache_dtype, func, __VA_ARGS__);                           \
    default:                                                                                  \
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, dtype)); \
  }

#ifdef ENABLE_CUDA
// Utility function for initializing YARN rotary embedding (used by sparse MLA indexer layers)
template <typename T>
Status InitYarnRotaryEmbedding(std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda>& rotary_embedding_cuda,
                               const RoPEScalingFactor& rope_scaling_factor_config, void* cos_sin_cache_ptr,
                               float rope_theta, int rope_head_dim, int max_seq_len, int head_dim, int n_heads,
                               bool is_neox, cudaStream_t stream);
#elif ENABLE_KUNLUN
// Cache dtype is independent of the compute dtype.
Status InitYarnRotaryEmbedding(std::optional<kunlun::RotaryEmbedding>& rotary_embedding_klx,
                               const RoPEScalingFactor& rope_scaling_factor_config, void* cos_sin_cache_ptr,
                               float rope_theta, int rope_head_dim, int max_seq_len, int head_dim, int n_heads,
                               bool is_neox, Stream& stream, DataType cache_dtype = TYPE_FP32,
                               xpytorch::xpu::api::Context* cast_context = nullptr);
#endif
}  // namespace ksana_llm
