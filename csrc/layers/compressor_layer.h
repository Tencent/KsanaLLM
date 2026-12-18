/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "layers/base_layer.h"
#include "utils/tensor.h"

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/rotary_embedding/rotary_embedding.h"
#elif ENABLE_KUNLUN
#  include "kernels/kunlun/rotary_embedding/rotary_embedding.h"
#  include "layers/kunlun/compressor_v41_meta.h"
#endif

namespace ksana_llm {

// -----------------------------------------------------------------------------
// CompressorLayer
// -----------------------------------------------------------------------------
// Fused gated-pooling token compressor for Deepseek-V4/V4.1
class CompressorLayer : public BaseLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  // Prefill path – compress_ratio_ == 4.
  Status ForwardPrefillC4(const Tensor* kv_score_buffer_tensor, const Tensor* kv_score_input, const Tensor* score_bias,
                          const Tensor* indices, const Tensor* extra, Tensor* compress_plan, Tensor* write_plan,
                          const Tensor* seq_lens, const Tensor* extend_lens, const Tensor* norm_weight,
                          const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc, Tensor* output,
                          bool plan_initialized);

  // Prefill path – compress_ratio_ == 128.
  Status ForwardPrefillC128(const Tensor* kv_score_buffer_tensor, const Tensor* kv_score_input,
                            const Tensor* score_bias, const Tensor* indices, const Tensor* load_indices,
                            Tensor* compress_plan, Tensor* write_plan, const Tensor* seq_lens,
                            const Tensor* extend_lens, const Tensor* norm_weight, const Tensor* layer_kv_cache_ptr,
                            const Tensor* compressed_out_loc, Tensor* output, bool plan_initialized);

  // Decode path – compress_ratio_ == 4.
  Status ForwardDecodeC4(const Tensor* kv_score_buffer_tensor, const Tensor* kv_score_input, const Tensor* score_bias,
                         const Tensor* indices, const Tensor* seq_lens, const Tensor* extra, const Tensor* norm_weight,
                         const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc, Tensor* output);

  // Decode path – compress_ratio_ == 128.
  Status ForwardDecodeC128(const Tensor* kv_score_buffer_tensor, const Tensor* kv_score_input, const Tensor* score_bias,
                           const Tensor* indices, const Tensor* seq_lens, const Tensor* norm_weight,
                           const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc, Tensor* output);

  // compress_ratio_ == 1.
  Status ForwardC1(const Tensor* kv_score_input, const Tensor* norm_weight, const Tensor* positions,
                   const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc, Tensor* output);

#ifdef ENABLE_KUNLUN
  Status NormalizeC1(const Tensor& input, const Tensor& norm_weight, Tensor& latent);
  Status PoolC2(const Tensor& input, const Tensor& norm_weight, const CompressorBatchMeta& meta, Tensor& latent,
                const C2PcpRange* range = nullptr);
  Status RestorePcpC2State(const Tensor& input, const CompressorBatchMeta& meta);
  Status StoreCompressed(const Tensor& latent, const Tensor& positions, const Tensor& layer_kv_cache_ptr,
                         const Tensor& slots);

  // Unified path for prefill/decode - compress_ratio_ == 2.
  Status ForwardC2Decode(const Tensor* kv_score_input, const Tensor* norm_weight, const Tensor* layer_kv_cache_ptr,
                         const CompressorBatchMeta& meta, Tensor* output);
#else
  // Prefill path – compress_ratio_ == 2.
  Status ForwardC2Prefill(const Tensor* kv_score_input, const Tensor* positions, const Tensor* indices,
                          const Tensor* layer_state_ptr, uint32_t ring_size, const Tensor* norm_weight,
                          const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc, Tensor* output);

  // Decode path – compress_ratio_ == 2.
  Status ForwardC2Decode(const Tensor* kv_score_input, const Tensor* positions, const Tensor* indices,
                         const Tensor* layer_state_ptr, uint32_t ring_size, const Tensor* norm_weight,
                         const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc, Tensor* output);
#endif

  // Indexer K store - compress_ratio_ == 1/2.
  Status ForwardIndexerStore(const Tensor* k_input, const Tensor* norm_weight, float norm_eps, const Tensor* positions,
                             const Tensor* layer_indexer_kv_cache_ptr, const Tensor* compressed_out_loc);

 private:
  // Model/layer config
  uint32_t compress_ratio_;  // 1 or 2 (V4.1), 4 or 128 (V4)
  int head_dim_;             // head dimension (128 or 512)
  float rms_norm_eps_;
  int layer_idx_;              // local layer index
  bool is_overlap_;            // true when compress_ratio_ == 4
  DataType kv_cache_dtype_;    // for mla extra cache
  DataType compressor_dtype_;  // internal state dtype (TYPE_FP32 or TYPE_BF16)

  // Fused store config (only when head_dim_==512)
  uint32_t compressed_page_bits_{0};  // log2(block_token_num / compress_ratio)
  int64_t page_stride_{0};            // bytes per page in paged cache

  void* freqs_cis_{nullptr};          // for rotary embedding
  void* indexer_freqs_cis_{nullptr};  // for indexer rotary embedding
#ifdef ENABLE_KUNLUN
  int index_head_dim_{128};
  int rope_head_dim_{64};
  int max_position_embeddings_{0};
  std::optional<kunlun::RotaryEmbedding> rotary_embedding_klx_;
#elif ENABLE_CUDA
  // RoPE embedding
  std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda> rotary_embedding_cuda_;
#endif
};

}  // namespace ksana_llm
