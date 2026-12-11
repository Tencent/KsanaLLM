/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h"
#include "runtime/forward_request.h"
#include "utils/status.h"

#ifdef ENABLE_KUNLUN
#  include "layers/kunlun/compressor_v41_meta.h"
#  include "layers/kunlun/dsv41_mqa_meta.h"
#  include "layers/kunlun/dsv4_indexer_meta.h"
#else
#  include "layers/nvidia/compressor_v41_meta.h"
#  include "layers/nvidia/dsv41_mqa_meta.h"
#  include "layers/nvidia/dsv4_indexer_meta.h"
#endif

namespace ksana_llm {

// Forward declarations.
class GatherFirstDimLayer;
struct DeepSeekV41TailAttentionMetadata;

// DeepSeekV4.1-specific shared attention tensors (standard + DSA + c1/c2 indexer +
// compressor + MQA).
struct DeepSeekV41SharedAttentionMeta : public StandardSharedAttentionMeta {
  DSASharedAttentionMeta dsa;
  Dsv4IndexerMeta shared_indexer;
  // PCP (cp_size > 1) rank-local twin of shared_indexer: its prefill rows are this rank's zigzag share
  // while the K side (chunks, seq-len offsets, compressed-KV ranges) stays global. The full-sequence
  // shared_indexer above is still built every prefill step because the late-layer tail replay derives
  // its own metadata from it (Dsv4IndexerMeta::PrepareReplay), so the runtime indexer reads this twin
  // whenever Dsv41Mqa's PCP path runs rank-local.
  Dsv4IndexerMeta shared_indexer_local;
  CompressorMeta shared_compressor_v41;
  MqaV41SharedAttentionMeta mqa_v41;
  std::unique_ptr<DeepSeekV41TailAttentionMetadata> late_layer_tail;
  int published_topk_ratio = -1;

  ~DeepSeekV41SharedAttentionMeta() override;

  // Partition needs DSpark's noncausal window size before the builders run.
  void SetRunMode(RunMode run_mode) override { mqa_v41.batch.noncausal = run_mode == RunMode::kDSpark; }

  DSASharedAttentionMeta* GetDSA() override { return &dsa; }
  const DSASharedAttentionMeta* GetDSA() const override { return &dsa; }
  MqaV41SharedAttentionMeta* GetMqaV41() override { return &mqa_v41; }
  const MqaV41SharedAttentionMeta* GetMqaV41() const override { return &mqa_v41; }
};

// Independent query storage; the source's compressed cache and indexer block table remain shared.
struct DeepSeekV41TailAttentionMetadata {
  LateLayerTailLayout layout;
  std::unique_ptr<DeepSeekV41SharedAttentionMeta> shared;
  std::unique_ptr<FlashAttentionMeta> flash;
  Tensor token_indices;
  Tensor trunk_token_indices;
  Tensor input_ids;
  Tensor tail_topk_indices;
  std::vector<int32_t> token_indices_host;
  std::vector<int32_t> trunk_token_indices_host;
  std::vector<int32_t> input_ids_host;
  std::vector<uint64_t> logits_indices_host;
#ifdef ENABLE_CUDA
  std::vector<int32_t> raw_out_loc_host;
  std::vector<int64_t> positions_host;
  std::vector<int32_t> swa_indices_host;
#endif
  bool prepared = false;
  size_t full_tokens = 0;
  size_t local_full_tokens = 0;
  size_t trunk_tail_tokens = 0;
  size_t token_capacity = 0;
  std::vector<int32_t> trunk_group_offsets;
  size_t total_prefix_tokens = 0;
  uint32_t vocab_size = 0;
  int mm_prefix_image_token_id = -1;
  Event ready_event{};

  ~DeepSeekV41TailAttentionMetadata();

  static size_t TokenCapacity(const RuntimeConfig& runtime_config);

  // Both backends use rank, layer count and table capacity for indexer storage.
  // Kunlun also needs layer_start_on_node and cache_layout for its MQA cache geometry.
  void Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
            const DeepSeekV41SharedAttentionMeta& full_shared, int rank = 0, int layer_num_on_node = 0,
            int layer_start_on_node = 0, size_t max_table_block_num = 0, BaseModelCacheLayout* cache_layout = nullptr);
  // Build tail replay metadata for the current batch.
  Status Build(const FlashAttentionMeta& full_flash, const DeepSeekV41SharedAttentionMeta& full_shared,
               const RuntimeConfig& runtime_config, Stream& h2d_stream,
               const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages = nullptr,
               const std::vector<ForwardRequest>* all_reqs = nullptr);
  Status GatherSourceRows(const Tensor& full_topk, const DeepSeekV41SharedAttentionMeta& full_shared,
                          GatherFirstDimLayer& gather);
  void Reset();

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)

 private:
  Status BuildLocalMetadata(const FlashAttentionMeta& full_flash, const DeepSeekV41SharedAttentionMeta& full_shared,
                            const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages, Stream& h2d_stream);
  Status BuildAttentionMetadata(const FlashAttentionMeta& full_flash, const DeepSeekV41SharedAttentionMeta& full_shared,
                                const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages, Stream& h2d_stream);
#endif
};

}  // namespace ksana_llm
