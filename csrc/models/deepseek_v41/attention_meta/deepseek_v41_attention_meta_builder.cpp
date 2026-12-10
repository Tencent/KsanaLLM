/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"

namespace ksana_llm {

using namespace attention_meta_builder_detail;

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
namespace {

// The standard builder binds cache bases before the first nonempty bucket prepares the unified batch.
void PrepareBatchMetadata(DeepSeekV41SharedAttentionMeta& shared, const AttentionBuilderConfig& config,
                          Stream& stream) {
  if (config.run_mode != RunMode::kDSpark) {
    auto& compressor = shared.shared_compressor_v41;
    compressor.Prepare(compressor.slot_resource, stream);
  }
  if (config.run_mode == RunMode::kMain) {
    shared.shared_indexer.Prepare(shared.shared_indexer.decode, stream);
  }
#  ifdef ENABLE_KUNLUN
  shared.mqa_v41.Prepare(shared.layer_kv_cache_ptr, stream);
#  else
  shared.mqa_v41.Prepare(stream);
#  endif
}

}  // namespace
#endif

// ── Flash builder ──────────────────────────────────────────────────────────

void DeepSeekV41FlashAttentionMetaBuilder::OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta,
                                                                      StandardSharedAttentionMeta& shared_meta) {
  PrepareLayerKVCachePointers(meta, shared_meta, config_, /*layer_factor=*/1, /*kv_factor=*/1);
}

void DeepSeekV41FlashAttentionMetaBuilder::Build(FlashAttentionMeta& meta, SharedAttentionMeta& shared_meta,
                                                 size_t dp_total_prefix_len) {
  if (meta.dp_reqs.empty()) {
    return;
  }
  StandardFlashAttentionMetaBuilder::Build(meta, shared_meta, dp_total_prefix_len);

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  auto& dsv41_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(shared_meta);
  auto& stream = config_.context->device->GetH2DStream();
  PrepareBatchMetadata(dsv41_shared, config_, stream);
#  ifdef ENABLE_KUNLUN
  if (config_.runtime_config.parallel_basic_config.attn_cp_size > 1) {
    // Every CP rank needs the attend plan, including a rank with no local prefill rows.
    dsv41_shared.mqa_v41.PreparePcp(meta.local_abs_positions, stream);
    dsv41_shared.shared_compressor_v41.PreparePcp(meta.token_reverse_index.shape[0], config_.cp_size, config_.cp_rank,
                                                  stream);
    if (config_.run_mode == RunMode::kMain) {
      dsv41_shared.shared_indexer.SetPcpPrefillRows(dsv41_shared.shared_indexer.prefill, meta.local_abs_positions);
    }
  }
#  endif
  if (config_.run_mode == RunMode::kMain) {
    dsv41_shared.shared_indexer.Prepare(dsv41_shared.shared_indexer.prefill, stream);
  }
#endif
}

// ── Paged builder ──────────────────────────────────────────────────────────

void DeepSeekV41PagedAttentionMetaBuilder::OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta,
                                                                      StandardSharedAttentionMeta& shared_meta) {
  PrepareLayerKVCachePointers(meta, shared_meta, config_, /*layer_factor=*/1, /*kv_factor=*/1);
}

void DeepSeekV41PagedAttentionMetaBuilder::Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) {
  if (meta.dp_reqs.empty()) {
    return;
  }
  StandardPagedAttentionMetaBuilder::Build(meta, shared_meta);

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  auto& dsv41_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(shared_meta);
  auto& stream = config_.context->device->GetH2DStream();
  PrepareBatchMetadata(dsv41_shared, config_, stream);
#endif
}

}  // namespace ksana_llm
