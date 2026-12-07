/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"

#include <algorithm>

#include "models/base/attention_meta/dsa_attention_meta_builder.h"
#include "models/base/attention_meta/indexer_attention_meta_builder.h"
#include "models/base/attention_meta/mla_attention_meta_builder.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_mqa_builder.h"

namespace ksana_llm {

using namespace attention_meta_builder_detail;

#ifdef ENABLE_CUDA
Status BuildV41TailIndexerHost(const IndexerAttentionMeta& full_meta, const IndexerSharedAttentionMeta& full_shared,
                               const LateLayerTailLayout& layout, IndexerAttentionMeta& tail_meta,
                               IndexerSharedAttentionMeta& tail_shared) {
  tail_meta.Reset();
  const size_t full_rows = full_meta.total_dp_input_ids_len;
  if (full_meta.cu_seq_len_end_host.size() != full_rows || full_meta.cu_seq_len_k_start_host.size() != full_rows ||
      full_meta.cu_seq_len_k_end_host.size() != full_rows || full_meta.batch_indices_host.size() != full_rows ||
      (!full_meta.cu_seq_len_blocks_host.empty() && full_meta.cu_seq_len_blocks_host.size() != full_rows) ||
      full_shared.chunk_token_starts_host.GetElementNumber() == 0) {
    return Status(RET_INVALID_ARGUMENT, "Incomplete full V4.1 flash indexer metadata");
  }
  const int32_t* starts = full_shared.chunk_token_starts_host.GetPtr<int32_t>();
  const size_t count = full_shared.chunk_token_starts_host.GetElementNumber();
  if (starts[count - 1] < 0 || static_cast<size_t>(starts[count - 1]) != full_rows ||
      full_shared.chunk_kv_token_ranges_host.GetElementNumber() != 2 * (count - 1) ||
      full_shared.chunk_max_compressed_kv_lens_host.GetElementNumber() < count - 1) {
    return Status(RET_INVALID_ARGUMENT, "Full V4.1 flash indexer chunks do not cover the query rows");
  }
  LateLayerTailChunks chunks;
  STATUS_CHECK_RETURN(BuildLateLayerTailChunks(layout, std::vector<int32_t>(starts, starts + count), chunks));
  if (tail_shared.chunk_token_starts_host.GetElementNumber() < chunks.token_starts.size() ||
      tail_shared.chunk_kv_token_ranges_host.GetElementNumber() < 2 * chunks.source_chunks.size() ||
      tail_shared.chunk_max_compressed_kv_lens_host.GetElementNumber() < chunks.source_chunks.size()) {
    return Status(RET_INVALID_ARGUMENT, "Insufficient independent tail indexer chunk capacity");
  }
  const int32_t* ranges = full_shared.chunk_kv_token_ranges_host.GetPtr<int32_t>();
  const int32_t* maximums = full_shared.chunk_max_compressed_kv_lens_host.GetPtr<int32_t>();
  for (size_t c = 0; c < chunks.source_chunks.size(); ++c) {
    const size_t source = chunks.source_chunks[c];
    const int32_t kv_begin = ranges[2 * source];
    const int32_t kv_end = ranges[2 * source + 1];
    if (kv_begin < 0 || kv_end < kv_begin) {
      return Status(RET_INVALID_ARGUMENT, "Invalid source indexer KV range");
    }
    tail_shared.chunk_kv_token_ranges_host.GetPtr<int32_t>()[2 * c] = kv_begin;
    tail_shared.chunk_kv_token_ranges_host.GetPtr<int32_t>()[2 * c + 1] = kv_end;
    tail_shared.chunk_max_compressed_kv_lens_host.GetPtr<int32_t>()[c] = maximums[source];
    tail_meta.chunk_max_compressed_seq_lens.push_back(static_cast<size_t>(maximums[source]));
    for (int32_t i = chunks.token_starts[c]; i < chunks.token_starts[c + 1]; ++i) {
      const size_t row = static_cast<size_t>(layout.token_indices[i]);
      const int32_t k_start = full_meta.cu_seq_len_k_start_host[row];
      const int32_t k_end = full_meta.cu_seq_len_k_end_host[row];
      if (k_start < 0 || k_end < k_start || k_end > kv_end - kv_begin) {
        return Status(RET_INVALID_ARGUMENT, "Tail indexer query falls outside its source KV range");
      }
      tail_meta.cu_seq_len_end_host.push_back(full_meta.cu_seq_len_end_host[row]);
      tail_meta.cu_seq_len_k_start_host.push_back(k_start);
      tail_meta.cu_seq_len_k_end_host.push_back(k_end);
      tail_meta.batch_indices_host.push_back(full_meta.batch_indices_host[row]);
      if (!full_meta.cu_seq_len_blocks_host.empty()) {
        tail_meta.cu_seq_len_blocks_host.push_back(full_meta.cu_seq_len_blocks_host[row]);
      }
    }
  }
  std::copy(chunks.token_starts.begin(), chunks.token_starts.end(),
            tail_shared.chunk_token_starts_host.GetPtr<int32_t>());
  tail_shared.chunk_token_starts_host.shape = {chunks.token_starts.size()};
  tail_shared.chunk_kv_token_ranges_host.shape = {2 * chunks.source_chunks.size()};
  tail_shared.chunk_max_compressed_kv_lens_host.shape = {chunks.source_chunks.size()};
  tail_meta.total_dp_input_ids_len = layout.total_tail_tokens;
  tail_meta.max_compressed_seq_len = full_meta.max_compressed_seq_len;
  tail_meta.compressed_seq_len_offset_host = full_meta.compressed_seq_len_offset_host;
  tail_meta.compressed_seq_len_offset_tensor = full_meta.compressed_seq_len_offset_tensor;
  tail_shared.compress_ratio = full_shared.compress_ratio;
  tail_shared.max_chunked_q_tokens = full_shared.max_chunked_q_tokens;
  tail_shared.max_chunked_kv_tokens = full_shared.max_chunked_kv_tokens;
  tail_shared.attn_dp_group_id = full_shared.attn_dp_group_id;
  tail_shared.dp_context_tokens = layout.total_tail_tokens;
  tail_shared.dp_decode_tokens = 0;
  return Status();
}
#endif

// ── Flash builder ──────────────────────────────────────────────────────────

void DeepSeekV41FlashAttentionMetaBuilder::OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta,
                                                                      StandardSharedAttentionMeta& shared_meta) {
  PrepareKVCacheBlockTable(meta, shared_meta, config_, /*layer_factor=*/1, /*kv_factor=*/1);
}

void DeepSeekV41FlashAttentionMetaBuilder::Build(FlashAttentionMeta& meta, SharedAttentionMeta& shared_meta,
                                                 size_t dp_total_prefix_len) {
  StandardFlashAttentionMetaBuilder::Build(meta, shared_meta, dp_total_prefix_len);

  if (meta.dp_reqs.empty()) {
    return;
  }

  auto& dsv41_meta = static_cast<DeepSeekV41FlashAttentionMeta&>(meta);
  auto& dsv41_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(shared_meta);
#ifdef ENABLE_KUNLUN
  // Standard preparation binds the compressed cache pointers before this first
  // nonempty bucket prepares the unified compressor and MQA metadata for all layer calls.
  auto& stream = config_.context->device->GetH2DStream();
  if (config_.run_mode != RunMode::kDSpark) {
    dsv41_shared.shared_compressor_v41.Prepare(dsv41_shared.compressor_v41, dsv41_shared.compressor_v41.slot_resource_,
                                               stream);
  }
  dsv41_shared.shared_mqa_v41.Prepare(dsv41_shared.mqa_v41, dsv41_shared.layer_kv_cache_ptr, stream);
  if (config_.runtime_config.parallel_basic_config.attn_cp_size > 1) {
    // PCP: this rank's zigzag rows plus the decode rows of the step, against the merged batch meta (context first).
    // Must run on every CP rank, including one whose zigzag share is empty: its attend still covers the decode rows
    // (attend_rows = local + decode), so pcp_rows must be set to match or Dsv41Mqa::ForwardKunlunPcp's check fails.
    dsv41_shared.shared_mqa_v41.PreparePcp(dsv41_shared.mqa_v41, meta.local_abs_positions, stream);
    dsv41_shared.shared_compressor_v41.PreparePcp(dsv41_shared.compressor_v41, meta.token_reverse_index.shape[0],
                                                  config_.cp_size, config_.cp_rank, stream);
  }
#elif defined(ENABLE_CUDA)
  auto& standard_meta = static_cast<StandardAttentionMeta&>(meta);

  PrepareFlashMla(dsv41_meta.mla, dsv41_meta.dsa, dsv41_shared.mla, dsv41_shared.dsa, standard_meta, config_);
  if (meta.use_cache) {
    PrepareStoreOutLoc(dsv41_meta.dsa, dsv41_shared.dsa, meta, config_);
    PrepareDSAExpandedBlockTable(dsv41_meta.dsa, dsv41_shared.dsa, meta, config_);
  }
  PrepareMqaV41Flash(dsv41_meta.mqa_v41, dsv41_shared.mqa_v41, meta, config_);
#endif
  if (config_.run_mode == RunMode::kMain) {
#ifdef ENABLE_KUNLUN
    // NOTE(zhongzhicao): meta prepare无同步，forward时间远大于meta H2D时间，风险极低，此处仅记录
    if (config_.runtime_config.parallel_basic_config.attn_cp_size > 1) {
      dsv41_shared.shared_indexer.SetPcpPrefillRows(dsv41_meta.indexer, meta.local_abs_positions);
    }
    dsv41_shared.shared_indexer.Prepare(dsv41_meta.indexer, stream);
#elif defined(ENABLE_CUDA)
    PrepareFlashIndexer(dsv41_meta.c1_indexer, dsv41_shared.c1_indexer, meta, config_);
    PrepareFlashIndexer(dsv41_meta.c2_indexer, dsv41_shared.c2_indexer, meta, config_);
#endif
  }
}

// ── Paged builder ──────────────────────────────────────────────────────────

void DeepSeekV41PagedAttentionMetaBuilder::OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta,
                                                                      StandardSharedAttentionMeta& shared_meta) {
  PrepareKVCacheBlockTable(meta, shared_meta, config_, /*layer_factor=*/1, /*kv_factor=*/1);
}

void DeepSeekV41PagedAttentionMetaBuilder::Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) {
  if (meta.dp_reqs.empty()) {
    return;
  }
  StandardPagedAttentionMetaBuilder::Build(meta, shared_meta);

  auto& dsv41_meta = static_cast<DeepSeekV41PagedAttentionMeta&>(meta);
  auto& dsv41_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(shared_meta);
#ifdef ENABLE_KUNLUN
  auto& stream = config_.context->device->GetH2DStream();
  if (config_.run_mode != RunMode::kDSpark) {
    dsv41_shared.shared_compressor_v41.Prepare(dsv41_shared.compressor_v41, dsv41_shared.compressor_v41.slot_resource_,
                                               stream);
  }
  dsv41_shared.shared_mqa_v41.Prepare(dsv41_shared.mqa_v41, dsv41_shared.layer_kv_cache_ptr, stream);
#elif defined(ENABLE_CUDA)
  auto& standard_meta = static_cast<StandardAttentionMeta&>(meta);

  PrepareFlashMla(dsv41_meta.mla, dsv41_meta.dsa, dsv41_shared.mla, dsv41_shared.dsa, standard_meta, config_);
  PrepareStoreOutLoc(dsv41_meta.dsa, dsv41_shared.dsa, meta, config_);
  PrepareDSAExpandedBlockTable(dsv41_meta.dsa, dsv41_shared.dsa, meta, config_);
  PrepareMqaV41Paged(dsv41_meta.mqa_v41, dsv41_shared.mqa_v41, meta, config_);
#endif
  if (config_.run_mode == RunMode::kMain) {
#ifdef ENABLE_KUNLUN
    // NOTE(zhongzhicao): meta prepare无同步，forward时间远大于meta H2D时间，风险极低，此处仅记录
    dsv41_shared.shared_indexer.Prepare(dsv41_meta.indexer, stream);
#elif defined(ENABLE_CUDA)
    PreparePagedIndexer(dsv41_meta.c1_indexer, dsv41_shared.c1_indexer, meta, config_);
    PreparePagedIndexer(dsv41_meta.c2_indexer, dsv41_shared.c2_indexer, meta, config_);
#endif
  }
}

}  // namespace ksana_llm
