/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/attention_meta/indexer_attention_meta_builder.h"

#include <fmt/core.h>

#include <algorithm>

#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

// ── Internal helpers ──────────────────────────────────────────────────────────

// Macro-less equivalent of HOST_TO_SHARED_DEVICE: creates a view from `shared_tensor`,
// advances its shape[0], and issues an async H2D memcpy of `host_vec` to the view.
template <typename T>
static void HostToSharedDevice(const std::vector<T>& host_vec, Tensor& shared_tensor, Tensor& meta_tensor,
                               const AttentionBuilderConfig& config) {
  meta_tensor = shared_tensor.GetView({host_vec.size()}, shared_tensor.shape[0]);
  shared_tensor.shape[0] += meta_tensor.GetElementNumber();
  MemcpyAsync(meta_tensor.GetPtr<void>(), host_vec.data(), host_vec.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE,
              config.context->device->GetH2DStream());
}

// Builds chunk Q-boundaries and KV ranges into indexer_shared host tensors.
// Mirrors IndexerMeta::PrepareChunk().
static void PrepareChunk(IndexerSharedAttentionMeta& indexer_shared, IndexerAttentionMeta& /*indexer_meta*/,
                         const FlashAttentionMeta& flash_meta) {
  const auto& reqs = flash_meta.dp_reqs;
  const int batch_size = static_cast<int>(reqs.size());
  const int compress_ratio = indexer_shared.compress_ratio;
  const int max_chunked_q_tokens = indexer_shared.max_chunked_q_tokens;
  const int max_chunked_kv_tokens = indexer_shared.max_chunked_kv_tokens;

  int num_chunks = 0;
  int* token_starts_ptr = indexer_shared.chunk_token_starts_host.GetPtr<int>();
  int* kv_token_ranges_ptr = indexer_shared.chunk_kv_token_ranges_host.GetPtr<int>();
  token_starts_ptr[0] = 0;
  num_chunks++;

  int cu_extend_len = 0;
  int cu_compressed_seq_len = 0;
  int cur_q_tokens = 0;
  int cur_kv_tokens = 0;

  auto CompressedKV = [&](int pos) { return pos / compress_ratio; };

  auto CloseLastChunk = [&](int q_end, int kv_end) {
    token_starts_ptr[num_chunks] = q_end;
    const int chunk_idx = num_chunks - 1;
    kv_token_ranges_ptr[2 * chunk_idx] = kv_end - cur_kv_tokens;
    kv_token_ranges_ptr[2 * chunk_idx + 1] = kv_end;
    KLLM_LOG_DEBUG << fmt::format("Indexer chunk({}): Q [{}, {}), KV [{}, {})", chunk_idx,
                                  token_starts_ptr[num_chunks - 1], token_starts_ptr[num_chunks],
                                  kv_token_ranges_ptr[2 * chunk_idx], kv_token_ranges_ptr[2 * chunk_idx + 1]);
    num_chunks++;
    cur_q_tokens = 0;
    cur_kv_tokens = 0;
  };

  for (int r = 0; r < batch_size; ++r) {
    const int extend_len = static_cast<int>(reqs[r]->GetInputIdsLength());
    const int seq_len = static_cast<int>(reqs[r]->forwarding_tokens->size());
    const int prefix_len = seq_len - extend_len;
    const int compressed_prefix_len = CompressedKV(prefix_len);

    // Close a full Q chunk before counting the next request's prefix. Its KV
    // range must contain only requests that contribute queries to this chunk.
    if (cur_q_tokens >= max_chunked_q_tokens || cur_kv_tokens + compressed_prefix_len >= max_chunked_kv_tokens) {
      CloseLastChunk(cu_extend_len, cu_compressed_seq_len);
    }

    cur_kv_tokens += compressed_prefix_len;

    int taken = 0;
    int compressed_taken = compressed_prefix_len;
    while (taken < extend_len) {
      const int remaining = extend_len - taken;
      const int remaining_kv = max_chunked_kv_tokens - cur_kv_tokens;
      const int can_take_by_kv = ((compressed_taken + remaining_kv + 1) * compress_ratio - 1) - (prefix_len + taken);
      const int can_take = std::min({remaining, max_chunked_q_tokens - cur_q_tokens, can_take_by_kv});

      taken += can_take;
      cur_q_tokens += can_take;
      const int prev = compressed_taken;
      compressed_taken = CompressedKV(prefix_len + taken);
      cur_kv_tokens += compressed_taken - prev;

      if (can_take < remaining) {
        CloseLastChunk(cu_extend_len + taken, cu_compressed_seq_len + compressed_taken);
        cur_kv_tokens = compressed_taken;
      }
    }

    cu_extend_len += extend_len;
    cu_compressed_seq_len += CompressedKV(seq_len);
  }

  CloseLastChunk(cu_extend_len, cu_compressed_seq_len);

  indexer_shared.chunk_token_starts_host.shape[0] = num_chunks;
  indexer_shared.chunk_kv_token_ranges_host.shape[0] = 2 * (num_chunks - 1);
}

// Builds per-token KV range [start, end) host arrays and uploads to device.
// Mirrors IndexerMeta::PrepareCuSeqLen().
static void PrepareCuSeqLen(IndexerAttentionMeta& indexer_meta, IndexerSharedAttentionMeta& indexer_shared,
                            const std::vector<ForwardRequest*>& dp_reqs, bool is_paged,
                            const AttentionBuilderConfig& config) {
  const int compress_ratio = indexer_shared.compress_ratio;
  const auto* dsv41_cfg = config.model_config.dsv41_attn;
  const bool hierarchical = dsv41_cfg != nullptr && dsv41_cfg->IsHierarchicalIndexerEnabled();
  const int candidate_group = hierarchical ? static_cast<int>(dsv41_cfg->candidate_block_size) : 0;
  indexer_meta.cu_seq_len_end_host.clear();
  indexer_meta.cu_seq_len_blocks_host.clear();
  indexer_meta.cu_seq_len_k_start_host.clear();
  indexer_meta.cu_seq_len_k_end_host.clear();

  if (!is_paged) {
    const int* token_starts_ptr = indexer_shared.chunk_token_starts_host.GetPtr<int>();
    const int* kv_token_ranges_ptr = indexer_shared.chunk_kv_token_ranges_host.GetPtr<int>();
    const size_t num_chunks = indexer_shared.chunk_token_starts_host.shape[0] - 1;
    const int batch_size = static_cast<int>(dp_reqs.size());

    int r = 0;
    int cu_extend_len = 0;
    int cu_compressed_seq_len = 0;
    size_t c = 0;

    while (r < batch_size && c < num_chunks) {
      const int chunk_start = token_starts_ptr[c];
      const int chunk_end = token_starts_ptr[c + 1];
      const int extend_len = static_cast<int>(dp_reqs[r]->GetInputIdsLength());
      const int seq_len = static_cast<int>(dp_reqs[r]->forwarding_tokens->size());
      const int prefix_len = seq_len - extend_len;
      const int req_end = cu_extend_len + extend_len;

      const int overlap_start = std::max(cu_extend_len, chunk_start);
      const int overlap_end = std::min(req_end, chunk_end);

      if (overlap_start < overlap_end) {
        const int req_kv_start = cu_compressed_seq_len - kv_token_ranges_ptr[2 * c];
        for (int i = overlap_start - cu_extend_len + 1; i <= overlap_end - cu_extend_len; ++i) {
          const int visible = (prefix_len + i) / compress_ratio;
          indexer_meta.cu_seq_len_end_host.push_back(visible);
          if (hierarchical) {
            indexer_meta.cu_seq_len_blocks_host.push_back(DivRoundUp(visible, candidate_group));
          }
          indexer_meta.cu_seq_len_k_start_host.push_back(req_kv_start);
          indexer_meta.cu_seq_len_k_end_host.push_back(req_kv_start + visible);
        }
      }

      if (req_end <= chunk_end) {
        cu_extend_len += extend_len;
        cu_compressed_seq_len += seq_len / compress_ratio;
        r++;
      } else {
        c++;
      }
    }
  } else {
    for (const auto* req : dp_reqs) {
      const int seq_len = static_cast<int>(req->forwarding_tokens->size());
      const int extend_len = static_cast<int>(req->GetInputIdsLength());
      const int prefix_len = seq_len - extend_len;
      for (int i = 1; i <= extend_len; ++i) {
        const int visible = (prefix_len + i) / compress_ratio;
        indexer_meta.cu_seq_len_end_host.push_back(visible);
        if (hierarchical) {
          indexer_meta.cu_seq_len_blocks_host.push_back(DivRoundUp(visible, candidate_group));
        }
      }
    }
  }

  KLLM_LOG_DEBUG << "cu_seq_len_end_host: " << indexer_meta.cu_seq_len_end_host;
  HostToSharedDevice(indexer_meta.cu_seq_len_end_host, indexer_shared.cu_seq_len_end_tensor,
                     indexer_meta.cu_seq_len_end_tensor, config);
  KLLM_LOG_DEBUG << "cu_seq_len_k_start_host: " << indexer_meta.cu_seq_len_k_start_host;
  HostToSharedDevice(indexer_meta.cu_seq_len_k_start_host, indexer_shared.cu_seq_len_k_start_tensor,
                     indexer_meta.cu_seq_len_k_start_tensor, config);
  KLLM_LOG_DEBUG << "cu_seq_len_k_end_host: " << indexer_meta.cu_seq_len_k_end_host;
  HostToSharedDevice(indexer_meta.cu_seq_len_k_end_host, indexer_shared.cu_seq_len_k_end_tensor,
                     indexer_meta.cu_seq_len_k_end_tensor, config);
  if (hierarchical) {
    KLLM_LOG_DEBUG << "cu_seq_len_blocks_host: " << indexer_meta.cu_seq_len_blocks_host;
    HostToSharedDevice(indexer_meta.cu_seq_len_blocks_host, indexer_shared.cu_seq_len_blocks_tensor,
                       indexer_meta.cu_seq_len_blocks_tensor, config);
  }
}

// Builds per-token batch index array.
// Mirrors IndexerMeta::PrepareBatchIndices().
static void PrepareBatchIndices(IndexerAttentionMeta& indexer_meta, IndexerSharedAttentionMeta& indexer_shared,
                                const std::vector<ForwardRequest*>& dp_reqs, const AttentionBuilderConfig& config) {
  indexer_meta.batch_indices_host.clear();
  indexer_meta.batch_indices_host.reserve(indexer_meta.total_dp_input_ids_len);
  const int batch_size = static_cast<int>(dp_reqs.size());
  for (int r = 0; r < batch_size; ++r) {
    const int extend_len = static_cast<int>(dp_reqs[r]->GetInputIdsLength());
    for (int i = 0; i < extend_len; ++i) {
      indexer_meta.batch_indices_host.push_back(r);
    }
  }
  KLLM_LOG_DEBUG << "batch_indices_host: " << indexer_meta.batch_indices_host;
  HostToSharedDevice(indexer_meta.batch_indices_host, indexer_shared.batch_indices_tensor,
                     indexer_meta.batch_indices_tensor, config);
}

static void PrepareCompressedSeqLenOffset(IndexerAttentionMeta& indexer_meta,
                                          IndexerSharedAttentionMeta& indexer_shared,
                                          const std::vector<ForwardRequest*>& dp_reqs,
                                          const AttentionBuilderConfig& config) {
  const int compress_ratio = indexer_shared.compress_ratio;
  indexer_meta.compressed_seq_len_offset_host.assign(1, 0);
  for (const auto* req : dp_reqs) {
    const size_t seq_len = req->forwarding_tokens->size();
    indexer_meta.compressed_seq_len_offset_host.push_back(indexer_meta.compressed_seq_len_offset_host.back() +
                                                          seq_len / compress_ratio);
  }
  HostToSharedDevice(indexer_meta.compressed_seq_len_offset_host, indexer_shared.compressed_seq_len_offset_tensor,
                     indexer_meta.compressed_seq_len_offset_tensor, config);
}

// ── Public API ────────────────────────────────────────────────────────────────

// Compute max(seq_len / compress_ratio) across requests; for flash path also fills per-chunk HOST tensor.
static void PrepareMaxCompressedSeqLen(IndexerAttentionMeta& indexer_meta, IndexerSharedAttentionMeta& indexer_shared,
                                       const std::vector<ForwardRequest*>& dp_reqs, bool is_paged) {
  const int batch_size = static_cast<int>(dp_reqs.size());
  const int compress_ratio = indexer_shared.compress_ratio;

  size_t global_max = 0;
  for (int r = 0; r < batch_size; ++r) {
    const size_t seq_len = dp_reqs[r]->forwarding_tokens->size();
    const size_t compressed = seq_len / compress_ratio;
    global_max = std::max(global_max, compressed);
  }
  indexer_meta.max_compressed_seq_len = global_max;

  if (is_paged) return;

  if (indexer_shared.chunk_token_starts_host.shape[0] > 1) {
    const int* token_starts_ptr = indexer_shared.chunk_token_starts_host.GetPtr<int>();
    const size_t num_chunks = indexer_shared.chunk_token_starts_host.shape[0] - 1;
    indexer_meta.chunk_max_compressed_seq_lens.resize(num_chunks, 0);

    int32_t* chunk_max_kv_ptr = indexer_shared.chunk_max_compressed_kv_lens_host.GetPtr<int32_t>();

    int r = 0;
    int cu_extend_len = 0;
    for (size_t c = 0; c < num_chunks; ++c) {
      const int chunk_end = token_starts_ptr[c + 1];
      size_t chunk_max = 0;

      while (r < batch_size && cu_extend_len < chunk_end) {
        const size_t seq_len = dp_reqs[r]->forwarding_tokens->size();
        const size_t compressed = seq_len / compress_ratio;
        chunk_max = std::max(chunk_max, compressed);

        const int extend_len = static_cast<int>(dp_reqs[r]->GetInputIdsLength());
        if (cu_extend_len + extend_len <= chunk_end) {
          cu_extend_len += extend_len;
          r++;
        } else {
          break;
        }
      }
      indexer_meta.chunk_max_compressed_seq_lens[c] = chunk_max;
      chunk_max_kv_ptr[c] = static_cast<int32_t>(chunk_max);
    }
    indexer_shared.chunk_max_compressed_kv_lens_host.shape[0] = num_chunks;
  }
}

// ── Public API ────────────────────────────────────────────────────────────────

#ifdef ENABLE_KUNLUN
// Reuse NVIDIA's Q boundaries and concatenated KV ranges, but describe each
// request's Q/K span for the ragged BF16 MQA API. Keep all chunks in one upload.
static void PrepareKunlunChunkMeta(IndexerAttentionMeta& meta, IndexerSharedAttentionMeta& shared,
                                   const AttentionBuilderConfig& config) {
  const auto* q_starts = shared.chunk_token_starts_host.GetPtr<int32_t>();
  const auto* kv_ranges = shared.chunk_kv_token_ranges_host.GetPtr<int32_t>();
  auto& packed = meta.chunk_meta_host;
  auto& offsets = meta.chunk_meta_offsets;
  const size_t chunks = shared.chunk_token_starts_host.shape[0] - 1;
  offsets.push_back(0);
  for (size_t c = 0; c < chunks; ++c) {
    const int q_start = q_starts[c];
    const int q_end = q_starts[c + 1];
    const size_t q_lod_offset = packed.size();
    packed.push_back(0);
    for (int row = q_start; row < q_end;) {
      const int request = meta.batch_indices_host[row];
      do {
        ++row;
      } while (row < q_end && meta.batch_indices_host[row] == request);
      packed.push_back(row - q_start);
    }
    const size_t requests = packed.size() - q_lod_offset - 1;
    const size_t k_lod_offset = packed.size();
    packed.push_back(0);
    for (size_t r = 0; r < requests; ++r) {
      const int request = meta.batch_indices_host[q_start + packed[q_lod_offset + r]];
      const size_t request_start = meta.compressed_seq_len_offset_host[request];
      const size_t request_end = meta.compressed_seq_len_offset_host[request + 1];
      KLLM_CHECK_WITH_INFO(request_start >= static_cast<size_t>(kv_ranges[2 * c]),
                           "Indexer chunk must retain the first request's full compressed prefix");
      const size_t k_end = std::min(request_end, static_cast<size_t>(kv_ranges[2 * c + 1]));
      KLLM_CHECK(k_end >= request_start);
      packed.push_back(packed.back() + static_cast<int32_t>(k_end - request_start));
    }
    KLLM_CHECK_WITH_INFO(packed[k_lod_offset + requests] == kv_ranges[2 * c + 1] - kv_ranges[2 * c],
                         "Indexer chunk K LOD must cover its gathered KV range");
    for (size_t r = 0; r < requests; ++r) {
      packed.push_back(meta.batch_indices_host[q_start + packed[q_lod_offset + r]]);
    }
    offsets.push_back(packed.size());
  }
  HostToSharedDevice(packed, shared.chunk_meta_tensor, meta.chunk_meta_tensor, config);
}
#endif

void PrepareFlashIndexer(IndexerAttentionMeta& indexer_meta, IndexerSharedAttentionMeta& indexer_shared,
                         const FlashAttentionMeta& flash_meta, const AttentionBuilderConfig& config) {
  indexer_meta.Reset();
  indexer_meta.total_dp_input_ids_len = flash_meta.total_dp_input_ids_len;
  indexer_shared.dp_context_tokens += flash_meta.total_dp_input_ids_len;

  PrepareChunk(indexer_shared, indexer_meta, flash_meta);
  PrepareCuSeqLen(indexer_meta, indexer_shared, flash_meta.dp_reqs, /*is_paged=*/false, config);
  PrepareBatchIndices(indexer_meta, indexer_shared, flash_meta.dp_reqs, config);
  PrepareCompressedSeqLenOffset(indexer_meta, indexer_shared, flash_meta.dp_reqs, config);
  PrepareMaxCompressedSeqLen(indexer_meta, indexer_shared, flash_meta.dp_reqs, /*is_paged=*/false);
#ifdef ENABLE_KUNLUN
  PrepareKunlunChunkMeta(indexer_meta, indexer_shared, config);
#endif
}

void PreparePagedIndexer(IndexerAttentionMeta& indexer_meta, IndexerSharedAttentionMeta& indexer_shared,
                         const PagedAttentionMeta& page_meta, const AttentionBuilderConfig& config) {
  indexer_meta.Reset();
  indexer_meta.total_dp_input_ids_len = page_meta.total_dp_input_ids_len;
  indexer_shared.dp_decode_tokens += page_meta.total_dp_input_ids_len;

  PrepareCuSeqLen(indexer_meta, indexer_shared, page_meta.dp_reqs, /*is_paged=*/true, config);
  PrepareMaxCompressedSeqLen(indexer_meta, indexer_shared, page_meta.dp_reqs, /*is_paged=*/true);
}

}  // namespace ksana_llm
