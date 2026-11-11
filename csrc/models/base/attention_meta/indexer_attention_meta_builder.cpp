/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/attention_meta/indexer_attention_meta_builder.h"

#include <fmt/core.h>

#include <algorithm>

#include "models/base/attention_meta/paged_attention_meta_builder.h"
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

// Compressed-chunk count visible at global token position `token_pos`, i.e. the number of
// compress-boundary chunks in [0, token_pos / compress_ratio). Under DCP, a COMPRESSING indexer
// (compress_ratio > 1, i.e. C4/C128 fed by the Compressor module) has its chunks round-robin
// sharded by chunk_id % dcp_size and packed DENSELY into this rank's own physical compressed-KV
// pool (local_chunk_idx = chunk_id / dcp_size -- see deepseek_v4_compressor_builder.cpp's
// PrepareOutLoc/GetPhysicalChunkPos, the write-side convention this must mirror exactly). Reusing
// ComputeDcpLocalDenseLen is valid because round-robin sharding of the chunk-id domain is the same
// math as round-robin sharding of the raw-token-position domain it was written for.
//
// compress_ratio == 1 (plain DSA, e.g. DeepSeek-V3.2) is a DIFFERENT, SPARSE write convention
// (PrepareStoreOutLoc in dsa_attention_meta_builder.cpp: non-owned positions are skipped via -1,
// but owned positions keep their full GLOBAL address -- no rank-local repacking), so it must keep
// the original un-scaled `token_pos / compress_ratio` here; conflating the two would silently
// break V3.2 DSA under DCP. dcp_size<=1 (the default) is identical to the pre-DCP formula either
// way.
static inline int DcpLocalCompressedLen(int token_pos, int compress_ratio, int dcp_size, int dcp_rank) {
  const int global_compressed = token_pos / compress_ratio;
  return (dcp_size > 1 && compress_ratio > 1) ? ComputeDcpLocalDenseLen(global_compressed, dcp_size, dcp_rank)
                                              : global_compressed;
}

// Builds chunk Q-boundaries and KV ranges into indexer_shared host tensors.
// Mirrors IndexerMeta::PrepareChunk().
static void PrepareChunk(IndexerSharedAttentionMeta& indexer_shared, IndexerAttentionMeta& /*indexer_meta*/,
                         const FlashAttentionMeta& flash_meta, const AttentionBuilderConfig& config) {
  const auto& reqs = flash_meta.dp_reqs;
  const int batch_size = static_cast<int>(reqs.size());
  const int compress_ratio = indexer_shared.compress_ratio;
  const int max_chunked_q_tokens = indexer_shared.max_chunked_q_tokens;
  const int max_chunked_kv_tokens = indexer_shared.max_chunked_kv_tokens;
  const int dcp_size = config.dcp_size;
  const int dcp_rank = config.dcp_rank;

  int num_chunks = 0;
  int* token_starts_ptr = indexer_shared.chunk_token_starts_host.GetPtr<int>();
  int* kv_token_ranges_ptr = indexer_shared.chunk_kv_token_ranges_host.GetPtr<int>();
  token_starts_ptr[0] = 0;
  num_chunks++;

  int cu_extend_len = 0;
  int cu_compressed_seq_len = 0;
  int cur_q_tokens = 0;
  int cur_kv_tokens = 0;

  // DCP-local dense compressed count visible at token position `pos` (see DcpLocalCompressedLen).
  auto CompressedKV = [&](int pos) { return DcpLocalCompressedLen(pos, compress_ratio, dcp_size, dcp_rank); };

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
                            const AttentionBuilderConfig& config, int dcp_mtp_token_index = -1) {
  const int compress_ratio = indexer_shared.compress_ratio;
  const int dcp_size = config.dcp_size;
  const int dcp_rank = config.dcp_rank;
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
          const int visible = DcpLocalCompressedLen(prefix_len + i, compress_ratio, dcp_size, dcp_rank);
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
        cu_compressed_seq_len += DcpLocalCompressedLen(seq_len, compress_ratio, dcp_size, dcp_rank);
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
      // DCP+MTP/DSpark split meta (dcp_mtp_token_index >= 0): AttentionMetaCreator::
      // BuildAttentionMetas splits one multi-token verify request into N single-token page_metas
      // sharing the same req, each calling PreparePagedIndexer (-> here) once. req->
      // GetInputIdsLength() (extend_len) still reports the ORIGINAL request's full width on every
      // split call, so looping i=1..extend_len here -- instead of handling just this split's own
      // token at dcp_mtp_token_index+1 -- re-walks every position on every one of the N calls,
      // pushing N^2 entries total into indexer_meta.cu_seq_len_end_host (and, via
      // HostToSharedDevice below, advancing indexer_shared.cu_seq_len_end_tensor's shared write
      // cursor by N^2 instead of N) -- the same cursor-overflow bug class already fixed in
      // PrepareStoreOutLoc/PrepareOutLoc/PrepareBlockIndicesAndTopkLengths (see memory
      // project_cp_pcp_verification_checklist.md §41.0/§42.0), just not previously caught here.
      if (dcp_mtp_token_index >= 0) {
        const int i = dcp_mtp_token_index + 1;
        const int visible = DcpLocalCompressedLen(prefix_len + i, compress_ratio, dcp_size, dcp_rank);
        indexer_meta.cu_seq_len_end_host.push_back(visible);
        if (hierarchical) {
          indexer_meta.cu_seq_len_blocks_host.push_back(DivRoundUp(visible, candidate_group));
        }
        continue;
      }
      for (int i = 1; i <= extend_len; ++i) {
        const int visible = DcpLocalCompressedLen(prefix_len + i, compress_ratio, dcp_size, dcp_rank);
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
  const int dcp_size = config.dcp_size;
  const int dcp_rank = config.dcp_rank;
  indexer_meta.compressed_seq_len_offset_host.assign(1, 0);
  for (const auto* req : dp_reqs) {
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    indexer_meta.compressed_seq_len_offset_host.push_back(
        indexer_meta.compressed_seq_len_offset_host.back() +
        static_cast<size_t>(DcpLocalCompressedLen(seq_len, compress_ratio, dcp_size, dcp_rank)));
  }
  HostToSharedDevice(indexer_meta.compressed_seq_len_offset_host, indexer_shared.compressed_seq_len_offset_tensor,
                     indexer_meta.compressed_seq_len_offset_tensor, config);
}

// ── Public API ────────────────────────────────────────────────────────────────

// Compute max(local dense compressed seq_len) across requests; for flash path also fills per-chunk
// HOST tensor. See DcpLocalCompressedLen for the DCP round-robin dense-packing convention.
static void PrepareMaxCompressedSeqLen(IndexerAttentionMeta& indexer_meta, IndexerSharedAttentionMeta& indexer_shared,
                                       const std::vector<ForwardRequest*>& dp_reqs, bool is_paged,
                                       const AttentionBuilderConfig& config) {
  const int batch_size = static_cast<int>(dp_reqs.size());
  const int compress_ratio = indexer_shared.compress_ratio;
  const int dcp_size = config.dcp_size;
  const int dcp_rank = config.dcp_rank;

  size_t global_max = 0;
  for (int r = 0; r < batch_size; ++r) {
    const int seq_len = static_cast<int>(dp_reqs[r]->forwarding_tokens->size());
    const size_t compressed = static_cast<size_t>(DcpLocalCompressedLen(seq_len, compress_ratio, dcp_size, dcp_rank));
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
        const int seq_len = static_cast<int>(dp_reqs[r]->forwarding_tokens->size());
        const size_t compressed =
            static_cast<size_t>(DcpLocalCompressedLen(seq_len, compress_ratio, dcp_size, dcp_rank));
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

// CP-localized (cp_size > 1) indexer metadata. Builds chunk boundaries and per-token
// cu_seq_len_k_{start,end}/cu_seq_len_end/batch_indices over THIS rank's zigzag-local tokens only
// (flash_meta.local_abs_positions), while keeping the K side (compressed-KV ranges and
// compressed_seq_len_offset) in the global full-sequence space: the top-k still scores every local
// Q row against the FULL compressed KV, so K-side metadata must stay global.
static void PrepareCpLocalFlashIndexer(IndexerAttentionMeta& indexer_meta,
                                       IndexerSharedAttentionMeta& indexer_shared,
                                       const FlashAttentionMeta& flash_meta,
                                       const AttentionBuilderConfig& config) {
  const int compress_ratio = indexer_shared.compress_ratio;
  const int max_chunked_q_tokens = indexer_shared.max_chunked_q_tokens;
  const int max_chunked_kv_tokens = indexer_shared.max_chunked_kv_tokens;
  const auto& reqs = flash_meta.dp_reqs;
  const auto& local_abs = flash_meta.local_abs_positions;
  const int batch_size = static_cast<int>(reqs.size());

  // Per-request new-token-space start (extend_start) and global compressed-KV start. local_abs_positions
  // is expressed in the new-token-only space (see PrepareCpFlashSlots), so extend_start cumulates new
  // lengths; compressed_seq_start cumulates full seq_len / compress_ratio in the global K space.
  std::vector<int> extend_start(batch_size + 1, 0);
  std::vector<int> prefix_len(batch_size, 0);
  std::vector<int> compressed_seq_start(batch_size + 1, 0);
  for (int r = 0; r < batch_size; ++r) {
    const int seq_len = static_cast<int>(reqs[r]->forwarding_tokens->size());
    const int new_len = static_cast<int>(reqs[r]->GetInputIdsLength());
    prefix_len[r] = seq_len - new_len;
    extend_start[r + 1] = extend_start[r] + new_len;
    compressed_seq_start[r + 1] = compressed_seq_start[r] + seq_len / compress_ratio;
  }

  int* token_starts = indexer_shared.chunk_token_starts_host.GetPtr<int>();
  int* kv_ranges = indexer_shared.chunk_kv_token_ranges_host.GetPtr<int>();
  int32_t* chunk_max_kv = indexer_shared.chunk_max_compressed_kv_lens_host.GetPtr<int32_t>();

  indexer_meta.cu_seq_len_end_host.clear();
  indexer_meta.cu_seq_len_k_start_host.clear();
  indexer_meta.cu_seq_len_k_end_host.clear();
  indexer_meta.batch_indices_host.clear();
  indexer_meta.chunk_max_compressed_seq_lens.clear();

  const size_t local_tokens = local_abs.size();
  int num_chunks = 0;
  size_t cur_q = 0;
  int chunk_kv_start = 0;
  int chunk_kv_end = 0;

  token_starts[0] = 0;
  num_chunks = 1;

  auto CloseChunk = [&](int q_end) {
    const int chunk_idx = num_chunks - 1;
    token_starts[num_chunks] = q_end;
    kv_ranges[2 * chunk_idx] = chunk_kv_start;
    kv_ranges[2 * chunk_idx + 1] = chunk_kv_end;
    const int32_t chunk_kv_size = chunk_kv_end - chunk_kv_start;
    chunk_max_kv[chunk_idx] = chunk_kv_size;
    indexer_meta.chunk_max_compressed_seq_lens.push_back(static_cast<size_t>(chunk_kv_size));
    num_chunks++;
    cur_q = 0;
    chunk_kv_start = 0;
    chunk_kv_end = 0;
  };

  // local_abs is monotonically non-decreasing, so the request index r only advances forward.
  int r = 0;
  for (size_t idx = 0; idx < local_tokens; ++idx) {
    const int abs_pos = local_abs[idx];
    while (r + 1 < batch_size && abs_pos >= extend_start[r + 1]) {
      ++r;
    }
    const int i = abs_pos - extend_start[r] + 1;  // 1-based new-token position within request
    const int visible = (prefix_len[r] + i) / compress_ratio;
    const int global_k = compressed_seq_start[r] + visible;

    if (cur_q > 0 && (cur_q >= static_cast<size_t>(max_chunked_q_tokens) ||
                      (global_k - chunk_kv_start) >= max_chunked_kv_tokens)) {
      CloseChunk(static_cast<int>(idx));
    }
    if (cur_q == 0) {
      chunk_kv_start = compressed_seq_start[r];
    }
    cur_q++;
    chunk_kv_end = global_k;

    const int k_start = compressed_seq_start[r] - chunk_kv_start;
    indexer_meta.cu_seq_len_end_host.push_back(visible);
    indexer_meta.cu_seq_len_k_start_host.push_back(k_start);
    indexer_meta.cu_seq_len_k_end_host.push_back(k_start + visible);
    indexer_meta.batch_indices_host.push_back(r);
  }
  if (cur_q > 0) {
    CloseChunk(static_cast<int>(local_tokens));
  }

  indexer_shared.chunk_token_starts_host.shape[0] = num_chunks;
  indexer_shared.chunk_kv_token_ranges_host.shape[0] = 2 * (num_chunks - 1);
  indexer_shared.chunk_max_compressed_kv_lens_host.shape[0] = num_chunks - 1;

  // K side stays global: max_compressed_seq_len (logits column upper bound) and
  // compressed_seq_len_offset both use full requests. chunk_max_compressed_seq_lens is set per local
  // chunk above (its exact KV-range size), NOT via PrepareMaxCompressedSeqLen's full-sequence
  // chunk walk, which would overwrite it with per-request max(seq_len/ratio) -- the wrong value
  // when one local chunk spans several requests.
  indexer_meta.max_compressed_seq_len = 0;
  for (int r = 0; r < batch_size; ++r) {
    const int seq_len = static_cast<int>(reqs[r]->forwarding_tokens->size());
    indexer_meta.max_compressed_seq_len =
        std::max(indexer_meta.max_compressed_seq_len, static_cast<size_t>(seq_len / compress_ratio));
  }
  PrepareCompressedSeqLenOffset(indexer_meta, indexer_shared, reqs, config);

  HostToSharedDevice(indexer_meta.cu_seq_len_end_host, indexer_shared.cu_seq_len_end_tensor,
                     indexer_meta.cu_seq_len_end_tensor, config);
  HostToSharedDevice(indexer_meta.cu_seq_len_k_start_host, indexer_shared.cu_seq_len_k_start_tensor,
                     indexer_meta.cu_seq_len_k_start_tensor, config);
  HostToSharedDevice(indexer_meta.cu_seq_len_k_end_host, indexer_shared.cu_seq_len_k_end_tensor,
                     indexer_meta.cu_seq_len_k_end_tensor, config);
  HostToSharedDevice(indexer_meta.batch_indices_host, indexer_shared.batch_indices_tensor,
                     indexer_meta.batch_indices_tensor, config);
}

void PrepareFlashIndexer(IndexerAttentionMeta& indexer_meta, IndexerSharedAttentionMeta& indexer_shared,
                         const FlashAttentionMeta& flash_meta, const AttentionBuilderConfig& config) {
  indexer_meta.Reset();
  indexer_meta.total_dp_input_ids_len = flash_meta.total_dp_input_ids_len;

  const auto* dsv41_cfg = config.model_config.dsv41_attn;
  const bool hierarchical = dsv41_cfg != nullptr && dsv41_cfg->IsHierarchicalIndexerEnabled();
  if (config.cp_size > 1 && !hierarchical) {
    // CP-local Q side: dp_context_tokens is THIS rank's zigzag-local token count, not the full group
    // width (C4Indexer::Forward slices its Q region by this value; the K side stays global via
    // PrepareFlashC4Indexer's dp_context_kv_tokens). The hierarchical (DSV4.1) path is not yet
    // localized, so it falls through to the full-sequence walk below.
    indexer_shared.dp_context_tokens += flash_meta.local_abs_positions.size();
    PrepareCpLocalFlashIndexer(indexer_meta, indexer_shared, flash_meta, config);
    return;
  }

  // PCP (attn_cp_size > 1): flash_meta.total_dp_input_ids_len is DELIBERATELY this rank's
  // zigzag-LOCAL token count (= flash_meta.local_abs_positions.size(); see model_input.cpp's
  // PrepareCpFlashSlots comment -- PrepareFlashRotary's blocked branch needs exactly that local
  // count to size its own host buffers). But indexer_shared.dp_context_tokens feeds
  // C4Indexer::Forward's own dp_context_tokens (via IndexerSharedAttentionMeta), which slices the
  // "flash/prefill" region out of a DIFFERENT, CP-FULL-WIDTH tensor: Dsv4Mqa::Forward's
  // c4_indexer_x_input is explicitly the CP-group's whole gathered token set
  // (full_context_tokens rows, reconstructed via AllGatherKv), not this rank's local zigzag share.
  // Using the local count here made C4Indexer::Forward's `if (dp_context_tokens > 0)` branch only
  // process the FIRST local-share-sized slice of that full-width input, leaving the back half
  // (the CP peer rank's gathered share) with whatever topk_indices happened to be there before --
  // stale/uninitialized sparse retrieval indices for roughly half the CP group's prefill tokens,
  // every subsequent attention step over those rows then sampling over wrong history. dp_size == 1
  // (CP disabled) makes local_abs_positions.size() already equal the full per-request sum, so this
  // fix is value-identical there and only changes behavior when CP actually narrows it.
  size_t full_flash_token_count = 0;
  for (const auto* req : flash_meta.dp_reqs) {
    full_flash_token_count += req->GetInputIdsLength();
  }
  indexer_shared.dp_context_tokens += full_flash_token_count;

  PrepareChunk(indexer_shared, indexer_meta, flash_meta, config);
  PrepareCuSeqLen(indexer_meta, indexer_shared, flash_meta.dp_reqs, /*is_paged=*/false, config);
  PrepareBatchIndices(indexer_meta, indexer_shared, flash_meta.dp_reqs, config);
  PrepareCompressedSeqLenOffset(indexer_meta, indexer_shared, flash_meta.dp_reqs, config);
  PrepareMaxCompressedSeqLen(indexer_meta, indexer_shared, flash_meta.dp_reqs, /*is_paged=*/false, config);
}

void PreparePagedIndexer(IndexerAttentionMeta& indexer_meta, IndexerSharedAttentionMeta& indexer_shared,
                         const PagedAttentionMeta& page_meta, const AttentionBuilderConfig& config) {
  indexer_meta.Reset();
  indexer_meta.total_dp_input_ids_len = page_meta.total_dp_input_ids_len;
  indexer_shared.dp_decode_tokens += page_meta.total_dp_input_ids_len;

  PrepareCuSeqLen(indexer_meta, indexer_shared, page_meta.dp_reqs, /*is_paged=*/true, config,
                 page_meta.dcp_mtp_token_index);
  PrepareMaxCompressedSeqLen(indexer_meta, indexer_shared, page_meta.dp_reqs, /*is_paged=*/true, config);
}

}  // namespace ksana_llm
