/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/kunlun/dsv4_indexer_shard_meta.h"

#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

#include "layers/kunlun/dsv4_indexer_meta.h"
#include "utils/logger.h"

namespace ksana_llm {

bool Dsv4IndexerShardMeta::SupportsSharding(const RuntimeConfig& runtime_config) {
  const auto& parallel = runtime_config.parallel_basic_config;
  // Four-rank PCP decode has the same requests on every peer, and its CP
  // group is the node-wide BKCL group used by the indexer gather. Prefill
  // already owns zigzag-local queries and must never be partitioned again.
  const bool replicated_decode_group = parallel.attn_cp_size == 1 || parallel.IsPcpTp4Topology();
  return !runtime_config.enable_cuda_graph && parallel.tensor_parallel_size >= 4 &&
         parallel.attn_data_parallel_size == 1 && replicated_decode_group &&
         static_cast<size_t>(runtime_config.max_batch_size) >= parallel.tensor_parallel_size &&
         runtime_config.max_step_token_num >= kMinRows;
}

void Dsv4IndexerShardMeta::Init(const RuntimeConfig& runtime_config, int rank) {
  *this = {};
  world_size_ = runtime_config.parallel_basic_config.tensor_parallel_size;
  rank_ = rank;
  enabled_ = SupportsSharding(runtime_config);
  decode_only_ = runtime_config.parallel_basic_config.attn_cp_size > 1;
  if (enabled_) {
    KLLM_CHECK(rank >= 0 && static_cast<size_t>(rank) < world_size_);
  }
}

void Dsv4IndexerShardMeta::Prepare(const Dsv4IndexerBatchMeta& batch, Dsv4IndexerRatioMeta& ratio) const {
  auto& shard = ratio.shard;
  shard = {.token_num = batch.token_num};
  if (!enabled_ || (decode_only_ && batch.type != Dsv4IndexerBatchMeta::Type::kDecode)) return;
  if (batch.type == Dsv4IndexerBatchMeta::Type::kDecode) {
    const int64_t work =
        std::accumulate(ratio.seq_lens_host.GetPtr<int32_t>(),
                        ratio.seq_lens_host.GetPtr<int32_t>() + ratio.seq_lens_host.GetElementNumber(), int64_t{0});
    const int64_t min_work = decode_only_ ? kMinPcpDecodeWork : kMinDecodeWork;
    if (ratio.max_seq_kv < kMinDecodeKv || work < min_work) return;
  } else {
    KLLM_CHECK(batch.type == Dsv4IndexerBatchMeta::Type::kPrefill);
    if (batch.token_num < kMinRows) return;
    // KV gathering can dominate skewed prefill even when summed causal lengths are small.
    if (ratio.max_seq_kv < kMinPrefillKv) {
      const int64_t work =
          std::accumulate(ratio.seq_lens_host.GetPtr<int32_t>(),
                          ratio.seq_lens_host.GetPtr<int32_t>() + ratio.seq_lens_host.GetElementNumber(), int64_t{0});
      if (work < kMinPrefillWork) return;
    }
  }
  PrepareLayout(batch, ratio);
}

void Dsv4IndexerShardMeta::PrepareLayout(const Dsv4IndexerBatchMeta& batch, Dsv4IndexerRatioMeta& ratio) const {
  auto& shard = ratio.shard;
  shard.enabled = true;
  shard.padded_rows = (batch.token_num + world_size_ - 1) / world_size_;
  shard.token_begin = std::min(batch.token_num, static_cast<size_t>(rank_) * shard.padded_rows);
  const size_t token_end = std::min(batch.token_num, shard.token_begin + shard.padded_rows);
  shard.token_num = token_end - shard.token_begin;
  if (batch.type == Dsv4IndexerBatchMeta::Type::kDecode) {
    if (ratio.compress_ratio != 1) return;  // C2 already has one causal KV length per query.
    const auto& q_lod = batch.query_lod_host;
    shard.request_begin = std::upper_bound(q_lod.begin(), q_lod.end(), shard.token_begin) - q_lod.begin() - 1;
    const size_t request_end = std::lower_bound(q_lod.begin(), q_lod.end(), token_end) - q_lod.begin();
    shard.request_num = request_end - shard.request_begin;
    // Pack local Q LOD followed by one visible KV endpoint per request fragment.
    ratio.chunk_lod_host.assign(2 * shard.request_num + 1, 0);
    for (size_t i = 0; i < shard.request_num; ++i) {
      const size_t end = std::min(token_end, static_cast<size_t>(q_lod[shard.request_begin + i + 1]));
      ratio.chunk_lod_host[i + 1] = end - shard.token_begin;
      // Right-aligned MQA must end at the fragment's last query, not at the full MTP request's end.
      ratio.chunk_lod_host[shard.request_num + 1 + i] = ratio.seq_lens_host.GetPtr<int32_t>()[end - 1];
    }
    ratio.chunk_lod_tensor.shape = {ratio.chunk_lod_host.size()};
    return;
  }
  const size_t lod_array_count = ratio.compress_ratio == 2 ? 3 : 2;
  std::vector<Dsv4IndexerChunkMeta> chunks;
  std::vector<int32_t> lods;
  chunks.reserve(ratio.chunks.size());
  lods.reserve(ratio.chunk_lod_host.size());
  // Q LODs and request indices are chunk-local, so first/last restart for each chunk.
  for (const auto& original : ratio.chunks) {
    const size_t begin = std::max(shard.token_begin, original.token_offset);
    const size_t end = std::min(token_end, original.token_offset + original.token_num);
    if (begin >= end) continue;
    const auto* original_q_lod = ratio.chunk_lod_host.data() + original.lod_offset;
    const auto* original_k_lod = original_q_lod + original.request_num + 1;
    const auto* original_uncompressed_k_lod =
        lod_array_count == 3 ? original_k_lod + original.request_num + 1 : original_k_lod;
    size_t first = 0;
    while (original.token_offset + original_q_lod[first + 1] <= begin) ++first;
    size_t last = first;
    while (last + 1 < original.request_num && original.token_offset + original_q_lod[last + 1] < end) ++last;
    auto chunk = original;
    chunk.token_offset = begin;
    chunk.token_num = end - begin;
    chunk.first_request += first;
    chunk.request_num = last - first + 1;
    chunk.lod_offset = lods.size();
    chunk.max_seq_q = 0;
    chunk.max_seq_kv = 0;
    const size_t n = chunk.request_num + 1;
    lods.resize(lods.size() + lod_array_count * n, 0);
    auto* q_lod = lods.data() + chunk.lod_offset;
    auto* k_lod = q_lod + n;
    auto* uncompressed_k_lod = lod_array_count == 3 ? k_lod + n : nullptr;
    for (size_t i = first; i <= last; ++i) {
      const size_t q_begin = std::max(begin, original.token_offset + original_q_lod[i]);
      const size_t q_end = std::min(end, original.token_offset + original_q_lod[i + 1]);
      const int32_t q_len = q_end - q_begin;
      // XFA right-aligns causal Q: clipping the tail also shortens the K
      // endpoint. C2 must retain the uncompressed odd/even endpoint.
      const int32_t endpoint = original_uncompressed_k_lod[i + 1] - original_uncompressed_k_lod[i] -
                               (original.token_offset + original_q_lod[i + 1] - q_end);
      const int32_t kv_len = endpoint / ratio.compress_ratio;
      const size_t j = i - first;
      q_lod[j + 1] = q_lod[j] + q_len;
      k_lod[j + 1] = k_lod[j] + kv_len;
      if (uncompressed_k_lod) uncompressed_k_lod[j + 1] = uncompressed_k_lod[j] + endpoint;
      chunk.max_seq_q = std::max(chunk.max_seq_q, q_len);
      chunk.max_seq_kv = std::max(chunk.max_seq_kv, kv_len);
    }
    chunk.kv_num = k_lod[n - 1];
    chunks.push_back(chunk);
  }
  // A shard is a subset of the original layout, so its LODs fit the bound view.
  ratio.chunks = std::move(chunks);
  ratio.chunk_lod_host = std::move(lods);
  ratio.chunk_lod_tensor.shape = {ratio.chunk_lod_host.size()};
}

}  // namespace ksana_llm
