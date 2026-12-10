/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/kunlun/dsv4_indexer_meta.h"

#include <algorithm>
#include <utility>

#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {
namespace {

// Lod arrays appended per chunk: Q LOD + compressed K LOD, plus an uncompressed K LOD when ratio==2.
constexpr size_t LodArrayCount(size_t ratio_index) { return ratio_index == 1 ? 3 : 2; }

// Worst case each token appends one entry to every lod array, each chunk prepends a leading zero per
// array, and there can be as many chunks as tokens: 2 entries per token per array.
constexpr size_t MaxChunkLodEntriesPerToken(size_t ratio_index) { return 2 * LodArrayCount(ratio_index); }

// Backing capacity of one ratio meta's chunk_lod storage: the prefill worst case above, plus room for
// the decode query offsets that reuse the same allocation (C1 decode, see BindBatchViews).
constexpr size_t ChunkLodCapacity(size_t ratio_index, size_t max_token_num, size_t max_batch_size) {
  return MaxChunkLodEntriesPerToken(ratio_index) * max_token_num + 2 * max_batch_size + 2;
}

template <typename T>
void Upload(const std::vector<T>& host, Tensor& tensor, Stream& stream) {
  if (!host.empty()) {
    MemcpyAsync(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE, stream);
  }
}

}  // namespace

void Dsv4IndexerMeta::Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
                           int layer_num_on_node, size_t max_table_block_num, int rank) {
  shard_meta_.Init(runtime_config, rank);
  global_prefill_ = runtime_config.parallel_basic_config.IsAddCardDpGrouping();
  pcp_enabled_ = runtime_config.parallel_basic_config.attn_cp_size > 1;
  max_token_num_ = runtime_config.max_step_token_num;
  max_batch_size_ = runtime_config.max_batch_size;
  const size_t block_token_num = runtime_config.attn_backend_config.block_token_num;
  KLLM_CHECK(block_token_num > 0);
  // The creator passes the batch-wide element budget (columns × rows). Recover the per-row column count from it
  // instead of re-deriving it from max_seq_len, so the backing matches the width the runtime actually builds
  // (which includes the speculative lookahead). Keep the sequence bound as a floor for the case where the budget
  // was clipped by the device block count, and account for the lookahead there as well.
  const size_t per_row_columns = max_batch_size_ > 0 ? max_table_block_num / max_batch_size_ : 0;
  const size_t seq_bound_columns =
      DivRoundUp(runtime_config.max_seq_len + runtime_config.spec_extra_kv_tokens, block_token_num);
  max_table_block_num_ = std::max(per_row_columns, seq_bound_columns);
  max_chunked_kv_tokens_ = runtime_config.max_chunked_kv_tokens > 0
                               ? runtime_config.max_chunked_kv_tokens
                               : std::max(runtime_config.max_step_token_num, runtime_config.max_seq_len);
  attn_head_dim_ = model_config.size_per_head;
  // Only the leading INT64 positions can add padding: at most 4 bytes per
  // nonempty bucket, whose count is bounded by the cumulative token capacity.
  upload_.Init({{&positions_tensor_, TYPE_INT64, max_token_num_},
                {&block_table_tensor_, TYPE_INT32, max_batch_size_ * max_table_block_num_},
                {&expanded_block_table_tensor_, TYPE_INT32, max_token_num_ * max_table_block_num_},
                {&request_seq_lens_tensor_, TYPE_INT32, max_batch_size_},
                {&batch_indices_tensor_, TYPE_INT32, max_token_num_},
                {&ratio_storage_[0].seq_lens_tensor, TYPE_INT32, max_token_num_},
                {&ratio_storage_[1].seq_lens_tensor, TYPE_INT32, max_token_num_}},
               sizeof(int32_t) * max_token_num_);
  for (size_t i = 0; i < ratio_storage_.size(); ++i) {
    max_chunked_q_tokens_[i] = ComputeIndexerMaxQChunkSize(runtime_config.max_seq_len / (i + 1), max_token_num_);
    ratio_storage_[i].chunk_lod_tensor =
        Tensor(LOCATION_DEVICE, TYPE_INT32, {ChunkLodCapacity(i, max_token_num_, max_batch_size_)});
  }
  layer_kv_cache_ptr_tensor = Tensor(LOCATION_HOST, TYPE_INT64, {1 + static_cast<size_t>(2 * layer_num_on_node)});
  ResetCursor();
}

void Dsv4IndexerMeta::ResetCursor() {
  prefill.Reset();
  decode.Reset();
  upload_.Reset({&positions_tensor_, &block_table_tensor_, &expanded_block_table_tensor_, &request_seq_lens_tensor_,
                 &batch_indices_tensor_, &ratio_storage_[0].seq_lens_tensor, &ratio_storage_[0].chunk_lod_tensor,
                 &ratio_storage_[1].seq_lens_tensor, &ratio_storage_[1].chunk_lod_tensor});
}

void Dsv4IndexerMeta::Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id) {
  ResetCursor();
  std::vector<ForwardRequest*> prefill_requests;
  std::vector<ForwardRequest*> decode_requests;
  prefill_requests.reserve(requests.size());
  decode_requests.reserve(requests.size());
  for (const auto& request : requests) {
    const bool is_prefill = request.GetType() == ForwardRequestType::kFlash;
    if (!(global_prefill_ && is_prefill) && request.attn_dp_group_id != attn_dp_group_id) continue;
    (is_prefill ? prefill_requests : decode_requests).push_back(const_cast<ForwardRequest*>(&request));
  }
  BindBatchViews(prefill_requests, Dsv4IndexerBatchMeta::Type::kPrefill, prefill);
  BindBatchViews(decode_requests, Dsv4IndexerBatchMeta::Type::kDecode, decode);
}

void Dsv4IndexerMeta::BindBatchViews(const std::vector<ForwardRequest*>& requests, Dsv4IndexerBatchMeta::Type type,
                                     Dsv4IndexerBatchMeta& meta, const std::vector<int32_t>& query_lens) {
  meta.Reset();
  meta.type = type;
  meta.attn_head_dim = attn_head_dim_;
  meta.requests = requests;
  meta.query_lens = query_lens;
  for (size_t i = 0; i < meta.ratio_metas.size(); ++i) meta.ratio_metas[i].compress_ratio = i + 1;
  meta.layer_kv_cache_ptr_tensor = layer_kv_cache_ptr_tensor;
  // An empty prefill bucket has no block table (zero pages), but retains the shared cache pointer view.
  if (requests.empty()) return;

  size_t pages = 0;
  const bool replay = !meta.query_lens.empty();
  KLLM_CHECK(!replay || meta.query_lens.size() == requests.size());
  for (size_t r = 0; r < requests.size(); ++r) {
    const auto* request = requests[r];
    const size_t tokens = replay ? static_cast<size_t>(meta.query_lens[r]) : request->GetInputIdsLength();
    KLLM_CHECK(tokens > 0 && tokens <= request->forwarding_tokens->size());
    meta.extend_len = std::max(meta.extend_len, tokens);
    if (type == Dsv4IndexerBatchMeta::Type::kPrefill) {
      const size_t prefix = request->forwarding_tokens->size() - tokens;
      meta.prefill_spans.push_back({r, prefix, prefix + tokens});
    }
    meta.token_num += tokens;
    pages = std::max(pages, request->atb_kv_cache_base_blk_ids.size());
  }
  // `pages` is the widest block table of this step (one column per KV block of the longest request) and
  // `max_table_block_num_` is the per-row capacity of block_table_tensor_. GetView does not bounds check, so an
  // oversized width would silently spill into the neighbouring tensors; report both sides to make the mismatch
  // diagnosable from the log alone.
  KLLM_CHECK_WITH_INFO(
      pages <= max_table_block_num_,
      fmt::format("Dsv4IndexerMeta block table needs {} columns but the backing holds {} (requests={}, tokens={}, "
                  "rows={}); check whether max_blocks_per_seq exceeds max_seq_len/block_token_num",
                  pages, max_table_block_num_, requests.size(), meta.token_num, max_batch_size_));
  // `backing.shape[0]` is the write cursor, cleared by ResetCursor, so the capacity is passed explicitly:
  // Tensor::GetView does not bounds check and an overflow would silently reuse the next tensor's memory.
  auto view = [&](Tensor& backing, size_t capacity, const std::vector<size_t>& shape, auto& host) {
    size_t elements = 1;
    for (size_t dim : shape) {
      elements *= dim;
    }
    KLLM_CHECK_WITH_INFO(backing.shape[0] + elements <= capacity,
                         "Dsv4IndexerMeta view cursor exceeds its backing capacity");
    Tensor result = upload_.GetView(backing, shape, host);
    backing.shape[0] += elements;
    return result;
  };
  const size_t block_table_elements = max_batch_size_ * max_table_block_num_;
  const size_t expanded_table_elements = max_token_num_ * max_table_block_num_;
  meta.positions_tensor = view(positions_tensor_, max_token_num_, {meta.token_num}, meta.positions_host);
  meta.block_table_tensor =
      view(block_table_tensor_, block_table_elements, {requests.size(), pages}, meta.block_table_host);
  if (type == Dsv4IndexerBatchMeta::Type::kDecode) {
    meta.expanded_block_table_tensor = meta.token_num == requests.size()
                                           ? meta.block_table_tensor
                                           : view(expanded_block_table_tensor_, expanded_table_elements,
                                                  {meta.token_num, pages}, meta.expanded_block_table_host);
    meta.request_seq_lens_tensor =
        view(request_seq_lens_tensor_, max_batch_size_, {requests.size()}, meta.request_seq_lens_host);
  }
  meta.batch_indices_tensor = view(batch_indices_tensor_, max_token_num_, {meta.token_num}, meta.batch_indices_host);
  for (size_t i = 0; i < meta.ratio_metas.size(); ++i) {
    auto& ratio_meta = meta.ratio_metas[i];
    auto& storage = ratio_storage_[i];
    const size_t chunk_lod_elements = ChunkLodCapacity(i, max_token_num_, max_batch_size_);
    auto lod_view = [&](size_t count) {
      auto& backing = storage.chunk_lod_tensor;
      KLLM_CHECK_WITH_INFO(backing.shape[0] + count <= chunk_lod_elements,
                           "Dsv4IndexerMeta view cursor exceeds its backing capacity");
      Tensor result = backing.GetView({count}, backing.shape[0]);
      backing.shape[0] += count;
      return result;
    };
    ratio_meta.seq_lens_tensor =
        view(storage.seq_lens_tensor, max_token_num_, {meta.token_num}, ratio_meta.seq_lens_host);
    if (type == Dsv4IndexerBatchMeta::Type::kDecode) {
      if (i == 0) {
        meta.query_lod_tensor = lod_view(requests.size() + 1);
        if (shard_meta_.Enabled()) {
          ratio_meta.chunk_lod_tensor = lod_view(2 * requests.size() + 1);
        }
      }
      continue;
    }
    PreparePrefillChunks(meta, ratio_meta);
    // Zigzag may introduce more chunk boundaries than a contiguous batch; PCP re-shrinks after
    // SetPcpPrefillRows, so reserve the per-token worst case for the full (pre-PCP) token count.
    const size_t lod_capacity =
        pcp_enabled_ ? MaxChunkLodEntriesPerToken(i) * meta.token_num : ratio_meta.chunk_lod_host.size();
    ratio_meta.chunk_lod_tensor = lod_view(lod_capacity);
  }
}

void Dsv4IndexerMeta::SetPcpPrefillRows(Dsv4IndexerBatchMeta& meta, const std::vector<int>& local_abs_positions) {
  KLLM_CHECK(pcp_enabled_ && meta.type == Dsv4IndexerBatchMeta::Type::kPrefill);
  std::vector<Dsv4IndexerBatchMeta::PrefillSpan> spans;
  size_t full_rows = 0;
  size_t local_row = 0;
  for (const auto& span : meta.prefill_spans) {
    const size_t request_end = full_rows + span.end - span.begin;
    while (local_row < local_abs_positions.size() &&
           static_cast<size_t>(local_abs_positions[local_row]) < request_end) {
      const size_t first = local_abs_positions[local_row++];
      KLLM_CHECK(first >= full_rows);
      size_t end = first + 1;
      while (local_row < local_abs_positions.size() && end < request_end &&
             static_cast<size_t>(local_abs_positions[local_row]) == end) {
        ++local_row;
        ++end;
      }
      spans.push_back({span.request, span.begin + first - full_rows, span.begin + end - full_rows});
    }
    full_rows = request_end;
  }
  KLLM_CHECK(local_row == local_abs_positions.size());
  meta.prefill_spans = std::move(spans);
  meta.pcp_local = true;
  meta.token_num = local_row;
  meta.positions_tensor.shape = {local_row};
  meta.positions_host.shape = {local_row};
  meta.batch_indices_tensor.shape = {local_row};
  meta.batch_indices_host.shape = {local_row};
  for (auto& ratio : meta.ratio_metas) {
    ratio.chunks.clear();
    ratio.chunk_lod_host.clear();
    ratio.seq_lens_tensor.shape = {local_row};
    ratio.seq_lens_host.shape = {local_row};
    PreparePrefillChunks(meta, ratio);
    KLLM_CHECK(ratio.chunk_lod_host.size() <= ratio.chunk_lod_tensor.GetElementNumber());
    ratio.chunk_lod_tensor.shape = {ratio.chunk_lod_host.size()};
  }
}

void Dsv4IndexerMeta::PreparePrefillChunks(const Dsv4IndexerBatchMeta& meta, Dsv4IndexerRatioMeta& ratio_meta) {
  const size_t ratio = ratio_meta.compress_ratio;
  const size_t q_limit = max_chunked_q_tokens_[ratio - 1];
  Dsv4IndexerChunkMeta chunk;
  std::vector<int32_t> q_lod{0}, k_lod{0}, uncompressed_k_lod{0};
  auto close = [&] {
    if (chunk.token_num == 0) return;
    chunk.lod_offset = ratio_meta.chunk_lod_host.size();
    ratio_meta.chunk_lod_host.insert(ratio_meta.chunk_lod_host.end(), q_lod.begin(), q_lod.end());
    ratio_meta.chunk_lod_host.insert(ratio_meta.chunk_lod_host.end(), k_lod.begin(), k_lod.end());
    if (ratio == 2) {
      ratio_meta.chunk_lod_host.insert(ratio_meta.chunk_lod_host.end(), uncompressed_k_lod.begin(),
                                       uncompressed_k_lod.end());
    }
    ratio_meta.chunks.push_back(chunk);
    const size_t next = chunk.token_offset + chunk.token_num;
    chunk = Dsv4IndexerChunkMeta();
    chunk.token_offset = next;
    q_lod = {0};
    k_lod = {0};
    uncompressed_k_lod = {0};
  };
  size_t next_request = 0;
  for (const auto& span : meta.prefill_spans) {
    // The SDK takes a contiguous slice of the block table; a second span of
    // the same request or a skipped request starts a new logits chunk.
    if (chunk.token_num > 0 && span.request != next_request) close();
    next_request = span.request + 1;
    size_t position = span.begin;
    while (position < span.end) {
      const size_t next_kv = (position + 1) / ratio;
      if (chunk.token_num == q_limit || chunk.kv_num + next_kv > max_chunked_kv_tokens_) close();
      KLLM_CHECK_WITH_INFO(next_kv <= max_chunked_kv_tokens_,
                           "Dsv4IndexerMeta: a request prefix exceeds the KV chunk capacity");
      const size_t available_kv = max_chunked_kv_tokens_ - chunk.kv_num;
      const size_t kv_bound = (available_kv + 1) * ratio - 1 - position;
      const size_t tokens = std::min({span.end - position, q_limit - chunk.token_num, kv_bound});
      KLLM_CHECK_WITH_INFO(tokens > 0, "Dsv4IndexerMeta: chunk must make progress");
      if (chunk.request_num == 0) chunk.first_request = span.request;
      position += tokens;
      chunk.token_num += tokens;
      chunk.kv_num += position / ratio;
      ++chunk.request_num;
      chunk.max_seq_q = std::max(chunk.max_seq_q, static_cast<int>(tokens));
      const size_t kv_end = meta.pcp_local ? position : meta.requests[span.request]->forwarding_tokens->size();
      chunk.max_seq_kv = std::max(chunk.max_seq_kv, static_cast<int>(kv_end / ratio));
      q_lod.push_back(chunk.token_num);
      k_lod.push_back(chunk.kv_num);
      uncompressed_k_lod.push_back(uncompressed_k_lod.back() + position);
      if (position < span.end) close();
    }
  }
  close();
}

void Dsv4IndexerMeta::Prepare(Dsv4IndexerBatchMeta& meta, Stream& stream) {
  if (meta.prepared || meta.requests.empty()) return;
  const size_t pages = meta.block_table_tensor.shape[1];
  auto* positions = meta.positions_host.GetPtr<int64_t>();
  auto* batch_indices = meta.batch_indices_host.GetPtr<int32_t>();
  auto* block_table = meta.block_table_host.GetPtr<int32_t>();
  meta.query_lod_host = {0};
  std::fill_n(block_table, meta.block_table_host.GetElementNumber(), -1);
  size_t row = 0;
  for (auto& ratio_meta : meta.ratio_metas) {
    ratio_meta.max_seq_kv = 0;
  }
  auto add_token = [&](size_t request, size_t position) {
    positions[row] = position;
    for (auto& ratio_meta : meta.ratio_metas) {
      const int32_t visible = (position + 1) / ratio_meta.compress_ratio;
      ratio_meta.seq_lens_host.GetPtr<int32_t>()[row] = visible;
      ratio_meta.max_seq_kv = std::max(ratio_meta.max_seq_kv, visible);
    }
    batch_indices[row++] = request;
  };
  for (size_t r = 0; r < meta.requests.size(); ++r) {
    const auto* request = meta.requests[r];
    const auto& blocks = request->atb_kv_cache_base_blk_ids;
    std::copy(blocks.begin(), blocks.end(), block_table + r * pages);
    if (meta.type != Dsv4IndexerBatchMeta::Type::kDecode) continue;
    const size_t seq = request->forwarding_tokens->size();
    const size_t extend = meta.query_lens.empty() ? request->GetInputIdsLength() : meta.query_lens[r];
    meta.request_seq_lens_host.GetPtr<int32_t>()[r] = static_cast<int32_t>(seq);
    meta.query_lod_host.push_back(meta.query_lod_host.back() + static_cast<int32_t>(extend));
    for (size_t pos = seq - extend; pos < seq; ++pos) {
      add_token(r, pos);
      if (meta.token_num != meta.requests.size()) {
        std::copy_n(block_table + r * pages, pages,
                    meta.expanded_block_table_host.GetPtr<int32_t>() + (row - 1) * pages);
      }
    }
  }
  for (const auto& span : meta.prefill_spans) {
    for (size_t pos = span.begin; pos < span.end; ++pos) add_token(span.request, pos);
  }
  for (auto& ratio_meta : meta.ratio_metas) {
    shard_meta_.Prepare(meta, ratio_meta);
    Upload(ratio_meta.chunk_lod_host, ratio_meta.chunk_lod_tensor, stream);
  }
  if (meta.type == Dsv4IndexerBatchMeta::Type::kDecode) Upload(meta.query_lod_host, meta.query_lod_tensor, stream);
  upload_.Upload({{meta.positions_tensor, meta.positions_host},
                  {meta.block_table_tensor, meta.block_table_host},
                  {meta.expanded_block_table_tensor, meta.expanded_block_table_host},
                  {meta.request_seq_lens_tensor, meta.request_seq_lens_host},
                  {meta.batch_indices_tensor, meta.batch_indices_host},
                  {meta.ratio_metas[0].seq_lens_tensor, meta.ratio_metas[0].seq_lens_host},
                  {meta.ratio_metas[1].seq_lens_tensor, meta.ratio_metas[1].seq_lens_host}},
                 stream);
  meta.prepared = true;
}

}  // namespace ksana_llm
