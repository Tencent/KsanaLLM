/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/kunlun/dsv4_indexer_meta.h"

#include <algorithm>

#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {
namespace {

template <typename T>
void Upload(const std::vector<T>& host, Tensor& tensor, Stream& stream) {
  if (!host.empty()) {
    MemcpyAsync(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE, stream);
  }
}

}  // namespace

void Dsv4IndexerMeta::Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
                           int layer_num_on_node, size_t max_table_block_num) {
  max_token_num_ = runtime_config.max_step_token_num;
  max_batch_size_ = runtime_config.max_batch_size;
  dcp_size_ = runtime_config.parallel_basic_config.dcp_size;
  max_table_row_num_ = dcp_size_ > 1 ? max_token_num_ : max_batch_size_;
  const size_t block_token_num = runtime_config.attn_backend_config.block_token_num;
  KLLM_CHECK(block_token_num > 0);
  // The creator passes the batch-wide element budget (columns × rows). Recover the per-row column count from it
  // instead of re-deriving it from max_seq_len, so the backing matches the width the runtime actually builds
  // (which includes the speculative lookahead). Keep the sequence bound as a floor for the case where the budget
  // was clipped by the device block count, and account for the lookahead there as well.
  const size_t per_row_columns = max_table_row_num_ > 0 ? max_table_block_num / max_table_row_num_ : 0;
  const size_t seq_bound_columns =
      DivRoundUp(runtime_config.max_seq_len + runtime_config.spec_extra_kv_tokens, block_token_num);
  max_table_block_num_ = std::max(per_row_columns, seq_bound_columns);
  max_chunked_kv_tokens_ = runtime_config.max_chunked_kv_tokens > 0
                               ? runtime_config.max_chunked_kv_tokens
                               : std::max(runtime_config.max_step_token_num, runtime_config.max_seq_len);
  attn_head_dim_ = model_config.size_per_head;
  positions_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT64, {max_token_num_});
  block_table_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_table_row_num_ * max_table_block_num_});
  expanded_block_table_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_token_num_ * max_table_block_num_});
  request_seq_lens_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_table_row_num_});
  batch_indices_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_token_num_});
  for (size_t i = 0; i < ratio_storage_.size(); ++i) {
    max_chunked_q_tokens_[i] = ComputeIndexerMaxQChunkSize(runtime_config.max_seq_len / (i + 1), max_token_num_);
    auto& storage = ratio_storage_[i];
    storage.seq_lens_tensor = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_token_num_});
    // Each segment contributes two LOD entries; the tail owns an independent Dsv4IndexerMeta instance.
    storage.chunk_lod_tensor =
        Tensor(LOCATION_DEVICE, TYPE_INT32, {4 * max_token_num_ + 2 * max_batch_size_ + 2});
  }
  layer_kv_cache_ptr_tensor_ = Tensor(LOCATION_HOST, TYPE_INT64, {1 + static_cast<size_t>(2 * layer_num_on_node)});
  ResetCursor();
}

void Dsv4IndexerMeta::ResetCursor() {
  for (Tensor* tensor : {&positions_tensor_, &block_table_tensor_, &expanded_block_table_tensor_,
                         &request_seq_lens_tensor_, &batch_indices_tensor_}) {
    tensor->shape = {0};
  }
  for (auto& storage : ratio_storage_) {
    for (Tensor* tensor : {&storage.seq_lens_tensor, &storage.chunk_lod_tensor}) {
      tensor->shape = {0};
    }
  }
}

void Dsv4IndexerMeta::Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id,
                                Dsv4IndexerBatchMeta& prefill, std::vector<Dsv4IndexerBatchMeta>& decode) {
  std::vector<ForwardRequest*> prefill_requests;
  decode.clear();
  for (const auto& request : requests) {
    if (request.attn_dp_group_id != attn_dp_group_id) continue;
    auto* request_ptr = const_cast<ForwardRequest*>(&request);
    const size_t extend = request.GetInputIdsLength();
    if (request.GetType() == ForwardRequestType::kFlash) {
      prefill_requests.push_back(request_ptr);
    } else if (dcp_size_ > 1 && extend > 1) {
      // Request-major single-token buckets match the standard attention Q slices.
      for (size_t token = 0; token < extend; ++token) {
        decode.emplace_back();
        decode.back().dcp_mtp_token_index = static_cast<int>(token);
        decode.back().requests.push_back(request_ptr);
      }
    } else {
      // Preserve input order; the scheduler has already sorted decode lengths.
      if (decode.empty() || decode.back().extend_len != extend) {
        decode.emplace_back();
        decode.back().extend_len = extend;
      }
      decode.back().requests.push_back(request_ptr);
    }
  }
  BindBatchViews(prefill_requests, Dsv4IndexerBatchMeta::Type::kPrefill, prefill);
  for (auto& meta : decode) {
    // BindBatchViews resets the output, so keep the routing inputs outside it.
    auto bucket_requests = std::move(meta.requests);
    const int token_index = meta.dcp_mtp_token_index;
    BindBatchViews(bucket_requests, Dsv4IndexerBatchMeta::Type::kDecode, meta, token_index);
  }
}

void Dsv4IndexerMeta::PartitionReplay(const std::vector<ForwardRequest*>& requests,
                                      const std::vector<int32_t>& query_starts,
                                      const std::vector<int32_t>& query_lens, Dsv4IndexerBatchMeta& meta) {
  KLLM_CHECK(requests.size() == query_starts.size() && requests.size() == query_lens.size());
  for (size_t i = 0; i < requests.size(); ++i) {
    KLLM_CHECK(requests[i] != nullptr && query_starts[i] >= 0 && query_lens[i] >= 0 &&
               static_cast<size_t>(query_starts[i] + query_lens[i]) == requests[i]->forwarding_tokens->size());
  }
  // The overrides make BindBatchViews size positions/chunks for the tail rows on the first pass.
  BindBatchViews(requests, Dsv4IndexerBatchMeta::Type::kPrefill, meta, /*dcp_mtp_token_index=*/-1, &query_starts,
                 &query_lens);
}

void Dsv4IndexerMeta::BindBatchViews(const std::vector<ForwardRequest*>& requests, Dsv4IndexerBatchMeta::Type type,
                                     Dsv4IndexerBatchMeta& meta, int dcp_mtp_token_index,
                                     const std::vector<int32_t>* query_starts,
                                     const std::vector<int32_t>* query_lens) {
  meta = Dsv4IndexerBatchMeta();
  meta.type = type;
  meta.dcp_mtp_token_index = dcp_mtp_token_index;
  meta.attn_head_dim = attn_head_dim_;
  meta.requests = requests;
  if (query_starts != nullptr) meta.query_starts = *query_starts;
  if (query_lens != nullptr) meta.query_lens = *query_lens;
  for (size_t i = 0; i < meta.ratio_metas.size(); ++i) meta.ratio_metas[i].compress_ratio = i + 1;
  meta.layer_kv_cache_ptr_tensor = layer_kv_cache_ptr_tensor_;
  if (requests.empty()) return;

  size_t pages = 0;
  const bool replay = !meta.query_lens.empty();
  KLLM_CHECK(!replay || meta.query_lens.size() == requests.size());
  meta.extend_len = dcp_mtp_token_index >= 0 ? 1 : requests.front()->GetInputIdsLength();
  for (size_t r = 0; r < requests.size(); ++r) {
    const auto* request = requests[r];
    const size_t tokens = replay ? static_cast<size_t>(meta.query_lens[r]) : request->GetInputIdsLength();
    KLLM_CHECK(tokens > 0 && tokens <= request->forwarding_tokens->size());
    if (dcp_mtp_token_index >= 0) {
      KLLM_CHECK(type == Dsv4IndexerBatchMeta::Type::kDecode &&
                 (tokens == 1 || static_cast<size_t>(dcp_mtp_token_index) < tokens));
    } else {
      KLLM_CHECK(type != Dsv4IndexerBatchMeta::Type::kDecode || tokens == meta.extend_len);
    }
    meta.token_num += dcp_mtp_token_index >= 0 ? 1 : tokens;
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
                  pages, max_table_block_num_, requests.size(), meta.token_num, max_table_row_num_));
  // `backing.shape[0]` is the write cursor, cleared by ResetCursor, so the capacity is passed explicitly:
  // Tensor::GetView does not bounds check and an overflow would silently reuse the next tensor's memory.
  auto view = [](Tensor& backing, size_t capacity, const std::vector<size_t>& shape) {
    size_t elements = 1;
    for (size_t dim : shape) {
      elements *= dim;
    }
    KLLM_CHECK_WITH_INFO(backing.shape[0] + elements <= capacity,
                         "Dsv4IndexerMeta view cursor exceeds its backing capacity");
    Tensor result = backing.GetView(shape, backing.shape[0]);
    backing.shape[0] += elements;
    return result;
  };
  const size_t block_table_elements = max_table_row_num_ * max_table_block_num_;
  const size_t expanded_table_elements = max_token_num_ * max_table_block_num_;
  const size_t chunk_lod_elements = 4 * max_token_num_ + 2 * max_batch_size_ + 2;
  meta.positions_tensor = view(positions_tensor_, max_token_num_, {meta.token_num});
  meta.block_table_tensor = view(block_table_tensor_, block_table_elements, {requests.size(), pages});
  if (type == Dsv4IndexerBatchMeta::Type::kDecode && meta.extend_len > 1) {
    meta.expanded_block_table_tensor =
        view(expanded_block_table_tensor_, expanded_table_elements, {meta.token_num, pages});
    meta.request_seq_lens_tensor = view(request_seq_lens_tensor_, max_table_row_num_, {requests.size()});
  } else if (type == Dsv4IndexerBatchMeta::Type::kPrefill) {
    meta.batch_indices_tensor = view(batch_indices_tensor_, max_token_num_, {meta.token_num});
  }
  for (size_t i = 0; i < meta.ratio_metas.size(); ++i) {
    auto& ratio_meta = meta.ratio_metas[i];
    auto& storage = ratio_storage_[i];
    ratio_meta.seq_lens_tensor = view(storage.seq_lens_tensor, max_token_num_, {meta.token_num});
    if (type != Dsv4IndexerBatchMeta::Type::kPrefill) continue;
    PrepareChunks(meta, ratio_meta);
    ratio_meta.chunk_lod_tensor =
        view(storage.chunk_lod_tensor, chunk_lod_elements, {ratio_meta.chunk_lod_host.size()});
    for (auto& chunk : ratio_meta.chunks) {
      chunk.q_lod_tensor = ratio_meta.chunk_lod_tensor.GetView({chunk.request_num + 1}, chunk.lod_offset);
      chunk.k_lod_tensor =
          ratio_meta.chunk_lod_tensor.GetView({chunk.request_num + 1}, chunk.lod_offset + chunk.request_num + 1);
    }
  }
}

void Dsv4IndexerMeta::PrepareChunks(const Dsv4IndexerBatchMeta& meta, Dsv4IndexerRatioMeta& ratio_meta) {
  const size_t ratio = ratio_meta.compress_ratio;
  const size_t q_limit = max_chunked_q_tokens_[ratio - 1];
  Dsv4IndexerChunkMeta chunk;
  std::vector<int32_t> q_lod{0}, k_lod{0};
  auto close = [&] {
    if (chunk.token_num == 0) return;
    chunk.lod_offset = ratio_meta.chunk_lod_host.size();
    ratio_meta.chunk_lod_host.insert(ratio_meta.chunk_lod_host.end(), q_lod.begin(), q_lod.end());
    ratio_meta.chunk_lod_host.insert(ratio_meta.chunk_lod_host.end(), k_lod.begin(), k_lod.end());
    ratio_meta.chunks.push_back(chunk);
    const size_t next = chunk.token_offset + chunk.token_num;
    chunk = Dsv4IndexerChunkMeta();
    chunk.token_offset = next;
    q_lod = {0};
    k_lod = {0};
  };
  for (size_t r = 0; r < meta.requests.size(); ++r) {
    const auto* request = meta.requests[r];
    const size_t seq = request->forwarding_tokens->size();
    const size_t extend = meta.query_lens.empty() ? request->GetInputIdsLength() : meta.query_lens[r];
    const size_t prefix = meta.query_starts.empty() ? seq - extend : static_cast<size_t>(meta.query_starts[r]);
    KLLM_CHECK(prefix + extend == seq);
    size_t taken = 0;
    while (taken < extend) {
      const size_t next_kv = (prefix + taken + 1) / ratio;
      // Close before adding the next request's prefix to a full chunk.
      if (chunk.token_num == q_limit || chunk.kv_num + next_kv > max_chunked_kv_tokens_) close();
      KLLM_CHECK_WITH_INFO(next_kv <= max_chunked_kv_tokens_,
                           "Dsv4IndexerMeta: a request prefix exceeds the KV chunk capacity");
      const size_t available_kv = max_chunked_kv_tokens_ - chunk.kv_num;
      const size_t kv_bound = (available_kv + 1) * ratio - 1 - (prefix + taken);
      const size_t tokens = std::min({extend - taken, q_limit - chunk.token_num, kv_bound});
      KLLM_CHECK_WITH_INFO(tokens > 0, "Dsv4IndexerMeta: chunk must make progress");
      if (chunk.request_num == 0) chunk.first_request = r;
      taken += tokens;
      chunk.token_num += tokens;
      chunk.kv_num += (prefix + taken) / ratio;
      ++chunk.request_num;
      chunk.max_seq_q = std::max(chunk.max_seq_q, static_cast<int>(tokens));
      chunk.max_seq_kv = std::max(chunk.max_seq_kv, static_cast<int>(seq / ratio));
      q_lod.push_back(chunk.token_num);
      k_lod.push_back(chunk.kv_num);
      if (taken < extend) close();
    }
  }
  close();
}

void Dsv4IndexerMeta::Prepare(Dsv4IndexerBatchMeta& meta, Stream& stream) {
  if (meta.requests.empty()) return;
  const size_t pages = meta.block_table_tensor.shape[1];
  meta.positions_host.clear();
  meta.batch_indices_host.clear();
  meta.block_table_host.assign(meta.requests.size() * pages, -1);
  meta.expanded_block_table_host.clear();
  meta.request_seq_lens_host.clear();
  for (auto& ratio_meta : meta.ratio_metas) {
    ratio_meta.seq_lens_host.clear();
    ratio_meta.max_seq_kv = 0;
  }
  for (size_t r = 0; r < meta.requests.size(); ++r) {
    const auto* request = meta.requests[r];
    const auto& blocks = request->atb_kv_cache_base_blk_ids;
    std::copy(blocks.begin(), blocks.end(), meta.block_table_host.begin() + r * pages);
    const size_t seq = request->forwarding_tokens->size();
    const size_t extend = meta.query_lens.empty() ? request->GetInputIdsLength() : meta.query_lens[r];
    const size_t prefix = meta.query_starts.empty() ? seq - extend : static_cast<size_t>(meta.query_starts[r]);
    KLLM_CHECK(prefix + extend == seq);
    const size_t start = prefix + (meta.dcp_mtp_token_index >= 0 && extend > 1 ? meta.dcp_mtp_token_index : 0);
    const size_t end = meta.dcp_mtp_token_index >= 0 ? start + 1 : seq;
    if (meta.type == Dsv4IndexerBatchMeta::Type::kDecode && meta.extend_len > 1) {
      meta.request_seq_lens_host.push_back(static_cast<int32_t>(seq));
    }
    for (size_t pos = start; pos < end; ++pos) {
      meta.positions_host.push_back(pos);
      for (auto& ratio_meta : meta.ratio_metas) {
        const int32_t visible = (pos + 1) / ratio_meta.compress_ratio;
        ratio_meta.seq_lens_host.push_back(visible);
        ratio_meta.max_seq_kv = std::max(ratio_meta.max_seq_kv, visible);
      }
      if (meta.type == Dsv4IndexerBatchMeta::Type::kPrefill) meta.batch_indices_host.push_back(r);
      if (meta.type == Dsv4IndexerBatchMeta::Type::kDecode && meta.extend_len > 1) {
        meta.expanded_block_table_host.insert(meta.expanded_block_table_host.end(),
                                              meta.block_table_host.begin() + r * pages,
                                              meta.block_table_host.begin() + (r + 1) * pages);
      }
    }
  }
  Upload(meta.positions_host, meta.positions_tensor, stream);
  Upload(meta.block_table_host, meta.block_table_tensor, stream);
  Upload(meta.expanded_block_table_host, meta.expanded_block_table_tensor, stream);
  Upload(meta.request_seq_lens_host, meta.request_seq_lens_tensor, stream);
  Upload(meta.batch_indices_host, meta.batch_indices_tensor, stream);
  for (auto& ratio_meta : meta.ratio_metas) {
    Upload(ratio_meta.seq_lens_host, ratio_meta.seq_lens_tensor, stream);
    Upload(ratio_meta.chunk_lod_host, ratio_meta.chunk_lod_tensor, stream);
  }
}

}  // namespace ksana_llm
