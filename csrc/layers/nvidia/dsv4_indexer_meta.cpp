/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/nvidia/dsv4_indexer_meta.h"

#include <algorithm>
#include <limits>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "kernels/nvidia/deepseek_deepgemm_wrapper.h"

namespace ksana_llm {

void Dsv4IndexerMeta::Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
                           int layer_num_on_node, size_t max_table_block_num, int /*rank*/) {
  global_prefill_ = runtime_config.parallel_basic_config.IsAddCardDpGrouping();
  pcp_enabled_ = runtime_config.parallel_basic_config.attn_cp_size > 1;
  max_token_num_ = runtime_config.max_step_token_num;
  max_batch_size_ = runtime_config.max_batch_size;
  block_token_num_ = runtime_config.attn_backend_config.block_token_num;
  max_chunked_kv_tokens_ = runtime_config.max_chunked_kv_tokens;
  KLLM_CHECK_WITH_INFO(
      max_token_num_ > 0 && max_batch_size_ > 0 && block_token_num_ > 0 && max_chunked_kv_tokens_ > 0 &&
          runtime_config.max_seq_len >= 2 &&
          max_token_num_ < static_cast<size_t>(std::numeric_limits<int32_t>::max() - 1) &&
          max_batch_size_ < static_cast<size_t>(std::numeric_limits<int32_t>::max() - 1) - max_token_num_,
      "Dsv4IndexerMeta requires positive geometry and INT32 chunk capacity");
  max_table_block_num_ =
      std::max(max_table_block_num / max_batch_size_,
               DivRoundUp(runtime_config.max_seq_len + runtime_config.spec_extra_kv_tokens, block_token_num_));
  chunk_capacity_ = max_token_num_ + max_batch_size_ + 1;
  if (model_config.dsv41_attn && model_config.dsv41_attn->IsHierarchicalIndexerEnabled()) {
    candidate_block_size_ = model_config.dsv41_attn->candidate_block_size;
    KLLM_CHECK(candidate_block_size_ > 0);
  }
  // Position and two UINT64 offset fields can each add four alignment bytes per bucket.
  upload_.Init({{&positions_tensor_, TYPE_INT64, max_token_num_},
                {&store_out_loc_tensor_, TYPE_INT32, max_token_num_},
                {&block_table_tensor_, TYPE_INT32, max_token_num_ * max_table_block_num_},
                {&batch_indices_tensor_, TYPE_INT32, max_token_num_},
                {&ratio_storage_[0].seq_lens_tensor, TYPE_INT32, max_token_num_},
                {&ratio_storage_[0].cu_seq_len_k_start_tensor, TYPE_INT32, max_token_num_},
                {&ratio_storage_[0].cu_seq_len_k_end_tensor, TYPE_INT32, max_token_num_},
                {&ratio_storage_[0].cu_seq_len_blocks_tensor, TYPE_INT32, max_token_num_},
                {&ratio_storage_[0].compressed_seq_len_offset_tensor, TYPE_UINT64, max_batch_size_ + 1},
                {&ratio_storage_[1].seq_lens_tensor, TYPE_INT32, max_token_num_},
                {&ratio_storage_[1].cu_seq_len_k_start_tensor, TYPE_INT32, max_token_num_},
                {&ratio_storage_[1].cu_seq_len_k_end_tensor, TYPE_INT32, max_token_num_},
                {&ratio_storage_[1].cu_seq_len_blocks_tensor, TYPE_INT32, max_token_num_},
                {&ratio_storage_[1].compressed_seq_len_offset_tensor, TYPE_UINT64, max_batch_size_ + 1}},
               12 * max_token_num_);
  const size_t num_sms = llm_kernels::utils::GetSMCount();
  for (size_t i = 0; i < ratio_storage_.size(); ++i) {
    auto& storage = ratio_storage_[i];
    max_chunked_q_tokens_[i] = ComputeIndexerMaxQChunkSize(runtime_config.max_seq_len / (i + 1), max_token_num_);
    storage.chunk_token_starts_host = Tensor(LOCATION_HOST, TYPE_INT32, {chunk_capacity_ + 1});
    storage.chunk_kv_token_ranges_host = Tensor(LOCATION_HOST, TYPE_INT32, {2 * chunk_capacity_});
    storage.chunk_max_compressed_kv_lens_host = Tensor(LOCATION_HOST, TYPE_INT32, {chunk_capacity_});
    storage.paged_schedule_meta = Tensor(LOCATION_DEVICE, TYPE_INT32, {num_sms + 1, 2});
  }
  layer_kv_cache_ptr_tensor = Tensor(LOCATION_HOST, TYPE_INT64, {1 + static_cast<size_t>(2 * layer_num_on_node)});
  ResetCursor();
}

void Dsv4IndexerMeta::ResetCursor() {
  prefill.Reset();
  decode.Reset();
  upload_.Reset({&positions_tensor_, &store_out_loc_tensor_, &block_table_tensor_, &batch_indices_tensor_});
  for (auto& storage : ratio_storage_) {
    storage.seq_lens_tensor.shape = {0};
    storage.cu_seq_len_k_start_tensor.shape = {0};
    storage.cu_seq_len_k_end_tensor.shape = {0};
    storage.cu_seq_len_blocks_tensor.shape = {0};
    storage.compressed_seq_len_offset_tensor.shape = {0};
  }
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
                                     Dsv4IndexerBatchMeta& meta) {
  meta.Reset();
  meta.type = type;
  meta.requests = requests;
  const auto& reqs = meta.requests;
  meta.layer_kv_cache_ptr_tensor = layer_kv_cache_ptr_tensor;
  for (size_t i = 0; i < meta.ratio_metas.size(); ++i) meta.ratio_metas[i].compress_ratio = i + 1;
  if (reqs.empty()) return;
  size_t pages = 0;
  for (const auto* request : reqs) {
    const size_t tokens = request->GetInputIdsLength();
    KLLM_CHECK(tokens > 0 && tokens <= request->forwarding_tokens->size());
    meta.token_num += tokens;
    pages = std::max(pages, request->atb_kv_cache_base_blk_ids.size());
  }
  KLLM_CHECK_WITH_INFO(pages <= max_table_block_num_, "Dsv4IndexerMeta block table exceeds its column capacity");
  // Prefill gathers by request; decode and top-k both address one table row per query.
  meta.block_table_tensor.shape = {type == Dsv4IndexerBatchMeta::Type::kDecode ? meta.token_num : reqs.size(), pages};
  BindViews(meta, false);
  if (type == Dsv4IndexerBatchMeta::Type::kPrefill) {
    for (auto& ratio : meta.ratio_metas) PreparePrefillChunks(meta, ratio);
  }
}

void Dsv4IndexerMeta::BindViews(Dsv4IndexerBatchMeta& meta, bool replay) {
  auto view = [&](Tensor& backing, size_t capacity, const std::vector<size_t>& shape, Tensor& host) {
    size_t elements = 1;
    for (size_t dim : shape) elements *= dim;
    KLLM_CHECK_WITH_INFO(backing.shape[0] <= capacity && elements <= capacity - backing.shape[0],
                         "Dsv4IndexerMeta view cursor exceeds its backing capacity");
    Tensor result = upload_.GetView(backing, shape, host);
    backing.shape[0] += elements;
    return result;
  };
  meta.positions_tensor = view(positions_tensor_, max_token_num_, {meta.token_num}, meta.positions_host);
  meta.store_out_loc_tensor = view(store_out_loc_tensor_, max_token_num_, {meta.token_num}, meta.store_out_loc_host);
  meta.batch_indices_tensor = view(batch_indices_tensor_, max_token_num_, {meta.token_num}, meta.batch_indices_host);
  if (!replay) {
    meta.block_table_tensor = view(block_table_tensor_, max_token_num_ * max_table_block_num_,
                                   meta.block_table_tensor.shape, meta.block_table_host);
  }
  for (size_t i = 0; i < meta.ratio_metas.size(); ++i) {
    auto& ratio = meta.ratio_metas[i];
    auto& storage = ratio_storage_[i];
    ratio.seq_lens_tensor = view(storage.seq_lens_tensor, max_token_num_, {meta.token_num}, ratio.seq_lens_host);
    if (candidate_block_size_ > 0) {
      ratio.cu_seq_len_blocks_tensor =
          view(storage.cu_seq_len_blocks_tensor, max_token_num_, {meta.token_num}, ratio.cu_seq_len_blocks_host);
    }
    if (meta.type == Dsv4IndexerBatchMeta::Type::kDecode) {
      ratio.schedule_meta_tensor = storage.paged_schedule_meta;
      continue;
    }
    ratio.cu_seq_len_k_start_tensor =
        view(storage.cu_seq_len_k_start_tensor, max_token_num_, {meta.token_num}, ratio.cu_seq_len_k_start_host);
    ratio.cu_seq_len_k_end_tensor =
        view(storage.cu_seq_len_k_end_tensor, max_token_num_, {meta.token_num}, ratio.cu_seq_len_k_end_host);
    if (!replay) {
      ratio.compressed_seq_len_offset_tensor = view(storage.compressed_seq_len_offset_tensor, max_batch_size_ + 1,
                                                    {meta.requests.size() + 1}, ratio.compressed_seq_len_offset_host);
    }
    ratio.chunk_token_starts_host = storage.chunk_token_starts_host;
    ratio.chunk_kv_token_ranges_host = storage.chunk_kv_token_ranges_host;
    ratio.chunk_max_compressed_kv_lens_host = storage.chunk_max_compressed_kv_lens_host;
  }
}

void Dsv4IndexerMeta::PreparePrefillChunks(const Dsv4IndexerBatchMeta& meta, Dsv4IndexerRatioMeta& ratio_meta) {
  const int ratio = ratio_meta.compress_ratio;
  const int q_limit = max_chunked_q_tokens_[ratio - 1];
  const int kv_limit = max_chunked_kv_tokens_;
  int* starts = ratio_meta.chunk_token_starts_host.GetPtr<int>();
  int* ranges = ratio_meta.chunk_kv_token_ranges_host.GetPtr<int>();
  int* maxima = ratio_meta.chunk_max_compressed_kv_lens_host.GetPtr<int>();
  size_t chunks = 0;
  int q_offset = 0, kv_offset = 0, q_tokens = 0, kv_tokens = 0;
  starts[0] = 0;
  auto close = [&](int q_end, int kv_end) {
    KLLM_CHECK_WITH_INFO(chunks < chunk_capacity_, "Dsv4IndexerMeta host chunk capacity exceeded");
    starts[chunks + 1] = q_end;
    ranges[2 * chunks] = kv_end - kv_tokens;
    ranges[2 * chunks + 1] = kv_end;
    ++chunks;
    q_tokens = kv_tokens = 0;
  };
  for (const auto* request : meta.requests) {
    const int extend = request->GetInputIdsLength();
    const int seq = request->forwarding_tokens->size();
    const int prefix = seq - extend;
    if (q_tokens >= q_limit || kv_tokens + prefix / ratio >= kv_limit) close(q_offset, kv_offset);
    kv_tokens += prefix / ratio;
    int taken = 0, compressed_taken = prefix / ratio;
    while (taken < extend) {
      const int remaining = extend - taken;
      const int can_take = std::min({remaining, q_limit - q_tokens,
                                     ((compressed_taken + kv_limit - kv_tokens + 1) * ratio - 1) - (prefix + taken)});
      KLLM_CHECK_WITH_INFO(can_take > 0, "Dsv4IndexerMeta: chunk must make progress within Q/KV limits");
      taken += can_take;
      q_tokens += can_take;
      const int previous = compressed_taken;
      compressed_taken = (prefix + taken) / ratio;
      kv_tokens += compressed_taken - previous;
      if (can_take < remaining) {
        close(q_offset + taken, kv_offset + compressed_taken);
        kv_tokens = compressed_taken;
      }
    }
    q_offset += extend;
    kv_offset += seq / ratio;
  }
  close(q_offset, kv_offset);
  // Each chunk's logits width uses full sequence maxima, as in the existing CUDA path.
  size_t request = 0;
  int request_start = 0;
  for (size_t c = 0; c < chunks; ++c) {
    int maximum = 0;
    while (request < meta.requests.size() && request_start < starts[c + 1]) {
      maximum = std::max(maximum, static_cast<int>(meta.requests[request]->forwarding_tokens->size() / ratio));
      const int extend = meta.requests[request]->GetInputIdsLength();
      if (request_start + extend > starts[c + 1]) break;
      request_start += extend;
      ++request;
    }
    maxima[c] = maximum;
  }
  ratio_meta.chunk_token_starts_host.shape = {chunks + 1};
  ratio_meta.chunk_kv_token_ranges_host.shape = {2 * chunks};
  ratio_meta.chunk_max_compressed_kv_lens_host.shape = {chunks};
}

void Dsv4IndexerMeta::SetPcpPrefillRows(Dsv4IndexerBatchMeta& meta, const std::vector<int>& local_abs_positions) {
  KLLM_CHECK_WITH_INFO(pcp_enabled_ && meta.type == Dsv4IndexerBatchMeta::Type::kPrefill,
                       "SetPcpPrefillRows requires a CP-enabled prefill batch");
  KLLM_CHECK_WITH_INFO(local_abs_positions.size() <= max_token_num_,
                       "PCP local indexer rows exceed the token capacity");
  meta.pcp_local = true;
  meta.pcp_local_abs_positions = local_abs_positions;
  const size_t rows = local_abs_positions.size();
  meta.token_num = rows;
  // The views bound by BindBatchViews start at this rank's slice of each backing tensor, so narrowing
  // their leading dimension keeps the same storage while making every upload cover only local rows.
  meta.positions_tensor.shape = {rows};
  meta.positions_host.shape = {rows};
  meta.store_out_loc_tensor.shape = {rows};
  meta.store_out_loc_host.shape = {rows};
  meta.batch_indices_tensor.shape = {rows};
  meta.batch_indices_host.shape = {rows};
  for (auto& ratio : meta.ratio_metas) {
    ratio.seq_lens_tensor.shape = {rows};
    ratio.seq_lens_host.shape = {rows};
    ratio.cu_seq_len_k_start_tensor.shape = {rows};
    ratio.cu_seq_len_k_start_host.shape = {rows};
    ratio.cu_seq_len_k_end_tensor.shape = {rows};
    ratio.cu_seq_len_k_end_host.shape = {rows};
    if (candidate_block_size_ > 0) {
      ratio.cu_seq_len_blocks_tensor.shape = {rows};
      ratio.cu_seq_len_blocks_host.shape = {rows};
    }
    PreparePcpPrefillChunks(meta, ratio);
  }
}

void Dsv4IndexerMeta::PreparePcpPrefillChunks(const Dsv4IndexerBatchMeta& meta, Dsv4IndexerRatioMeta& ratio_meta) {
  const int ratio = ratio_meta.compress_ratio;
  const int q_limit = max_chunked_q_tokens_[ratio - 1];
  const int kv_limit = max_chunked_kv_tokens_;
  int* starts = ratio_meta.chunk_token_starts_host.GetPtr<int32_t>();
  int* ranges = ratio_meta.chunk_kv_token_ranges_host.GetPtr<int32_t>();
  int* maxima = ratio_meta.chunk_max_compressed_kv_lens_host.GetPtr<int32_t>();
  const auto& reqs = meta.requests;
  const auto& local_abs = meta.pcp_local_abs_positions;
  std::vector<int> extend_start(reqs.size() + 1, 0);
  std::vector<int> compressed_start(reqs.size() + 1, 0);
  std::vector<int> prefix_len(reqs.size(), 0);
  for (size_t r = 0; r < reqs.size(); ++r) {
    const int seq = static_cast<int>(reqs[r]->forwarding_tokens->size());
    const int extend = static_cast<int>(reqs[r]->GetInputIdsLength());
    prefix_len[r] = seq - extend;
    extend_start[r + 1] = extend_start[r] + extend;
    compressed_start[r + 1] = compressed_start[r] + seq / ratio;
  }
  size_t chunks = 0;
  size_t cur_q = 0;
  int r = 0;
  int chunk_kv_start = 0;
  int chunk_kv_end = 0;
  starts[0] = 0;
  auto close = [&](int q_end) {
    KLLM_CHECK_WITH_INFO(chunks < chunk_capacity_, "PCP indexer host chunk capacity exceeded");
    starts[chunks + 1] = q_end;
    ranges[2 * chunks] = chunk_kv_start;
    ranges[2 * chunks + 1] = chunk_kv_end;
    maxima[chunks] = chunk_kv_end - chunk_kv_start;
    ++chunks;
    cur_q = 0;
    chunk_kv_start = 0;
    chunk_kv_end = 0;
  };
  // local_abs is monotonically non-decreasing (zigzag row order), so the request index only advances.
  for (size_t idx = 0; idx < local_abs.size(); ++idx) {
    const int abs_pos = local_abs[idx];
    while (r + 1 < static_cast<int>(reqs.size()) && abs_pos >= extend_start[r + 1]) ++r;
    const int pos = prefix_len[r] + abs_pos - extend_start[r];
    const int visible = (pos + 1) / ratio;
    const int global_k = compressed_start[r] + visible;
    if (cur_q > 0 &&
        (cur_q >= static_cast<size_t>(q_limit) || (global_k - chunk_kv_start) >= kv_limit)) {
      close(static_cast<int>(idx));
    }
    if (cur_q == 0) chunk_kv_start = compressed_start[r];
    ++cur_q;
    chunk_kv_end = global_k;
  }
  if (cur_q > 0) close(static_cast<int>(local_abs.size()));
  ratio_meta.chunk_token_starts_host.shape = {chunks + 1};
  ratio_meta.chunk_kv_token_ranges_host.shape = {2 * chunks};
  ratio_meta.chunk_max_compressed_kv_lens_host.shape = {chunks};
}

void Dsv4IndexerMeta::Prepare(Dsv4IndexerBatchMeta& meta, Stream& stream) {
  if (meta.prepared || meta.requests.empty()) return;
  const size_t pages = meta.block_table_tensor.shape[1];
  int32_t* table = meta.block_table_host.GetPtr<int32_t>();
  std::fill_n(table, meta.block_table_host.GetElementNumber(), -1);
  std::array<size_t, 2> offsets{};
  std::array<size_t, 2> chunks{};
  for (auto& ratio : meta.ratio_metas) {
    if (meta.type == Dsv4IndexerBatchMeta::Type::kPrefill) {
      ratio.compressed_seq_len_offset_host.GetPtr<uint64_t>()[0] = 0;
    }
  }
  if (meta.pcp_local) {
    const auto& reqs = meta.requests;
    const size_t rows = meta.token_num;
    if (rows == 0) {
      meta.prepared = true;
      return;
    }
    std::fill_n(meta.block_table_host.GetPtr<int32_t>(), meta.block_table_host.GetElementNumber(), -1);
    for (size_t r = 0; r < reqs.size(); ++r) {
      const auto& blocks = reqs[r]->atb_kv_cache_base_blk_ids;
      std::copy(blocks.begin(), blocks.end(), table + r * pages);
    }
    std::vector<size_t> extend_start(reqs.size() + 1, 0);
    std::vector<size_t> prefix_len(reqs.size(), 0);
    for (size_t r = 0; r < reqs.size(); ++r) {
      const size_t seq = reqs[r]->forwarding_tokens->size();
      const size_t extend = reqs[r]->GetInputIdsLength();
      prefix_len[r] = seq - extend;
      extend_start[r + 1] = extend_start[r] + extend;
    }
    // Row -> (request, position inside the request's sequence). The row's Q index is local, its
    // position indexes the full sequence, which is what keeps the K side global.
    std::vector<size_t> row_request(rows, 0);
    std::vector<size_t> row_position(rows, 0);
    size_t r = 0;
    for (size_t row = 0; row < rows; ++row) {
      const size_t abs_pos = static_cast<size_t>(meta.pcp_local_abs_positions[row]);
      while (r + 1 < reqs.size() && abs_pos >= extend_start[r + 1]) ++r;
      KLLM_CHECK_WITH_INFO(abs_pos < extend_start[r + 1], "PCP indexer row falls outside its request");
      const size_t pos = prefix_len[r] + abs_pos - extend_start[r];
      const auto& blocks = reqs[r]->atb_kv_cache_base_blk_ids;
      KLLM_CHECK_WITH_INFO(pos / block_token_num_ < blocks.size(), "Indexer write position has no cache block");
      meta.positions_host.GetPtr<int64_t>()[row] = static_cast<int64_t>(pos);
      meta.batch_indices_host.GetPtr<int32_t>()[row] = static_cast<int32_t>(r);
      meta.store_out_loc_host.GetPtr<int32_t>()[row] =
          blocks[pos / block_token_num_] * block_token_num_ + pos % block_token_num_;
      row_request[row] = r;
      row_position[row] = pos;
    }
    for (auto& ratio : meta.ratio_metas) {
      const int compress = ratio.compress_ratio;
      std::vector<size_t> compressed_start(reqs.size() + 1, 0);
      for (size_t i = 0; i < reqs.size(); ++i) {
        compressed_start[i + 1] = compressed_start[i] + reqs[i]->forwarding_tokens->size() / compress;
      }
      const size_t chunks = ratio.chunk_token_starts_host.GetElementNumber() - 1;
      const int32_t* starts = ratio.chunk_token_starts_host.GetPtr<int32_t>();
      const int32_t* ranges = ratio.chunk_kv_token_ranges_host.GetPtr<int32_t>();
      size_t chunk = 0;
      for (size_t row = 0; row < rows; ++row) {
        const size_t visible = (row_position[row] + 1) / compress;
        ratio.seq_lens_host.GetPtr<int32_t>()[row] = static_cast<int32_t>(visible);
        if (candidate_block_size_ > 0) {
          ratio.cu_seq_len_blocks_host.GetPtr<int32_t>()[row] = DivRoundUp(visible, candidate_block_size_);
        }
        while (chunk + 1 < chunks && row >= static_cast<size_t>(starts[chunk + 1])) ++chunk;
        const int32_t range_begin = ranges[2 * chunk];
        const int32_t range_end = ranges[2 * chunk + 1];
        const int32_t start = static_cast<int32_t>(compressed_start[row_request[row]]) - range_begin;
        KLLM_CHECK_WITH_INFO(start >= 0 && start + static_cast<int32_t>(visible) <= range_end - range_begin,
                             "PCP indexer query falls outside its chunk KV range");
        ratio.cu_seq_len_k_start_host.GetPtr<int32_t>()[row] = start;
        ratio.cu_seq_len_k_end_host.GetPtr<int32_t>()[row] = start + static_cast<int32_t>(visible);
      }
      // The K side stays global: the logits column bound and the compressed offsets use full requests.
      ratio.max_seq_kv = 0;
      for (size_t i = 0; i < reqs.size(); ++i) {
        ratio.max_seq_kv = std::max(ratio.max_seq_kv, reqs[i]->forwarding_tokens->size() / compress);
      }
      ratio.compressed_seq_len_offset_host.GetPtr<uint64_t>()[0] = 0;
      for (size_t i = 0; i < reqs.size(); ++i) {
        ratio.compressed_seq_len_offset_host.GetPtr<uint64_t>()[i + 1] = compressed_start[i + 1];
      }
    }
    Upload(meta, stream);
    return;
  }

  size_t row = 0;
  for (size_t r = 0; r < meta.requests.size(); ++r) {
    const auto* request = meta.requests[r];
    const auto& blocks = request->atb_kv_cache_base_blk_ids;
    if (meta.type == Dsv4IndexerBatchMeta::Type::kPrefill) {
      std::copy(blocks.begin(), blocks.end(), table + r * pages);
    }
    const size_t seq = request->forwarding_tokens->size();
    const size_t extend = request->GetInputIdsLength();
    for (size_t pos = seq - extend; pos < seq; ++pos, ++row) {
      meta.positions_host.GetPtr<int64_t>()[row] = pos;
      meta.batch_indices_host.GetPtr<int32_t>()[row] = r;
      KLLM_CHECK_WITH_INFO(pos / block_token_num_ < blocks.size(), "Indexer write position has no cache block");
      meta.store_out_loc_host.GetPtr<int32_t>()[row] =
          blocks[pos / block_token_num_] * block_token_num_ + pos % block_token_num_;
      if (meta.type == Dsv4IndexerBatchMeta::Type::kDecode) {
        std::copy(blocks.begin(), blocks.end(), table + row * pages);
      }
      for (size_t i = 0; i < meta.ratio_metas.size(); ++i) {
        auto& ratio = meta.ratio_metas[i];
        const int visible = (pos + 1) / ratio.compress_ratio;
        ratio.seq_lens_host.GetPtr<int32_t>()[row] = visible;
        if (candidate_block_size_ > 0) {
          ratio.cu_seq_len_blocks_host.GetPtr<int32_t>()[row] = DivRoundUp(visible, candidate_block_size_);
        }
        if (meta.type == Dsv4IndexerBatchMeta::Type::kPrefill) {
          const auto* starts = ratio.chunk_token_starts_host.GetPtr<int32_t>();
          while (row >= static_cast<size_t>(starts[chunks[i] + 1])) ++chunks[i];
          const int start = offsets[i] - ratio.chunk_kv_token_ranges_host.GetPtr<int32_t>()[2 * chunks[i]];
          ratio.cu_seq_len_k_start_host.GetPtr<int32_t>()[row] = start;
          ratio.cu_seq_len_k_end_host.GetPtr<int32_t>()[row] = start + visible;
        }
      }
    }
    for (size_t i = 0; i < meta.ratio_metas.size(); ++i) {
      auto& ratio = meta.ratio_metas[i];
      const size_t compressed = seq / ratio.compress_ratio;
      ratio.max_seq_kv = std::max(ratio.max_seq_kv, compressed);
      offsets[i] += compressed;
      if (meta.type == Dsv4IndexerBatchMeta::Type::kPrefill) {
        ratio.compressed_seq_len_offset_host.GetPtr<uint64_t>()[r + 1] = offsets[i];
      }
    }
  }
  KLLM_CHECK(row == meta.token_num);
  Upload(meta, stream);
}

void Dsv4IndexerMeta::Upload(Dsv4IndexerBatchMeta& meta, Stream& stream) {
  auto& c1 = meta.ratio_metas[0];
  auto& c2 = meta.ratio_metas[1];
  // Replay offsets/table are immutable borrowed views and have no upload host slice.
  upload_.Upload({{meta.positions_tensor, meta.positions_host},
                  {meta.store_out_loc_tensor, meta.store_out_loc_host},
                  {meta.block_table_tensor, meta.block_table_host},
                  {meta.batch_indices_tensor, meta.batch_indices_host},
                  {c1.seq_lens_tensor, c1.seq_lens_host},
                  {c2.seq_lens_tensor, c2.seq_lens_host},
                  {c1.cu_seq_len_k_start_tensor, c1.cu_seq_len_k_start_host},
                  {c1.cu_seq_len_k_end_tensor, c1.cu_seq_len_k_end_host},
                  {c1.cu_seq_len_blocks_tensor, c1.cu_seq_len_blocks_host},
                  {c1.compressed_seq_len_offset_tensor, c1.compressed_seq_len_offset_host},
                  {c2.cu_seq_len_k_start_tensor, c2.cu_seq_len_k_start_host},
                  {c2.cu_seq_len_k_end_tensor, c2.cu_seq_len_k_end_host},
                  {c2.cu_seq_len_blocks_tensor, c2.cu_seq_len_blocks_host},
                  {c2.compressed_seq_len_offset_tensor, c2.compressed_seq_len_offset_host}},
                 stream);
  meta.prepared = true;
}

Status Dsv4IndexerMeta::PrepareReplay(const Dsv4IndexerBatchMeta& full, const std::vector<int64_t>& token_indices,
                                      Dsv4IndexerBatchMeta& replay, Stream& stream) {
  if (full.type != Dsv4IndexerBatchMeta::Type::kPrefill || token_indices.size() > max_token_num_) {
    return Status(RET_INVALID_ARGUMENT, "Invalid replay indexer batch geometry");
  }
  int64_t previous = -1;
  for (int64_t row : token_indices) {
    if (row <= previous || row < 0 || static_cast<size_t>(row) >= full.token_num) {
      return Status(RET_INVALID_ARGUMENT, "Replay rows must be ordered within the full indexer batch");
    }
    previous = row;
  }
  for (const auto& ratio : full.ratio_metas) {
    const size_t count = ratio.chunk_token_starts_host.GetElementNumber();
    if (count == 0 || ratio.seq_lens_host.GetElementNumber() != full.token_num ||
        ratio.cu_seq_len_k_start_host.GetElementNumber() != full.token_num ||
        ratio.cu_seq_len_k_end_host.GetElementNumber() != full.token_num ||
        ratio.chunk_token_starts_host.GetPtr<int32_t>()[count - 1] != static_cast<int32_t>(full.token_num) ||
        ratio.chunk_kv_token_ranges_host.GetElementNumber() != 2 * (count - 1) ||
        ratio.chunk_max_compressed_kv_lens_host.GetElementNumber() != count - 1) {
      return Status(RET_INVALID_ARGUMENT, "Incomplete full indexer metadata for replay");
    }
    const auto* starts = ratio.chunk_token_starts_host.GetPtr<int32_t>();
    if (starts[0] != 0 || !std::is_sorted(starts, starts + count)) {
      return Status(RET_INVALID_ARGUMENT, "Invalid full indexer query chunk boundaries");
    }
  }
  if (full.positions_host.GetElementNumber() != full.token_num ||
      full.batch_indices_host.GetElementNumber() != full.token_num) {
    return Status(RET_INVALID_ARGUMENT, "Incomplete full indexer row mapping for replay");
  }
  ResetCursor();
  replay.Reset();
  replay.requests = full.requests;
  replay.token_num = token_indices.size();
  replay.block_table_tensor = full.block_table_tensor;
  replay.layer_kv_cache_ptr_tensor = full.layer_kv_cache_ptr_tensor;
  BindViews(replay, true);
  for (size_t row = 0; row < token_indices.size(); ++row) {
    const size_t source = token_indices[row];
    replay.positions_host.GetPtr<int64_t>()[row] = full.positions_host.GetPtr<int64_t>()[source];
    replay.batch_indices_host.GetPtr<int32_t>()[row] = full.batch_indices_host.GetPtr<int32_t>()[source];
    replay.store_out_loc_host.GetPtr<int32_t>()[row] = -1;
  }
  for (size_t i = 0; i < replay.ratio_metas.size(); ++i) {
    auto& ratio = replay.ratio_metas[i];
    const auto& source = full.ratio_metas[i];
    ratio.compress_ratio = source.compress_ratio;
    ratio.max_seq_kv = source.max_seq_kv;
    ratio.compressed_seq_len_offset_tensor = source.compressed_seq_len_offset_tensor;
    const auto* starts = source.chunk_token_starts_host.GetPtr<int32_t>();
    const auto* ranges = source.chunk_kv_token_ranges_host.GetPtr<int32_t>();
    size_t source_chunk = 0, chunks = 0, row = 0;
    auto* replay_starts = ratio.chunk_token_starts_host.GetPtr<int32_t>();
    replay_starts[0] = 0;
    while (row < token_indices.size()) {
      while (token_indices[row] >= starts[source_chunk + 1]) ++source_chunk;
      KLLM_CHECK(chunks < chunk_capacity_);
      const int32_t begin = ranges[2 * source_chunk], end = ranges[2 * source_chunk + 1];
      if (begin < 0 || end < begin) return Status(RET_INVALID_ARGUMENT, "Invalid source indexer KV range");
      ratio.chunk_kv_token_ranges_host.GetPtr<int32_t>()[2 * chunks] = begin;
      ratio.chunk_kv_token_ranges_host.GetPtr<int32_t>()[2 * chunks + 1] = end;
      ratio.chunk_max_compressed_kv_lens_host.GetPtr<int32_t>()[chunks] =
          source.chunk_max_compressed_kv_lens_host.GetPtr<int32_t>()[source_chunk];
      do {
        const size_t selected = token_indices[row];
        const int32_t k_start = source.cu_seq_len_k_start_host.GetPtr<int32_t>()[selected];
        const int32_t k_end = source.cu_seq_len_k_end_host.GetPtr<int32_t>()[selected];
        if (k_start < 0 || k_end < k_start || k_end > end - begin) {
          return Status(RET_INVALID_ARGUMENT, "Replay query falls outside its source KV range");
        }
        ratio.seq_lens_host.GetPtr<int32_t>()[row] = source.seq_lens_host.GetPtr<int32_t>()[selected];
        ratio.cu_seq_len_k_start_host.GetPtr<int32_t>()[row] = k_start;
        ratio.cu_seq_len_k_end_host.GetPtr<int32_t>()[row] = k_end;
        if (candidate_block_size_ > 0) {
          ratio.cu_seq_len_blocks_host.GetPtr<int32_t>()[row] =
              DivRoundUp(ratio.seq_lens_host.GetPtr<int32_t>()[row], candidate_block_size_);
        }
        ++row;
      } while (row < token_indices.size() && token_indices[row] < starts[source_chunk + 1]);
      replay_starts[++chunks] = row;
    }
    ratio.chunk_token_starts_host.shape = {chunks + 1};
    ratio.chunk_kv_token_ranges_host.shape = {2 * chunks};
    ratio.chunk_max_compressed_kv_lens_host.shape = {chunks};
  }
  Upload(replay, stream);
  return Status();
}

}  // namespace ksana_llm
