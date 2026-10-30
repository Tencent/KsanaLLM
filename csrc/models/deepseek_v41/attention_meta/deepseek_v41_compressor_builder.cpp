/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_compressor_builder.h"

#include <fmt/core.h>

#include "device/device_utils.h"
#include "executor/inflight_resource.h"
#include "models/base/attention_meta/common.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

namespace {
// Whether the request is handled by the paged (decode) path.
inline bool IsPaged(const ForwardRequest& req) {
  return req.GetType() == ForwardRequestType::kPage && req.GetInputIdsLength() == 1;
}

// Convert a logical token position to its physical cache position.
inline int GetPhysicalTokenPos(const std::vector<int32_t>& block_ids, int token_pos, int compress_ratio,
                               int block_token_num) {
  return token_pos < 0 ? -1
                       : block_ids[token_pos / block_token_num] * (block_token_num / compress_ratio) +
                             (token_pos / compress_ratio) % (block_token_num / compress_ratio);
}

// Fill the per-token payloads (positions / indices / out_loc) for one compressor
// path and upload them as a contiguous slice of the shared backing tensors.
void PrepareV41Tokens(CompressorV41AttentionMeta& compressor, CompressorV41SharedAttentionMeta& compressor_shared,
                      CompressorSlotResource* slot_resource, std::shared_ptr<Context> context) {
  // Local aliases so HOST_TO_SHARED_DEVICE macro resolves correctly.
  auto& context_ = context;
  auto& positions_tensor = compressor_shared.positions_tensor;
  auto& indices_tensor = compressor_shared.indices_tensor;
  auto& c1_out_loc_tensor = compressor_shared.c1_out_loc_tensor;
  auto& c2_out_loc_tensor = compressor_shared.c2_out_loc_tensor;
  auto& positions_i64_tensor = compressor_shared.positions_i64_tensor;
  auto& positions_minus1_i64_tensor = compressor_shared.positions_minus1_i64_tensor;
  auto& state_slot_i64_tensor = compressor_shared.state_slot_i64_tensor;
  auto& c1_out_loc_i64_tensor = compressor_shared.c1_out_loc_i64_tensor;
  auto& c2_out_loc_i64_tensor = compressor_shared.c2_out_loc_i64_tensor;
  auto& query_start_loc_tensor = compressor_shared.query_start_loc_tensor;
  auto& token_to_req_tensor = compressor_shared.token_to_req_tensor;

  compressor.query_start_loc_host.push_back(0);
  int32_t query_cursor = 0;
  int32_t req_index = 0;
  for (const auto* req : compressor.dp_reqs) {
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int extend_len = static_cast<int>(req->GetInputIdsLength());
    const int prefix_len = seq_len - extend_len;
    const int slot_id = slot_resource->Get(req->req_id);
    // Flat state addressing, same contract as the V4 compressor (GetPageIndex):
    // the pool is laid out [slot][layer][ring_row] with each layer's region
    // contiguous, so indices[t] = slot_id * c2_layer_num_on_node and the c2
    // kernel resolves the ring row as indices[t] * c2_slot_num + pos % c2_slot_num.
    const int flat_slot = slot_id * compressor_shared.c2_layer_num_on_node;
    const auto& block_ids = req->atb_kv_cache_base_blk_ids;
    // Encoder replay: the FA boundary of a request is constant, so prefill keeps it across chunked
    // steps and only decode/draft steps carry 0 (see InferRequest::ApplySwaEncoderReplayAfterAllocate).
    const uint32_t fa_cached = static_cast<uint32_t>(req->fa_cached_token_num);

    for (int pos = prefix_len; pos < seq_len; ++pos) {
      compressor.positions_host.push_back(pos);
      compressor.indices_host.push_back(flat_slot);
      // ratio 1: every token stores its own latent.
      compressor.c1_out_loc_host.push_back(
          ResolveV41StoreLoc(block_ids, pos, 1, compressor_shared.block_token_num, fa_cached));
      // ratio 2: only odd positions complete a pair and store.
      compressor.c2_out_loc_host.push_back(
          ResolveV41C2StoreLoc(block_ids, pos, compressor_shared.block_token_num, fa_cached));

      // INT64 mirrors for the Kunlun compressor ops. The ratio-2 state ring is addressed by
      // `indices * c2_slot_num + position % c2_slot_num`: the first factor picks the request's
      // ring block, the second the cell inside it, which is how the SDK op indexes its
      // [num_blocks, capacity, 1024] state cache.
      compressor.positions_i64_host.push_back(pos);
      compressor.positions_minus1_i64_host.push_back(pos - 1);
      compressor.state_slot_i64_host.push_back(
          static_cast<int64_t>(flat_slot) * compressor_shared.c2_slot_num +
          pos % compressor_shared.c2_slot_num);
      compressor.c1_out_loc_i64_host.push_back(compressor.c1_out_loc_host.back());
      compressor.c2_out_loc_i64_host.push_back(compressor.c2_out_loc_host.back());
      compressor.token_to_req_host.push_back(req_index);
    }
    query_cursor += extend_len;
    compressor.query_start_loc_host.push_back(query_cursor);
    ++req_index;
  }

  HOST_TO_SHARED_DEVICE(positions, compressor);
  HOST_TO_SHARED_DEVICE(indices, compressor);
  HOST_TO_SHARED_DEVICE(c1_out_loc, compressor);
  HOST_TO_SHARED_DEVICE(c2_out_loc, compressor);
  HOST_TO_SHARED_DEVICE(positions_i64, compressor);
  HOST_TO_SHARED_DEVICE(positions_minus1_i64, compressor);
  HOST_TO_SHARED_DEVICE(state_slot_i64, compressor);
  HOST_TO_SHARED_DEVICE(c1_out_loc_i64, compressor);
  HOST_TO_SHARED_DEVICE(c2_out_loc_i64, compressor);
  HOST_TO_SHARED_DEVICE(query_start_loc, compressor);
  HOST_TO_SHARED_DEVICE(token_to_req, compressor);
}
}  // namespace

int32_t ResolveV41StoreLoc(const std::vector<int32_t>& block_ids, int pos, int compress_ratio, int block_token_num,
                           uint32_t fa_cached) {
  // encoder replay: rows below the FA-cached boundary belong to shared prefix-tree blocks and must keep
  // their content. -1 only skips the store: the C1 store kernel still publishes the pre-RoPE latent
  // (index-source layers consume it in the same forward) and the C2 pooling/parking passes never read
  // out_loc, so the ratio-2 state ring keeps ingesting the whole replay window.
  if (fa_cached > 0 && static_cast<uint32_t>(pos) < fa_cached) {
    return -1;
  }
  return GetPhysicalTokenPos(block_ids, pos, compress_ratio, block_token_num);
}

int32_t ResolveV41C2StoreLoc(const std::vector<int32_t>& block_ids, int pos, int block_token_num, uint32_t fa_cached) {
  // ratio 2 pools token pairs: only the odd position completes a pair and stores, so even positions are
  // never written regardless of the FA boundary. Kept as its own pure function so the pair gate and the
  // replay filter can be asserted together at unit-test level.
  return (pos & 1) == 1 ? ResolveV41StoreLoc(block_ids, pos, 2, block_token_num, fa_cached) : -1;
}

void PrepareCompressorV41(const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id,
                          CompressorV41SharedAttentionMeta& compressor_shared,
                          CompressorV41AttentionMeta& flash_compressor, CompressorV41AttentionMeta* paged_compressor,
                          std::shared_ptr<Context> context) {
  // Reset shared tensor offsets.
  compressor_shared.positions_tensor.shape = {0};
  compressor_shared.indices_tensor.shape = {0};
  compressor_shared.c1_out_loc_tensor.shape = {0};
  compressor_shared.c2_out_loc_tensor.shape = {0};
  compressor_shared.positions_i64_tensor.shape = {0};
  compressor_shared.positions_minus1_i64_tensor.shape = {0};
  compressor_shared.state_slot_i64_tensor.shape = {0};
  compressor_shared.c1_out_loc_i64_tensor.shape = {0};
  compressor_shared.c2_out_loc_i64_tensor.shape = {0};
  compressor_shared.query_start_loc_tensor.shape = {0};
  compressor_shared.token_to_req_tensor.shape = {0};

  // Resolve state buffer base pointers once (block base is only known at runtime).
  if (__builtin_expect(!compressor_shared.layer_state_ptr_initialized, false)) {
    compressor_shared.layer_state_ptr_initialized = true;

    void** layer_c2_state_ptr = compressor_shared.layer_c2_state_ptr_tensor.GetPtr<void*>();
    uint8_t* const state_base_ptr = compressor_shared.state_ring_buffer.GetPtr<uint8_t>();
    const int layer_num = static_cast<int>(compressor_shared.layer_c2_state_ptr_tensor.shape[0]);
    for (int layer_idx = 0; layer_idx < layer_num; ++layer_idx) {
      *layer_c2_state_ptr = state_base_ptr + reinterpret_cast<size_t>(*layer_c2_state_ptr);
      ++layer_c2_state_ptr;
    }
  }

  // Reset per-batch state.
  flash_compressor.Reset();
  if (paged_compressor) {
    paged_compressor->Reset();
  }

  // Slot allocation and eviction is managed by InflightResourceManager::ProcessScheduleOutput
  // in the preprocess thread; here we only read the slot ids.
  auto* slot_resource = compressor_shared.slot_resource_;
  KLLM_CHECK_WITH_INFO(slot_resource,
                       "InflightResourceManager is not wired into PrepareCompressorV41. "
                       "Ensure RegisterInflightResources + SetInflightResourceManager are called "
                       "before worker threads start, and that ForwardingContext carries the reference.");

  // Categorise requests and accumulate dp_reqs / dp_tokens. All flash
  // (non-IsPaged) requests must precede the paged (IsPaged) ones within the dp
  // group (guaranteed by model_builder's decode-descending sort) so the flash /
  // paged tensor slices stay contiguous with the kv_score row layout.
  bool seen_paged = false;
  for (const auto& req : forward_reqs) {
    if (req.attn_dp_group_id != attn_dp_group_id) continue;
    if (!IsPaged(req)) {
      KLLM_CHECK_WITH_INFO(!seen_paged,
                           fmt::format("CompressorV41 requires all flash (non-IsPaged) requests to appear before "
                                       "paged (IsPaged) requests in forward_reqs for a given dp group. "
                                       "Detected out-of-order request (req_id={}).",
                                       req.req_id));
      flash_compressor.dp_reqs.emplace_back(&req);
      flash_compressor.dp_tokens += req.GetInputIdsLength();
    } else {
      seen_paged = true;
      if (paged_compressor) {
        paged_compressor->dp_reqs.emplace_back(&req);
        paged_compressor->dp_tokens += req.GetInputIdsLength();
      }
    }
  }

  if (!flash_compressor.dp_reqs.empty()) {
    PrepareV41Tokens(flash_compressor, compressor_shared, slot_resource, context);
  }
  if (paged_compressor && !paged_compressor->dp_reqs.empty()) {
    PrepareV41Tokens(*paged_compressor, compressor_shared, slot_resource, context);
  }
}

}  // namespace ksana_llm
