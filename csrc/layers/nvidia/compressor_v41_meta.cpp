/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "layers/nvidia/compressor_v41_meta.h"

#include <fmt/core.h>

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_set>

#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "device/device_utils.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "pd_v2/public/pd_v2_debug_utils.h"
#include "pd_v2/public/pd_v2_device_checksum.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {
// Whether the request is handled by the paged (decode) path.
inline bool IsPaged(const ForwardRequest& req) {
  return req.GetType() == ForwardRequestType::kPage && req.GetInputIdsLength() == 1;
}

// pd_v2 KV-migration byte-equality probe (decode/read side). On the FIRST decode
// step of a pd_v2 request (kPage, either compressor list) the ratio-2 ring slot still holds exactly the bytes
// Prefill RDMA-wrote (decode has not parked its own pair yet), so its digest must
// match the Prefill write-side [PD-CHK][P-c4] digest for the same (req, slot).
// V4.1 publishes the pair ring through the V4 "c4 state" pool slot (see
// deepseek_v41_attention_meta_creator), so the Prefill log tag stays P-c4 and both
// sides derive the stride the same way: total_bytes / slot_pool_capacity.
//
// Gated by KLLM_PD_KVCHK=1 AND DEBUG logging: each digest is a synchronous D2H copy
// of a whole ring slot and its only consumer is the KLLM_LOG_DEBUG line below,
// which is dropped at any higher level.
void ProbeV41RingSlotOnce(const Tensor& ring, int64_t req_id, int slot_id) {
  static const bool k_pd_chk_debug_log_on = [] {
    const std::vector<std::string> levels = GetLogLevels();
    return std::any_of(levels.begin(), levels.end(), [](const std::string& s) { return s == "DEBUG"; });
  }();
  if (slot_id < 0 || !pd_v2::PdKvChecksumEnabled() || !k_pd_chk_debug_log_on) {
    return;
  }
  // Bounded once-per-req set, shared across threads: the same request reaches this
  // builder from more than one thread (main decode step and MTP draft), and a
  // thread-local set would print each of them. Only the FIRST observation is
  // meaningful -- it is the state before this node's own kernels touched the slot.
  // Best-effort debug bookkeeping, so dropping the history wholesale at the cap
  // only lets a very old request print one extra line.
  constexpr size_t kPdChkSeenMax = 4096;
  static std::mutex pd_chk_mu;
  static std::unordered_set<int64_t> pd_chk_seen;
  {
    std::lock_guard<std::mutex> lk(pd_chk_mu);
    if (pd_chk_seen.size() >= kPdChkSeenMax) {
      pd_chk_seen.clear();
    }
    if (!pd_chk_seen.insert(req_id).second) {
      return;
    }
  }
  if (ring.shape.empty() || ring.shape[0] == 0) {
    return;
  }
  const size_t stride = ring.GetTotalBytes() / ring.shape[0];
  const uint8_t* base = ring.GetPtr<uint8_t>();
  if (base == nullptr || stride == 0) {
    return;
  }
  const uint64_t digest = pd_v2::DeviceChecksumFNV(base + static_cast<size_t>(slot_id) * stride, stride);
  KLLM_LOG_DEBUG << "[PD-CHK][D-c2] req=" << req_id << " slot=" << slot_id << " len=" << stride
                 << " chk=" << pd_v2::Hex(digest) << " ring_base=" << pd_v2::Hex(reinterpret_cast<uint64_t>(base))
                 << " slot_off=" << pd_v2::Hex(static_cast<uint64_t>(slot_id) * stride);
  // Once per process: is ANY byte of this ring allocated/written? The digest above
  // covers one slot; if the whole ring is zero, the compressor's writes never
  // reached this allocation (see DeviceScanNonZero).
  static std::once_flag ring_scan_once;
  std::call_once(ring_scan_once, [&]() {
    size_t nz = 0, first = 0;
    const size_t total = ring.GetTotalBytes();
    if (pd_v2::DeviceScanNonZero(base, total, &nz, &first)) {
      KLLM_LOG_DEBUG << "[PD-CHK][ring] ring_base=" << pd_v2::Hex(reinterpret_cast<uint64_t>(base))
                     << " total=" << total << " nz_bytes=" << nz << " first_nz_off=" << first << " (=slot "
                     << (stride ? first / stride : 0) << ")";
    }
  });
}

}  // namespace

void CompressorMeta::Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
                          int layer_num_on_node, int layer_start_on_node, BaseModelCacheLayout& cache_layout) {
  global_prefill_ = runtime_config.parallel_basic_config.IsAddCardDpGrouping();
  c2_layer_num = static_cast<int>(ComputeC2LayerNum(model_config, layer_start_on_node, layer_num_on_node));
  max_token_num_ = runtime_config.max_step_token_num;
  block_token_num_ = runtime_config.attn_backend_config.block_token_num;
  KLLM_CHECK(block_token_num_ >= 2 && block_token_num_ % 2 == 0);
  upload_.Init({{&positions_tensor_, TYPE_INT32, max_token_num_},
                {&indices_tensor_, TYPE_INT32, max_token_num_},
                {&c1_out_loc_tensor_, TYPE_INT32, max_token_num_},
                {&c2_out_loc_tensor_, TYPE_INT32, max_token_num_}});

  ring_size_ = ComputeC2RingSize();
  const auto state_layout = cache_layout.GetBlockCacheLayout("C2-state");
  if (c2_layer_num > 0) {
    state_ring_buffer_tensor =
        Tensor(LOCATION_DEVICE, TYPE_BYTES,
               {runtime_config.SlotPoolCapacity(), ring_size_, state_layout->GetBlockCacheSize()});
  }
  layer_state_ptr_tensor_ = Tensor(LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(layer_num_on_node)});
  for (int layer = 0; layer < layer_num_on_node; ++layer) {
    layer_state_ptr_tensor_.GetPtr<void*>()[layer] =
        c2_layer_num == 0 ? nullptr
                          : state_ring_buffer_tensor.GetPtr<uint8_t>() +
                                state_layout->GetKvCacheLayerOffsets(layer, "attention").k_offset * ring_size_;
  }
  ResetCursor();
}

void CompressorMeta::ResetCursor() {
  batch.Reset();
  prefill.Reset();
  decode.Reset();
  upload_.Reset({&positions_tensor_, &indices_tensor_, &c1_out_loc_tensor_, &c2_out_loc_tensor_});
}

void CompressorMeta::Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id) {
  ResetCursor();
  auto& meta = batch;
  prefill.type = CompressorBatchMeta::Type::kPrefill;
  // The model's decode-descending sort keeps the two kernel ranges contiguous in the projection.
  for (const auto& request : requests) {
    const bool shared_prefill = global_prefill_ && request.GetType() == ForwardRequestType::kFlash;
    if (!shared_prefill && request.attn_dp_group_id != attn_dp_group_id) continue;
    if (IsPaged(request)) {
      decode.requests.push_back(&request);
      decode.token_num += request.GetInputIdsLength();
    } else {
      KLLM_CHECK_WITH_INFO(decode.token_num == 0,
                           fmt::format("CompressorMeta: prefill/multi-token requests must precede single-token "
                                       "decode (req_id={})",
                                       request.req_id));
      prefill.requests.push_back(&request);
      prefill.token_num += request.GetInputIdsLength();
    }
    meta.requests.push_back(&request);
  }
  meta.token_num = prefill.token_num + decode.token_num;
  auto view = [&](Tensor& backing, Tensor& host) {
    Tensor result = upload_.GetView(backing, {meta.token_num}, host);
    backing.shape[0] += meta.token_num;
    return result;
  };
  meta.positions_tensor = view(positions_tensor_, meta.positions_host);
  meta.indices_tensor = view(indices_tensor_, meta.indices_host);
  meta.c1_out_loc_tensor = view(c1_out_loc_tensor_, meta.c1_out_loc_host);
  meta.c2_out_loc_tensor = view(c2_out_loc_tensor_, meta.c2_out_loc_host);
  meta.layer_state_ptr_tensor = layer_state_ptr_tensor_.GetView(layer_state_ptr_tensor_.shape);
  meta.ring_size = ring_size_;
  BindBatchViews(prefill, 0);
  BindBatchViews(decode, prefill.token_num);
}

void CompressorMeta::BindBatchViews(CompressorBatchMeta& meta, size_t token_offset) {
  meta.token_offset = token_offset;
  meta.ring_size = batch.ring_size;
  meta.layer_state_ptr_tensor = batch.layer_state_ptr_tensor;
  meta.positions_tensor = batch.positions_tensor.GetView({meta.token_num}, token_offset);
  meta.positions_host = batch.positions_host.GetView({meta.token_num}, token_offset);
  meta.indices_tensor = batch.indices_tensor.GetView({meta.token_num}, token_offset);
  meta.indices_host = batch.indices_host.GetView({meta.token_num}, token_offset);
  meta.c1_out_loc_tensor = batch.c1_out_loc_tensor.GetView({meta.token_num}, token_offset);
  meta.c1_out_loc_host = batch.c1_out_loc_host.GetView({meta.token_num}, token_offset);
  meta.c2_out_loc_tensor = batch.c2_out_loc_tensor.GetView({meta.token_num}, token_offset);
  meta.c2_out_loc_host = batch.c2_out_loc_host.GetView({meta.token_num}, token_offset);
}

void CompressorMeta::Prepare(CompressorSlotResource* slot_resource, Stream& stream) {
  auto& meta = batch;
  if (meta.prepared) {
    return;
  }
  KLLM_CHECK_WITH_INFO(c2_layer_num == 0 || meta.requests.empty() || slot_resource,
                       "CompressorMeta: compressor_slot resource is not wired");
  auto* positions = meta.positions_host.GetPtr<int32_t>();
  auto* indices = meta.indices_host.GetPtr<int32_t>();
  auto* c1_out_loc = meta.c1_out_loc_host.GetPtr<int32_t>();
  auto* c2_out_loc = meta.c2_out_loc_host.GetPtr<int32_t>();
  const bool checksum_enabled = pd_v2::PdKvChecksumEnabled();
  size_t row = 0;
  for (const auto* req : meta.requests) {
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int extend_len = static_cast<int>(req->GetInputIdsLength());
    const int prefix_len = seq_len - extend_len;
    KLLM_CHECK_WITH_INFO(prefix_len >= 0 && extend_len > 0 && static_cast<size_t>(extend_len) <= meta.token_num - row,
                         "CompressorMeta: invalid query span");
    if (slot_resource && req->GetType() == ForwardRequestType::kPage) {
      ProbeV41RingSlotOnce(state_ring_buffer_tensor, req->req_id, slot_resource->Get(req->req_id));
    }
    const int slot_id = c2_layer_num == 0 ? 0 : slot_resource->Get(req->req_id);
    // Flat state addressing, same contract as the V4 compressor (GetPageIndex):
    // the pool is laid out [slot][layer][ring_row] with each layer's region
    // contiguous, so indices[t] = slot_id * c2_layer_num_on_node and the c2
    // kernel resolves the ring row as indices[t] * c2_slot_num + pos % c2_slot_num.
    const int flat_slot = slot_id * c2_layer_num;
    const auto& block_ids = req->atb_kv_cache_base_blk_ids;
    // Encoder replay: the FA boundary of a request is constant, so prefill keeps it across chunked
    // steps and only decode/draft steps carry 0 (see InferRequest::ApplySwaEncoderReplayAfterAllocate).
    const uint32_t fa_cached = static_cast<uint32_t>(req->fa_cached_token_num);

    // pd_v2 KV checksum probe support: the state ring is written by the c2 kernel at
    // flat_slot, while the transfer probe reads the slot the dispatcher resolved later.
    // If the two disagree, Prefill ships an untouched slot and Decode reads stale bytes,
    // so log both plus how many tokens actually complete a ratio-2 pair.
    size_t c1_store = 0;
    size_t c2_store = 0;

    for (int pos = prefix_len; pos < seq_len; ++pos) {
      // Replay still publishes latents and parks C2 state, but skips stores below fa_cached.
      const bool store = static_cast<uint32_t>(pos) >= fa_cached;
      const int32_t c1 = store ? block_ids[pos / block_token_num_] * block_token_num_ + pos % block_token_num_ : -1;
      // Only odd positions complete a C2 pair; its physical slot is half the raw slot.
      const int32_t c2 = store && (pos & 1) ? (c1 - 1) / 2 : -1;
      positions[row] = pos;
      indices[row] = flat_slot;
      c1_out_loc[row] = c1;
      c2_out_loc[row++] = c2;
      if (checksum_enabled) {
        c1_store += c1 >= 0;
        c2_store += c2 >= 0;
      }
    }

    if (checksum_enabled) {
      KLLM_LOG_DEBUG << "[PD-CHK][slot] req=" << req->req_id
                     << " type=" << (req->GetType() == ForwardRequestType::kPage ? "page" : "flash")
                     << " slot=" << slot_id << " flat_slot=" << flat_slot << " c2_layer_num_on_node=" << c2_layer_num
                     << " tokens=" << (seq_len - prefix_len) << " c1_store=" << c1_store << " c2_store=" << c2_store;
    }
  }
  KLLM_CHECK_WITH_INFO(row == meta.token_num, "CompressorMeta: query count changed after partition");
  upload_.Upload({{meta.positions_tensor, meta.positions_host},
                  {meta.indices_tensor, meta.indices_host},
                  {meta.c1_out_loc_tensor, meta.c1_out_loc_host},
                  {meta.c2_out_loc_tensor, meta.c2_out_loc_host}},
                 stream);
  meta.prepared = true;
  prefill.prepared = true;
  decode.prepared = true;
}

}  // namespace ksana_llm
