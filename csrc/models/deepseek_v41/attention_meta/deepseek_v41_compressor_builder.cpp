/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_compressor_builder.h"

#include <fmt/core.h>

#include <algorithm>
#include <string>
#include <mutex>
#include <unordered_set>

#include "device/device_utils.h"
#include "executor/inflight_resource.h"
#include "models/base/attention_meta/common.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "pd_v2/public/pd_v2_debug_utils.h"
#include "pd_v2/public/pd_v2_device_checksum.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

namespace {
// Convert a logical token position to its physical cache position.
inline int GetPhysicalTokenPos(const std::vector<int32_t>& block_ids, int token_pos, int compress_ratio,
                               int block_token_num) {
  return token_pos < 0 ? -1
                       : block_ids[token_pos / block_token_num] * (block_token_num / compress_ratio) +
                             (token_pos / compress_ratio) % (block_token_num / compress_ratio);
}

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
void ProbeV41RingSlotOnce(const CompressorV41SharedAttentionMeta& compressor_shared, int64_t req_id, int slot_id) {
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
  const Tensor& ring = compressor_shared.state_ring_buffer;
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
                 << " chk=" << pd_v2::Hex(digest)
                 << " ring_base=" << pd_v2::Hex(reinterpret_cast<uint64_t>(base))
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
                     << " total=" << total << " nz_bytes=" << nz << " first_nz_off=" << first
                     << " (=slot " << (stride ? first / stride : 0) << ")";
    }
  });
}

void PrepareV41TokensHost(CompressorV41AttentionMeta& compressor,
                          const CompressorV41SharedAttentionMeta& compressor_shared,
                          CompressorSlotResource* slot_resource) {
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

    // pd_v2 KV checksum probe support: the state ring is written by the c2 kernel at
    // flat_slot, while the transfer probe reads the slot the dispatcher resolved later.
    // If the two disagree, Prefill ships an untouched slot and Decode reads stale bytes,
    // so log both plus how many tokens actually complete a ratio-2 pair.
    const size_t c2_before = compressor.c2_out_loc_host.size();
    const size_t c1_before = compressor.c1_out_loc_host.size();

    for (int pos = prefix_len; pos < seq_len; ++pos) {
      compressor.positions_host.push_back(pos);
      compressor.indices_host.push_back(flat_slot);
      // ratio 1: every token stores its own latent.
      compressor.c1_out_loc_host.push_back(
          ResolveV41StoreLoc(block_ids, pos, 1, compressor_shared.block_token_num, fa_cached));
      // ratio 2: only odd positions complete a pair and store.
      compressor.c2_out_loc_host.push_back(
          ResolveV41C2StoreLoc(block_ids, pos, compressor_shared.block_token_num, fa_cached));
    }

    if (pd_v2::PdKvChecksumEnabled()) {
      size_t c2_store = 0;
      for (size_t i = c2_before; i < compressor.c2_out_loc_host.size(); ++i) {
        if (compressor.c2_out_loc_host[i] >= 0) ++c2_store;
      }
      size_t c1_store = 0;
      for (size_t i = c1_before; i < compressor.c1_out_loc_host.size(); ++i) {
        if (compressor.c1_out_loc_host[i] >= 0) ++c1_store;
      }
      KLLM_LOG_DEBUG << "[PD-CHK][slot] req=" << req->req_id << " type="
                     << (req->GetType() == ForwardRequestType::kPage ? "page" : "flash") << " slot=" << slot_id
                     << " flat_slot=" << flat_slot << " c2_layer_num_on_node="
                     << compressor_shared.c2_layer_num_on_node << " tokens=" << (seq_len - prefix_len)
                     << " c1_store=" << c1_store << " c2_store=" << c2_store;
    }
  }
}

void UploadV41Tokens(CompressorV41AttentionMeta& compressor, CompressorV41SharedAttentionMeta& compressor_shared,
                     const std::shared_ptr<Context>& context) {
  // Local aliases so HOST_TO_SHARED_DEVICE macro resolves correctly.
  auto& context_ = context;
  auto& positions_tensor = compressor_shared.positions_tensor;
  auto& indices_tensor = compressor_shared.indices_tensor;
  auto& c1_out_loc_tensor = compressor_shared.c1_out_loc_tensor;
  auto& c2_out_loc_tensor = compressor_shared.c2_out_loc_tensor;

  HOST_TO_SHARED_DEVICE(positions, compressor);
  HOST_TO_SHARED_DEVICE(indices, compressor);
  HOST_TO_SHARED_DEVICE(c1_out_loc, compressor);
  HOST_TO_SHARED_DEVICE(c2_out_loc, compressor);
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

void PrepareCompressorV41Host(const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id,
                              const CompressorV41SharedAttentionMeta& compressor_shared,
                              CompressorV41AttentionMeta& flash_compressor,
                              CompressorV41AttentionMeta* paged_compressor, bool global_prefill) {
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
    // Add-card prefill is gathered at full width on every CP rank; decode remains group-local,
    // including multi-token decode requests processed by the flash compressor.
    const bool shared_prefill = global_prefill && req.GetType() == ForwardRequestType::kFlash;
    if (!shared_prefill && req.attn_dp_group_id != attn_dp_group_id) continue;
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

  // pd_v2 readback probe: the first decode-step batch of a request still sees the
  // Prefill-written ring slot (host-side prep below does not touch device state).
  // Decode steps are kPage, but with MTP (mtp_step_num > 0) they carry 1 + draft
  // tokens and IsPaged() routes them to the FLASH compressor, so probe both lists
  // and select decode requests by type. pd_v2 Prefill-side requests are forced to
  // kFlash (ClassifyForwardRequest), so they are never probed here.
  auto probe_decode_reqs = [&](const CompressorV41AttentionMeta& meta) {
    for (const auto* req : meta.dp_reqs) {
      if (req->GetType() == ForwardRequestType::kPage) {
        ProbeV41RingSlotOnce(compressor_shared, req->req_id, slot_resource->Get(req->req_id));
      }
    }
  };
  if (!flash_compressor.dp_reqs.empty()) {
    probe_decode_reqs(flash_compressor);
    PrepareV41TokensHost(flash_compressor, compressor_shared, slot_resource);
  }
  if (paged_compressor && !paged_compressor->dp_reqs.empty()) {
    probe_decode_reqs(*paged_compressor);
    PrepareV41TokensHost(*paged_compressor, compressor_shared, slot_resource);
  }
}

void PrepareCompressorV41(const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id,
                          CompressorV41SharedAttentionMeta& compressor_shared,
                          CompressorV41AttentionMeta& flash_compressor, CompressorV41AttentionMeta* paged_compressor,
                          std::shared_ptr<Context> context, bool global_prefill) {
  // Reset shared tensor offsets.
  compressor_shared.positions_tensor.shape = {0};
  compressor_shared.indices_tensor.shape = {0};
  compressor_shared.c1_out_loc_tensor.shape = {0};
  compressor_shared.c2_out_loc_tensor.shape = {0};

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

  PrepareCompressorV41Host(forward_reqs, attn_dp_group_id, compressor_shared, flash_compressor, paged_compressor,
                           global_prefill);
  if (!flash_compressor.dp_reqs.empty()) {
    UploadV41Tokens(flash_compressor, compressor_shared, context);
  }
  if (paged_compressor && !paged_compressor->dp_reqs.empty()) {
    UploadV41Tokens(*paged_compressor, compressor_shared, context);
  }
}

}  // namespace ksana_llm
