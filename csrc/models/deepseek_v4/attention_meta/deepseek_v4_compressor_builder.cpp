/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_builder.h"

#include <fmt/core.h>
#include <algorithm>
#include <atomic>
#include <string>
#include <unordered_set>
#include <vector>

#include "configure/environment.h"
#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v4/plan.h"
#include "device/device_utils.h"
#include "executor/inflight_resource.h"
#include "models/base/attention_meta/common.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "pd_v2/public/pd_v2_debug_utils.h"
#include "pd_v2/public/pd_v2_device_checksum.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

static constexpr int kC4Ratio = MqaSharedAttentionMeta::kC4Ratio;
static constexpr int kC128Ratio = MqaSharedAttentionMeta::kC128Ratio;

// Whether the request is handled by the paged (decode) path.
// Mirrors CompressorMeta::GetForwardRequestType(): q_seq_len==1 with cached tokens.
static inline bool IsPaged(const ForwardRequest& req) {
  return req.GetInputIdsLength() == 1 && req.kv_cached_token_num > 0;
}

// Translate a global block index to the physical SWA block ID.
// Performs a linear search over swa_block_idx_offsets, which supports both contiguous and
// non-contiguous (sparse) SWA allocations.  The SWA window is at most kSwaSize/block_token_num
// blocks wide (typically 2-4 entries), so linear search is always O(1) in practice.
// Returns -1 when global_block_idx is absent from swa_block_idx_offsets (no physical SWA
// allocation for that FA block — callers must skip rather than write garbage).
static int MapGlobalBlockToSwa(const std::vector<int>& swa_block_ids, const std::vector<size_t>& swa_block_idx_offsets,
                               int global_block_idx) {
  for (size_t i = 0; i < swa_block_idx_offsets.size(); ++i) {
    if (static_cast<int>(swa_block_idx_offsets[i]) == global_block_idx) {
      return swa_block_ids[i];
    }
  }
  return -1;
}

// Convert a DCP-local compressed-chunk index to its physical cache position.
// Chunk ownership under DCP mirrors the round-robin convention used elsewhere for token
// ownership (see ComputeDcpLocalDenseLen, paged_attention_meta_builder.cpp:18): a global
// compress-boundary token at position i belongs to chunk_id = i / compress_ratio, owned by
// rank (chunk_id % dcp_size); local_chunk_idx = chunk_id / dcp_size is that rank's own 0-based
// sequence number among the chunks it owns, and block_ids only ever covers this rank's local
// share of physical blocks -- callers must pass local_chunk_idx, never the global chunk_id.
static inline int GetPhysicalChunkPos(const std::vector<int32_t>& block_ids, int local_chunk_idx, int compress_ratio,
                                      int block_token_num) {
  if (local_chunk_idx < 0) {
    return -1;
  }
  const int slots_per_block = block_token_num / compress_ratio;
  const int block_idx = local_chunk_idx / slots_per_block;
  KLLM_CHECK_WITH_INFO(
      block_idx < static_cast<int>(block_ids.size()),
      fmt::format("GetPhysicalChunkPos: local_chunk_idx={} needs block_ids[{}], but only {} blocks allocated "
                  "-- DCP chunk ownership/capacity mismatch",
                  local_chunk_idx, block_idx, block_ids.size()));
  return block_ids[block_idx] * slots_per_block + local_chunk_idx % slots_per_block;
}

static inline int GetSubSlotId(int token_num, int compress_ratio, int c4_slot_num, int c128_slot_num) {
  if (compress_ratio == kC4Ratio) {
    return (token_num - 1) / kC4Ratio % c4_slot_num;
  } else {
    return (token_num - 1) / kC128Ratio % c128_slot_num;
  }
}

static inline int GetC4PrevSlotId(int slot_id, int c4_slot_num) { return (slot_id + c4_slot_num - 1) % c4_slot_num; }

static inline int GetPageIndex(int slot_id, int sub_slot, int compress_ratio, int c4_slot_num, int c128_slot_num,
                               int c4_layer_num_on_node, int c128_layer_num_on_node) {
  if (compress_ratio == kC4Ratio) {
    return (slot_id * c4_slot_num + sub_slot) * c4_layer_num_on_node;
  } else {
    return (slot_id * c128_slot_num + sub_slot) * c128_layer_num_on_node;
  }
}

// 与 plan.cuh start_write_pos 对齐；fa_cached 只额外抬高 write 下限。
static uint32_t ComputeStartWritePos(int seq_len, int extend_len, int prefix_len, int compress_ratio, bool is_overlap) {
  if (static_cast<size_t>(extend_len) <= MqaSharedAttentionMeta::kFallbackWriteAllThreshold) {
    return static_cast<uint32_t>(prefix_len);
  }
  const uint32_t pos = static_cast<uint32_t>(seq_len / compress_ratio * compress_ratio);
  if (!is_overlap) {
    return pos;
  }
  return pos >= static_cast<uint32_t>(compress_ratio) ? pos - compress_ratio : 0u;
}

// ragged extend 顺序；write 同时受 start_write_pos 与 fa_cached 约束，避免 c4 overlap 覆盖已缓存 FA。
void AppendPrefillPlans(const std::vector<const ForwardRequest*>& dp_reqs, int compress_ratio, bool is_overlap,
                        std::vector<llm_kernels::nvidia::PrefillPlan>* compress_plans,
                        std::vector<llm_kernels::nvidia::PrefillPlan>* write_plans) {
  uint32_t ragged_id = 0;
  for (uint32_t batch_id = 0; batch_id < dp_reqs.size(); ++batch_id) {
    const auto* req = dp_reqs[batch_id];
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int extend_len = req->GetInputIdsLength();
    const int prefix_len = seq_len - extend_len;
    const uint32_t start_write_pos = ComputeStartWritePos(seq_len, extend_len, prefix_len, compress_ratio, is_overlap);
    const uint32_t fa_cached = static_cast<uint32_t>(req->fa_cached_token_num);
    const uint32_t ratio_u = static_cast<uint32_t>(compress_ratio);
    const uint32_t ratio_eff = ratio_u * (1u + (is_overlap ? 1u : 0u));
    for (int j = 0; j < extend_len; ++j, ++ragged_id) {
      const uint32_t position = static_cast<uint32_t>(prefix_len + j);
      const uint32_t window_len =
          (static_cast<uint32_t>(j) + 1u < ratio_eff) ? (ratio_eff - static_cast<uint32_t>(j) - 1u) : 0u;
      if ((position + 1u) % ratio_u == 0u) {
        compress_plans->push_back({ragged_id, batch_id, position, window_len});
      }
      if (position >= start_write_pos && position >= fa_cached) {
        const uint32_t last_page_id = static_cast<uint32_t>(seq_len - 1) / ratio_u;
        const uint32_t token_page_id = position / ratio_u;
        write_plans->push_back({ragged_id, batch_id, position, last_page_id - token_page_id});
      }
    }
  }
}

// encoder-replay 首步与 pd_v2 远程 KV 都没有可读的本地 SWA tail。
bool ShouldSkipCompressorTailRead(const ForwardRequest& req) {
  return req.kv_from_remote || req.fa_cached_token_num > 0;
}

static void UploadPrefillPlan(Tensor& tensor, const std::vector<llm_kernels::nvidia::PrefillPlan>& plans,
                              std::shared_ptr<Context> context_) {
  if (!plans.empty()) {
    MemcpyAsync(tensor.GetPtr<void>(), plans.data(), plans.size() * sizeof(llm_kernels::nvidia::PrefillPlan),
                MEMCPY_HOST_TO_DEVICE, context_->device->GetH2DStream());
  }
  tensor.shape[0] = plans.size();
  tensor.shape[2] = 1;
}

// 仅本 TU。fa_cached>0 时整批 host 建 plan，write 丢掉已缓存 FA。
static void PreparePrefillPlan(const std::vector<const ForwardRequest*>& dp_reqs,
                               CompressorSharedAttentionMeta& compressor_shared, std::shared_ptr<Context> context) {
  // Refer to
  // 3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/deepseek_v4/plan.cuh
  size_t c4_compress_num = 0, c4_write_num = 0;
  size_t c128_compress_num = 0, c128_write_num = 0;
  bool need_host_write_filter = false;
  for (const auto* req : dp_reqs) {
    const int extend_len = req->GetInputIdsLength();
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int prefix_len = seq_len - extend_len;
    if (req->fa_cached_token_num > 0) {
      need_host_write_filter = true;
    }

    c4_compress_num += static_cast<size_t>(seq_len / kC4Ratio - prefix_len / kC4Ratio);
    {
      if (static_cast<size_t>(extend_len) <= MqaSharedAttentionMeta::kFallbackWriteAllThreshold) {
        c4_write_num += static_cast<size_t>(extend_len);
      } else {
        const int aligned = seq_len / kC4Ratio * kC4Ratio;
        const int start_write_pos = (aligned >= kC4Ratio) ? aligned - kC4Ratio : 0;
        if (start_write_pos <= prefix_len) {
          c4_write_num += static_cast<size_t>(extend_len);
        } else if (start_write_pos < seq_len) {
          c4_write_num += static_cast<size_t>(seq_len - start_write_pos);
        }
      }
    }

    c128_compress_num += static_cast<size_t>(seq_len / kC128Ratio - prefix_len / kC128Ratio);
    {
      if (static_cast<size_t>(extend_len) <= MqaSharedAttentionMeta::kFallbackWriteAllThreshold) {
        c128_write_num += static_cast<size_t>(extend_len);
      } else {
        const int start_write_pos = seq_len / kC128Ratio * kC128Ratio;
        if (start_write_pos <= prefix_len) {
          c128_write_num += static_cast<size_t>(extend_len);
        } else if (start_write_pos < seq_len) {
          c128_write_num += static_cast<size_t>(seq_len - start_write_pos);
        }
      }
    }

    KLLM_LOG_DEBUG << "[PD-DUMP][compressor-plan] req=" << req->req_id << " seq_len=" << seq_len
                   << " extend_len=" << extend_len << " prefix_len=" << prefix_len
                   << " prefix_len%128=" << (prefix_len % kC128Ratio)
                   << " c4_compress_delta=" << (seq_len / kC4Ratio - prefix_len / kC4Ratio)
                   << " c128_compress_delta=" << (seq_len / kC128Ratio - prefix_len / kC128Ratio)
                   << " c128_skipped_prefix_chunks=" << (prefix_len / kC128Ratio)
                   << " fa_cached=" << req->fa_cached_token_num;
  }
  compressor_shared.c4_compress_plan_tensor.shape[0] = c4_compress_num;
  compressor_shared.c4_write_plan_tensor.shape[0] = c4_write_num;
  compressor_shared.c128_compress_plan_tensor.shape[0] = c128_compress_num;
  compressor_shared.c128_write_plan_tensor.shape[0] = c128_write_num;

  // fa_cached>0 时必须在首层 write 之前过滤；host 建 plan 并置 shape[2]=1 跳过 CUDA planner。
  if (need_host_write_filter) {
    std::vector<llm_kernels::nvidia::PrefillPlan> c4_compress;
    std::vector<llm_kernels::nvidia::PrefillPlan> c4_write;
    std::vector<llm_kernels::nvidia::PrefillPlan> c128_compress;
    std::vector<llm_kernels::nvidia::PrefillPlan> c128_write;
    AppendPrefillPlans(dp_reqs, kC4Ratio, /*is_overlap=*/true, &c4_compress, &c4_write);
    AppendPrefillPlans(dp_reqs, kC128Ratio, /*is_overlap=*/false, &c128_compress, &c128_write);
    UploadPrefillPlan(compressor_shared.c4_compress_plan_tensor, c4_compress, context);
    UploadPrefillPlan(compressor_shared.c4_write_plan_tensor, c4_write, context);
    UploadPrefillPlan(compressor_shared.c128_compress_plan_tensor, c128_compress, context);
    UploadPrefillPlan(compressor_shared.c128_write_plan_tensor, c128_write, context);
  }
}

// 仅本 TU。encoder-replay 首步与远程 KV 跳过 tail-READ，tail-WRITE 仍要写。
static void PrepareTailIndices(const std::vector<ForwardRequest>& reqs, uint32_t attn_dp_group_id,
                               const std::unordered_set<int64_t>& new_req_ids,
                               CompressorSharedAttentionMeta& compressor_shared, CompressorSlotResource* slot_resource,
                               std::shared_ptr<Context> context, bool dp_grouping) {
  if (compressor_shared.tail_read_block_tensor.shape.empty()) {
    return;
  }

  std::vector<int> tail_read_block_host;
  std::vector<int> tail_target_indices_host;

  for (const auto& req : reqs) {
    // Prefill is GLOBAL only under add-card CP (tail-read rebuilds every rank's zigzag share); other
    // configs filter both prefill and decode by group.
    if (req.attn_dp_group_id != attn_dp_group_id && (dp_grouping ? IsPaged(req) : true)) continue;
    if (new_req_ids.find(req.req_id) == new_req_ids.end()) continue;
    // 仅跳过 tail-READ；下方 tail-WRITE 仍要写 replay 段 SWA。
    if (ShouldSkipCompressorTailRead(req)) {
      continue;
    }

    const int seq_len = static_cast<int>(req.forwarding_tokens->size());
    const int extend_len = static_cast<int>(req.GetInputIdsLength());
    const int prefix_len = seq_len - extend_len;
    if (prefix_len > 0) {
      KLLM_CHECK_WITH_INFO(prefix_len % compressor_shared.block_token_num == 0,
                           "CompressorSharedAttentionMeta requires prefix_len to be a multiple of block_token_num");
      // swa_kv_cache_block_idx_offsets stores the same per-block_token_num virtual SWA index the
      // model side uses (deepseek_v4_mqa_builder.cpp's GetSwaBufferTokenPos: global_block_idx =
      // token_pos / block_token_num, with NO extra dcp_size factor). dcp_size is already spent
      // turning each real FA block position into dcp_size virtual slots at that same
      // block_token_num granularity (prefix_cache_manager.cpp's AllocateRequestBlocks /
      // AllocateRequestBlocksInternal: fa_real_pos * dcp_size + sub) -- multiplying it in again
      // here would look up an index dcp_size times too small for the array's actual values.
      const int last_prefix_block_idx = (prefix_len - 1) / compressor_shared.block_token_num;
      const int tail_read_block_id =
          MapGlobalBlockToSwa(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets, last_prefix_block_idx);
      KLLM_CHECK_WITH_INFO(
          tail_read_block_id >= 0,
          fmt::format("compressor tail read: global_block_idx {} not found in "
                      "swa_kv_cache_block_idx_offsets (req_id={} prefix_len={} swa_size={}).",
                      last_prefix_block_idx, req.req_id, prefix_len, req.swa_kv_cache_block_idx_offsets.size()));
      tail_read_block_host.push_back(tail_read_block_id);
      const int slot_id = slot_resource->Get(req.req_id);
      const int sub_slot_load =
          GetSubSlotId(prefix_len, kC4Ratio, compressor_shared.c4_slot_num, compressor_shared.c128_slot_num);
      const int tail_target_page =
          GetPageIndex(slot_id, sub_slot_load, kC4Ratio, compressor_shared.c4_slot_num, compressor_shared.c128_slot_num,
                       compressor_shared.c4_layer_num_on_node, compressor_shared.c128_layer_num_on_node);
      tail_target_indices_host.push_back(tail_target_page);
      // [PD-DUMP] c4/c4_indexer 的 prefix tail 重建（CopyTailToState 的目标）。c128 无此重建。
      // 关注 prefix-hit 请求在 P（kv_from_remote=false）上是否走到这里重建 c4 前缀状态。
      KLLM_LOG_DEBUG << "[PD-DUMP][compressor-tail-read] req=" << req.req_id << " kv_from_remote=" << req.kv_from_remote
                     << " seq_len=" << seq_len << " extend_len=" << extend_len << " prefix_len=" << prefix_len
                     << " last_prefix_block_idx=" << last_prefix_block_idx
                     << " tail_read_swa_block_id=" << tail_read_block_id << " slot_id=" << slot_id
                     << " c4_sub_slot_load=" << sub_slot_load << " c4_tail_target_page=" << tail_target_page;
    }
  }

  auto& context_ = context;
  HOST_TO_DEVICE(tail_read_block_host, compressor_shared.tail_read_block_tensor);
  HOST_TO_DEVICE(tail_target_indices_host, compressor_shared.tail_target_indices_tensor);

  // ===== Tail-write indices (per-token) =====
  constexpr int kTailTokens = 4;
  const int tail_first_pos_in_block = compressor_shared.block_token_num - kTailTokens;
  std::vector<int> tail_write_indices_host;

  for (const auto& req : reqs) {
    // Prefill is GLOBAL only under add-card CP (tail-write covers every rank's zigzag share); other
    // configs filter both prefill and decode by group.
    if (req.attn_dp_group_id != attn_dp_group_id && (dp_grouping ? IsPaged(req) : true)) continue;

    const int seq_len = static_cast<int>(req.forwarding_tokens->size());
    const int extend_len = static_cast<int>(req.GetInputIdsLength());
    const int prefix_len = seq_len - extend_len;
    for (int i = prefix_len; i < seq_len; ++i) {
      const int pos_in_block = i % compressor_shared.block_token_num;
      if (pos_in_block >= tail_first_pos_in_block) {
        const int block_idx = i / compressor_shared.block_token_num;
        const int block_id =
            MapGlobalBlockToSwa(req.swa_kv_cache_blocks, req.swa_kv_cache_block_idx_offsets, block_idx);
        if (block_id < 0) {
          // FA block not present in SWA allocation (non-contiguous gap): skip tail write.
          tail_write_indices_host.push_back(-1);
        } else {
          const int slot = pos_in_block - tail_first_pos_in_block;
          tail_write_indices_host.push_back(block_id * kTailTokens | slot);
        }
      } else {
        tail_write_indices_host.push_back(-1);
      }
    }
  }

  HOST_TO_DEVICE(tail_write_indices_host, compressor_shared.tail_write_indices_tensor);
}

// 仅本 TU，填充 c4/c128 slot 索引。
static void PrepareIndices(CompressorAttentionMeta& compressor, CompressorSharedAttentionMeta& compressor_shared,
                           bool is_paged, CompressorSlotResource* slot_resource, std::shared_ptr<Context> context) {
  // Local aliases so HOST_TO_SHARED_DEVICE macro resolves correctly.
  auto& context_ = context;
  auto& c4_indices_tensor = compressor_shared.c4_indices_tensor;
  auto& c128_indices_tensor = compressor_shared.c128_indices_tensor;
  auto& c4_indices_bundle_tensor = compressor_shared.c4_indices_bundle_tensor;
  auto& c128_load_indices_tensor = compressor_shared.c128_load_indices_tensor;
  auto& c4_indices_prev_tensor = compressor_shared.c4_indices_prev_tensor;

  const int c4_slot_num = compressor_shared.c4_slot_num;
  const int c128_slot_num = compressor_shared.c128_slot_num;
  const int c4_layer_num = compressor_shared.c4_layer_num_on_node;
  const int c128_layer_num = compressor_shared.c128_layer_num_on_node;

  for (const auto* req : compressor.dp_reqs) {
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int extend_len = static_cast<int>(req->GetInputIdsLength());
    const int prefix_len = seq_len - extend_len;

    const int slot_id = slot_resource->Get(req->req_id);

    // pd_v2 KV-migration byte-equality probe (decode/read side). On the FIRST decode
    // step of a pd_v2 request the compressor slot still holds exactly the bytes Prefill
    // RDMA-wrote (decode has not yet appended its own chunk), so its digest must match
    // the Prefill write-side [PD-CHK][P-c128]/[P-c4] digest for the same (req, slot).
    // Per-slot stride = total_bytes / slot_pool_capacity (buffer shape
    // {slot_pool_capacity, *_slot_num, block_cache_size}). Gated by KLLM_PD_KVCHK=1;
    // once-per-req so later decode steps (which legitimately mutate the slot) don't spam.
    //
    // Second gate: DEBUG logging must actually be on. Each digest is a synchronous D2H
    // copy of a whole slot and its ONLY consumers are the KLLM_LOG_DEBUG lines below,
    // which are dropped at any higher level — computing it then costs the copy for nothing.
    static const bool kPdChkDebugLogOn = [] {
      const std::vector<std::string> levels = GetLogLevels();
      return std::any_of(levels.begin(), levels.end(), [](const std::string& s) { return s == "DEBUG"; });
    }();
    if (is_paged && slot_id >= 0 && pd_v2::PdKvChecksumEnabled() && kPdChkDebugLogOn) {
      // Bounded once-per-req set: the probe is best-effort debug bookkeeping, so dropping
      // the history wholesale at the cap only lets a very old request print one extra
      // line — cheaper than unbounded growth over a long KLLM_PD_KVCHK run.
      constexpr size_t kPdChkSeenMax = 4096;
      thread_local std::unordered_set<int64_t> pd_chk_seen;
      if (pd_chk_seen.size() >= kPdChkSeenMax) {
        pd_chk_seen.clear();
      }
      if (pd_chk_seen.insert(req->req_id).second) {
        const auto slot_digest = [slot_id](const Tensor& buf) -> uint64_t {
          if (buf.shape.empty() || buf.shape[0] == 0) return 0;
          const size_t stride = buf.GetTotalBytes() / buf.shape[0];
          const uint8_t* base = buf.GetPtr<uint8_t>();
          if (base == nullptr || stride == 0) return 0;
          return pd_v2::DeviceChecksumFNV(base + static_cast<size_t>(slot_id) * stride, stride);
        };
        const Tensor& c128_buf = compressor_shared.c128_state_buffer;
        const Tensor& c4_buf = compressor_shared.c4_state_buffer;
        const size_t c128_stride = c128_buf.shape.empty() ? 0 : c128_buf.GetTotalBytes() / c128_buf.shape[0];
        const size_t c4_stride = c4_buf.shape.empty() ? 0 : c4_buf.GetTotalBytes() / c4_buf.shape[0];
        KLLM_LOG_DEBUG << "[PD-CHK][D-c128] req=" << req->req_id << " slot=" << slot_id << " len=" << c128_stride
                       << " chk=" << pd_v2::Hex(slot_digest(c128_buf));
        KLLM_LOG_DEBUG << "[PD-CHK][D-c4] req=" << req->req_id << " slot=" << slot_id << " len=" << c4_stride
                       << " chk=" << pd_v2::Hex(slot_digest(c4_buf));
      }
    }

    const int c4_curr_slot_id = GetSubSlotId(seq_len, kC4Ratio, c4_slot_num, c128_slot_num);
    const int c4_prev_slot_id = GetC4PrevSlotId(c4_curr_slot_id, c4_slot_num);
    const int c4_curr_page =
        GetPageIndex(slot_id, c4_curr_slot_id, kC4Ratio, c4_slot_num, c128_slot_num, c4_layer_num, c128_layer_num);
    const int c4_prev_page =
        GetPageIndex(slot_id, c4_prev_slot_id, kC4Ratio, c4_slot_num, c128_slot_num, c4_layer_num, c128_layer_num);
    compressor.c4_indices_host.push_back(c4_curr_page);

    const int c128_curr_slot_id = GetSubSlotId(seq_len, kC128Ratio, c4_slot_num, c128_slot_num);
    const int c128_curr_page =
        GetPageIndex(slot_id, c128_curr_slot_id, kC128Ratio, c4_slot_num, c128_slot_num, c4_layer_num, c128_layer_num);
    compressor.c128_indices_host.push_back(c128_curr_page);

    // [PD-DUMP] compressor 每请求索引：is_paged=false 为 prefill 路径，true 为 decode 路径。
    // slot_id 为本请求 compressor state 槽；curr 为“当前块”sub-slot/page。
    KLLM_LOG_DEBUG << "[PD-DUMP][compressor-idx] req=" << req->req_id << " is_paged=" << is_paged
                   << " slot_id=" << slot_id << " seq_len=" << seq_len << " prefix_len=" << prefix_len
                   << " c4_curr_slot=" << c4_curr_slot_id << " c4_prev_slot=" << c4_prev_slot_id
                   << " c4_curr_page=" << c4_curr_page << " c4_prev_page=" << c4_prev_page
                   << " c128_curr_slot=" << c128_curr_slot_id << " c128_curr_page=" << c128_curr_page;

    if (!is_paged) {
      const int c4_load_second_slot_id = GetSubSlotId(prefix_len, kC4Ratio, c4_slot_num, c128_slot_num);
      const int c4_load_first_slot_id = GetC4PrevSlotId(c4_load_second_slot_id, c4_slot_num);
      const int load_second_page = GetPageIndex(slot_id, c4_load_second_slot_id, kC4Ratio, c4_slot_num, c128_slot_num,
                                                c4_layer_num, c128_layer_num);
      const int load_first_page = GetPageIndex(slot_id, c4_load_first_slot_id, kC4Ratio, c4_slot_num, c128_slot_num,
                                               c4_layer_num, c128_layer_num);
      const int c4_prev_prev_slot_id = GetC4PrevSlotId(c4_prev_slot_id, c4_slot_num);
      const int c4_prev_prev_page = GetPageIndex(slot_id, c4_prev_prev_slot_id, kC4Ratio, c4_slot_num, c128_slot_num,
                                                 c4_layer_num, c128_layer_num);
      // Bundle layout: load_first | load_second | write_pages[0]=prev | write_pages[1]=prev_prev
      compressor.c4_indices_bundle_host.push_back(load_first_page);
      compressor.c4_indices_bundle_host.push_back(load_second_page);
      compressor.c4_indices_bundle_host.push_back(c4_prev_page);
      compressor.c4_indices_bundle_host.push_back(c4_prev_prev_page);
      const int c128_load_slot_id = GetSubSlotId(prefix_len, kC128Ratio, c4_slot_num, c128_slot_num);
      const int c128_load_page = GetPageIndex(slot_id, c128_load_slot_id, kC128Ratio, c4_slot_num, c128_slot_num,
                                              c4_layer_num, c128_layer_num);
      compressor.c128_load_indices_host.push_back(c128_load_page);
      // [PD-DUMP] ★重点排查★ c128_load_indices = GetSubSlotId(prefix_len)。
      // c128 每 128 token 压一次、block=256（128 倍数）→ 前缀边界必 128 对齐，首个 suffix chunk
      // 概念上不需要历史 state。但 kernel 仍会按此 index 去 load：
      //   - chunked prefill：该 sub-slot 是“本请求”上一块写的 → 有效；
      //   - prefix-cache 命中：prefix 段由“别的请求”算的，本请求 state 槽是全新分配 →
      //     GetSubSlotId(prefix_len) 指向的 sub-slot 本请求从未写过 → 读到脏值（疑似乱码根源）。
      // 观察点：prefix_len>0（命中）时 c128_load_slot 是否 == 某个本次未写过的槽；对比 c128_curr_slot。
      KLLM_LOG_DEBUG << "[PD-DUMP][compressor-idx-prefill] req=" << req->req_id << " prefix_len=" << prefix_len
                     << " prefix_len%128=" << (prefix_len % kC128Ratio) << " seq_len=" << seq_len
                     << " c128_load_slot=" << c128_load_slot_id << " c128_load_page=" << c128_load_page
                     << " c128_curr_slot=" << c128_curr_slot_id << " c4_load_first_slot=" << c4_load_first_slot_id
                     << " c4_load_second_slot=" << c4_load_second_slot_id
                     << " (prefix_len>0 且 load_slot 本次未写 => c128 读脏值)";
    } else {
      compressor.c4_indices_prev_host.push_back(c4_prev_page);
    }
  }

  HOST_TO_SHARED_DEVICE(c4_indices, compressor);
  HOST_TO_SHARED_DEVICE(c128_indices, compressor);
  if (!is_paged) {
    HOST_TO_SHARED_DEVICE(c4_indices_bundle, compressor);
    HOST_TO_SHARED_DEVICE(c128_load_indices, compressor);
  } else {
    HOST_TO_SHARED_DEVICE(c4_indices_prev, compressor);
  }
}

// 仅本 TU，按 token 位置写 c4/c128 out loc。
// DCP (dcp_size>1): a compress-boundary token's chunk is owned by rank (chunk_id % dcp_size);
// non-owned chunks write -1 so fused_norm_rope_store_kernel skips the physical store -- mirrors
// PrepareStoreOutLoc's filter (dsa_attention_meta_builder.cpp:36-46) and MQA's PrepareOutLoc
// (deepseek_v4_mqa_builder.cpp:105,115). block_ids only ever covers this rank's local block
// share, so the owned chunk must be re-indexed to its local_chunk_idx before GetPhysicalChunkPos.
static void PrepareOutLoc(CompressorAttentionMeta& compressor, CompressorSharedAttentionMeta& compressor_shared,
                          std::shared_ptr<Context> context, int dcp_size, int dcp_rank) {
  auto& context_ = context;
  auto& c4_out_loc_tensor = compressor_shared.c4_out_loc_tensor;
  auto& c128_out_loc_tensor = compressor_shared.c128_out_loc_tensor;
  const bool do_dcp_filter = dcp_size > 1;

  for (const auto* req : compressor.dp_reqs) {
    const int extend_len = req->GetInputIdsLength();
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int prefix_len = seq_len - extend_len;
    const auto& block_ids = req->atb_kv_cache_base_blk_ids;
    for (int i = prefix_len; i < seq_len; ++i) {
      if ((i + 1) % kC4Ratio == 0) {
        const int chunk_id = i / kC4Ratio;
        if (do_dcp_filter && chunk_id % dcp_size != dcp_rank) {
          compressor.c4_out_loc_host.push_back(-1);
        } else {
          const int local_chunk_idx = do_dcp_filter ? chunk_id / dcp_size : chunk_id;
          compressor.c4_out_loc_host.push_back(
              GetPhysicalChunkPos(block_ids, local_chunk_idx, kC4Ratio, compressor_shared.block_token_num));
        }
      } else {
        compressor.c4_out_loc_host.push_back(-1);
      }
      if ((i + 1) % kC128Ratio == 0) {
        const int chunk_id = i / kC128Ratio;
        if (do_dcp_filter && chunk_id % dcp_size != dcp_rank) {
          compressor.c128_out_loc_host.push_back(-1);
        } else {
          const int local_chunk_idx = do_dcp_filter ? chunk_id / dcp_size : chunk_id;
          compressor.c128_out_loc_host.push_back(
              GetPhysicalChunkPos(block_ids, local_chunk_idx, kC128Ratio, compressor_shared.block_token_num));
        }
      } else {
        compressor.c128_out_loc_host.push_back(-1);
      }
    }
  }
  HOST_TO_SHARED_DEVICE(c4_out_loc, compressor);
  HOST_TO_SHARED_DEVICE(c128_out_loc, compressor);
}

void PrepareCompressor(const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id,
                       CompressorSharedAttentionMeta& compressor_shared, CompressorAttentionMeta& flash_compressor,
                       CompressorAttentionMeta* paged_compressor, std::shared_ptr<Context> context,
                       bool is_speculative_draft, int dcp_size, int dcp_rank, bool dp_grouping) {
  // Reset shared tensor offsets
  compressor_shared.c4_indices_tensor.shape = {0};
  compressor_shared.c128_indices_tensor.shape = {0};
  compressor_shared.c4_indices_bundle_tensor.shape = {0};
  compressor_shared.c128_load_indices_tensor.shape = {0};
  compressor_shared.c4_indices_prev_tensor.shape = {0};
  compressor_shared.seq_lens_tensor.shape = {0};
  compressor_shared.extend_lens_tensor.shape = {0};
  compressor_shared.c4_out_loc_tensor.shape = {0};
  compressor_shared.c128_out_loc_tensor.shape = {0};

  compressor_shared.c4_compress_plan_tensor.shape[2] = 0;
  compressor_shared.c4_write_plan_tensor.shape[2] = 0;
  compressor_shared.c128_compress_plan_tensor.shape[2] = 0;
  compressor_shared.c128_write_plan_tensor.shape[2] = 0;

  // Resolve state buffer base pointers once (block base is only known at runtime).
  if (__builtin_expect(!compressor_shared.layer_state_ptr_initialized, false)) {
    compressor_shared.layer_state_ptr_initialized = true;

    void** layer_c4_state_ptr = compressor_shared.layer_c4_state_ptr_tensor.GetPtr<void*>();
    void** layer_c4_indexer_state_ptr = compressor_shared.layer_c4_indexer_state_ptr_tensor.GetPtr<void*>();
    void** layer_c128_state_ptr = compressor_shared.layer_c128_state_ptr_tensor.GetPtr<void*>();
    uint8_t* const c4_state_ptr = compressor_shared.c4_state_buffer.GetPtr<uint8_t>();
    uint8_t* const c4_indexer_state_ptr = compressor_shared.c4_indexer_state_buffer.GetPtr<uint8_t>();
    uint8_t* const c128_state_ptr = compressor_shared.c128_state_buffer.GetPtr<uint8_t>();

    const int layer_num = static_cast<int>(compressor_shared.layer_c4_state_ptr_tensor.shape[0]);
    for (int layer_idx = 0; layer_idx < layer_num; ++layer_idx) {
      *layer_c4_state_ptr = c4_state_ptr + reinterpret_cast<size_t>(*layer_c4_state_ptr);
      *layer_c4_indexer_state_ptr = c4_indexer_state_ptr + reinterpret_cast<size_t>(*layer_c4_indexer_state_ptr);
      *layer_c128_state_ptr = c128_state_ptr + reinterpret_cast<size_t>(*layer_c128_state_ptr);
      ++layer_c4_state_ptr;
      ++layer_c4_indexer_state_ptr;
      ++layer_c128_state_ptr;
    }
  }

  // Slot allocation and eviction is managed by InflightResourceManager::ProcessScheduleOutput
  // in the preprocess thread. Here we only track which requests need tail index preparation
  // (first time seen in PrepareCompressor).
  // slot_resource_ is cached at registration time to avoid map lookup + RTTI on every step.
  auto* slot_resource = compressor_shared.slot_resource_;
  KLLM_CHECK_WITH_INFO(slot_resource,
                       "InflightResourceManager is not wired into PrepareCompressor. "
                       "Ensure RegisterInflightResources + SetInflightResourceManager are called "
                       "before worker threads start, and that ForwardingContext carries the reference.");

  // Build the set of currently active req_ids for this dp group from forward_reqs.
  // This is used both to prune stale entries from tail_prepared_req_ids_ and to find
  // new requests that need tail index preparation.  Using active_ids avoids acquiring
  // the slot_resource shared_mutex for each entry — ProcessScheduleOutput guarantees
  // that every req in executor_running_reqs already has a slot allocated.
  std::unordered_set<int64_t> active_ids;
  active_ids.reserve(forward_reqs.size());
  for (const auto& req : forward_reqs) {
    // Prefill is GLOBAL only under add-card CP (every rank compresses its own zigzag share of every
    // prefill request); other configs filter both prefill and decode by group.
    if (req.attn_dp_group_id == attn_dp_group_id || (dp_grouping && !IsPaged(req))) {
      active_ids.insert(req.req_id);
    }
  }

  // Prune stale tail-prepared entries.  An entry is stale only when its slot has been freed
  // (request finished or recomputed).  Two cases must be distinguished:
  //   1. Entry IS in active_ids → current batch, definitely not stale → keep.
  //   2. Entry NOT in active_ids but slot still EXISTS → belongs to another PP batch
  //      (max_pp_batch_num > 1 shares this CompressorSharedAttentionMeta across batches) → keep.
  //   3. Entry NOT in active_ids AND slot GONE → truly stale → erase.
  // Using active_ids for case 1 avoids a Has() call for the majority of entries in steady state.
  // Has() is only needed for case 2 entries (other-batch size ≈ (K-1)/K of total for K batches).
  auto& tail_prepared = compressor_shared.tail_prepared_req_ids_;
  for (auto it = tail_prepared.begin(); it != tail_prepared.end();) {
    if (active_ids.count(*it) || slot_resource->Has(*it)) {
      ++it;
    } else {
      it = tail_prepared.erase(it);
    }
  }

  // Build new_req_ids: active requests not yet in tail_prepared need tail index preparation.
  std::unordered_set<int64_t> new_req_ids;
  for (int64_t id : active_ids) {
    if (tail_prepared.insert(id).second) {
      new_req_ids.insert(id);
    }
  }

  // 草稿槽（MTP / DSpark）的层 compress_ratio == 0，不使用 compressor 的 c4/c128 state；
  // 其 prefix 是刚 prefill 完的 prompt（长度任意），不是 256 对齐的 cache 前缀，
  // tail-read 的前提不成立，只在主 forward 上执行。
  if (!is_speculative_draft) {
    PrepareTailIndices(forward_reqs, attn_dp_group_id, new_req_ids, compressor_shared, slot_resource, context,
                       dp_grouping);
  }

  // Reset per-batch state
  flash_compressor.Reset();
  if (paged_compressor) {
    paged_compressor->Reset();
  }

  // Categorise requests, accumulate dp_reqs / dp_tokens, and assert ordering.
  // Correctness of kv_score slicing in compressor.cpp depends on all !IsPaged requests
  // appearing before IsPaged requests within the same dp group (guaranteed by model_builder's
  // decode-descending sort: MTP decode token_num > 1 before std decode token_num == 1).
  bool seen_paged = false;
  for (const auto& req : forward_reqs) {
    const bool is_flash = !IsPaged(req);
    const bool group_match = req.attn_dp_group_id == attn_dp_group_id;
    // Prefill is GLOBAL only under add-card CP; other configs filter both prefill and decode by group.
    if (!dp_grouping && !group_match) {
      continue;
    }
    if (is_flash) {
      // add-card keeps prefill global, so a different group's flash may legitimately appear after
      // this group's paged under the group-major order; only THIS group's flash must precede its own
      // paged (kv_score slicing in compressor.cpp relies on that within-group ordering).
      KLLM_CHECK_WITH_INFO(!seen_paged || !group_match,
                           fmt::format("Compressor requires all flash (non-IsPaged) requests to appear before "
                                       "paged (IsPaged) requests in forward_reqs for a given dp group. "
                                       "Detected out-of-order request (req_id={}).",
                                       req.req_id));
      flash_compressor.dp_reqs.emplace_back(&req);
      flash_compressor.dp_tokens += req.GetInputIdsLength();
    } else if (group_match) {
      seen_paged = true;
      if (paged_compressor) {
        paged_compressor->dp_reqs.emplace_back(&req);
        paged_compressor->dp_tokens += req.GetInputIdsLength();
      }
    }
  }

  auto& context_ = context;
  auto& seq_lens_tensor = compressor_shared.seq_lens_tensor;
  auto& extend_lens_tensor = compressor_shared.extend_lens_tensor;

  if (!flash_compressor.dp_reqs.empty()) {
    PrepareIndices(flash_compressor, compressor_shared, /*is_paged=*/false, slot_resource, context);
    PrepareOutLoc(flash_compressor, compressor_shared, context, dcp_size, dcp_rank);
    for (const auto* req : flash_compressor.dp_reqs) {
      flash_compressor.seq_lens_host.push_back(static_cast<int>(req->forwarding_tokens->size()));
      flash_compressor.extend_lens_host.push_back(static_cast<int>(req->GetInputIdsLength()));
    }
    HOST_TO_SHARED_DEVICE(seq_lens, flash_compressor);
    HOST_TO_SHARED_DEVICE(extend_lens, flash_compressor);
    PreparePrefillPlan(flash_compressor.dp_reqs, compressor_shared, context);
  }

  if (paged_compressor && !paged_compressor->dp_reqs.empty()) {
    PrepareIndices(*paged_compressor, compressor_shared, /*is_paged=*/true, slot_resource, context);
    PrepareOutLoc(*paged_compressor, compressor_shared, context, dcp_size, dcp_rank);
    for (const auto* req : paged_compressor->dp_reqs) {
      paged_compressor->seq_lens_host.push_back(static_cast<int>(req->forwarding_tokens->size()));
    }
    HOST_TO_SHARED_DEVICE(seq_lens, (*paged_compressor));
  }
}

}  // namespace ksana_llm
