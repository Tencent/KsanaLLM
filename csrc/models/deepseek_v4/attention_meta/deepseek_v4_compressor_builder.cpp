/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_builder.h"

#include <fmt/core.h>
#include <unordered_set>

#include "configure/environment.h"
#include "device/device_utils.h"
#include "executor/inflight_resource.h"
#include "models/base/attention_meta/common.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

namespace {

static constexpr int kC4Ratio = 4;
static constexpr int kC128Ratio = 128;

// Whether the request is handled by the paged (decode) path.
// Mirrors CompressorMeta::GetForwardRequestType(): q_seq_len==1 with cached tokens.
inline bool IsPaged(const ForwardRequest& req) { return req.GetInputIdsLength() == 1 && req.kv_cached_token_num > 0; }

// Translate a global block index to the physical SWA block ID.
// Performs a linear search over swa_block_idx_offsets, which supports both contiguous and
// non-contiguous (sparse) SWA allocations.  The SWA window is at most kSwaSize/block_token_num
// blocks wide (typically 2-4 entries), so linear search is always O(1) in practice.
// Returns -1 when global_block_idx is absent from swa_block_idx_offsets (no physical SWA
// allocation for that FA block — callers must skip rather than write garbage).
int MapGlobalBlockToSwa(const std::vector<int>& swa_block_ids, const std::vector<size_t>& swa_block_idx_offsets,
                        int global_block_idx) {
  for (size_t i = 0; i < swa_block_idx_offsets.size(); ++i) {
    if (static_cast<int>(swa_block_idx_offsets[i]) == global_block_idx) {
      return swa_block_ids[i];
    }
  }
  return -1;
}

// Convert a logical token position to its physical cache position.
inline int GetPhysicalTokenPos(const std::vector<int32_t>& block_ids, int token_pos, int compress_ratio,
                               int block_token_num) {
  return token_pos < 0 ? -1
                       : block_ids[token_pos / block_token_num] * (block_token_num / compress_ratio) +
                             (token_pos / compress_ratio) % (block_token_num / compress_ratio);
}

inline int GetSubSlotId(int token_num, int compress_ratio, int c4_slot_num, int c128_slot_num) {
  if (compress_ratio == kC4Ratio) {
    return (token_num - 1) / kC4Ratio % c4_slot_num;
  } else {
    return (token_num - 1) / kC128Ratio % c128_slot_num;
  }
}

inline int GetC4PrevSlotId(int slot_id, int c4_slot_num) { return (slot_id + c4_slot_num - 1) % c4_slot_num; }

inline int GetPageIndex(int slot_id, int sub_slot, int compress_ratio, int c4_slot_num, int c128_slot_num,
                        int c4_layer_num_on_node, int c128_layer_num_on_node) {
  if (compress_ratio == kC4Ratio) {
    return (slot_id * c4_slot_num + sub_slot) * c4_layer_num_on_node;
  } else {
    return (slot_id * c128_slot_num + sub_slot) * c128_layer_num_on_node;
  }
}

void PreparePrefillPlan(const std::vector<const ForwardRequest*>& dp_reqs,
                        CompressorSharedAttentionMeta& compressor_shared) {
  // Refer to
  // 3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/deepseek_v4/plan.cuh
  size_t c4_compress_num = 0, c4_write_num = 0;
  size_t c128_compress_num = 0, c128_write_num = 0;
  for (const auto* req : dp_reqs) {
    const int extend_len = req->GetInputIdsLength();
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int prefix_len = seq_len - extend_len;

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

    // [PD-DUMP] compressor 压缩计划：prefix 命中时 c4/c128 都只压缩 [prefix_len, seq_len)。
    // 关注 prefix_len 是否 128 对齐（block=256），以及 c128 跳过的前缀块数（prefix_len/128）。
    KLLM_LOG_DEBUG << "[PD-DUMP][compressor-plan] req=" << req->req_id << " seq_len=" << seq_len
                  << " extend_len=" << extend_len << " prefix_len=" << prefix_len
                  << " prefix_len%128=" << (prefix_len % kC128Ratio)
                  << " c4_compress_delta=" << (seq_len / kC4Ratio - prefix_len / kC4Ratio)
                  << " c128_compress_delta=" << (seq_len / kC128Ratio - prefix_len / kC128Ratio)
                  << " c128_skipped_prefix_chunks=" << (prefix_len / kC128Ratio);
  }
  compressor_shared.c4_compress_plan_tensor.shape[0] = c4_compress_num;
  compressor_shared.c4_write_plan_tensor.shape[0] = c4_write_num;
  compressor_shared.c128_compress_plan_tensor.shape[0] = c128_compress_num;
  compressor_shared.c128_write_plan_tensor.shape[0] = c128_write_num;
}

void PrepareTailIndices(const std::vector<ForwardRequest>& reqs, const std::unordered_set<int64_t>& new_req_ids,
                        CompressorSharedAttentionMeta& compressor_shared, CompressorSlotResource* slot_resource,
                        std::shared_ptr<Context> context) {
  if (compressor_shared.tail_read_block_tensor.shape.empty()) {
    return;
  }

  std::vector<int> tail_read_block_host;
  std::vector<int> tail_target_indices_host;

  for (const auto& req : reqs) {
    if (req.attn_dp_group_id != compressor_shared.attn_dp_group_id) continue;
    if (new_req_ids.find(req.req_id) == new_req_ids.end()) continue;
    // pd_v2: PD 交接请求（kv_from_remote）的 c4 / c4-indexer state 已由 Prefill 整
    // slot RDMA 直传到其 slot，不能再用 SWA tail 的历史 kv_score 重建覆盖。跳过
    // tail-READ 索引生成即可让该请求首步不触发 CopyTailToState（后续 step 因
    // new_req_ids 机制本就不再进入此分支）。注意：此处仅跳过 tail-READ；下方
    // 第二个循环的 tail-WRITE 仍对本请求照常执行（承载真实 SWA KV 写入），不得跳过。
    if (req.kv_from_remote) continue;

    const int seq_len = static_cast<int>(req.forwarding_tokens->size());
    const int extend_len = static_cast<int>(req.GetInputIdsLength());
    const int prefix_len = seq_len - extend_len;
    if (prefix_len > 0) {
      KLLM_CHECK_WITH_INFO(prefix_len % compressor_shared.block_token_num == 0,
                           "CompressorSharedAttentionMeta requires prefix_len to be a multiple of block_token_num");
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
    if (req.attn_dp_group_id != compressor_shared.attn_dp_group_id) continue;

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

void PrepareIndices(CompressorAttentionMeta& compressor, CompressorSharedAttentionMeta& compressor_shared,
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

void PrepareOutLoc(CompressorAttentionMeta& compressor, CompressorSharedAttentionMeta& compressor_shared,
                   std::shared_ptr<Context> context) {
  auto& context_ = context;
  auto& c4_out_loc_tensor = compressor_shared.c4_out_loc_tensor;
  auto& c128_out_loc_tensor = compressor_shared.c128_out_loc_tensor;

  for (const auto* req : compressor.dp_reqs) {
    const int extend_len = req->GetInputIdsLength();
    const int seq_len = static_cast<int>(req->forwarding_tokens->size());
    const int prefix_len = seq_len - extend_len;
    const auto& block_ids = req->atb_kv_cache_base_blk_ids[compressor_shared.attn_dp_rank_id];
    for (int i = prefix_len; i < seq_len; ++i) {
      if ((i + 1) % kC4Ratio == 0) {
        compressor.c4_out_loc_host.push_back(
            GetPhysicalTokenPos(block_ids, i, kC4Ratio, compressor_shared.block_token_num));
      } else {
        compressor.c4_out_loc_host.push_back(-1);
      }
      if ((i + 1) % kC128Ratio == 0) {
        compressor.c128_out_loc_host.push_back(
            GetPhysicalTokenPos(block_ids, i, kC128Ratio, compressor_shared.block_token_num));
      } else {
        compressor.c128_out_loc_host.push_back(-1);
      }
    }
  }
  HOST_TO_SHARED_DEVICE(c4_out_loc, compressor);
  HOST_TO_SHARED_DEVICE(c128_out_loc, compressor);
}

}  // namespace

void PrepareCompressor(const std::vector<ForwardRequest>& forward_reqs,
                       CompressorSharedAttentionMeta& compressor_shared, CompressorAttentionMeta& flash_compressor,
                       CompressorAttentionMeta& paged_compressor, std::shared_ptr<Context> context) {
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

    for (int layer_idx = 0; layer_idx < compressor_shared.layer_num_on_node; ++layer_idx) {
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
  if (!slot_resource) {
    KLLM_CHECK_WITH_INFO(false,
                         "InflightResourceManager is not wired into PrepareCompressor. "
                         "Ensure RegisterInflightResources + SetInflightResourceManager are called "
                         "before worker threads start, and that ForwardingContext carries the reference.");
  }

  // Build the set of currently active req_ids for this dp group from forward_reqs.
  // This is used both to prune stale entries from tail_prepared_req_ids_ and to find
  // new requests that need tail index preparation.  Using active_ids avoids acquiring
  // the slot_resource shared_mutex for each entry — ProcessScheduleOutput guarantees
  // that every req in executor_running_reqs already has a slot allocated.
  std::unordered_set<int64_t> active_ids;
  active_ids.reserve(forward_reqs.size());
  for (const auto& req : forward_reqs) {
    if (req.attn_dp_group_id == compressor_shared.attn_dp_group_id) {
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

  PrepareTailIndices(forward_reqs, new_req_ids, compressor_shared, slot_resource, context);

  // Reset per-batch state
  flash_compressor.Reset();
  paged_compressor.Reset();

  // Categorise requests, accumulate dp_reqs / dp_tokens, and assert ordering.
  // Correctness of kv_score slicing in compressor.cpp depends on all !IsPaged requests
  // appearing before IsPaged requests within the same dp group (guaranteed by model_builder's
  // decode-descending sort: MTP decode token_num > 1 before std decode token_num == 1).
  bool seen_paged = false;
  for (const auto& req : forward_reqs) {
    if (req.attn_dp_group_id != compressor_shared.attn_dp_group_id) continue;
    if (!IsPaged(req)) {
      KLLM_CHECK_WITH_INFO(!seen_paged,
                           fmt::format("Compressor requires all flash (non-IsPaged) requests to appear before "
                                       "paged (IsPaged) requests in forward_reqs for a given dp group. "
                                       "Detected out-of-order request (req_id={}).",
                                       req.req_id));
      flash_compressor.dp_reqs.emplace_back(&req);
      flash_compressor.dp_tokens += req.GetInputIdsLength();
    } else {
      seen_paged = true;
      paged_compressor.dp_reqs.emplace_back(&req);
      paged_compressor.dp_tokens += req.GetInputIdsLength();
    }
  }

  auto& context_ = context;
  auto& seq_lens_tensor = compressor_shared.seq_lens_tensor;
  auto& extend_lens_tensor = compressor_shared.extend_lens_tensor;

  if (!flash_compressor.dp_reqs.empty()) {
    PrepareIndices(flash_compressor, compressor_shared, /*is_paged=*/false, slot_resource, context);
    PrepareOutLoc(flash_compressor, compressor_shared, context);
    for (const auto* req : flash_compressor.dp_reqs) {
      flash_compressor.seq_lens_host.push_back(static_cast<int>(req->forwarding_tokens->size()));
      flash_compressor.extend_lens_host.push_back(static_cast<int>(req->GetInputIdsLength()));
    }
    HOST_TO_SHARED_DEVICE(seq_lens, flash_compressor);
    HOST_TO_SHARED_DEVICE(extend_lens, flash_compressor);
    PreparePrefillPlan(flash_compressor.dp_reqs, compressor_shared);
  }

  if (!paged_compressor.dp_reqs.empty()) {
    PrepareIndices(paged_compressor, compressor_shared, /*is_paged=*/true, slot_resource, context);
    PrepareOutLoc(paged_compressor, compressor_shared, context);
    for (const auto* req : paged_compressor.dp_reqs) {
      paged_compressor.seq_lens_host.push_back(static_cast<int>(req->forwarding_tokens->size()));
    }
    HOST_TO_SHARED_DEVICE(seq_lens, paged_compressor);
  }
}

}  // namespace ksana_llm
