/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Kunlun decode indexer for GLM kpool.
// Each new token on a long sequence is scattered into the tail ring. A token
// that closes a pool is also compressed into the page. Sequences that still
// keep every token (pool count <= index_topk / pool_size) publish 0..len-1, but
// they still run the tail/assemble/scatter maintenance first: a later step that
// crosses the threshold ranks that history, so it must be current. Longer ones
// rank compressed pools; a closed pool is stored at
// physical_block * rows_per_block + pool_in_block.

#include "layers/paged_sparse_mla_indexer_layer.h"

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "cache_manager/cache_layout/glm5_int8_kv.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/kunlun/kpool_query_rotate.h"
#include "layers/kunlun/kunlun_kernel_check.h"
#include "layers/position_encoding.h"

namespace xpukernel = xpytorch::xpu::api;

namespace ksana_llm {

namespace {

size_t AlignUp(size_t bytes) {
  constexpr size_t kAlign = 256;
  return (bytes + kAlign - 1) & ~(kAlign - 1);
}

Status Upload(const void* host, void* device, size_t bytes) {
  if (bytes == 0) {
    return Status();
  }
  if (xpu_memcpy(device, host, bytes, XPU_HOST_TO_DEVICE) != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer upload failed");
  }
  return Status();
}

struct KpoolScratch {
  uint8_t* base{nullptr};
  size_t cap{0};
};

// One region per call site. Regions are process-static and grow-only, so a
// region never moves once it has reached its high-water mark. The size-keyed
// map this replaces had the tail write path keying on slot_capacity while
// publishing and the fallback keyed on batch, which put two call sites with
// different meanings on one region whenever the numbers were equal.
enum class KpoolRegion : size_t { kTailWrite, kPublish, kFallback, kCount };

KpoolScratch& ScratchFor(KpoolRegion region) {
  // Per thread: ForwardRankedVerify is reachable from the MTP draft forward, which shares no lock with the main
  // forward (see sparse_mla_attention_layer.cpp's threading contract).
  thread_local KpoolScratch regions[static_cast<size_t>(KpoolRegion::kCount)];
  return regions[static_cast<size_t>(region)];
}

KpoolScratch& TailWriteScratch() { return ScratchFor(KpoolRegion::kTailWrite); }
KpoolScratch& PublishScratch() { return ScratchFor(KpoolRegion::kPublish); }
KpoolScratch& FallbackScratch() { return ScratchFor(KpoolRegion::kFallback); }

// Grow these regions without ever releasing the old block. A region is shared by
// every batch bucket and a bucket that grows later runs while an earlier bucket's
// captured graph still replays against the old base, so freeing it would leave
// replay reading freed memory (the fallback path below is reachable for DSA
// models without the GLM5 kpool decode metadata). Retired blocks are kept until
// process exit, so the number of grows is what bounds that memory.
Status ReserveScratchRetiring(KpoolScratch& scratch, size_t bytes, void* stream) {
  thread_local std::vector<void*> retired;
  if (scratch.cap >= bytes) {
    return Status();
  }
  const size_t previous_cap = scratch.cap;
  if (scratch.base != nullptr) {
    if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun scratch grow could not drain its stream");
    }
    retired.push_back(scratch.base);
    scratch.base = nullptr;
    scratch.cap = 0;
  }
  // The need grows with the batch and with the packed history length (max_pool and
  // max_seq both walk up as a request decodes), so exact-size allocation would
  // retire a whole block every few tokens and never release any of them. Grow
  // geometrically instead: still grow-only, O(log) allocations, at most 2x the
  // final size held.
  const size_t alloc = std::max(bytes, previous_cap * 2);
  if (xpu_malloc(reinterpret_cast<void**>(&scratch.base), alloc) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun scratch allocation failed");
  }
  scratch.cap = alloc;
  return Status();
}

uint8_t* Take(uint8_t*& cursor, size_t bytes) {
  uint8_t* out = cursor;
  cursor += AlignUp(bytes);
  return out;
}

// Scratch region sizes. Kept in one place so the layout and the grow decision
// read from the same numbers.
struct ScratchSizes {
  size_t tail_bytes = 0;
  size_t assemble_i64 = 0;
  size_t scatter_i64 = 0;
  size_t score_loc_bytes = 0;
  size_t logit_bytes = 0;
  size_t logit_tmp_bytes = 0;
  size_t weight_bytes = 0;
  size_t gathered_bytes = 0;
  size_t rotated_bytes = 0;
  size_t index_bytes = 0;
  size_t page_bytes = 0;
  size_t cu_bytes = 0;
  size_t lod_bytes = 0;
  size_t visible_bytes = 0;
  size_t packed_index_bytes = 0;
  size_t total = 0;
};

ScratchSizes ComputeScratchSizes(int batch, int max_pool, int max_seq, int n_pools, int n_scatter, int n_score,
                                 int slot_capacity, int kernel_stride, int n_heads, int head_dim, int tail_elems) {
  ScratchSizes s;
  const int score_stride = std::max(std::max(max_pool, 1), kernel_stride);
  const int page_stride = std::max((max_seq + 63) / 64, 1);
  s.tail_bytes = static_cast<size_t>(slot_capacity) * static_cast<size_t>(tail_elems) * sizeof(bfloat16);
  s.assemble_i64 = static_cast<size_t>(std::max(n_pools, 1)) * 3 * sizeof(int64_t);
  s.scatter_i64 = static_cast<size_t>(std::max(n_scatter, 1)) * 2 * sizeof(int64_t);
  s.score_loc_bytes = static_cast<size_t>(std::max(n_score, 1)) * sizeof(int64_t);
  s.logit_bytes = static_cast<size_t>(batch) * score_stride * sizeof(float);
  s.logit_tmp_bytes = static_cast<size_t>(std::max(max_pool, 1)) * sizeof(float);
  s.weight_bytes = static_cast<size_t>(batch) * n_heads * sizeof(float);
  s.gathered_bytes = static_cast<size_t>(std::max(n_score, 1)) * head_dim * sizeof(bfloat16);
  s.rotated_bytes = static_cast<size_t>(batch) * n_heads * head_dim * sizeof(bfloat16);
  s.index_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
  s.page_bytes = static_cast<size_t>(batch) * page_stride * sizeof(int32_t);
  s.cu_bytes = static_cast<size_t>(batch + 1) * sizeof(int32_t);
  s.lod_bytes = 4 * sizeof(int32_t);
  s.visible_bytes = KpoolVisibleRowDataElements(batch) * sizeof(int32_t);
  // Only out_stride == block_topk * ratio + ratio - 1 was observed to work: 2051
  // succeeds, 2112 returns rc=1, so a wide output row is published from a packed
  // row via one device copy2d.
  s.packed_index_bytes = static_cast<size_t>(batch) * kernel_stride * sizeof(int32_t);
  s.total = AlignUp(s.tail_bytes) * 2 + AlignUp(s.assemble_i64) + AlignUp(s.scatter_i64) + AlignUp(s.score_loc_bytes) +
            AlignUp(s.logit_bytes) + AlignUp(s.logit_tmp_bytes) + AlignUp(s.weight_bytes) + AlignUp(s.gathered_bytes) +
            AlignUp(s.rotated_bytes) + AlignUp(s.index_bytes) * 6 + AlignUp(s.page_bytes) + AlignUp(s.cu_bytes) +
            AlignUp(s.lod_bytes) + AlignUp(s.visible_bytes) + AlignUp(s.packed_index_bytes) + 256;
  return s;
}

// One row writes n_write consecutive tail slots starting at dst.
struct TailUpdate {
  int32_t req;
  int32_t dst;
  int32_t src;
  int32_t n_write;
};

// A closed pool: pool_size-1 tokens come from the tail, the last from the chunk.
struct PoolWrite {
  int32_t req;
  int32_t n_from_tail;
  int32_t src;
  int32_t base;
  int32_t loc;
};

// Scatter first, then assemble. A token that closes a pool is still copied into
// the tail so the ring matches a step that writes that position on its own.
Status ApplyKpoolWrites(xpukernel::Context* xpu_ctx, baidu::xpu::api::Context* xdnn_ctx,
                        const bfloat16* chunk_k, const bfloat16* chunk_score, const float* ape, bfloat16* cache,
                        bfloat16* tail_k, bfloat16* tail_score, const std::vector<TailUpdate>& scatters,
                        const std::vector<PoolWrite>& assembles, int slot_capacity, int stride_req, int tail_elems,
                        int tail_size, int chunk_rows, int64_t buf_rows, void* stream) {
  const int n_scatter = static_cast<int>(scatters.size());
  const int n_pools = static_cast<int>(assembles.size());
  if (n_scatter == 0 && n_pools == 0) {
    return Status();
  }
  const bool compact_tail = (stride_req == tail_elems);
  const size_t tail_bytes = static_cast<size_t>(slot_capacity) * static_cast<size_t>(tail_elems) * sizeof(bfloat16);
  const size_t pack_bytes = compact_tail ? 0 : tail_bytes;
  const size_t save_bytes = (n_pools > 0) ? tail_bytes : 0;
  const size_t assemble_i64 = static_cast<size_t>(std::max(n_pools, 1)) * 3 * sizeof(int64_t);
  const size_t scatter_i64 = static_cast<size_t>(std::max(n_scatter, 1)) * 2 * sizeof(int64_t);
  const int n_index = std::max(std::max(n_scatter, n_pools), 1);
  const size_t index_bytes = static_cast<size_t>(n_index) * sizeof(int32_t);
  const size_t bytes = AlignUp(pack_bytes) * 2 + AlignUp(save_bytes) * 2 + AlignUp(assemble_i64) +
                       AlignUp(scatter_i64) + AlignUp(index_bytes) * 4;
  KpoolScratch& scratch = TailWriteScratch();
  STATUS_CHECK_RETURN(ReserveScratchRetiring(scratch, bytes, stream));
  uint8_t* cursor = scratch.base;
  auto* pack_k = compact_tail ? tail_k : reinterpret_cast<bfloat16*>(Take(cursor, pack_bytes));
  auto* pack_score = compact_tail ? tail_score : reinterpret_cast<bfloat16*>(Take(cursor, pack_bytes));
  auto* saved_k = reinterpret_cast<bfloat16*>(Take(cursor, save_bytes));
  auto* saved_score = reinterpret_cast<bfloat16*>(Take(cursor, save_bytes));
  auto* req64 = reinterpret_cast<int64_t*>(Take(cursor, assemble_i64));
  auto* src64 = req64 + std::max(n_pools, 1);
  auto* loc64 = src64 + std::max(n_pools, 1);
  auto* scatter_req64 = reinterpret_cast<int64_t*>(Take(cursor, scatter_i64));
  auto* scatter_src64 = scatter_req64 + std::max(n_scatter, 1);
  auto* assemble_n32 = reinterpret_cast<int32_t*>(Take(cursor, index_bytes));
  auto* assemble_base32 = reinterpret_cast<int32_t*>(Take(cursor, index_bytes));
  auto* scatter_dst32 = reinterpret_cast<int32_t*>(Take(cursor, index_bytes));
  auto* scatter_n32 = reinterpret_cast<int32_t*>(Take(cursor, index_bytes));

  if (!compact_tail) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, tail_k, pack_k, slot_capacity, stride_req, tail_elems, tail_elems),
        "paged indexer pack tail k"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, tail_score, pack_score, slot_capacity, stride_req, tail_elems, tail_elems),
        "paged indexer pack tail score"));
  }
  if (n_scatter > 0) {
    std::vector<int64_t> req_host(n_scatter), src_host(n_scatter);
    std::vector<int32_t> dst_host(n_scatter), n_host(n_scatter);
    for (int i = 0; i < n_scatter; ++i) {
      req_host[i] = scatters[i].req;
      src_host[i] = scatters[i].src;
      dst_host[i] = scatters[i].dst;
      n_host[i] = scatters[i].n_write;
    }
    STATUS_CHECK_RETURN(Upload(req_host.data(), scatter_req64, req_host.size() * sizeof(int64_t)));
    STATUS_CHECK_RETURN(Upload(src_host.data(), scatter_src64, src_host.size() * sizeof(int64_t)));
    STATUS_CHECK_RETURN(Upload(dst_host.data(), scatter_dst32, dst_host.size() * sizeof(int32_t)));
    STATUS_CHECK_RETURN(Upload(n_host.data(), scatter_n32, n_host.size() * sizeof(int32_t)));
    STATUS_CHECK_RETURN(CheckKernel(XpuKpoolScatterTailUpdates(xdnn_ctx, chunk_k, chunk_score, pack_k, pack_score,
                                                               scatter_req64, scatter_dst32, scatter_src64,
                                                               scatter_n32, n_scatter, slot_capacity, tail_size,
                                                               chunk_rows),
                                    "paged indexer scatter tail"));
  }
  if (n_pools > 0) {
    const int64_t pack_elems = static_cast<int64_t>(slot_capacity) * tail_elems;
    STATUS_CHECK_RETURN(CheckKernel(XpuCopy<bfloat16>(xpu_ctx, pack_k, saved_k, pack_elems),
                                    "paged indexer save tail k"));
    STATUS_CHECK_RETURN(CheckKernel(XpuCopy<bfloat16>(xpu_ctx, pack_score, saved_score, pack_elems),
                                    "paged indexer save tail score"));
    std::vector<int64_t> req_host(n_pools), src_host(n_pools), loc_host(n_pools);
    std::vector<int32_t> n_host(n_pools), base_host(n_pools);
    for (int i = 0; i < n_pools; ++i) {
      req_host[i] = assembles[i].req;
      src_host[i] = assembles[i].src;
      loc_host[i] = assembles[i].loc;
      n_host[i] = assembles[i].n_from_tail;
      base_host[i] = assembles[i].base;
    }
    STATUS_CHECK_RETURN(Upload(req_host.data(), req64, req_host.size() * sizeof(int64_t)));
    STATUS_CHECK_RETURN(Upload(src_host.data(), src64, src_host.size() * sizeof(int64_t)));
    STATUS_CHECK_RETURN(Upload(loc_host.data(), loc64, loc_host.size() * sizeof(int64_t)));
    STATUS_CHECK_RETURN(Upload(n_host.data(), assemble_n32, n_host.size() * sizeof(int32_t)));
    STATUS_CHECK_RETURN(Upload(base_host.data(), assemble_base32, base_host.size() * sizeof(int32_t)));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuKpoolAssembleCompressWrite(xdnn_ctx, cache, chunk_k, chunk_score, pack_k, pack_score, ape, req64,
                                      assemble_n32, src64, assemble_base32, loc64, n_pools, slot_capacity, tail_size,
                                      chunk_rows, buf_rows),
        "paged indexer assemble"));
    STATUS_CHECK_RETURN(CheckKernel(XpuCopy<bfloat16>(xpu_ctx, saved_k, pack_k, pack_elems),
                                    "paged indexer restore tail k"));
    STATUS_CHECK_RETURN(CheckKernel(XpuCopy<bfloat16>(xpu_ctx, saved_score, pack_score, pack_elems),
                                    "paged indexer restore tail score"));
  }
  if (!compact_tail) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, pack_k, tail_k, slot_capacity, tail_elems, stride_req, tail_elems),
        "paged indexer unpack tail k"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, pack_score, tail_score, slot_capacity, tail_elems, stride_req, tail_elems),
        "paged indexer unpack tail score"));
  }
  return Status();
}

}  // namespace

Status PagedSparseMlaIndexerLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                        std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  if (inter_data_type_ != DataType::TYPE_BF16) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer requires bf16");
  }
  if (parameters.size() < 21) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer Init expects 21 parameters");
  }

  int param_idx = 0;
  n_heads_ = std::any_cast<int>(parameters[param_idx++]);
  head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  rope_head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  index_topk_ = std::any_cast<int>(parameters[param_idx++]);
  if (index_topk_ != 512 && index_topk_ != 1024 && index_topk_ != 2048) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer requires index_topk in {512, 1024, 2048}");
  }
  block_size_ = std::any_cast<int>(parameters[param_idx++]);
  const int quant_block_size = std::any_cast<int>(parameters[param_idx++]);
  if (quant_block_size != 128) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer requires quant_block_size == 128");
  }
  if (n_heads_ <= 0 || n_heads_ % 16 != 0 || head_dim_ <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer requires n_heads to be a positive multiple of 16");
  }
  if (rope_head_dim_ < 0 || rope_head_dim_ > head_dim_ || (rope_head_dim_ % 2) != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer rope_head_dim must be an even slice of head_dim");
  }
  if (rope_head_dim_ > 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer RoPE is not implemented");
  }

  n_heads_inv_sqrt_ = 1.0f / std::sqrt(static_cast<float>(n_heads_));
  softmax_scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));

  const PositionEncoding position_encoding = std::any_cast<PositionEncoding>(parameters[param_idx++]);
  if (position_encoding != PositionEncoding::ROPE && position_encoding != PositionEncoding::NO_ROPE) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer only supports ROPE/NO_ROPE");
  }
  param_idx++;  // rope_theta
  param_idx++;  // cos/sin cache, unused while rope_head_dim is 0
  const auto rope_scaling = std::any_cast<RoPEScalingFactor>(parameters[param_idx++]);
  if (rope_scaling.type != "yarn" && rope_scaling.type != "default") {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer only supports yarn/default rope scaling");
  }
  max_batch_size_ = std::any_cast<int>(parameters[param_idx++]);
  max_seq_len_ = std::any_cast<int>(parameters[param_idx++]);
  layer_index_ = std::any_cast<int>(parameters[param_idx++]);
  layer_num_ = std::any_cast<int>(parameters[param_idx++]);
  is_neox_ = !std::any_cast<bool>(parameters[param_idx++]);
  scale_ue8m0_ = (std::any_cast<std::string>(parameters[param_idx++]) == "ue8m0");

  compress_ratio_ = static_cast<size_t>(std::any_cast<uint32_t>(parameters[param_idx++]));
  if (compress_ratio_ != 1 && compress_ratio_ != 2 && compress_ratio_ != 4) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer requires compress_ratio in {1, 2, 4}");
  }
  hierarchical_mode_ = std::any_cast<int>(parameters[param_idx++]);
  hierarchical_topk_blocks_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  hierarchical_block_size_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  if (hierarchical_mode_ != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer hierarchical top-k is not implemented");
  }
  max_decode_tokens_per_req_ = std::any_cast<int>(parameters[param_idx++]);
  // Config invariant: checked once here so neither forward path re-checks it.
  if (max_decode_tokens_per_req_ < 1) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer decode token count must be positive");
  }

  use_kpool_ = (index_topk_ == 2048 && compress_ratio_ == 4);
  if (!use_kpool_) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer currently implements the GLM kpool path");
  }
  if (block_size_ != 64) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer kpool requires block_size == 64");
  }
  if (head_dim_ != 128) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer kpool requires index head dim 128");
  }
  page_bits_ = __builtin_ctz(block_size_);
  block_stride_ = static_cast<int>(runtime_config.attn_backend_config.block_size);
  max_seq_len_ /= static_cast<int>(compress_ratio_);
  visible_identity_pages_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kKpoolVisiblePageCount});
  STATUS_CHECK_RETURN(CheckKernel(XpuInitKpoolVisiblePageTable(visible_identity_pages_.GetPtr<int32_t>()),
                                  "paged kpool identity page table"));
  return CheckKernel(kunlun_kpool::InitHadamardMatrix(), "paged kpool hadamard");
}

size_t PagedSparseMlaIndexerLayer::GetWorkspaceSize() { return 0; }

// Uniform multi-token bucket. Tokens of request b occupy rows [b * N, (b + 1) * N).
namespace {

// What the shared validation derives. Both entry points use these values, so the
// checks and the derivation live together instead of being written twice.
struct PagedIndexerChecked {
  const bfloat16* bias{nullptr};
  bfloat16* tail_k{nullptr};
  bfloat16* tail_score{nullptr};
  bfloat16* cache{nullptr};
  int out_cols{0};
  int tail_size{0};
  int stride_req{0};
  int tail_elems{0};
  int slot_capacity{0};
  int rows_per_block{0};
  int64_t num_blocks{0};
};

// Shared parameter validation for the two entry points of this layer. Only the
// checks that produce no value live here: the bias pointer, the cache pointer
// triples, the tail stride and the cache geometry stay at each call site because
// their results feed that entry point's derived values.
Status CheckPagedIndexerCommon(const PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams& p, int rows, int head_dim,
                               int index_topk, int pool_size, int block_stride, int64_t ptr_index,
                               int max_decode_tokens, Tensor* output, PagedIndexerChecked* c) {
  if (p.q->dtype != DataType::TYPE_BF16 || p.k->dtype != DataType::TYPE_BF16) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer q and k must be bf16");
  }
  if (p.k_norm_weight == nullptr || p.k_norm_weight->dtype != DataType::TYPE_BF16 ||
      p.k_norm_weight->shape[0] != static_cast<size_t>(head_dim)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer k norm weight must be bf16 [head_dim]");
  }
  if (p.gate_score == nullptr || p.gate_score->dtype != DataType::TYPE_BF16 ||
      p.gate_score->shape[0] != static_cast<size_t>(rows) || static_cast<int>(p.gate_score->shape[1]) != head_dim) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer gate score must be bf16 [tokens, head_dim]");
  }
  if (p.index_kpool_compress_ape == nullptr || p.index_kpool_compress_ape->dtype != DataType::TYPE_FP32 ||
      static_cast<int>(p.index_kpool_compress_ape->shape[0]) != pool_size ||
      static_cast<int>(p.index_kpool_compress_ape->shape[1]) != head_dim) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer ape must be fp32 [pool_size, head_dim]");
  }
  // Callers may reach this before their own pointer-presence check, so the two
  // tables this helper dereferences are validated here.
  if (p.layer_kpool_state_ptr == nullptr || p.layer_kv_cache_ptr == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer is missing its tail or cache");
  }
  if (p.layer_kpool_state_ptr->location != MemoryLocation::LOCATION_HOST ||
      p.layer_kv_cache_ptr->location != MemoryLocation::LOCATION_HOST ||
      static_cast<int64_t>(p.layer_kpool_state_ptr->shape[0]) <= ptr_index + 1 ||
      static_cast<int64_t>(p.layer_kv_cache_ptr->shape[0]) <= ptr_index) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer pointer tables are invalid");
  }
  c->bias = nullptr;
  if (p.k_norm_bias != nullptr && p.k_norm_bias->GetElementNumber() != 0) {
    if (p.k_norm_bias->dtype != DataType::TYPE_BF16 || p.k_norm_bias->shape[0] != static_cast<size_t>(head_dim)) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer k norm bias must be bf16 [head_dim]");
    }
    c->bias = p.k_norm_bias->GetPtr<bfloat16>();
  }
  c->out_cols = index_topk + pool_size - 1;
  if (output->GetTotalBytes() < static_cast<size_t>(rows) * c->out_cols * sizeof(int32_t)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer topk output is too small");
  }
  if (p.kpool_state_buffer == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer is missing its tail or cache");
  }
  c->tail_k = reinterpret_cast<bfloat16*>(p.layer_kpool_state_ptr->GetPtr<int64_t>()[ptr_index]);
  c->tail_score = reinterpret_cast<bfloat16*>(p.layer_kpool_state_ptr->GetPtr<int64_t>()[ptr_index + 1]);
  c->cache = reinterpret_cast<bfloat16*>(p.layer_kv_cache_ptr->GetPtr<int64_t>()[ptr_index]);
  if (c->tail_k == nullptr || c->tail_score == nullptr || c->cache == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer cache pointer is null");
  }
  c->tail_size = pool_size - 1 + max_decode_tokens;
  c->stride_req = static_cast<int>(p.kpool_state_buffer->shape[1] / sizeof(bfloat16));
  c->tail_elems = c->tail_size * head_dim;
  if (c->stride_req < c->tail_elems) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer state stride is smaller than the tail ring");
  }
  c->slot_capacity = static_cast<int>(p.kpool_state_buffer->shape[0]);
  // A physical DSA cache block holds every layer's region, so this layer's next
  // block starts block_stride bytes later, while the pooled cache rows are
  // bf16 [head_dim] wide.
  const int row_bytes = head_dim * static_cast<int>(sizeof(bfloat16));
  c->rows_per_block = row_bytes > 0 ? static_cast<int>(block_stride / row_bytes) : 0;
  c->num_blocks = p.layer_kv_cache_ptr->GetPtr<int64_t>()[0];
  if (c->slot_capacity <= 0 || c->num_blocks <= 0 || c->rows_per_block <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer cache geometry is empty");
  }
  return Status();
}

// What the multi-token write plan derives on the host before any device work:
// one tail update per token and one pool assemble per completed pool.
struct WritePlanSteps {
  std::vector<TailUpdate> scatters;
  std::vector<PoolWrite> assembles;
  std::vector<int32_t> token_seq;
};

// This path publishes the all-visible table only. A row whose attended set
// exceeds index_topk + pool_size - 1 needs the ranked selection, which the
// multi-token write plan does not implement. Reject before the cache and the tail
// are modified: publishing a truncated identity table returns success while
// silently dropping history.
Status BuildWritePlanSteps(const PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams& p, int batch, int num_tokens,
                           int pool_size, int loc_stride, int slot_capacity, int index_topk, int total,
                           WritePlanSteps* out) {
  const int max_visible = index_topk + pool_size - 1;
  out->token_seq.assign(static_cast<size_t>(total), 0);
  out->scatters.reserve(static_cast<size_t>(total));
  for (int b = 0; b < batch; ++b) {
    const int req = p.kpool_write_req_host[b];
    const int start = p.kpool_write_start_host[b];
    if (req < 0 || req >= slot_capacity || start < 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer write plan slot or start is invalid");
    }
    const int base_pool = start / pool_size;
    for (int t = 0; t < num_tokens; ++t) {
      const int pos = start + t;
      const int src = b * num_tokens + t;
      if (pos + 1 > max_visible) {
        return Status(RET_INVALID_ARGUMENT,
                      "Kunlun paged indexer multi-token write plan does not implement the ranked topk path");
      }
      out->token_seq[static_cast<size_t>(src)] = pos + 1;
      out->scatters.push_back(TailUpdate{req, pos, src, 1});
      if (pos % pool_size != pool_size - 1) {
        continue;
      }
      const int col = pos / pool_size - base_pool;
      if (col < 0 || col >= loc_stride) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer write plan pool column is out of range");
      }
      const int32_t loc = p.kpool_write_loc_host[static_cast<size_t>(b) * loc_stride + col];
      if (loc < 0) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer write plan is missing a pool location");
      }
      out->assembles.push_back(PoolWrite{req, pool_size - 1, src, (pos / pool_size) * pool_size, loc});
    }
  }
  return Status();
}

}  // namespace

// Publish the all-visible index table: pack the per-row visible lengths, upload them and run
// the vendor expand kernel into `output`. The decode plan and the multi-token write plan do the
// same thing and differ only in where the lengths and the caller workspace come from, so the
// sequence lives here instead of being written twice.
Status PublishVisibleIndices(xdnn::Context* xdnn_ctx, void* stream, Tensor* output, int32_t* lengths_dev,
                             std::vector<int32_t>& row_lengths, const int32_t* identity_pages, int rows,
                             int buffer_stride, int out_cols) {
  struct VisibleScratch {
    void* base{nullptr};
    size_t cap{0};
  };
  thread_local VisibleScratch vis_scratch;
  const size_t need = XpuKpoolVisibleIndicesWorkspaceSize(static_cast<size_t>(rows), buffer_stride);
  if (need > vis_scratch.cap) {
    if (vis_scratch.base != nullptr) {
      if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
        return Status(RET_RUNTIME_FAILED, "Kunlun paged indexer visible index scratch wait failed");
      }
      xpu_free(vis_scratch.base);
      vis_scratch.base = nullptr;
      vis_scratch.cap = 0;
    }
    if (xpu_malloc(&vis_scratch.base, need) != 0) {
      return Status(RET_OUT_OF_DEVICE_MEMORY, "Kunlun paged indexer visible indices allocation failed");
    }
    vis_scratch.cap = need;
  }
  PackKpoolVisibleRowData(&row_lengths);
  STATUS_CHECK_RETURN(Upload(row_lengths.data(), lengths_dev, row_lengths.size() * sizeof(int32_t)));
  if (XpuKpoolVisibleIndices(xdnn_ctx, output->GetPtr<int32_t>(), lengths_dev, identity_pages, rows, buffer_stride,
                             vis_scratch.base, vis_scratch.cap) != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer visible indices failed");
  }
  output->dtype = DataType::TYPE_INT32;
  if (output->shape.size() < 2 || static_cast<int>(output->shape[1]) < out_cols) {
    output->shape = {static_cast<size_t>(rows), static_cast<size_t>(out_cols)};
  } else {
    output->shape[0] = static_cast<size_t>(rows);
  }
  return Status();
}

Status ForwardKpoolWritePlan(const PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams& p, Tensor* output,
                             void* stream, Context* context, int n_heads, int head_dim, int index_topk, int pool_size,
                             int block_token_num, int block_stride, int layer_index, int max_decode_tokens,
                             const int32_t* identity_pages) {
  const KpoolWritePlan& plan = *p.kpool_write_plan;
  if (plan.req.shape.size() != 1 || plan.write_start.shape.size() != 1 || plan.write_loc.shape.size() != 2) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer write plan rank is wrong");
  }
  const int batch = static_cast<int>(plan.req.shape[0]);
  const int total = static_cast<int>(p.q->shape[0]);
  if (batch <= 0 || total <= 0 || total % batch != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer write plan batch does not divide the tokens");
  }
  const int num_tokens = total / batch;
  const int loc_stride = static_cast<int>(plan.write_loc.shape[1]);
  if (static_cast<int>(plan.write_start.shape[0]) != batch || static_cast<int>(plan.write_loc.shape[0]) != batch ||
      loc_stride <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer write plan shape is wrong");
  }
  if (p.q->shape.size() != 3 || p.k->shape.size() != 2 || p.k->shape[0] != static_cast<size_t>(total) ||
      static_cast<int>(p.q->shape[1]) != n_heads || static_cast<int>(p.q->shape[2]) != head_dim ||
      static_cast<int>(p.k->shape[1]) != head_dim) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer write plan expects bf16 q and k");
  }
  PagedIndexerChecked ck;
  if (block_token_num <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer cache geometry is empty");
  }
  STATUS_CHECK_RETURN(CheckPagedIndexerCommon(p, total, head_dim, index_topk, pool_size, block_stride,
                                              1 + static_cast<int64_t>(layer_index) * 2, max_decode_tokens,
                                              output, &ck));
  const bfloat16* bias = ck.bias;
  const int out_cols = ck.out_cols;
  const int tail_size = ck.tail_size;
  const int stride_req = ck.stride_req;
  const int tail_elems = ck.tail_elems;
  const int slot_capacity = ck.slot_capacity;
  const int rows_per_block = ck.rows_per_block;
  const int64_t num_blocks = ck.num_blocks;
  auto* tail_k_dev = ck.tail_k;
  auto* tail_score_dev = ck.tail_score;
  auto* cache_dev = ck.cache;
  if (xpu_wait(context->device->GetH2DStream().Get()) != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer write plan sync failed");
  }
  // The builder keeps the host plan; the device copy is only read for its shapes.
  if (p.kpool_write_req_host == nullptr || p.kpool_write_start_host == nullptr || p.kpool_write_loc_host == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer write plan host is missing");
  }
  // The three host arrays are bare pointers, so their lengths travel with them:
  // the device plan's shapes cannot prove the host copies cover these rows.
  const size_t loc_rows = static_cast<size_t>(batch) * static_cast<size_t>(loc_stride);
  if (p.kpool_write_req_host_count < static_cast<size_t>(batch) ||
      p.kpool_write_start_host_count < static_cast<size_t>(batch) || p.kpool_write_loc_host_count < loc_rows) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer write plan host is shorter than batch x loc stride");
  }

  auto* xpu_ctx = static_cast<xpukernel::Context*>(context->device->ext->GetXpuKernelContext(stream));
  auto* xdnn_ctx = static_cast<baidu::xpu::api::Context*>(context->device->ext->GetXdnnContext(stream));
  auto* k = const_cast<bfloat16*>(p.k->GetPtr<bfloat16>());
  STATUS_CHECK_RETURN(CheckKernel(XpuLayerNorm<bfloat16, bfloat16>(xpu_ctx, k, k, total, head_dim, p.k_norm_eps,
                                                                   p.k_norm_weight->GetPtr<bfloat16>(), bias, nullptr,
                                                                   nullptr),
                                  "paged indexer layernorm"));

  WritePlanSteps steps;
  STATUS_CHECK_RETURN(BuildWritePlanSteps(p, batch, num_tokens, pool_size, loc_stride, slot_capacity, index_topk, total,
                                          &steps));
  const auto& scatters = steps.scatters;
  const auto& assembles = steps.assembles;
  auto& token_seq = steps.token_seq;  // PackKpoolVisibleRowData rewrites the lengths in place
  STATUS_CHECK_RETURN(ApplyKpoolWrites(xpu_ctx, xdnn_ctx, k, p.gate_score->GetPtr<bfloat16>(),
                                       p.index_kpool_compress_ape->GetPtr<float>(), cache_dev, tail_k_dev,
                                       tail_score_dev, scatters, assembles, slot_capacity, stride_req, tail_elems,
                                       tail_size, total, num_blocks * rows_per_block, stream));

  const int block_topk = std::max(index_topk / pool_size, 1);
  const int kernel_stride = block_topk * pool_size + pool_size - 1;
  const int buffer_stride = (output->shape.size() >= 2 && static_cast<int>(output->shape[1]) >= kernel_stride)
                                ? static_cast<int>(output->shape[1])
                                : kernel_stride;
  KpoolScratch& vscratch = PublishScratch();
  if (Glm5Int8KvEnabled()) {
    if (p.block_table == nullptr || p.block_table->dtype != TYPE_INT32 || p.block_table->shape.size() != 2 ||
        static_cast<int>(p.block_table->shape[0]) < batch || static_cast<int>(p.block_table->shape[1]) <= 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer int8 write plan requires a valid block table");
    }
    const int table_cols = static_cast<int>(p.block_table->shape[1]);
    const bool wide_row = buffer_stride != kernel_stride;
    std::vector<int32_t> lengths_host(static_cast<size_t>(total));
    std::vector<int32_t> tails_host(static_cast<size_t>(total));
    std::vector<int32_t> cu_host(static_cast<size_t>(batch) + 1);
    for (int r = 0; r < total; ++r) {
      lengths_host[static_cast<size_t>(r)] = token_seq[static_cast<size_t>(r)] / pool_size;
      tails_host[static_cast<size_t>(r)] = token_seq[static_cast<size_t>(r)] % pool_size;
    }
    for (int b = 0; b <= batch; ++b) {
      cu_host[static_cast<size_t>(b)] = b * num_tokens;
    }
    const size_t lens_bytes = static_cast<size_t>(total) * sizeof(int32_t);
    const size_t cu_bytes = static_cast<size_t>(batch + 1) * sizeof(int32_t);
    const size_t score_bytes = static_cast<size_t>(total) * static_cast<size_t>(kernel_stride) * sizeof(float);
    const size_t packed_bytes =
        wide_row ? static_cast<size_t>(total) * static_cast<size_t>(kernel_stride) * sizeof(int32_t) : 0;
    STATUS_CHECK_RETURN(ReserveScratchRetiring(
        vscratch, 2 * AlignUp(lens_bytes) + AlignUp(cu_bytes) + AlignUp(score_bytes) + AlignUp(packed_bytes),
        stream));
    uint8_t* cur = vscratch.base;
    auto* lengths_dev = reinterpret_cast<int32_t*>(Take(cur, lens_bytes));
    auto* tails_dev = reinterpret_cast<int32_t*>(Take(cur, lens_bytes));
    auto* cu_dev = reinterpret_cast<int32_t*>(Take(cur, cu_bytes));
    // score_pad is never read by XpuFastTopkTransformExpand here because all rows are unranked
    // (lengths_host[r] <= block_topk), so it masks strictly by row lengths without touching scores.
    auto* score_pad = reinterpret_cast<float*>(Take(cur, score_bytes));
    auto* packed_indices = wide_row ? reinterpret_cast<int32_t*>(Take(cur, packed_bytes)) : nullptr;
    auto xpu_stream = static_cast<XPUStream>(stream);
    if (xpu_memcpy_async(lengths_dev, lengths_host.data(), lens_bytes, XPU_HOST_TO_DEVICE, xpu_stream) != 0 ||
        xpu_memcpy_async(tails_dev, tails_host.data(), lens_bytes, XPU_HOST_TO_DEVICE, xpu_stream) != 0 ||
        xpu_memcpy_async(cu_dev, cu_host.data(), cu_bytes, XPU_HOST_TO_DEVICE, xpu_stream) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun paged indexer int8 write plan upload failed");
    }
    const bool fold_slots = p.fold_int8_slots && wide_row;
    if (wide_row && !fold_slots) {
      STATUS_CHECK_RETURN(CheckKernel(
          xdnn::constant<int32_t>(xdnn_ctx, output->GetPtr<int32_t>(), static_cast<int64_t>(total) * buffer_stride, -1),
          "paged write plan int8 output clear"));
    }
    int32_t* index_dst = wide_row ? packed_indices : output->GetPtr<int32_t>();
    STATUS_CHECK_RETURN(CheckKernel(
        XpuFastTopkTransformExpand(xdnn_ctx, score_pad, lengths_dev, tails_dev, p.block_table->GetPtr<int32_t>(),
                                   index_dst, total, batch, kernel_stride, table_cols, kernel_stride,
                                   cu_host.data(), cu_dev, block_topk, pool_size, block_token_num),
        "paged write plan int8 physical slots"));
    if (fold_slots) {
      STATUS_CHECK_RETURN(CheckKernel(
          XpuGlm5Int8FoldSlots(stream, packed_indices, output->GetPtr<int32_t>(), total, kernel_stride, buffer_stride,
                               Glm5Int8NumSlots(ck.num_blocks, block_token_num)),
          "paged write plan int8 fold"));
    } else if (wide_row) {
      STATUS_CHECK_RETURN(CheckKernel(
          XpuCopy2d<int32_t>(xpu_ctx, packed_indices, output->GetPtr<int32_t>(), total, kernel_stride, buffer_stride,
                             kernel_stride),
          "paged write plan int8 index pack"));
    }
    output->dtype = DataType::TYPE_INT32;
    if (output->shape.size() < 2 || static_cast<int>(output->shape[1]) < out_cols) {
      output->shape = {static_cast<size_t>(total), static_cast<size_t>(out_cols)};
    } else {
      output->shape[0] = static_cast<size_t>(total);
    }
    return Status();
  }
  const size_t index_bytes = KpoolVisibleRowDataElements(total) * sizeof(int32_t);
  STATUS_CHECK_RETURN(ReserveScratchRetiring(vscratch, index_bytes, stream));
  auto* lengths = reinterpret_cast<int32_t*>(vscratch.base);
  STATUS_CHECK_RETURN(PublishVisibleIndices(xdnn_ctx, stream, output, lengths, token_seq, identity_pages, total,
                                            buffer_stride, out_cols));
  return Status();
}

namespace {

// What one paged decode step derives from the module's host metas before it
// touches the device: the stride geometry, the pool counts, and the two device
// plan lists the kernels consume.
struct PagedIndexerStepPlan {
  int pools_per_block{0};
  int block_topk{0};
  int kernel_stride{0};
  int buffer_stride{0};
  int max_pool{0};
  int max_seq{0};
  bool long_path{false};
  int n_score{0};
  int n_pools{0};
  int n_scatter{0};
  std::vector<int32_t> assemble_req;
  std::vector<int32_t> assemble_n_tail;
  std::vector<int32_t> assemble_src;
  std::vector<int32_t> assemble_base;
  std::vector<int32_t> assemble_loc;
  std::vector<int32_t> scatter_req;
  std::vector<int32_t> scatter_dst;
  std::vector<int32_t> scatter_src;
  std::vector<int32_t> scatter_nwrite;
  std::vector<int32_t> pool_counts;
  std::vector<int32_t> score_locs;
};

Status BuildPagedIndexerStepPlan(const PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams& p, Tensor* output,
                                 int batch, int pool_size, int table_cols, int slot_capacity, int rows_per_block,
                                 int index_topk, int block_size, PagedIndexerStepPlan* plan) {
  const int32_t* state_indices = p.kpool_state_indices_host;
  const int32_t* seq_lens = p.kpool_seq_lens_host;
  const int32_t* block_table = p.block_table_host;
  plan->pools_per_block = std::max(block_size / pool_size, 1);
  plan->block_topk = std::max(index_topk / pool_size, 1);
  const int pools_per_block = plan->pools_per_block;
  const int block_topk = plan->block_topk;
  plan->kernel_stride = block_topk * pool_size + pool_size - 1;
  const int kernel_stride = plan->kernel_stride;
  const int buffer_stride = (output->shape.size() >= 2 && static_cast<int>(output->shape[1]) >= kernel_stride)
                                ? static_cast<int>(output->shape[1])
                                : kernel_stride;
  plan->buffer_stride = buffer_stride;
  int& max_pool = plan->max_pool;
  int& max_seq = plan->max_seq;
  for (int row = 0; row < batch; ++row) {
    if (seq_lens[row] <= 0 || state_indices[row] < 0 || state_indices[row] >= slot_capacity) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer seq len or state index is invalid");
    }
    max_pool = std::max(max_pool, seq_lens[row] / pool_size);
    max_seq = std::max(max_seq, seq_lens[row]);
  }
  // Ranked path starts once the pool count exceeds block_topk. The visible path
  // still needs n_score, because the scratch buffer stays sized for the ranked
  // path: growing it on the first ranked step would free memory that the
  // previous step's async tail writes may still touch. Only the per-pool
  // location list is ranked-only.
  const bool long_path = max_pool > plan->block_topk;
  plan->long_path = long_path;
  int& n_score = plan->n_score;

  auto cache_loc = [&](int row, int pool_id, int32_t* loc) -> Status {
    const int page = pool_id / pools_per_block;
    if (page < 0 || page >= table_cols) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer pool is outside the block table");
    }
    const int32_t blk = block_table[static_cast<size_t>(row) * table_cols + page];
    if (blk < 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer block id is negative");
    }
    *loc = blk * rows_per_block + pool_id % pools_per_block;
    return Status();
  };


  auto& assemble_req = plan->assemble_req;
  auto& assemble_n_tail = plan->assemble_n_tail;
  auto& assemble_src = plan->assemble_src;
  auto& assemble_base = plan->assemble_base;
  auto& assemble_loc = plan->assemble_loc;
  auto& scatter_req = plan->scatter_req;
  auto& scatter_dst = plan->scatter_dst;
  auto& scatter_src = plan->scatter_src;
  auto& scatter_nwrite = plan->scatter_nwrite;
  auto& pool_counts = plan->pool_counts;
  auto& score_locs = plan->score_locs;
  pool_counts.assign(batch, 0);
  for (int row = 0; row < batch; ++row) {
    const int seq_len = seq_lens[row];
    const int pool_len = seq_len / pool_size;
    pool_counts[row] = pool_len;
    n_score += pool_len;
    if (long_path) {
      for (int group = 0; group < pool_len; ++group) {
        int32_t loc = 0;
        STATUS_CHECK_RETURN(cache_loc(row, group, &loc));
        score_locs.push_back(loc);
      }
    }
    const int pos = seq_len - 1;
    if (pos % pool_size == pool_size - 1) {
      int32_t loc = 0;
      STATUS_CHECK_RETURN(cache_loc(row, pos / pool_size, &loc));
      assemble_req.push_back(state_indices[row]);
      assemble_n_tail.push_back(pool_size - 1);
      assemble_src.push_back(row);
      assemble_base.push_back((pos / pool_size) * pool_size);
      assemble_loc.push_back(loc);
    } else {
      scatter_req.push_back(state_indices[row]);
      scatter_dst.push_back(pos);
      scatter_src.push_back(row);
      scatter_nwrite.push_back(1);
    }
  }
  plan->n_pools = static_cast<int>(assemble_req.size());
  plan->n_scatter = static_cast<int>(scatter_req.size());
  return Status();
}

// xsglang klx_get_topk_paged_bfp16 scores every target-verify query in one
// dsa_paged_mqa_logits. A full decode Forward per draft token repeats the tail
// pack, gather and topk once per query per DSA layer.
Status ForwardRankedVerify(const PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams& p, Tensor* output,
                           const PagedIndexerChecked& checked, void* stream, xpukernel::Context* xpu_ctx,
                           baidu::xpu::api::Context* xdnn_ctx, int batch, int q_len, int n_heads, int head_dim,
                           int index_topk, int pool_size, int block_tokens, float weight_scale) {
  const int tokens = batch * q_len;
  const int pools_per_block = block_tokens / pool_size;
  const auto& metas = *p.kunlun_verify_meta;
  if (pools_per_block <= 0 || block_tokens % pool_size != 0 || metas.empty()) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify pool geometry is invalid");
  }
  if (p.block_table == nullptr || p.block_table->dtype != TYPE_INT32 || p.block_table->shape.size() != 2 ||
      static_cast<int>(p.block_table->shape[0]) < batch) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify block table is invalid");
  }
  const auto& pack = metas[0];
  const int tail_size = checked.tail_size;
  const int slot_capacity = checked.slot_capacity;
  if (pack.tail_k.shape.size() != 3 || pack.tail_k.shape[0] != static_cast<size_t>(slot_capacity) ||
      pack.tail_k.shape[1] != static_cast<size_t>(tail_size) || pack.tail_k.shape[2] != 128 ||
      pack.tail_score.shape != pack.tail_k.shape || pack.table.shape.size() != 2 ||
      pack.meta_host.GetElementNumber() != static_cast<size_t>(4 * batch + 2)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify metadata shape is invalid");
  }
  const int64_t capacity_pools = static_cast<int64_t>(pack.gathered.shape[1]);
  const int table_cols = static_cast<int>(p.block_table->shape[1]);
  const int packed_cols = index_topk + pool_size - 1;
  const int out_stride = static_cast<int>(output->shape[1]);
  if (capacity_pools <= 0 || out_stride < packed_cols || table_cols <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify output or block table is too small");
  }

  thread_local std::vector<int32_t> lens_host;
  thread_local std::vector<int32_t> tails_host;
  thread_local std::vector<int32_t> cu_host;
  lens_host.resize(static_cast<size_t>(tokens));
  tails_host.resize(static_cast<size_t>(tokens));
  cu_host.resize(static_cast<size_t>(batch + 1));
  int max_pool = 0;
  for (int t = 0; t < q_len; ++t) {
    const auto& query = metas[static_cast<size_t>(t)];
    if (query.meta_host.GetElementNumber() != pack.meta_host.GetElementNumber() ||
        query.params.GetElementNumber() != static_cast<size_t>(3 * batch) ||
        query.seq_lens.GetElementNumber() != static_cast<size_t>(batch)) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify query metadata does not match the batch");
    }
    const int32_t* host = query.meta_host.GetPtr<int32_t>();
    for (int b = 0; b < batch; ++b) {
      const int row = b * q_len + t;
      const int pools = host[b];
      const int tail = host[batch + b];
      if (pools < 0 || pools > capacity_pools || tail < 0 || tail >= pool_size) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify pool length is invalid");
      }
      lens_host[static_cast<size_t>(row)] = pools;
      tails_host[static_cast<size_t>(row)] = tail;
      max_pool = std::max(max_pool, pools);
    }
  }
  if (max_pool <= 0 || static_cast<int64_t>(max_pool) > static_cast<int64_t>(table_cols) * pools_per_block) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify pool length exceeds its block table");
  }
  for (int b = 0; b <= batch; ++b) cu_host[static_cast<size_t>(b)] = b * q_len;

  const int max_closed = (q_len + pool_size - 1) / pool_size;
  const size_t q_bytes = static_cast<size_t>(tokens) * n_heads * head_dim * sizeof(bfloat16);
  const size_t norm_bytes = static_cast<size_t>(tokens) * head_dim * sizeof(bfloat16);
  const size_t weight_bytes = static_cast<size_t>(tokens) * n_heads * sizeof(float);
  const size_t logit_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(max_pool) * sizeof(float);
  const size_t index_bytes = static_cast<size_t>(tokens) * packed_cols * sizeof(int32_t);
  const size_t table_bytes = static_cast<size_t>(tokens) * table_cols * sizeof(int32_t);
  const size_t lens_bytes = static_cast<size_t>(tokens) * sizeof(int32_t);
  const size_t cu_bytes = static_cast<size_t>(batch + 1) * sizeof(int32_t);
  const size_t req_bytes = static_cast<size_t>(batch) * sizeof(int64_t);
  const size_t start_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
  const size_t loc_bytes = static_cast<size_t>(batch) * static_cast<size_t>(max_closed) * sizeof(int64_t);
  const size_t gate_bytes = static_cast<size_t>(tokens) * sizeof(int64_t);
  thread_local KpoolScratch scratch;
  STATUS_CHECK_RETURN(ReserveScratchRetiring(
      scratch,
      AlignUp(norm_bytes) + AlignUp(q_bytes) + AlignUp(weight_bytes) + AlignUp(logit_bytes) + AlignUp(index_bytes) +
          AlignUp(table_bytes),
      stream));
  uint8_t* cursor = scratch.base;
  auto* norm_k = reinterpret_cast<bfloat16*>(Take(cursor, norm_bytes));
  auto* rot_q = reinterpret_cast<bfloat16*>(Take(cursor, q_bytes));
  auto* scaled_w = reinterpret_cast<float*>(Take(cursor, weight_bytes));
  auto* logits = reinterpret_cast<float*>(Take(cursor, logit_bytes));
  auto* packed = reinterpret_cast<int32_t*>(Take(cursor, index_bytes));
  auto* table_rep = reinterpret_cast<int32_t*>(Take(cursor, table_bytes));

  // Share the invariant H2D verify metadata across all 12 DSA layers of the same step.
  struct RankedVerifyUploadCache {
    int q_len{0};
    int rows_per_block{0};
    std::vector<int32_t> lens;
    std::vector<int32_t> tails;
    std::vector<int64_t> req;
    std::vector<int32_t> start;
    std::vector<int64_t> loc;
    KpoolScratch dev;
  };
  thread_local RankedVerifyUploadCache rcache;
  STATUS_CHECK_RETURN(ReserveScratchRetiring(
      rcache.dev,
      2 * AlignUp(lens_bytes) + AlignUp(cu_bytes) + AlignUp(req_bytes) + 2 * AlignUp(start_bytes) +
          AlignUp(loc_bytes) + AlignUp(gate_bytes),
      stream));
  uint8_t* mcur = rcache.dev.base;
  auto* lens_dev = reinterpret_cast<int32_t*>(Take(mcur, lens_bytes));
  auto* tails_dev = reinterpret_cast<int32_t*>(Take(mcur, lens_bytes));
  auto* cu_dev = reinterpret_cast<int32_t*>(Take(mcur, cu_bytes));
  auto* req_dev = reinterpret_cast<int64_t*>(Take(mcur, req_bytes));
  auto* start_dev = reinterpret_cast<int32_t*>(Take(mcur, start_bytes));
  auto* logical_dev = reinterpret_cast<int32_t*>(Take(mcur, start_bytes));
  auto* loc_dev = reinterpret_cast<int64_t*>(Take(mcur, loc_bytes));
  auto* cache_gate_dev = reinterpret_cast<int64_t*>(Take(mcur, gate_bytes));

  STATUS_CHECK_RETURN(CheckKernel(XpuLayerNorm<bfloat16, bfloat16>(
                                      xpu_ctx, p.k->GetPtr<bfloat16>(), norm_k, tokens, head_dim, p.k_norm_eps,
                                      p.k_norm_weight->GetPtr<bfloat16>(), checked.bias, nullptr, nullptr),
                                  "ranked verify K layernorm"));
  STATUS_CHECK_RETURN(CheckKernel(
      kunlun_kpool::RotateQueriesOut(xdnn_ctx, p.q->GetPtr<bfloat16>(), rot_q, static_cast<int64_t>(tokens) * n_heads),
      "ranked verify hadamard"));
  STATUS_CHECK_RETURN(CheckKernel(XpuMulScalar<float>(xpu_ctx, p.weights->GetPtr<float>(), scaled_w, weight_scale,
                                                     static_cast<int64_t>(tokens) * n_heads),
                                  "ranked verify weight scale"));

  const int tail_elems = checked.tail_elems;
  const bool compact_tail = (checked.stride_req == tail_elems);
  auto* pack_k = compact_tail ? checked.tail_k : pack.tail_k.GetPtr<bfloat16>();
  auto* pack_score = compact_tail ? checked.tail_score : pack.tail_score.GetPtr<bfloat16>();
  if (!compact_tail) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, checked.tail_k, pack_k, slot_capacity, checked.stride_req, tail_elems, tail_elems),
        "ranked verify tail key pack"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, checked.tail_score, pack_score, slot_capacity, checked.stride_req, tail_elems,
                            tail_elems),
        "ranked verify tail score pack"));
  }
  if (p.kpool_write_req_host == nullptr || p.kpool_write_start_host == nullptr || p.block_table_host == nullptr ||
      p.kpool_write_req_host_count < static_cast<size_t>(batch) ||
      p.kpool_write_start_host_count < static_cast<size_t>(batch) ||
      p.block_table_host_count < static_cast<size_t>(batch) * static_cast<size_t>(table_cols)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify write plan host is missing");
  }
  thread_local std::vector<int64_t> req_host;
  thread_local std::vector<int32_t> start_host;
  thread_local std::vector<int32_t> logical_host;
  thread_local std::vector<int64_t> loc_host;
  thread_local std::vector<int64_t> cache_gate_host;
  req_host.resize(static_cast<size_t>(batch));
  start_host.resize(static_cast<size_t>(batch));
  logical_host.resize(static_cast<size_t>(batch));
  loc_host.assign(static_cast<size_t>(batch) * static_cast<size_t>(max_closed), 0);
  cache_gate_host.assign(static_cast<size_t>(tokens), 1);
  for (int b = 0; b < batch; ++b) {
    const int32_t start = p.kpool_write_start_host[b];
    if (start < 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify write start is negative");
    }
    req_host[static_cast<size_t>(b)] = p.kpool_write_req_host[b];
    start_host[static_cast<size_t>(b)] = start;
    const int32_t base_pool = start / pool_size;
    logical_host[static_cast<size_t>(b)] = base_pool * pool_size;
    const int n_pool = (start + q_len) / pool_size - base_pool;
    for (int closed = 0; closed < n_pool; ++closed) {
      const int pool_id = base_pool + closed;
      const int page = pool_id / pools_per_block;
      if (page < 0 || page >= table_cols) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify closed pool is outside the block table");
      }
      const int32_t blk = p.block_table_host[static_cast<size_t>(b) * table_cols + page];
      if (blk < 0) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify block id is negative");
      }
      loc_host[static_cast<size_t>(b) * max_closed + closed] =
          static_cast<int64_t>(blk) * checked.rows_per_block + pool_id % pools_per_block;
    }
  }
  auto xpu_stream = static_cast<XPUStream>(stream);
  const bool cache_hit =
      (rcache.q_len == q_len && rcache.rows_per_block == checked.rows_per_block && rcache.lens == lens_host &&
       rcache.tails == tails_host && rcache.req == req_host && rcache.start == start_host && rcache.loc == loc_host);
  if (!cache_hit) {
    if (xpu_memcpy_async(req_dev, req_host.data(), req_bytes, XPU_HOST_TO_DEVICE, xpu_stream) != 0 ||
        xpu_memcpy_async(start_dev, start_host.data(), start_bytes, XPU_HOST_TO_DEVICE, xpu_stream) != 0 ||
        xpu_memcpy_async(logical_dev, logical_host.data(), start_bytes, XPU_HOST_TO_DEVICE, xpu_stream) != 0 ||
        xpu_memcpy_async(loc_dev, loc_host.data(), loc_bytes, XPU_HOST_TO_DEVICE, xpu_stream) != 0 ||
        xpu_memcpy_async(cache_gate_dev, cache_gate_host.data(), gate_bytes, XPU_HOST_TO_DEVICE, xpu_stream) != 0 ||
        xpu_memcpy_async(lens_dev, lens_host.data(), lens_bytes, XPU_HOST_TO_DEVICE, xpu_stream) != 0 ||
        xpu_memcpy_async(tails_dev, tails_host.data(), lens_bytes, XPU_HOST_TO_DEVICE, xpu_stream) != 0 ||
        xpu_memcpy_async(cu_dev, cu_host.data(), cu_bytes, XPU_HOST_TO_DEVICE, xpu_stream) != 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify metadata upload failed");
    }
    rcache.q_len = q_len;
    rcache.rows_per_block = checked.rows_per_block;
    rcache.lens = lens_host;
    rcache.tails = tails_host;
    rcache.req = req_host;
    rcache.start = start_host;
    rcache.loc = loc_host;
  }
  const int64_t cache_rows = checked.num_blocks * checked.rows_per_block;
  STATUS_CHECK_RETURN(
      CheckKernel(XpuKpoolWriteTailCompress<bfloat16>(
                      xdnn_ctx, checked.cache, pack_k, pack_score, norm_k, p.gate_score->GetPtr<bfloat16>(),
                      p.index_kpool_compress_ape->GetPtr<float>(), req_dev, start_dev, logical_dev, loc_dev,
                      cache_gate_dev, batch, slot_capacity, tail_size, q_len, max_closed, cache_rows),
                  "ranked verify kpool write"));
  if (!compact_tail) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, pack_k, checked.tail_k, slot_capacity, tail_elems, checked.stride_req, tail_elems),
        "ranked verify tail key unpack"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, pack_score, checked.tail_score, slot_capacity, tail_elems, checked.stride_req,
                            tail_elems),
        "ranked verify tail score unpack"));
  }

  const auto* src_table = p.block_table->GetPtr<int32_t>();
  for (int t = 0; t < q_len; ++t) {
    STATUS_CHECK_RETURN(
        CheckKernel(XpuCopy2d<int32_t>(xpu_ctx, src_table, table_rep + static_cast<int64_t>(t) * table_cols, batch,
                                       table_cols, static_cast<int64_t>(q_len) * table_cols, table_cols),
                    "ranked verify block table replicate"));
  }
  const int64_t k_stride = static_cast<int64_t>(checked.rows_per_block) * head_dim;
  STATUS_CHECK_RETURN(
      CheckKernel(XpuDsaPagedMqaLogits<bfloat16>(xdnn_ctx, rot_q, scaled_w, checked.cache, logits, tokens, max_pool,
                                                n_heads, head_dim, pools_per_block, table_cols, k_stride,
                                                /*clean_logits=*/false, lens_host.data(), lens_dev, table_rep, nullptr,
                                                nullptr, tokens),
                  "ranked verify paged MQA"));

  const int32_t* page_table = nullptr;
  int64_t src_stride = 0;
  if (Glm5Int8KvEnabled()) {
    page_table = src_table;
    src_stride = table_cols;
  } else if (pack.pages.shape.size() >= 2) {
    page_table = pack.pages.GetPtr<int32_t>();
    src_stride = static_cast<int64_t>(pack.pages.shape[1]);
  }
  if (page_table == nullptr || src_stride <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify expand page table is missing");
  }
  STATUS_CHECK_RETURN(
      CheckKernel(XpuFastTopkTransformExpand(xdnn_ctx, logits, lens_dev, tails_dev, page_table, packed, tokens, batch,
                                            max_pool, src_stride, packed_cols, cu_host.data(), cu_dev,
                                            index_topk / pool_size, pool_size, 64),
                  "ranked verify topk expand"));
  if (p.fold_int8_slots && out_stride > packed_cols) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuGlm5Int8FoldSlots(stream, packed, output->GetPtr<int32_t>(), tokens, packed_cols, out_stride,
                             Glm5Int8NumSlots(checked.num_blocks, block_tokens)),
        "ranked verify index fold"));
  } else {
    STATUS_CHECK_RETURN(CheckKernel(xdnn::constant<int32_t>(xdnn_ctx, output->GetPtr<int32_t>(),
                                                           static_cast<int64_t>(tokens) * out_stride, -1),
                                    "ranked verify output clear"));
    STATUS_CHECK_RETURN(CheckKernel(XpuCopy2d<int32_t>(xpu_ctx, packed, output->GetPtr<int32_t>(), tokens, packed_cols,
                                                      out_stride, packed_cols),
                                    "ranked verify index publish"));
  }
  output->shape[0] = static_cast<size_t>(tokens);
  output->dtype = TYPE_INT32;
  return Status();
}

}  // namespace

Status PagedSparseMlaIndexerLayer::Forward(const PagedSparseMlaIndexerParams& p, Tensor* output,
                                           const LayerExecContext& exec_ctx) {
  if (output == nullptr || p.q == nullptr || p.k == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer is missing q, k, or output");
  }
  if (p.kpool_write_plan != nullptr) {
    const auto& plan = *p.kpool_write_plan;
    const size_t batch = plan.req.shape[0];
    const size_t tokens = p.q->shape[0];
    if (batch == 0 || tokens % batch != 0 || p.kpool_write_start_host_count < batch) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer chain metadata does not cover its tokens");
    }
    const size_t q_len = tokens / batch;
    bool ranked = false;
    for (size_t b = 0; b < batch; ++b) {
      ranked |= p.kpool_write_start_host[b] + q_len > static_cast<size_t>(index_topk_ + compress_ratio_ - 1);
    }
    if (ranked) {
      // Each causal query owns an address-stable input plan prepared before LayerForward.
      // Reuse pure decode without uploading into the dynamically laid-out fallback scratch.
      if (p.kunlun_verify_meta == nullptr || p.kunlun_verify_meta->size() != q_len) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun ranked verify is missing its causal decode metadata");
      }
      PagedIndexerChecked checked;
      STATUS_CHECK_RETURN(CheckPagedIndexerCommon(p, static_cast<int>(tokens), head_dim_, index_topk_, compress_ratio_,
                                                  block_stride_, 1 + static_cast<int64_t>(layer_index_) * 2,
                                                  max_decode_tokens_per_req_, output, &checked));
      void* stream = GetComputeStream(exec_ctx);
      auto* xdnn_ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream));
      auto* xpu_ctx = static_cast<xpukernel::Context*>(context_->device->ext->GetXpuKernelContext(stream));
      return ForwardRankedVerify(p, output, checked, stream, xpu_ctx, xdnn_ctx, static_cast<int>(batch),
                                 static_cast<int>(q_len), n_heads_, head_dim_, index_topk_,
                                 static_cast<int>(compress_ratio_), block_size_,
                                 n_heads_inv_sqrt_ * softmax_scale_);
    }
    return ForwardKpoolWritePlan(p, output, GetComputeStream(exec_ctx), context_.get(), n_heads_, head_dim_,
                                 index_topk_, static_cast<int>(compress_ratio_), block_size_, block_stride_,
                                 layer_index_, max_decode_tokens_per_req_, visible_identity_pages_.GetPtr<int32_t>());
  }
  const int batch = static_cast<int>(p.q->shape[0]);
  if (batch == 0) {
    return Status();
  }
  if (p.k->shape[0] != static_cast<size_t>(batch) || p.q->shape.size() != 3 || p.k->shape.size() != 2 ||
      static_cast<int>(p.q->shape[1]) != n_heads_ || static_cast<int>(p.q->shape[2]) != head_dim_ ||
      static_cast<int>(p.k->shape[1]) != head_dim_) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer expects one bf16 token per request");
  }
  if (p.weights == nullptr || p.weights->dtype != DataType::TYPE_FP32 ||
      p.weights->shape[0] != static_cast<size_t>(batch) || static_cast<int>(p.weights->shape[1]) != n_heads_) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer weights must be fp32 [batch, heads]");
  }
  const int pool_size = static_cast<int>(compress_ratio_);
  PagedIndexerChecked ck;
  STATUS_CHECK_RETURN(CheckPagedIndexerCommon(p, batch, head_dim_, index_topk_, pool_size, block_stride_,
                                              1 + static_cast<int64_t>(layer_index_) * 2, max_decode_tokens_per_req_,
                                              output, &ck));
  const bfloat16* bias = ck.bias;
  const int out_cols = ck.out_cols;
  const int tail_size = ck.tail_size;
  const int stride_req = ck.stride_req;
  const int tail_elems = ck.tail_elems;
  const int slot_capacity = ck.slot_capacity;
  const int rows_per_block = ck.rows_per_block;
  const int64_t num_blocks = ck.num_blocks;
  auto* tail_k_dev = reinterpret_cast<uint16_t*>(ck.tail_k);
  auto* tail_score_dev = reinterpret_cast<uint16_t*>(ck.tail_score);
  auto* cache_dev = reinterpret_cast<uint16_t*>(ck.cache);
  if (p.block_table == nullptr || p.block_table->dtype != TYPE_INT32 || p.block_table->shape.size() != 2 ||
      p.kpool_state_indices == nullptr || p.kpool_seq_lens == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer is missing its block table, tail, or cache");
  }
  if (p.kpool_state_indices->shape[0] < static_cast<size_t>(batch) ||
      p.kpool_seq_lens->shape[0] < static_cast<size_t>(batch) || p.block_table->shape[0] < static_cast<size_t>(batch) ||
      p.block_table->shape[1] == 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer metadata is shorter than the batch");
  }
  const int table_cols = static_cast<int>(p.block_table->shape[1]);

  void* stream = GetComputeStream(exec_ctx);
  auto* xpu_ctx = static_cast<xpukernel::Context*>(context_->device->ext->GetXpuKernelContext(stream));
  auto* xdnn_ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream));
  auto* k = p.k->GetPtr<bfloat16>();
  auto* q = const_cast<bfloat16*>(p.q->GetPtr<bfloat16>());

  if (p.kunlun_decode_meta != nullptr) {
    const auto& m = *p.kunlun_decode_meta;
    if (m.max_seq_len == 0 || m.params.GetElementNumber() != static_cast<size_t>(3 * batch) ||
        m.meta.GetElementNumber() != static_cast<size_t>(4 * batch + 2) ||
        m.meta_host.GetElementNumber() != m.meta.GetElementNumber() || m.pages.shape.size() != 2 ||
        m.pages.shape[0] != static_cast<size_t>(batch) ||
        m.packed_indices.GetElementNumber() < static_cast<size_t>(batch) * out_cols || m.table.shape.size() != 2 ||
        m.table.shape[0] != static_cast<size_t>(slot_capacity) ||
        m.tail_k.shape !=
            std::vector<size_t>{static_cast<size_t>(slot_capacity), static_cast<size_t>(tail_size), 128} ||
        m.tail_score.shape != m.tail_k.shape || m.seq_lens.GetElementNumber() != static_cast<size_t>(batch) ||
        m.gathered.shape.size() != 3 || m.gathered.shape[0] != static_cast<size_t>(batch) ||
        m.logits.shape.size() != 2 || m.logits.shape[0] != static_cast<size_t>(batch)) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun kpool persistent decode metadata shape is invalid");
    }
    const int64_t max_pools = static_cast<int64_t>(m.gathered.shape[1]);
    const int64_t score_stride = static_cast<int64_t>(m.logits.shape[1]);
    const int64_t page_stride = static_cast<int64_t>(m.pages.shape[1]);
    const int buffer_stride = static_cast<int>(output->shape[1]);
    if (max_pools <= 0 || score_stride < max_pools || buffer_stride < out_cols ||
        m.rotated.GetElementNumber() < static_cast<size_t>(batch) * n_heads_ * head_dim_ ||
        m.weights.GetElementNumber() < static_cast<size_t>(batch) * n_heads_) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun kpool persistent decode workspace is too small");
    }
    const bool compact_tail = (stride_req == tail_elems);
    auto* pack_k = compact_tail ? reinterpret_cast<bfloat16*>(tail_k_dev) : m.tail_k.GetPtr<bfloat16>();
    auto* pack_score = compact_tail ? reinterpret_cast<bfloat16*>(tail_score_dev) : m.tail_score.GetPtr<bfloat16>();
    auto* params = m.params.GetPtr<int64_t>();
    auto* host = m.meta_host.GetPtr<int32_t>();
    auto* device = m.meta.GetPtr<int32_t>();
    if (!compact_tail) {
      STATUS_CHECK_RETURN(CheckKernel(
          XpuCopy2d<bfloat16>(xpu_ctx, reinterpret_cast<bfloat16*>(tail_k_dev), pack_k, slot_capacity, stride_req,
                              tail_elems, tail_elems),
          "paged F1 tail key pack"));
      STATUS_CHECK_RETURN(CheckKernel(
          XpuCopy2d<bfloat16>(xpu_ctx, reinterpret_cast<bfloat16*>(tail_score_dev), pack_score, slot_capacity,
                              stride_req, tail_elems, tail_elems),
          "paged F1 tail score pack"));
    }
    // This branch writes K straight into the pool cache and returns, so it must
    // normalize K first exactly like the paths below. The F1 kernel has no norm
    // weight/bias/eps and cannot apply it, so skipping this would store K in a
    // different space from the prefill history written by the same layer.
    STATUS_CHECK_RETURN(
        CheckKernel(XpuLayerNorm<bfloat16, bfloat16>(xpu_ctx, k, k, batch, head_dim_, p.k_norm_eps,
                                                     p.k_norm_weight->GetPtr<bfloat16>(), bias, nullptr, nullptr),
                    "paged persistent K layernorm"));
    STATUS_CHECK_RETURN(
        CheckKernel(XpuKpoolDecodeUpdateWrite(
                        xdnn_ctx, reinterpret_cast<bfloat16*>(cache_dev), pack_k, pack_score, k,
                        p.gate_score->GetPtr<bfloat16>(), p.index_kpool_compress_ape->GetPtr<float>(),
                        m.table.GetPtr<int32_t>(), params, params + batch, m.seq_lens.GetPtr<int32_t>(),
                        params + 2 * batch, batch, slot_capacity, tail_size, static_cast<int64_t>(m.table.shape[1]),
                        rows_per_block, block_size_ / pool_size, num_blocks * rows_per_block),
                    "paged F1 decode update"));
    if (!compact_tail) {
      STATUS_CHECK_RETURN(CheckKernel(XpuCopy2d<bfloat16>(xpu_ctx, pack_k, reinterpret_cast<bfloat16*>(tail_k_dev),
                                                          slot_capacity, tail_elems, stride_req, tail_elems),
                                      "paged F1 tail key unpack"));
      STATUS_CHECK_RETURN(
          CheckKernel(XpuCopy2d<bfloat16>(xpu_ctx, pack_score, reinterpret_cast<bfloat16*>(tail_score_dev),
                                          slot_capacity, tail_elems, stride_req, tail_elems),
                      "paged F1 tail score unpack"));
    }
    STATUS_CHECK_RETURN(CheckKernel(kunlun_kpool::RotateQueriesOut(xdnn_ctx, q, m.rotated.GetPtr<bfloat16>(),
                                                                   static_cast<int64_t>(batch) * n_heads_),
                                    "paged persistent hadamard"));
    STATUS_CHECK_RETURN(
        CheckKernel(XpuMulScalar<float>(xpu_ctx, p.weights->GetPtr<float>(), m.weights.GetPtr<float>(),
                                        n_heads_inv_sqrt_ * softmax_scale_, static_cast<int64_t>(batch) * n_heads_),
                    "paged persistent weight scale"));
    // The MQA LoD addresses only the score_lod prefix, so the remaining max_pools
    // slots are never read. Narrowing the gather to those rows is only safe when the
    // row count is chosen per step: the count is a launch argument, so a captured
    // graph would keep the capture-time value while the device LoD keeps growing.
    int64_t gather_rows = static_cast<int64_t>(batch) * max_pools;
    if (!p.graph_capturing) {
      const int64_t valid_rows = static_cast<int64_t>(host[4 * batch + 1]);
      if (valid_rows > 0 && valid_rows <= gather_rows) {
        gather_rows = valid_rows;
      }
    }
    STATUS_CHECK_RETURN(
        CheckKernel(XpuEmbeddingLookup<bfloat16>(xpu_ctx, m.score_loc.GetPtr<int64_t>(),
                                                 reinterpret_cast<bfloat16*>(cache_dev), m.gathered.GetPtr<bfloat16>(),
                                                 gather_rows, head_dim_, num_blocks * rows_per_block),
                    "paged persistent pool gather"));
    // fast_topk_transform_expand masks columns by device[row] (<= max_pools), so the
    // [max_pools, score_stride) tail is never read and -inf pre-fill is redundant.
    STATUS_CHECK_RETURN(
        CheckKernel(XpuDsaMqaLogits<bfloat16>(xdnn_ctx, m.rotated.GetPtr<bfloat16>(), m.weights.GetPtr<float>(),
                                              m.gathered.GetPtr<bfloat16>(), m.mqa_logits.GetPtr<float>(), batch, 1,
                                              max_pools, n_heads_, head_dim_, host + 2 * batch, device + 2 * batch,
                                              host + 3 * batch + 1, device + 3 * batch + 1, false),
                    "paged persistent batched MQA scores"));
    STATUS_CHECK_RETURN(CheckKernel(XpuCopy2d<float>(xpu_ctx, m.mqa_logits.GetPtr<float>(), m.logits.GetPtr<float>(),
                                                     batch, max_pools, score_stride, max_pools),
                                    "paged persistent MQA score publish"));
    const int32_t* page_table = m.pages.GetPtr<int32_t>();
    int64_t src_stride = page_stride;
    // Identity pages make the expand emit logical positions. INT8 attention
    // gathers physical slots, and a second remap per layer was the decode gap.
    if (Glm5Int8KvEnabled()) {
      if (p.block_table->dtype != TYPE_INT32 || static_cast<int64_t>(p.block_table->shape[1]) <= 0) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer int8 block table is invalid");
      }
      page_table = p.block_table->GetPtr<int32_t>();
      src_stride = static_cast<int64_t>(p.block_table->shape[1]);
    }
    STATUS_CHECK_RETURN(
        CheckKernel(XpuFastTopkTransformExpand(xdnn_ctx, m.logits.GetPtr<float>(), device, device + batch, page_table,
                                               m.packed_indices.GetPtr<int32_t>(), batch, batch, score_stride,
                                               src_stride, out_cols, host + 2 * batch, device + 2 * batch,
                                               index_topk_ / pool_size, pool_size, 64),
                    "paged persistent visible or ranked expand"));
    if (p.fold_int8_slots && buffer_stride > out_cols) {
      STATUS_CHECK_RETURN(CheckKernel(
          XpuGlm5Int8FoldSlots(stream, m.packed_indices.GetPtr<int32_t>(), output->GetPtr<int32_t>(), batch, out_cols,
                               buffer_stride, Glm5Int8NumSlots(num_blocks, block_size_)),
          "paged persistent output fold"));
    } else {
      STATUS_CHECK_RETURN(CheckKernel(
          xdnn::constant<int32_t>(xdnn_ctx, output->GetPtr<int32_t>(), static_cast<int64_t>(batch) * buffer_stride, -1),
          "paged persistent output clear"));
      STATUS_CHECK_RETURN(
          CheckKernel(XpuCopy2d<int32_t>(xpu_ctx, m.packed_indices.GetPtr<int32_t>(), output->GetPtr<int32_t>(), batch,
                                         out_cols, buffer_stride, out_cols),
                      "paged persistent output publish"));
    }
    output->dtype = TYPE_INT32;
    output->shape[0] = static_cast<size_t>(batch);
    return Status();
  }

  // R-5: read the module's host metas directly. These three arrays are read-only
  // here, so copying them into fresh per-layer vectors only added an allocation
  // (block_table is batch * table_cols int32) on every layer and step.
  // The module supplies these host metas for the q_seq_len == 1 decode path; the
  // write-plan path returns earlier, so no device read is needed here.
  if (p.kpool_state_indices_host == nullptr || p.kpool_seq_lens_host == nullptr || p.block_table_host == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer host metas are missing");
  }
  // The module passes each host array's length with the pointer; require it to
  // cover the rows this step copies. No device readback and no cached table.
  if (p.kpool_state_indices_host_count < static_cast<size_t>(batch) ||
      p.kpool_seq_lens_host_count < static_cast<size_t>(batch)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer host state indices or seq lens are shorter than batch");
  }
  if (p.block_table_host_count < static_cast<size_t>(batch) * static_cast<size_t>(table_cols)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun paged indexer host block table is shorter than batch x table_cols");
  }
  const int32_t* state_indices = p.kpool_state_indices_host;
  const int32_t* seq_lens = p.kpool_seq_lens_host;
  const int32_t* block_table = p.block_table_host;

  PagedIndexerStepPlan step;
  STATUS_CHECK_RETURN(BuildPagedIndexerStepPlan(p, output, batch, pool_size, table_cols, slot_capacity, rows_per_block,
                                                index_topk_, static_cast<int>(block_size_), &step));
  const int pools_per_block = step.pools_per_block;
  const int block_topk = step.block_topk;
  const int kernel_stride = step.kernel_stride;
  const int buffer_stride = step.buffer_stride;
  const int max_pool = step.max_pool;
  const int max_seq = step.max_seq;
  const bool long_path = step.long_path;
  const int n_score = step.n_score;
  const int n_pools = step.n_pools;
  const int n_scatter = step.n_scatter;
  const auto& assemble_req = step.assemble_req;
  const auto& assemble_n_tail = step.assemble_n_tail;
  const auto& assemble_src = step.assemble_src;
  const auto& assemble_base = step.assemble_base;
  const auto& assemble_loc = step.assemble_loc;
  const auto& scatter_req = step.scatter_req;
  const auto& scatter_dst = step.scatter_dst;
  const auto& scatter_src = step.scatter_src;
  const auto& scatter_nwrite = step.scatter_nwrite;
  const auto& pool_counts = step.pool_counts;
  const auto& score_locs = step.score_locs;
  STATUS_CHECK_RETURN(CheckKernel(XpuLayerNorm<bfloat16, bfloat16>(xpu_ctx, k, k, batch, head_dim_, p.k_norm_eps,
                                                                   p.k_norm_weight->GetPtr<bfloat16>(), bias, nullptr,
                                                                   nullptr),
                                  "paged indexer layernorm"));

  const int score_stride = std::max(std::max(max_pool, 1), kernel_stride);
  const int page_size = 64;
  const int page_stride = std::max((max_seq + page_size - 1) / page_size, 1);
  const float gate_scale = n_heads_inv_sqrt_ * softmax_scale_;

  const ScratchSizes sizes = ComputeScratchSizes(batch, max_pool, max_seq, n_pools, n_scatter, n_score, slot_capacity,
                                                 kernel_stride, n_heads_, head_dim_, tail_elems);
  // Grow-only, like a caching allocator: keep the largest size seen so the
  // steady state never reallocates. Sizing up front for the model envelope is
  // not viable here (max_position_embeddings is 1M, ~2 GB for batch 32).
  const size_t need = sizes.total;
  const size_t tail_bytes = sizes.tail_bytes;
  const size_t assemble_i64 = sizes.assemble_i64;
  const size_t scatter_i64 = sizes.scatter_i64;
  const size_t score_loc_bytes = sizes.score_loc_bytes;
  const size_t logit_bytes = sizes.logit_bytes;
  const size_t logit_tmp_bytes = sizes.logit_tmp_bytes;
  const size_t weight_bytes = sizes.weight_bytes;
  const size_t gathered_bytes = sizes.gathered_bytes;
  const size_t rotated_bytes = sizes.rotated_bytes;
  const size_t index_bytes = sizes.index_bytes;
  const size_t page_bytes = sizes.page_bytes;
  const size_t cu_bytes = sizes.cu_bytes;
  const size_t lod_bytes = sizes.lod_bytes;
  const size_t visible_bytes = sizes.visible_bytes;
  KpoolScratch& dscratch = FallbackScratch();
  STATUS_CHECK_RETURN(ReserveScratchRetiring(dscratch, need, stream));
  uint8_t* cursor = dscratch.base;
  const bool compact_tail = (stride_req == tail_elems);
  auto* pack_k =
      compact_tail ? reinterpret_cast<bfloat16*>(tail_k_dev) : reinterpret_cast<bfloat16*>(Take(cursor, tail_bytes));
  auto* pack_score = compact_tail ? reinterpret_cast<bfloat16*>(tail_score_dev)
                                  : reinterpret_cast<bfloat16*>(Take(cursor, tail_bytes));
  auto* req64 = reinterpret_cast<int64_t*>(Take(cursor, assemble_i64));
  auto* src64 = req64 + std::max(n_pools, 1);
  auto* loc64 = src64 + std::max(n_pools, 1);
  auto* scatter_req64 = reinterpret_cast<int64_t*>(Take(cursor, scatter_i64));
  auto* scatter_src64 = scatter_req64 + std::max(n_scatter, 1);
  auto* score_loc64 = reinterpret_cast<int64_t*>(Take(cursor, score_loc_bytes));
  auto* logits = reinterpret_cast<float*>(Take(cursor, logit_bytes));
  auto* logit_tmp = reinterpret_cast<float*>(Take(cursor, logit_tmp_bytes));
  auto* scaled_weights = reinterpret_cast<float*>(Take(cursor, weight_bytes));
  auto* gathered = reinterpret_cast<bfloat16*>(Take(cursor, gathered_bytes));
  auto* rotated = reinterpret_cast<bfloat16*>(Take(cursor, rotated_bytes));
  auto* assemble_n32 = reinterpret_cast<int32_t*>(Take(cursor, index_bytes));
  auto* assemble_base32 = reinterpret_cast<int32_t*>(Take(cursor, index_bytes));
  auto* scatter_dst32 = reinterpret_cast<int32_t*>(Take(cursor, index_bytes));
  auto* scatter_n32 = reinterpret_cast<int32_t*>(Take(cursor, index_bytes));
  auto* lengths = reinterpret_cast<int32_t*>(Take(cursor, index_bytes));
  auto* tail_lengths = reinterpret_cast<int32_t*>(Take(cursor, index_bytes));
  auto* pages = reinterpret_cast<int32_t*>(Take(cursor, page_bytes));
  auto* cu = reinterpret_cast<int32_t*>(Take(cursor, cu_bytes));
  auto* lod = reinterpret_cast<int32_t*>(Take(cursor, lod_bytes));
  auto* visible_lengths = reinterpret_cast<int32_t*>(Take(cursor, visible_bytes));
  auto* packed_indices = reinterpret_cast<int32_t*>(Take(cursor, sizes.packed_index_bytes));

  const bool touch_tail = n_pools > 0 || n_scatter > 0;
  if (!compact_tail && touch_tail) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, reinterpret_cast<bfloat16*>(tail_k_dev), pack_k, slot_capacity, stride_req,
                            tail_elems, tail_elems),
        "paged indexer pack tail k"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, reinterpret_cast<bfloat16*>(tail_score_dev), pack_score, slot_capacity, stride_req,
                            tail_elems, tail_elems),
        "paged indexer pack tail score"));
  }
  if (n_pools > 0) {
    std::vector<int64_t> req_host(n_pools), src_host(n_pools), loc_host(n_pools);
    for (int i = 0; i < n_pools; ++i) {
      req_host[i] = assemble_req[i];
      src_host[i] = assemble_src[i];
      loc_host[i] = assemble_loc[i];
    }
    STATUS_CHECK_RETURN(Upload(req_host.data(), req64, req_host.size() * sizeof(int64_t)));
    STATUS_CHECK_RETURN(Upload(src_host.data(), src64, src_host.size() * sizeof(int64_t)));
    STATUS_CHECK_RETURN(Upload(loc_host.data(), loc64, loc_host.size() * sizeof(int64_t)));
    STATUS_CHECK_RETURN(Upload(assemble_n_tail.data(), assemble_n32, assemble_n_tail.size() * sizeof(int32_t)));
    STATUS_CHECK_RETURN(Upload(assemble_base.data(), assemble_base32, assemble_base.size() * sizeof(int32_t)));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuKpoolAssembleCompressWrite(xdnn_ctx, cache_dev, k, p.gate_score->GetPtr<bfloat16>(), pack_k, pack_score,
                                      p.index_kpool_compress_ape->GetPtr<float>(), req64, assemble_n32, src64,
                                      assemble_base32, loc64, n_pools, slot_capacity, tail_size, batch,
                                      num_blocks * rows_per_block),
        "paged indexer assemble"));
  }
  if (n_scatter > 0) {
    std::vector<int64_t> req_host(n_scatter), src_host(n_scatter);
    for (int i = 0; i < n_scatter; ++i) {
      req_host[i] = scatter_req[i];
      src_host[i] = scatter_src[i];
    }
    STATUS_CHECK_RETURN(Upload(req_host.data(), scatter_req64, req_host.size() * sizeof(int64_t)));
    STATUS_CHECK_RETURN(Upload(src_host.data(), scatter_src64, src_host.size() * sizeof(int64_t)));
    STATUS_CHECK_RETURN(Upload(scatter_dst.data(), scatter_dst32, scatter_dst.size() * sizeof(int32_t)));
    STATUS_CHECK_RETURN(Upload(scatter_nwrite.data(), scatter_n32, scatter_nwrite.size() * sizeof(int32_t)));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuKpoolScatterTailUpdates(xdnn_ctx, k, p.gate_score->GetPtr<bfloat16>(), pack_k, pack_score, scatter_req64,
                                   scatter_dst32, scatter_src64, scatter_n32, n_scatter, slot_capacity, tail_size,
                                   batch),
        "paged indexer scatter tail"));
  }
  if (!compact_tail && touch_tail) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, pack_k, reinterpret_cast<bfloat16*>(tail_k_dev), slot_capacity, tail_elems,
                            stride_req, tail_elems),
        "paged indexer unpack tail k"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, pack_score, reinterpret_cast<bfloat16*>(tail_score_dev), slot_capacity, tail_elems,
                            stride_req, tail_elems),
        "paged indexer unpack tail score"));
  }

  // seq_len <= index_topk keeps every token, so the attended lanes are 0..len-1.
  // The tail/assemble maintenance above already ran, so a later step that
  // crosses the threshold can gather this history (B-1).
  // INT8 falls through so the expand below writes physical slots. The identity
  // visible table would leave logical positions, which attention no longer remaps.
  if (max_pool <= block_topk && !Glm5Int8KvEnabled()) {
    std::vector<int32_t> row_n(static_cast<size_t>(batch));
    for (int row = 0; row < batch; ++row) {
      row_n[static_cast<size_t>(row)] = std::min(seq_lens[row], buffer_stride);
    }
    STATUS_CHECK_RETURN(PublishVisibleIndices(xdnn_ctx, stream, output, visible_lengths, row_n,
                                              visible_identity_pages_.GetPtr<int32_t>(), batch, buffer_stride,
                                              out_cols));
    return Status();
  }

  STATUS_CHECK_RETURN(CheckKernel(
      kunlun_kpool::RotateQueriesOut(xdnn_ctx, q, rotated, static_cast<int64_t>(batch) * n_heads_),
      "paged kpool hadamard"));
  STATUS_CHECK_RETURN(CheckKernel(
      XpuMulScalar<float>(xpu_ctx, p.weights->GetPtr<float>(), scaled_weights, gate_scale,
                          static_cast<int64_t>(batch) * n_heads_),
      "paged indexer weight scale"));
  std::vector<int64_t> loc_host(score_locs.begin(), score_locs.end());
  STATUS_CHECK_RETURN(Upload(loc_host.data(), score_loc64, loc_host.size() * sizeof(int64_t)));
  STATUS_CHECK_RETURN(CheckKernel(
      XpuEmbeddingLookup<bfloat16>(xpu_ctx, score_loc64, reinterpret_cast<bfloat16*>(cache_dev), gathered, n_score,
                                   head_dim_, num_blocks * rows_per_block),
      "paged indexer gather"));
  // fast_topk_transform_expand masks strictly by length_host[row] == count; -inf clear is redundant.
  int gathered_pool = 0;
  for (int row = 0; row < batch; ++row) {
    const int count = pool_counts[row];
    if (count <= 0) {
      continue;
    }
    const int lod_host[4] = {0, 1, 0, count};
    STATUS_CHECK_RETURN(Upload(lod_host, lod, sizeof(lod_host)));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuDsaMqaLogits(xdnn_ctx, rotated + static_cast<int64_t>(row) * n_heads_ * head_dim_,
                        scaled_weights + static_cast<int64_t>(row) * n_heads_,
                        gathered + static_cast<int64_t>(gathered_pool) * head_dim_, logit_tmp, /*batch_num=*/1,
                        /*max_seq_q=*/1, count, n_heads_, head_dim_, lod_host, lod, lod_host + 2, lod + 2,
                        /*causal=*/false),
        "paged indexer logits"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<float>(xpu_ctx, logit_tmp, logits + static_cast<int64_t>(row) * score_stride, 1, count, score_stride,
                         count),
        "paged indexer logit pack"));
    gathered_pool += count;
  }

  std::vector<int32_t> length_host(batch), tail_host(batch), page_host(static_cast<size_t>(batch) * page_stride),
      cu_host(batch + 1);
  for (int row = 0; row < batch; ++row) {
    length_host[row] = seq_lens[row] / pool_size;
    tail_host[row] = seq_lens[row] % pool_size;
    cu_host[row] = row;
    for (int page = 0; page < page_stride; ++page) {
      int32_t value = page;
      if (Glm5Int8KvEnabled()) {
        const int32_t blk = page < table_cols ? block_table[static_cast<size_t>(row) * table_cols + page] : 0;
        value = blk > 0 ? blk : 0;
      }
      page_host[static_cast<size_t>(row) * page_stride + page] = value;
    }
  }
  cu_host[batch] = batch;
  STATUS_CHECK_RETURN(Upload(length_host.data(), lengths, length_host.size() * sizeof(int32_t)));
  STATUS_CHECK_RETURN(Upload(tail_host.data(), tail_lengths, tail_host.size() * sizeof(int32_t)));
  STATUS_CHECK_RETURN(Upload(page_host.data(), pages, page_host.size() * sizeof(int32_t)));
  STATUS_CHECK_RETURN(Upload(cu_host.data(), cu, cu_host.size() * sizeof(int32_t)));
  // Same contract as the flash path: only out_stride == kernel_stride was
  // observed to work, so write a packed row and publish it with one device copy2d
  // after clearing the wide row to -1.
  const bool wide_row = buffer_stride != kernel_stride;
  const bool fold_slots = p.fold_int8_slots && wide_row;
  if (wide_row && !fold_slots) {
    STATUS_CHECK_RETURN(CheckKernel(
        xdnn::constant<int>(xdnn_ctx, output->GetPtr<int>(), static_cast<int64_t>(batch) * buffer_stride, -1),
        "paged indexer index clear"));
  }
  int32_t* index_dst = wide_row ? packed_indices : output->GetPtr<int32_t>();
  STATUS_CHECK_RETURN(CheckKernel(
      XpuFastTopkTransformExpand(xdnn_ctx, logits, lengths, tail_lengths, pages, index_dst, batch, batch, score_stride,
                                 page_stride, kernel_stride, cu_host.data(), cu, block_topk, pool_size, page_size),
      "paged indexer topk"));
  if (fold_slots) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuGlm5Int8FoldSlots(stream, packed_indices, output->GetPtr<int32_t>(), batch, kernel_stride, buffer_stride,
                             Glm5Int8NumSlots(num_blocks, block_size_)),
        "paged indexer index fold"));
  } else if (wide_row) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<int32_t>(xpu_ctx, packed_indices, output->GetPtr<int32_t>(), batch, kernel_stride, buffer_stride,
                           kernel_stride),
        "paged indexer index pack"));
  }
  output->dtype = DataType::TYPE_INT32;
  if (output->shape.size() < 2 || static_cast<int>(output->shape[1]) < out_cols) {
    output->shape = {static_cast<size_t>(batch), static_cast<size_t>(out_cols)};
  } else {
    output->shape[0] = static_cast<size_t>(batch);
  }
  return Status();
}

}  // namespace ksana_llm
