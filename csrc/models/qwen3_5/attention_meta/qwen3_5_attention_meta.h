/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "utils/ret_code.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// 复用 deepseek_v4 的通用 slot 池（KimiK3/KimiLinear 同款）。
class CompressorSlotResource;

// prefill kernel varlen 元数据的 device 缓冲池（惰性扩容，跨 forward 复用）。
#ifdef ENABLE_CUDA
struct GdnPrefillMetaDevBuf {
  void* p = nullptr;
  size_t bytes = 0;
  ~GdnPrefillMetaDevBuf() {
    if (p != nullptr) cudaFree(p);
  }
  int32_t* realloc_i32(size_t n) { return static_cast<int32_t*>(Realloc(n * sizeof(int32_t))); }
  int64_t* realloc_i64(size_t n) { return static_cast<int64_t*>(Realloc(n * sizeof(int64_t))); }
  uint8_t* realloc_u8(size_t n) { return static_cast<uint8_t*>(Realloc(n)); }
  void* Realloc(size_t n) {
    if (bytes < n) {
      if (p != nullptr) cudaFree(p);
      cudaMalloc(&p, n == 0 ? 1 : n);
      bytes = n;
    }
    return p;
  }
};
#endif

// prefill varlen metadata（chunk/conv 辅助），builder 每次 forward 构建一次，
// 全层复用（同一次 forward 内各层 cu_seqlens/slots 相同）。device 缓冲带指纹
// 复用：匹配时跳过重建与 H2D。
struct GdnPrefillMetaCache {
  bool valid = false;
  int num_tokens = 0;
  int chunk_size = 0;
  int num_chunks = 0;  // 本批真实 chunk 数（≠ chunk_indices_dev 容量；防陈旧块）
  std::vector<int32_t> cu_seqlens;
  std::vector<int32_t> slots;
  std::vector<uint8_t> has_initial;
#ifdef ENABLE_CUDA
  GdnPrefillMetaDevBuf cu_seqlens_dev;
  GdnPrefillMetaDevBuf chunk_offsets_dev;
  GdnPrefillMetaDevBuf chunk_indices_dev;
  GdnPrefillMetaDevBuf conv_has_initial_dev;
  GdnPrefillMetaDevBuf conv_cache_indices_dev;
  // per-seq recurrent-state pool row offsets for chunk_h（int64 elems；
  // slot * RecRowStride / sizeof(float)，符号区分读写，0 = 无池行）。全层一致。
  GdnPrefillMetaDevBuf h0_offsets_dev;
#endif
};

// Qwen3.5/3.6 GDN 共享 meta：StandardSharedAttentionMeta + GDN 运行时缓冲
// （slot 索引 / cu_seqlens / spec-decode），全层共用，builder 每 forward 填充。
struct Qwen3_5SharedAttentionMeta : public StandardSharedAttentionMeta {
  Tensor slot_indices_buf;            // DEVICE INT32 [max_batch_size]
  Tensor cu_seqlens_buf;              // DEVICE INT32 [max_batch_size + 1]
  Tensor num_accepted_buf;            // spec（mtp > 0）[max_batch_size]
  Tensor rec_state_indices_buf;       // spec [max_batch_size, 1+mtp]
  Tensor decode_query_start_loc_buf;  // spec [max_batch_size + 1]
  size_t slot_capacity = 0;
  size_t cu_seqlens_capacity = 0;
  size_t spec_capacity = 0;  // num_accepted / rec_state_indices capacity

  // GDN state 池：布局 = block_cache_layout 注册的 "mamba-state"（GdnBlockLayout，
  // KimiK3 同款经 factory 消费）；显存在此分配，base = state_buffer 基址。
  GdnBlockLayout* block_layout = nullptr;

  // GDN state 池显存：容量 = max_batch_size * max_pp_batch_num 个 slot
  // + slot 0（NULL 哨兵）。slot 生命周期由 slot_resource 按 req_id 管理。
  Tensor state_buffer;  // DEVICE BYTES [num_slots * block_bytes]
  CompressorSlotResource* slot_resource = nullptr;

  // 每 forward 的 GDN 计数/累积（persistent 跨步，creator 每步清零；
  // flash builder 记 prefill，paged builder 累加 decode）。
  int prefill_request_count = 0;
  int decode_request_count = 0;
  int64_t decode_qstart_total = 0;  // decode_query_start_loc 前缀和游标

  // prefill kernel 元数据池（构建一次，全层复用）。
  GdnPrefillMetaCache prefill_meta_cache;

  void Init(const RuntimeConfig& runtime_config, int mtp_step_num);
  // GDN 几何/池初始化（KimiK3 SharedAttentionMeta::Init 同款：几何从
  // block_cache_layout 的 "mamba-state" 注册布局取，state 池在此分配）。
  void InitGdnStatePool(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config,
                        std::shared_ptr<BaseModelCacheLayout> block_cache_layout);
};

// Qwen3.5 GDN per-forward 元数据：host prefill slot/cu_seqlens + prefill
// kernel 视图。flash builder 一次构建，每层 module 从 shared meta 消费。
// decode/spec 元数据由 Qwen3_5PagedAttentionMetaBuilder 构建进 shared meta。
struct Qwen3_5FlashAttentionMeta : public FlashAttentionMeta {
  int prefill_request_count = 0;
  int prefill_token_count = 0;

  std::vector<int32_t> host_slots;  // prefill slots（decode 在 paged builder 侧）
  std::vector<int32_t> prefill_host_slots;
  std::vector<int32_t> host_cu_seqlens = {0};

  // SplitFuse 续传标记（!needs_clear && block_id>0），空 = 无续传。
  std::vector<uint8_t> prefill_is_continuation;

  // prefill kernel 元数据视图（指向 shared_meta.prefill_meta_cache 的缓冲）。
  int num_seqs = 0;
  int num_chunks = 0;  // NT（chunk 总数）
  int32_t* cu_seqlens_dev = nullptr;
  int32_t* chunk_offsets_dev = nullptr;
  int32_t* chunk_indices_dev = nullptr;
  int64_t* h0_offsets_dev = nullptr;
  uint8_t* conv_has_initial_dev = nullptr;
  int32_t* conv_cache_indices_dev = nullptr;
  const int32_t* cu_seqlens_host = nullptr;

  bool HasPrefill() const { return prefill_request_count > 0; }
};

}  // namespace ksana_llm
