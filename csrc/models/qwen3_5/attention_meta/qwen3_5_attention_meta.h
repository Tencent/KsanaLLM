/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "device/device_utils.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "utils/ret_code.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// 复用 dsv4 的通用 slot 池，GDN 侧加一次性"首个 forward"标记。
class Qwen35CompressorSlotResource;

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
#ifdef ENABLE_DCU
  Tensor chunk_indices_i64_buf;
  Tensor chunk_offsets_i64_buf;
  Tensor conv_initial_u8_buf;
  std::vector<int64_t> host_chunk_indices_i64;
  std::vector<int64_t> host_chunk_offsets_i64;
#endif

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
  // slot * RecRowStride / sizeof(uint16_t)，符号区分读写，0 = 无池行）。全层一致。
  GdnPrefillMetaDevBuf h0_offsets_dev;
#endif
};

// Qwen3.5/3.6 GDN 共享 meta：StandardSharedAttentionMeta + GDN 运行时缓冲
// （slot 索引 / cu_seqlens / spec-decode），全层共用，builder 每 forward 填充。
struct Qwen35SharedAttentionMeta : public StandardSharedAttentionMeta {
  Tensor slot_indices_buf;       // DEVICE INT32 [max_batch_size]
  Tensor cu_seqlens_buf;         // DEVICE INT32 [max_batch_size + 1]
  // prefill conv 的 has_initial_state：DEVICE INT32 [max_batch_size]。
  // builder 每步上传一次、全层复用。昆仑的 xpudnn::causal_conv1d_fn 收 int32（CUDA 的
  // Triton 版收 uint8，走 prefill_meta_cache.conv_has_initial_dev），故单独一份。
  Tensor prefill_has_initial_buf;
  Tensor num_accepted_buf;       // spec（mtp > 0）[max_batch_size]
  Tensor rec_state_indices_buf;  // spec [max_batch_size, 1+mtp]
  // 快照搬运任务表 [max_batch_size, 3] = {working_slot, swa_mem_id, src_row}，GDN 层每步 H2D。
  Tensor snapshot_tasks_buf;
  Tensor decode_query_start_loc_buf;  // spec [max_batch_size + 1]
  size_t slot_capacity = 0;
  size_t cu_seqlens_capacity = 0;
  size_t spec_capacity = 0;  // num_accepted / rec_state_indices capacity

  // GDN state 池：布局 = block_cache_layout 注册的 "mamba-state"（GdnBlockLayout，
  // KimiK3 同款经 factory 消费）；显存在此分配，base = state_buffer 基址。
  GdnBlockLayout* block_layout = nullptr;

  // D2D 快照（prefix cache）：kernel 恒读写 working 槽；任务表由 builder 每步填，首个 GDN 层 restore、末个 publish。
  struct GdnSnapshotTask {
    int32_t working_slot;  // working 槽（>0，NULL 哨兵跳过）
    int32_t swa_mem_id;    // 快照池 mem block id（>=0）
    int32_t src_row = 0;   // MTP：FA 块末对应的 working 源版本行（非 MTP 恒 0）
  };
  // FULL graph replay does not revisit host task selection; execute these copies around the graph.
  bool snapshot_tasks_outside_graph = false;
  std::vector<GdnSnapshotTask> snapshot_restore_tasks;  // forward 开头：快照 → working
  std::vector<GdnSnapshotTask> snapshot_publish_tasks;  // forward 末尾：working → 快照
  GdnBlockLayout* snapshot_layout = nullptr;            // "SWA-cache" 布局（is_snapshot）；null = 特性关
  void* swa_snapshot_base = nullptr;                    // 快照池 base（每步从首个 SWA 请求刷新）

  // GDN state 池显存：容量 = max_batch_size * max_pp_batch_num 个 slot
  // + slot 0（NULL 哨兵）。slot 生命周期由 slot_resource 按 req_id 管理。
  Tensor state_buffer;  // DEVICE BYTES [num_slots * block_bytes]
  Qwen35CompressorSlotResource* slot_resource = nullptr;

  // 全 fresh prefill 的 h0 零缓冲（昆仑）：尺寸 = gdn_zero_h0_seqs × HV×K×V × aux 字节。
  // 由 builder 惰性扩容、**只在扩容时清零一次**，之后恒只读 ⇒ 任意 ≤ 容量的批直接用前缀。
  // 用途见 GdnPrefillInputs::zero_h0 / Qwen35FlashAttentionMeta::prefill_all_fresh。
  Tensor gdn_zero_h0_buf;       // DEVICE BYTES
  size_t gdn_zero_h0_seqs = 0;  // 当前容量（按 seq 计）

  // 本步 forward 类型；flash builder 据此跳过 MTP 草稿步的 GDN meta 制备。
  void SetRunMode(RunMode mode) override { run_mode = mode; }
  RunMode run_mode = RunMode::kMain;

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
  // allocate_state_buffer=false 供 build-ahead 的 secondary 槽：它只要几何，池由 primary 槽共享。
  void InitGdnStatePool(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config,
                        std::shared_ptr<BaseModelCacheLayout> block_cache_layout, bool allocate_state_buffer = true);
};

// Qwen3.5 GDN per-forward 元数据：host prefill slot/cu_seqlens + prefill
// kernel 视图。flash builder 一次构建，每层 module 从 shared meta 消费。
// decode/spec 元数据由 Qwen35PagedAttentionMetaBuilder 构建进 shared meta。
struct Qwen35FlashAttentionMeta : public FlashAttentionMeta {
  int prefill_request_count = 0;
  int prefill_token_count = 0;

  std::vector<int32_t> host_slots;  // prefill slots（decode 在 paged builder 侧）
  std::vector<int32_t> prefill_host_slots;
  struct PrefillSnapshot {
    int32_t sequence_index;
    int32_t token_count;
    int32_t swa_mem_id;
  };
  std::vector<PrefillSnapshot> prefill_snapshots;
  std::vector<int32_t> host_cu_seqlens = {0};
  // has_initial（int32）的 host staging：H2D 异步拷贝的源必须活到拷贝完成，故放成员
  // （与 host_slots/host_cu_seqlens 同款），不能是 builder 的局部变量。
  std::vector<int32_t> host_has_initial;

  // 每个 prefill 请求是否"本步之后即结束"（1 = terminal，见 PrepareGdnPrefillMeta）。
  // 这类请求的 rec 状态回写（scatter）是死写，可跳过 —— 详见 XpuGdnRecScatter 的说明。
  std::vector<uint8_t> prefill_terminal;

  // SplitFuse 续传标记（!needs_clear && block_id>0），空 = 无续传。
  std::vector<uint8_t> prefill_is_continuation;

  // 本批 prefill **全 fresh**（每个请求 skip==0、slot 已整槽清零）⇒ 每个 seq 的 h0 恒为 0。
  // 此时 prefill 不需要 rec gather，h0 直接指向 shared.gdn_zero_h0_buf（builder 置位）。
  // 昆仑专用：CUDA 由 chunk_h 的 h0_offsets 负偏移表达同一件事。
  bool prefill_all_fresh = false;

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

// D2D 快照任务执行（**host 参考实现/单测用**；生产路径 = gdn_snapshot.{h,cu} 的 kernel）。
// restore=true：快照 → working。
// 非 MTP：working 单槽整段与快照块逐字节同构（两侧层段等长）⇒ 整块一次 memcpy。
// MTP：working 是 (1+mtp) 版本行 + conv SL=KW-1+mtp 列、快照单版本 —— 发布取 src_row 行、
// conv 取列 [src_row, src_row+KW-2] 左移进快照列 [0..KW-2]；恢复反之（行 0 / 列 0 起）。
// 列语义依据：decode causal_conv1d 从 num_accepted-1 起读 KW-1 列，prefill boundary 的
// prior tap 同样读列 [0..KW-2]（列 0 = 最旧）；首轮整行覆盖 ⇒ 其余版本行/尾列不必拷。
inline void InvokeGdnSnapshotTasks(Qwen35SharedAttentionMeta& shared,
                                   const std::vector<Qwen35SharedAttentionMeta::GdnSnapshotTask>& tasks, bool restore,
                                   Stream& stream) {
  if (tasks.empty() || shared.snapshot_layout == nullptr || shared.swa_snapshot_base == nullptr) return;
  const GdnBlockLayout* work = shared.block_layout;
  GdnBlockLayout* snap = shared.snapshot_layout;  // 非 const：GetBlockCacheSize() 非 const
  uint8_t* work_base = shared.state_buffer.GetPtr<uint8_t>();
  uint8_t* snap_base = static_cast<uint8_t*>(shared.swa_snapshot_base);
  const size_t snap_block = snap->GetBlockCacheSize();  // = 快照池 block_size

  if (work->StateVersionNum() == 1) {
    for (const auto& t : tasks) {
      if (t.working_slot <= 0 || t.swa_mem_id < 0) continue;
      uint8_t* work_slot = work_base + static_cast<size_t>(t.working_slot) * work->SlotStride();
      uint8_t* snap_slot = snap_base + static_cast<size_t>(t.swa_mem_id) * snap_block;
      if (restore) {
        MemcpyAsync(work_slot, snap_slot, snap_block, MEMCPY_DEVICE_TO_DEVICE, stream);
      } else {
        MemcpyAsync(snap_slot, work_slot, snap_block, MEMCPY_DEVICE_TO_DEVICE, stream);
      }
    }
    return;
  }

  // ── MTP：(1+mtp) 版本行 + conv SL 列 ↔ 单版本快照 ─────────────────────────
  const int num_slots = static_cast<int>(work->GetNumSlots());
  const size_t mtp = static_cast<size_t>(work->StateVersionNum() - 1);
  const size_t taps = static_cast<size_t>(work->ConvStateLen()) - mtp;  // = KW-1
  // 列距（两侧 conv 行同宽：ConvStateLen 单源）
  const size_t pitch = static_cast<size_t>(work->ConvStateLen()) * sizeof(uint16_t);
  const size_t conv_dim = work->ConvSlotBytes() / pitch;  // 特征数
  const size_t tap_bytes = taps * sizeof(uint16_t);
  const size_t conv_slot_bytes = work->ConvSlotBytes();
  const size_t rec_row = work->RecSlotBytes();
  for (const auto& t : tasks) {
    if (t.working_slot <= 0 || t.swa_mem_id < 0) continue;
    // 工作侧行/列号：发布 = 真值行 src_row；恢复 = 行 0（恢复后首轮恒读行 0 / 列 0 起）。
    const size_t row = restore ? 0 : static_cast<size_t>(std::max(t.src_row, 0));
    // MTP 布局是 per-layer 连续区：寻址按"层基址 + 层内偏移"现算，不能用 SlotStride()（MTP 下它是全池字节）。
    uint8_t* snap_slot = snap_base + static_cast<size_t>(t.swa_mem_id) * snap_block;
    for (int l = 0; l < snap->NumLayers(); ++l) {
      uint8_t* work_conv = work_base + work->ConvLayerOffset(l) + static_cast<size_t>(t.working_slot) * conv_slot_bytes;
      uint8_t* work_rec = work_base + work->RecLayerOffset(l) +
                          (row * static_cast<size_t>(num_slots) + static_cast<size_t>(t.working_slot)) * rec_row;
      uint8_t* snap_conv = snap_slot + snap->ConvLayerOffset(l);
      uint8_t* snap_rec = snap_slot + snap->RecLayerOffset(l);
      if (restore) {
        MemcpyAsync(work_rec, snap_rec, rec_row, MEMCPY_DEVICE_TO_DEVICE, stream);
        Memcpy2DAsync(work_conv, pitch, snap_conv, pitch, tap_bytes, conv_dim, MEMCPY_DEVICE_TO_DEVICE, stream);
      } else {
        MemcpyAsync(snap_rec, work_rec, rec_row, MEMCPY_DEVICE_TO_DEVICE, stream);
        Memcpy2DAsync(snap_conv, pitch, work_conv + row * sizeof(uint16_t), pitch, tap_bytes, conv_dim,
                      MEMCPY_DEVICE_TO_DEVICE, stream);
      }
    }
  }
}

}  // namespace ksana_llm
