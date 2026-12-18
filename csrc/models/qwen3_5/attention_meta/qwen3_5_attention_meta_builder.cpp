/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta_builder.h"

#include <utility>

#include <algorithm>

#include "device/device_utils.h"
#ifdef ENABLE_KUNLUN
#  include "kernels/kunlun/basic_kernel_wrapper.h"  // XpuConstant（设备填充）
#endif
#ifdef ENABLE_CUDA
#  include "kernels/nvidia/gdn_kernel_wrapper.h"
#endif
#include "models/qwen3_5/attention_meta/qwen3_5_compressor_slot_resource.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/ret_code.h"

namespace ksana_llm {

void Qwen35FlashAttentionMetaBuilder::Build(FlashAttentionMeta& meta, SharedAttentionMeta& shared_meta,
                                            size_t dp_total_prefix_len) {
  // 标准 flash 构建（FA 层 meta：rotary / kv-cache / block_table）。
  StandardFlashAttentionMetaBuilder::Build(meta, shared_meta, dp_total_prefix_len);

  auto& qwen3_5_meta = static_cast<Qwen35FlashAttentionMeta&>(meta);
  auto& qwen3_5_shared = static_cast<Qwen35SharedAttentionMeta&>(shared_meta);
  // kNextN 草稿步只跑 nextn 层、不读 GDN 元数据：整体跳过（否则草稿请求 kv_cached=0
  // 会被判成 fresh prefill，清掉主请求刚写好的 conv 行）。paged 侧同样跳过 GDN。
  if (qwen3_5_shared.run_mode == RunMode::kNextN) {
    return;
  }
  PrepareGdnPrefillMeta(qwen3_5_meta, qwen3_5_shared);
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  if (qwen3_5_meta.HasPrefill()) {
    PreparePrefillKernelMeta(qwen3_5_meta, qwen3_5_shared);
  }
#endif
}

// state 槽清零用的设备填充。昆仑没有原生 xpu_memset，MemsetAsync 只能借道 compat
// libcudart 的 Runtime API（见 docs/kunlun/cuda_compat_memset.md）；这里改用原生设备
// 填充算子（mhc_layer.cpp 同款），只吃标量、不经过 compat 路径。
// conv 区是 2 字节（bf16/fp16）、rec 区是 FP32，但**零的位模式在三种格式下都是全 0**
// ⇒ 按字节数填 2 字节的 0 即可，不需要区分 dtype（bytes 由调用方按池几何算好）。
static void ZeroRegion(std::shared_ptr<Context> context, Stream& stream, void* dst, size_t bytes) {
  if (bytes == 0) return;
#ifdef ENABLE_KUNLUN
  auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(GetXpuKernelCtxPtr(context->device.get(), stream));
  KLLM_CHECK_WITH_INFO(bytes % sizeof(uint16_t) == 0, "ZeroRegion: byte count must be a multiple of 2.");
  KLLM_CHECK_WITH_INFO(XpuConstant<bfloat16>(xpuctx, static_cast<bfloat16*>(dst),
                                             static_cast<int64_t>(bytes / sizeof(uint16_t)), bfloat16(0)) == 0,
                       fmt::format("ZeroRegion failed, bytes={}", bytes));
#else
  (void)context;
  MemsetAsync(dst, 0, bytes, stream);
#endif
}

// 新请求的 state 槽清零（KimiK3 ResetFreshStateSlots 同款）。
//   * 昆仑 + slot-major（非 MTP / 快照池）：slot 是连续的全层快照 ⇒ **一次填完整块**
//     （conv + rec 全部）。这样 fresh seq 的 rec 池行就是合法的 0 初始 h0，prefill 侧
//     直接照读即可（见 XpuGdnRecGather）。
//   * 其余（CUDA / MTP working 池）：仍逐层只清 conv 区。CUDA 的 chunk_h 用 h0_offsets
//     的负偏移表达"fresh 只写不读"，rec 行不需要预零；MTP 池 slot 不连续，也做不了整块填。
static void ResetFreshGdnSlot(const GdnBlockLayout& layout, const Tensor& state_buffer, int slot, Stream& stream,
                              std::shared_ptr<Context> context) {
  auto* state_base = state_buffer.GetPtr<uint8_t>();
#ifdef ENABLE_KUNLUN
  if (layout.IsSlotMajor()) {
    ZeroRegion(context, stream, state_base + static_cast<size_t>(slot) * layout.SlotStride(), layout.SlotStride());
    return;
  }
#endif
  const size_t conv_bytes = layout.ConvSlotBytes();
  for (int l = 0; l < layout.NumLayers(); ++l) {
    uint8_t* conv_base = state_base + layout.ConvLayerOffset(l);
    ZeroRegion(context, stream, conv_base + static_cast<size_t>(slot) * layout.ConvSlotStride(), conv_bytes);
#ifdef ENABLE_DCU
    uint8_t* rec_base = state_base + layout.RecLayerOffset(l);
    ZeroRegion(context, stream, rec_base + static_cast<size_t>(slot) * layout.RecRowStride(), layout.RecSlotBytes());
#endif
  }
}

namespace {
// FA 全局块号 → 快照池 mem block id（取 SWA 窗口绑定表）；不在窗口返回 -1。
int32_t LookupSwaMemId(const ForwardRequest& req, size_t fa_block) {
  const auto& offs = req.swa_kv_cache_block_idx_offsets;
  const auto& blks = req.swa_kv_cache_blocks;
  const size_t n = std::min(offs.size(), blks.size());
  for (size_t i = 0; i < n; ++i) {
    if (offs[i] == fa_block) return static_cast<int32_t>(blks[i]);
  }
  return -1;
}

// 快照任务表填充（flash/paged 两个 builder 共用）。恢复：首个 forward 且 skip>0（prefix cache 命中首轮）。
// 发布：只在 FA 块末发布，目标槽 = pos/block_token_num-1 绑定的快照槽；GDN 算子分块仍为 64。
// 非 MTP/prefill 只物化末态一行
// （位置 = end_state_pos、源行 0），MTP decode 物化 T=1+mtp 行（行 j 位置 = skip+1+j、源行 j）。
// content-fixed 章由 prefix_cache_manager 按提交长度盖（见 UpdateRequestTokens）。
void FillGdnSnapshotTasks(Qwen35SharedAttentionMeta& shared, const ForwardRequest& req, int32_t slot,
                          size_t block_token_num, size_t end_state_pos, int mtp_decode_rows, bool publish_enabled) {
  if (shared.snapshot_layout == nullptr) return;
  KLLM_CHECK_WITH_INFO(block_token_num > 0, "GDN snapshot requires a positive FA block_token_num.");
  if (req.swa_block_base_addr != nullptr) shared.swa_snapshot_base = req.swa_block_base_addr;
  const size_t skip = req.GetSkipTokenNum();
  // 首个 forward 询问一次即消费；先取再看 skip，避免短路漏掉这一次。
  if (shared.slot_resource->TakeFirstForward(req.req_id) && skip > 0) {
    KLLM_CHECK_WITH_INFO(
        skip % block_token_num == 0,
        fmt::format("GDN prefix cache hit length {} must align with block_token_num {}.", skip, block_token_num));
    const int32_t mem = LookupSwaMemId(req, skip / block_token_num - 1);
    if (mem >= 0 && slot > 0) {
      shared.snapshot_restore_tasks.push_back({slot, mem, /*src_row=*/0});
    }
  }
  if (!publish_enabled) return;  // prefix cache 关：池仍注册给 FA 层 KV 用，但没有消费者

  if (mtp_decode_rows > 0) {
    for (int j = 0; j < mtp_decode_rows; ++j) {
      const size_t pos = skip + 1 + static_cast<size_t>(j);
      if (pos % block_token_num != 0) continue;
      const int32_t mem = LookupSwaMemId(req, pos / block_token_num - 1);
      if (mem >= 0 && slot > 0) {
        shared.snapshot_publish_tasks.push_back({slot, mem, /*src_row=*/j});
      }
    }
    return;
  }
  if (end_state_pos > 0 && end_state_pos % block_token_num == 0) {
    const int32_t mem = LookupSwaMemId(req, end_state_pos / block_token_num - 1);
    if (mem >= 0 && slot > 0) {
      shared.snapshot_publish_tasks.push_back({slot, mem, /*src_row=*/0});
    }
  }
}
}  // namespace

void Qwen35FlashAttentionMetaBuilder::PrepareGdnPrefillMeta(Qwen35FlashAttentionMeta& meta,
                                                            Qwen35SharedAttentionMeta& shared) {
  GdnBlockLayout* block_layout = shared.block_layout;
  KLLM_CHECK_WITH_INFO(shared.state_buffer.GetPtr<void>() != nullptr,
                       "Qwen35SharedAttentionMeta::state_buffer not allocated (meta InitGdnStatePool).");

  // prefill slot 由 slot_resource 按 req_id 分配（+1 跳过 slot 0 = NULL 哨兵）。
  // prefill 在前、decode 在后，与 hidden 布局一致。
  // 清零契约：skip>0（prefix cache 命中 / chunk 续）不清——working 槽已有有效 state，has_initial=1
  // 让 chunk kernel 从断点续算；skip==0（fresh）清零从头重算。
  // decode 永不清零（状态每步累积）——decode 侧在 paged builder。
  std::vector<uint8_t> host_needs_clear;
  for (const auto* req : meta.dp_reqs) {
    if (req == nullptr) continue;
    const int32_t slot = static_cast<int32_t>(shared.slot_resource->Get(req->req_id)) + 1;
    const size_t skip = req->GetSkipTokenNum();
    meta.host_slots.push_back(slot);
    host_needs_clear.push_back(skip > 0 ? 0 : 1);
    // terminal = 本步之后该请求就结束 ⇒ 状态池里这一行的 rec 状态不会再被任何东西读，
    // scatter 是死写（可整段跳过，省 18×S 条 transpose）。判据与
    // request_finish_checker.h 的 IsRequestFinished 对齐：prefill 会采出 1 个 token，而
    // output_tokens 初值 = input_tokens ⇒ max_new_tokens == 1 时本步即末步（此时
    // output_tokens.size() = input + 1 >= input + max_new_tokens）。
    //  · 中间 prefill 段（split-fuse）不采样、之后还要续算 ⇒ 要求 is_last_prefill_step；
    //  · max_new_tokens == 0 表示"不限"（IsRequestFinished 那条分支要求 > 0），不算 terminal；
    //  · PD 分列（kv_to_remote/kv_from_remote）时状态要交给对端，保守不做这个优化。
    const bool terminal = req->is_last_prefill_step && req->sampling_config != nullptr &&
                          req->sampling_config->max_new_tokens == 1 && !req->kv_to_remote && !req->kv_from_remote;
    meta.prefill_terminal.push_back(terminal ? 1 : 0);
    // 快照任务表：prefill 只物化末态一行（判定见 FillGdnSnapshotTasks）。
    FillGdnSnapshotTasks(shared, *req, slot, config_.runtime_config.attn_backend_config.block_token_num,
                         /*end_state_pos=*/skip + req->GetInputIdsLength(), /*mtp_decode_rows=*/0,
                         /*publish_enabled=*/config_.runtime_config.linear_attn_snapshot_enabled);
    if (config_.runtime_config.linear_attn_prefill_snapshot_enabled && shared.snapshot_layout != nullptr) {
      const size_t block = config_.runtime_config.attn_backend_config.block_token_num;
      const size_t end = skip + req->GetInputIdsLength();
      const size_t count = std::min(req->swa_kv_cache_block_idx_offsets.size(), req->swa_kv_cache_blocks.size());
      for (size_t i = 0; i < count; ++i) {
        const size_t boundary = (req->swa_kv_cache_block_idx_offsets[i] + 1) * block;
        if (boundary > skip && boundary < end) {
          meta.prefill_snapshots.push_back({meta.prefill_request_count, static_cast<int32_t>(boundary - skip),
                                            static_cast<int32_t>(req->swa_kv_cache_blocks[i])});
        }
      }
    }
    meta.host_cu_seqlens.push_back(meta.host_cu_seqlens.back() + static_cast<int32_t>(req->GetInputIdsLength()));
    ++meta.prefill_request_count;
  }
  meta.prefill_token_count = meta.host_cu_seqlens.back();
  // decode builder 的 slot_indices 偏移需要 prefill 计数。
  shared.prefill_request_count = meta.prefill_request_count;

  if (std::max<size_t>(meta.host_slots.size(), 1) > shared.slot_capacity) {
    KLLM_THROW(fmt::format("GDN prefill request count {} exceeds slot_indices capacity {}.", meta.host_slots.size(),
                           shared.slot_capacity));
  }
  if (meta.host_cu_seqlens.size() > shared.cu_seqlens_capacity) {
    KLLM_THROW(fmt::format("GDN cu_seqlens size {} exceeds capacity {}.", meta.host_cu_seqlens.size(),
                           shared.cu_seqlens_capacity));
  }

  // block_id 越池（> N，物理可用 block 数）会越界读，直接报错而非静默跳过。
  // 量纲 = block layout 绑定的 N（meta InitGdnStatePool 分配即绑定）。
  const int64_t block_capacity = static_cast<int64_t>(block_layout->GetNumSlots()) - 1;
  for (size_t i = 0; i < meta.host_slots.size(); ++i) {
    KLLM_CHECK_WITH_INFO(
        meta.host_slots[i] <= block_capacity,
        fmt::format("GDN state slot {} exceeds block layout capacity {}.", meta.host_slots[i], block_capacity));
  }
  if (meta.host_slots.empty()) meta.host_slots.push_back(0);
  if (meta.host_cu_seqlens.size() == 1) meta.host_cu_seqlens.push_back(0);

  if (meta.prefill_request_count > 0) {
    KLLM_CHECK_WITH_INFO(meta.host_slots.size() >= static_cast<size_t>(meta.prefill_request_count),
                         "GDN host_slots too short for prefill metadata.");
    meta.prefill_host_slots.assign(meta.host_slots.begin(), meta.host_slots.begin() + meta.prefill_request_count);
  }

  // 续传 = prefill 且 cached > 0（块已具备 H@cached，从断点继续）。
  {
    const size_t np = static_cast<size_t>(meta.prefill_request_count);
    meta.prefill_is_continuation.assign(np, 0);
    bool any = false;
    for (size_t i = 0; i < np && i < meta.host_slots.size(); ++i) {
      if ((i < host_needs_clear.size() && host_needs_clear[i] == 0) && meta.host_slots[i] > 0) {
        meta.prefill_is_continuation[i] = 1;
        any = true;
      }
    }
    if (!any) meta.prefill_is_continuation.clear();
  }

  auto stream = config_.context->device->GetPrimaryComputeStream();
  MemcpyAsync(shared.slot_indices_buf.GetPtr<void>(), meta.host_slots.data(), meta.host_slots.size() * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(shared.cu_seqlens_buf.GetPtr<void>(), meta.host_cu_seqlens.data(),
              meta.host_cu_seqlens.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
  // conv 的 has_initial_state（int32，DEV）也在这里一次上传：全 GDN 层复用同一份 device
  // 缓冲，层内不再逐层 H2D。prefill_is_continuation 为空 = 全 fresh = 全 0。
  {
    const size_t np = static_cast<size_t>(meta.prefill_request_count);
    meta.host_has_initial.assign(np, 0);
    for (size_t i = 0; i < np && i < meta.prefill_is_continuation.size(); ++i) {
      meta.host_has_initial[i] = meta.prefill_is_continuation[i] ? 1 : 0;
    }
    if (np > 0) {
      // 该缓冲由 Qwen35SharedAttentionMeta::Init 按 slot_capacity 分配；手工构造 meta 的
      // 调用方（单测）必须自己分配，否则 MemcpyAsync 会拿到空指针。
      KLLM_CHECK_WITH_INFO(shared.prefill_has_initial_buf.GetPtr<void>() != nullptr,
                           "Qwen35SharedAttentionMeta::prefill_has_initial_buf not allocated (meta Init).");
      MemcpyAsync(shared.prefill_has_initial_buf.GetPtr<void>(), meta.host_has_initial.data(),
                  np * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
    }
  }
  for (size_t i = 0; i < meta.host_slots.size() && i < host_needs_clear.size(); ++i) {
    if (host_needs_clear[i] && meta.host_slots[i] > 0) {
      // 新块清零（slot 边界已在上方校验 <= N 且 > 0）。
      ResetFreshGdnSlot(*block_layout, shared.state_buffer, meta.host_slots[i], stream, config_.context);
    }
  }

  // 全 fresh ⇒ 每个 seq 的 h0 恒为 0（上一步刚把整槽清零）⇒ prefill 不必做 rec gather，
  // 直接把 h0 指向一块常驻零缓冲：每步省 18×S 次 transpose（每 seq 每层 1 次）。
  // 缓冲惰性扩容、**只在扩容时清一次零**，之后恒只读 ⇒ 任意 ≤ 容量的批直接用前缀。
  // 混合批（fresh + 续算）不走这条路：h0 不一致，只能照常 gather。
  meta.prefill_all_fresh = false;
#ifdef ENABLE_KUNLUN
  {
    const size_t np = static_cast<size_t>(meta.prefill_request_count);
    bool all_fresh = np > 0 && np <= meta.host_slots.size() && np <= host_needs_clear.size();
    for (size_t i = 0; all_fresh && i < np; ++i) {
      all_fresh = host_needs_clear[i] != 0 && meta.host_slots[i] > 0;
    }
    if (all_fresh) {
      // 每个 seq 的 h0 元素数 = [HV, V, K]（池内布局）；算子侧只关心总元素数。
      const size_t per = block_layout->RecSlotBytes() / GetTypeSize(GdnBlockLayout::RecPoolDtype());
      // h0 的元素类型 = aux（GdnAuxDtype）：bf16 激活 → FP32、fp16 激活 → FP16。
      const size_t aux_bytes =
          config_.runtime_config.inter_data_type == TYPE_FP16 ? sizeof(uint16_t) : sizeof(float);
      if (shared.gdn_zero_h0_seqs < np) {
        const size_t bytes = np * per * aux_bytes;
        shared.gdn_zero_h0_buf = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {bytes});
        ZeroRegion(config_.context, stream, shared.gdn_zero_h0_buf.GetPtr<void>(), bytes);
        shared.gdn_zero_h0_seqs = np;
        KLLM_LOG_INFO << fmt::format("Qwen35 GDN zero-h0 buffer grown: seqs={} bytes={}", np, bytes);
      }
      meta.prefill_all_fresh = true;
    }
  }
#endif

  shared.slot_indices_buf.shape = {meta.host_slots.size()};
  shared.cu_seqlens_buf.shape = {meta.host_cu_seqlens.size()};
}

#ifdef ENABLE_CUDA
void Qwen35FlashAttentionMetaBuilder::PreparePrefillKernelMeta(Qwen35FlashAttentionMeta& meta,
                                                               Qwen35SharedAttentionMeta& shared) {
  GdnBlockLayout* block_layout = shared.block_layout;
  const int num_seqs = meta.prefill_request_count;
  const int num_tokens = meta.prefill_token_count;
  const std::vector<int32_t>& cu_seqlens_host = meta.host_cu_seqlens;
  const std::vector<int32_t>& slots_host = meta.prefill_host_slots;
  std::vector<uint8_t> has_initial_host = meta.prefill_is_continuation;
  if (has_initial_host.empty()) has_initial_host.assign(num_seqs, 0);

  auto& cache = shared.prefill_meta_cache;
  const bool meta_hit = cache.valid && cache.num_tokens == num_tokens && cache.chunk_size == kGdnChunkSize &&
                        cache.cu_seqlens == cu_seqlens_host && cache.slots == slots_host &&
                        cache.has_initial == has_initial_host;

  auto stream = config_.context->device->GetPrimaryComputeStream();
  if (!meta_hit) {
    const int chunk_size = kGdnChunkSize;
    cache.cu_seqlens_dev.realloc_i32(num_seqs + 1);
    MemcpyAsync(cache.cu_seqlens_dev.p, cu_seqlens_host.data(), (num_seqs + 1) * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                stream);

    std::vector<int32_t> chunk_offsets_host = {0};
    std::vector<int32_t> chunk_indices_host;
    int NT = 0;
    for (int s = 0; s < num_seqs; ++s) {
      const int L_s = cu_seqlens_host[s + 1] - cu_seqlens_host[s];
      const int NT_s = static_cast<int>(DivRoundUp(static_cast<size_t>(L_s), static_cast<size_t>(chunk_size)));
      for (int c = 0; c < NT_s; ++c) {
        chunk_indices_host.push_back(s);  // seq_idx
        chunk_indices_host.push_back(c);  // chunk_id_in_seq
      }
      chunk_offsets_host.push_back(chunk_offsets_host.back() + NT_s);
      NT += NT_s;
    }
    if (NT < 1) NT = 1;
    cache.chunk_offsets_dev.realloc_i32(num_seqs + 1);
    cache.chunk_indices_dev.realloc_i32(NT * 2);
    MemcpyAsync(cache.chunk_offsets_dev.p, chunk_offsets_host.data(), (num_seqs + 1) * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, stream);
    MemcpyAsync(cache.chunk_indices_dev.p, chunk_indices_host.data(), static_cast<size_t>(NT) * 2 * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, stream);

    // conv1d helper（多 seq varlen）：cache_indices [N,8] [s,0]=slot_s（stride BAKED=8）。
    std::vector<int32_t> cache_indices_2d_host(static_cast<size_t>(num_seqs) * 8, 0);
    for (int s = 0; s < num_seqs; ++s) {
      cache_indices_2d_host[s * 8] = slots_host[s];
    }
    cache.conv_has_initial_dev.realloc_u8(num_seqs);
    cache.conv_cache_indices_dev.realloc_i32(num_seqs * 8);
    MemcpyAsync(cache.conv_has_initial_dev.p, has_initial_host.data(), num_seqs * sizeof(uint8_t),
                MEMCPY_HOST_TO_DEVICE, stream);
    MemcpyAsync(cache.conv_cache_indices_dev.p, cache_indices_2d_host.data(),
                static_cast<size_t>(num_seqs) * 8 * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);

    // per-seq pool row offsets for chunk_h (int64)。Sign splits read/write:
    // positive = seq has prior state (read + write)，negative = fresh seq whose
    // final state must still land in the pool row (write only)，0 = slot<=0 has
    // no pool row (skip both)。
    const size_t rec_row_stride_elems = block_layout->RecRowStrideElems();
    std::vector<int64_t> h0_offsets_host(static_cast<size_t>(num_seqs), 0);
    for (int s = 0; s < num_seqs; ++s) {
      if (slots_host[s] > 0) {
        const int64_t off = static_cast<int64_t>(slots_host[s]) * static_cast<int64_t>(rec_row_stride_elems);
        h0_offsets_host[s] = has_initial_host[s] ? off : -off;
      }
    }
    cache.h0_offsets_dev.realloc_i64(num_seqs);
    MemcpyAsync(cache.h0_offsets_dev.p, h0_offsets_host.data(), num_seqs * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                stream);

    cache.valid = true;
    cache.num_tokens = num_tokens;
    cache.chunk_size = chunk_size;
    cache.num_chunks = NT;
    cache.cu_seqlens = cu_seqlens_host;
    cache.slots = slots_host;
    cache.has_initial = has_initial_host;
  }

  meta.num_seqs = num_seqs;
  // num_chunks 必须是本批真实 NT。chunk_indices_dev.bytes 是"容量"（Realloc 只增
  // 不减）：前一批 NT 更大时按容量取数会多出陈旧 chunk 块，chunk_o 以陈旧
  // (s,c)+陈旧 cu_seqlens 算出的行区间可落在本批活 token 上，再把未初始化
  // workspace 的 h/g 写进无辜请求的 o（NaN 传染 → 全 token 0"!"）。
  meta.num_chunks = cache.num_chunks;
  meta.cu_seqlens_dev = static_cast<int32_t*>(cache.cu_seqlens_dev.p);
  meta.chunk_offsets_dev = static_cast<int32_t*>(cache.chunk_offsets_dev.p);
  meta.chunk_indices_dev = static_cast<int32_t*>(cache.chunk_indices_dev.p);
  meta.h0_offsets_dev = static_cast<int64_t*>(cache.h0_offsets_dev.p);
  meta.conv_has_initial_dev = static_cast<uint8_t*>(cache.conv_has_initial_dev.p);
  meta.conv_cache_indices_dev = static_cast<int32_t*>(cache.conv_cache_indices_dev.p);
  meta.cu_seqlens_host = cu_seqlens_host.data();
}
#elif defined(ENABLE_DCU)
void Qwen35FlashAttentionMetaBuilder::PreparePrefillKernelMeta(Qwen35FlashAttentionMeta& meta,
                                                               Qwen35SharedAttentionMeta& shared) {
  constexpr int kChunkSize = 64;
  auto& cache = shared.prefill_meta_cache;
  std::vector<uint8_t> initial = meta.prefill_is_continuation;
  if (initial.empty()) initial.assign(static_cast<size_t>(meta.prefill_request_count), 0);
  const bool hit = cache.valid && cache.cu_seqlens == meta.host_cu_seqlens && cache.slots == meta.prefill_host_slots &&
                   cache.has_initial == initial;
  if (!hit) {
    cache.host_chunk_indices_i64.clear();
    cache.host_chunk_offsets_i64.assign(1, 0);
    for (int seq = 0; seq < meta.prefill_request_count; ++seq) {
      const int length = meta.host_cu_seqlens[seq + 1] - meta.host_cu_seqlens[seq];
      const int chunks = (length + kChunkSize - 1) / kChunkSize;
      for (int chunk = 0; chunk < chunks; ++chunk) {
        cache.host_chunk_indices_i64.push_back(seq);
        cache.host_chunk_indices_i64.push_back(chunk);
      }
      cache.host_chunk_offsets_i64.push_back(cache.host_chunk_offsets_i64.back() + chunks);
    }
    const size_t chunks = cache.host_chunk_indices_i64.size() / 2;
    if (cache.chunk_indices_i64_buf.GetElementNumber() < chunks * 2) {
      cache.chunk_indices_i64_buf = Tensor(LOCATION_DEVICE, TYPE_INT64, {chunks, 2});
    }
    const size_t sequences = static_cast<size_t>(meta.prefill_request_count);
    if (cache.chunk_offsets_i64_buf.GetElementNumber() < sequences + 1) {
      cache.chunk_offsets_i64_buf = Tensor(LOCATION_DEVICE, TYPE_INT64, {sequences + 1});
      cache.conv_initial_u8_buf = Tensor(LOCATION_DEVICE, TYPE_UINT8, {sequences});
    }
    cache.cu_seqlens = meta.host_cu_seqlens;
    cache.slots = meta.prefill_host_slots;
    cache.has_initial = std::move(initial);
    auto stream = config_.context->device->GetPrimaryComputeStream();
    MemcpyAsync(cache.chunk_indices_i64_buf.GetPtr<void>(), cache.host_chunk_indices_i64.data(),
                chunks * 2 * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE, stream);
    MemcpyAsync(cache.chunk_offsets_i64_buf.GetPtr<void>(), cache.host_chunk_offsets_i64.data(),
                (sequences + 1) * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE, stream);
    MemcpyAsync(cache.conv_initial_u8_buf.GetPtr<void>(), cache.has_initial.data(), sequences, MEMCPY_HOST_TO_DEVICE,
                stream);
    cache.num_chunks = static_cast<int>(chunks);
    cache.valid = true;
  }
  meta.num_chunks = cache.num_chunks;
}
#endif  // ENABLE_CUDA / ENABLE_DCU

// ── Paged builder（decode 侧）─────────────────────────────────────────────

void Qwen35PagedAttentionMetaBuilder::Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) {
  StandardPagedAttentionMetaBuilder::Build(meta, shared_meta);
  // The MTP draft layer uses full attention and never consumes GDN state.
  if (static_cast<Qwen35SharedAttentionMeta&>(shared_meta).run_mode == RunMode::kNextN) {
    return;
  }
  PrepareGdnDecodeMeta(meta, static_cast<Qwen35SharedAttentionMeta&>(shared_meta));
}

void Qwen35PagedAttentionMetaBuilder::PrepareGdnDecodeMeta(PagedAttentionMeta& meta,
                                                           Qwen35SharedAttentionMeta& shared) {
  GdnBlockLayout* block_layout = shared.block_layout;
  KLLM_CHECK_WITH_INFO(shared.state_buffer.GetPtr<void>() != nullptr,
                       "Qwen35SharedAttentionMeta::state_buffer not allocated (meta InitGdnStatePool).");

  auto stream = config_.context->device->GetPrimaryComputeStream();
  // slot_indices = [prefill np | decode nd]，本 bucket 从 (np + d0) 追加。
  const int np = shared.prefill_request_count;
  const int d0 = shared.decode_request_count;
  const size_t bs = meta.dp_reqs.size();

  std::vector<int32_t> slots_host;
  slots_host.reserve(bs);
  for (const auto* req : meta.dp_reqs) {
    if (req == nullptr) continue;
    const int32_t slot = static_cast<int32_t>(shared.slot_resource->Get(req->req_id)) + 1;
    slots_host.push_back(slot);
    // 快照任务表：decode 段逐 token 物化版本行（判定见 FillGdnSnapshotTasks）。
    const int versions = block_layout->StateVersionNum();
    FillGdnSnapshotTasks(
        shared, *req, slot, config_.runtime_config.attn_backend_config.block_token_num,
        /*end_state_pos=*/static_cast<size_t>(std::max(req->kv_cached_token_num, 0)) + req->GetInputIdsLength(),
        /*mtp_decode_rows=*/versions > 1 ? static_cast<int>(req->GetInputIdsLength()) : 0,
        /*publish_enabled=*/config_.runtime_config.linear_attn_snapshot_enabled);
    ++shared.decode_request_count;
  }

  if (static_cast<size_t>(np + shared.decode_request_count) > shared.slot_capacity) {
    KLLM_THROW(fmt::format("GDN request count {} exceeds slot_indices capacity {}.", np + shared.decode_request_count,
                           shared.slot_capacity));
  }
  // block_id 越池/封顶校验，与 prefill 侧同口径（量纲 = layout 的 N）。
  const int64_t block_capacity = static_cast<int64_t>(block_layout->GetNumSlots()) - 1;
  for (const int32_t slot : slots_host) {
    KLLM_CHECK_WITH_INFO(slot <= block_capacity,
                         fmt::format("GDN state slot {} exceeds block layout capacity {}.", slot, block_capacity));
  }
  if (!slots_host.empty()) {
    MemcpyAsync(shared.slot_indices_buf.GetPtr<int32_t>() + np + d0, slots_host.data(),
                slots_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
    shared.slot_indices_buf.shape = {static_cast<size_t>(np + shared.decode_request_count)};
  }

  // MTP spec-decode metadata（needs the GDN slots assigned just above)。
  // decode 永不清零（状态每步累积）；spec 行按 bucket 追加，前缀和跨 bucket 拼接。
  if (shared.spec_capacity > 0 && !slots_host.empty()) {
    const int num_slots = static_cast<int>(block_layout->GetNumSlots());
    // 列数 = 1+mtp（Qwen35SharedAttentionMeta::Init 按 mtp_step_num 分配；
    // 行 flat 索引 = step*num_slots + slot，per-layer 连续布局）。
    const size_t spec_cols = shared.rec_state_indices_buf.shape[1];
    std::vector<int32_t> num_accepted_host;
    std::vector<int32_t> rec_rows_host;
    std::vector<int32_t> qstart_host;
    num_accepted_host.reserve(bs);
    rec_rows_host.reserve(bs * spec_cols);
    qstart_host.reserve(bs + 1);
    qstart_host.push_back(static_cast<int32_t>(shared.decode_qstart_total));
    size_t j = 0;  // 非空 req 在 slots_host 中的游标
    for (size_t i = 0; i < bs; ++i) {
      const auto* req = meta.dp_reqs[i];
      if (req == nullptr) continue;
      const int slot = slots_host[j++];
      // kernel 以 num_accepted-1 读 state step；恒 1 = 永远读 step 0 → 接受后状态回退。
      num_accepted_host.push_back(req->num_accepted_tokens);
      // rec_state_indices [step0_row, ..., step_mtp_row] = [slot,
      // num_slots+slot, ...]: 每 token 步一行，kernel 按 i_t 列写回。
      for (size_t step = 0; step < spec_cols; ++step) {
        rec_rows_host.push_back(slot + static_cast<int>(step) * num_slots);
      }
      // decode_query_start_loc: prefix sum of per-req query lengths。
      shared.decode_qstart_total += req->GetInputIdsLength();
      qstart_host.push_back(static_cast<int32_t>(shared.decode_qstart_total));
    }
    MemcpyAsync(shared.num_accepted_buf.GetPtr<int32_t>() + d0, num_accepted_host.data(),
                num_accepted_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
    MemcpyAsync(shared.rec_state_indices_buf.GetPtr<int32_t>() + static_cast<size_t>(d0) * spec_cols,
                rec_rows_host.data(), rec_rows_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
    // 前缀和跨 bucket 拼接：本 bucket 写 [d0, d0+bs+1)，与下一 bucket 首元素重叠一致。
    MemcpyAsync(shared.decode_query_start_loc_buf.GetPtr<int32_t>() + d0, qstart_host.data(),
                qstart_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
    shared.num_accepted_buf.shape = {static_cast<size_t>(shared.decode_request_count)};
    shared.rec_state_indices_buf.shape = {static_cast<size_t>(shared.decode_request_count), spec_cols};
    shared.decode_query_start_loc_buf.shape = {static_cast<size_t>(shared.decode_request_count) + 1};
  }
}

}  // namespace ksana_llm
