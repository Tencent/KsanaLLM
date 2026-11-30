/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Kunlun sparse MLA for GLM-5.3-Flash (rope dim 0, bf16 latent).
// q is [tokens, heads, kv_lora] and kv is [tokens, kv_lora]. This model has
// rope 0, and that is the width passed to dsa_prefill. Output is the latent
// width only.
// Indices stay on the device. dsa_prefill uses topk as the row stride and then
// gathers every column inside the causal window, with no -1 skip. The shared
// buffer is even-aligned on Kunlun (2052 for the GLM kpool budget of 2051),
// not the CUDA align64 storage width. Its actual stride is also XFA's topk.
// Prefill reads the packed compressed KV and is causal. A split-fuse step that
// continues an earlier chunk reports how many rows its request already wrote;
// the packed prefix is gathered into a dense view so the kernel's request-local
// indexing sees [prefix rows | new rows].
// Several requests in one step stay separate sequences: qlod/kvlod are the
// per-request prefix sums, and each index is a logical position inside its
// own request. BF16 still stores into the shared slab, where block blk is
// block_size bytes later. INT8 attention uses a separate per-layer pool whose
// slot is block_id * block_token_num + token_in_block; block 0 is the dummy
// page and is not a live token. Decode writes the new latent into the
// slot of position kv_len - 1, gathers those rows on device into logical
// order, and attends that sequence without a causal mask. A decode
// step may hold one token from each of several requests and reads their cached
// history through its own paged path.

#include <infer_ops.h>
#include <xpu/runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "cache_manager/cache_layout/glm5_int8_kv.h"
#include "configure/environment.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"
#include "layers/flash_sparse_mla_attention_layer.h"
#include "layers/kpool_types.h"
#include "layers/kunlun/kunlun_kernel_check.h"
#include "layers/paged_sparse_mla_attention_layer.h"
#include "utils/logger.h"
#include "utils/singleton.h"
#include "utils/utils.h"

namespace ksana_llm {

namespace {


// qlod and kvlod are prefix sums. A null qlod is one query span over the whole
// kv (decode). Prefix-free prefill shares one LoD; a continuation has separate
// query/KV LoDs. Each index is local to its request's KV and must be
// mapped to the concatenated-KV row before the XFA sparse attention call.
XPUStream PrefillSideStream(int max_query_len, int64_t query_rows) {
  // Match xsglang's EXTEND-only gather scheduling, not its decode path. Short
  // requests keep the single stream: the gather pipeline is amortized by long
  // query spans. An explicit KSANA_DSA_PREFILL_SIDE=0 retains the serial path
  // for regression/diagnosis; absence enables long-prefill gather by default.
  // The side stream must differ from compute or the three-slot ring deadlocks.
  static const bool enable = std::getenv("KSANA_DSA_PREFILL_SIDE") == nullptr ||
                             IsEnvEnabled("KSANA_DSA_PREFILL_SIDE");
  static bool logged = false;
  if (!logged) {
    logged = true;
    KLLM_LOG_INFO << "DSA prefill side stream " << (enable ? "on" : "off");
  }
  // xsglang gates the gather on the forward mode alone, so a multi-request
  // EXTEND step gathers even when every request is short. This layer gates on
  // the longest single request instead, which keeps a step of N x 512 on the
  // serial path however many rows it carries. KSANA_DSA_PREFILL_SIDE_MIN_ROWS
  // adds a row-count gate for the A/B: unset (0) keeps the existing behaviour.
  static const int64_t min_rows = [] {
    const char* value = std::getenv("KSANA_DSA_PREFILL_SIDE_MIN_ROWS");
    return value == nullptr ? static_cast<int64_t>(0) : static_cast<int64_t>(std::atoll(value));
  }();
  const bool long_query = max_query_len >= 2048;
  const bool many_rows = min_rows > 0 && query_rows >= min_rows;
  XPUStream side = nullptr;
  if (enable && (long_query || many_rows)) {
    static XPUStream created = nullptr;
    if (created == nullptr && xpu_stream_create(&created) != 0) {
      created = nullptr;
    }
    side = created;
  }
  return side;
}

// Persistent softmax scratch. Freed and grown only when a larger step arrives,
// so a layer does not xpu_malloc on the hot path.
struct DsaScratch {
  void* max_logits = nullptr;
  void* lse = nullptr;
  size_t float_bytes = 0;
  void* lod = nullptr;
  size_t lod_bytes = 0;
  void* global_indices = nullptr;
  size_t index_bytes = 0;
  void* padded_kv = nullptr;
  size_t kv_bytes = 0;
  // Only a split-fuse continuation reads the rows an earlier chunk already wrote,
  // so this stays empty on the common path.
  void* prefix_kv = nullptr;
  size_t prefix_kv_bytes = 0;
};

DsaScratch& Scratch() {
  // Per thread: the draft forward and the main forward overlap (see the threading contract above).
  thread_local DsaScratch scratch;
  return scratch;
}

// A decode step only adds `batch` rows to the gather buffer, so sizing a buffer
// exactly to the current step reallocates on every step. Reserve 1.5x with a
// small floor instead; these buffers stay bounded by the max sequence length.
size_t GrownCapacity(size_t bytes) { return bytes + std::max<size_t>(bytes / 2, 4096); }

Status GrowDevice(void** ptr, size_t* cap, size_t bytes, void* stream) {
  if (*cap >= bytes) {
    return Status();
  }
  if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA gather grow could not drain its stream");
  }
  const size_t grown = GrownCapacity(bytes);
  xpu_free(*ptr);
  *ptr = nullptr;
  *cap = 0;
  if (xpu_malloc(ptr, grown) != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA failed to grow the decode gather buffer");
  }
  *cap = grown;
  return Status();
}

// Physical slot ids for one int8 store. The four int8 store paths (prefill, chain, decode, ranked) grow the same
// shape, so it lives next to GrowDevice instead of being redeclared in each branch.
struct Int8LocBuf {
  void* loc = nullptr;
  size_t cap = 0;
};

Status GrowInt8LocBuffer(Int8LocBuf& buf, size_t rows, void* stream) {
  return GrowDevice(&buf.loc, &buf.cap, rows * sizeof(int32_t), stream);
}

// Quantize [rows, kv_lora] bf16 latents into the flat int8 mixed pool at the physical slots `loc`. The pool row is
// the int8 latent plus one fp32 scale per 128 dims (528 bytes for a 512-wide latent), and num_slots bounds the
// addressing the kernel derives from `loc`.
Status StoreInt8Latents(baidu::xpu::api::Context* ctx, const uint16_t* latents, int32_t* loc, uint16_t* cache,
                        int32_t rows, int32_t kv_lora, int64_t num_slots) {
  const size_t token_bytes = Glm5Int8MixedTokenBytes(static_cast<size_t>(kv_lora));
  if (token_bytes == 0 || num_slots <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA int8 pool has no live slots");
  }
  const int rc = infer_ops::quantize_mla_kv_cache_split<::bfloat16, int32_t, int8_t, ::bfloat16>(
      ctx, reinterpret_cast<const ::bfloat16*>(latents), loc, reinterpret_cast<int8_t*>(cache), rows, kv_lora,
      /*k_rope_dim=*/0, kv_lora, static_cast<int64_t>(token_bytes), kGlm5Int8QuantBlock, num_slots);
  if (rc != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA int8 latent store failed");
  }
  return Status();
}

Status EnsureScratch(DsaScratch* scratch, size_t float_bytes, size_t lod_bytes, void* stream, size_t index_bytes = 0,
                     size_t kv_bytes = 0, size_t prefix_kv_bytes = 0) {
  // These buffers are written by async prefill kernels and the Kunlun runtime has
  // no stream-ordered free, so drain the stream before replacing them (same guard
  // as ReserveScratch). If the wait fails the buffers are left alone.
  if (scratch->float_bytes < float_bytes) {
    if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA scratch grow could not drain its stream");
    }
    const size_t grown = GrownCapacity(float_bytes);
    xpu_free(scratch->max_logits);
    xpu_free(scratch->lse);
    scratch->max_logits = nullptr;
    scratch->lse = nullptr;
    scratch->float_bytes = 0;
    if (xpu_malloc(&scratch->max_logits, grown) != 0 || xpu_malloc(&scratch->lse, grown) != 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA failed to allocate softmax scratch");
    }
    scratch->float_bytes = grown;
  }
  if (lod_bytes > 0 && scratch->lod_bytes < lod_bytes) {
    if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA lod grow could not drain its stream");
    }
    const size_t grown = GrownCapacity(lod_bytes);
    xpu_free(scratch->lod);
    scratch->lod = nullptr;
    scratch->lod_bytes = 0;
    if (xpu_malloc(&scratch->lod, grown) != 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA failed to allocate the lod");
    }
    scratch->lod_bytes = grown;
  }
  if (index_bytes > scratch->index_bytes) {
    if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA index scratch grow could not drain its stream");
    }
    xpu_free(scratch->global_indices);
    scratch->global_indices = nullptr;
    scratch->index_bytes = 0;
    const size_t grown = GrownCapacity(index_bytes);
    if (xpu_malloc(&scratch->global_indices, grown) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA could not allocate index scratch");
    }
    scratch->index_bytes = grown;
  }
  if (kv_bytes > scratch->kv_bytes) {
    if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA KV scratch grow could not drain its stream");
    }
    xpu_free(scratch->padded_kv);
    scratch->padded_kv = nullptr;
    scratch->kv_bytes = 0;
    const size_t grown = GrownCapacity(kv_bytes);
    if (xpu_malloc(&scratch->padded_kv, grown) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA could not allocate padded KV scratch");
    }
    scratch->kv_bytes = grown;
  }
  if (prefix_kv_bytes > scratch->prefix_kv_bytes) {
    if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA prefix KV scratch grow could not drain its stream");
    }
    xpu_free(scratch->prefix_kv);
    scratch->prefix_kv = nullptr;
    scratch->prefix_kv_bytes = 0;
    const size_t grown = GrownCapacity(prefix_kv_bytes);
    if (xpu_malloc(&scratch->prefix_kv, grown) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA could not allocate prefix KV scratch");
    }
    scratch->prefix_kv_bytes = grown;
  }
  return Status();
}

Status RunDenseSparseMla(baidu::xpu::api::Context* ctx, void* stream, const uint16_t* q, const uint16_t* kv,
                         const int32_t* indices, uint16_t* out, int tokens, int kv_len, int heads, int kv_lora,
                         int index_cols, float scale, bool causal, const std::vector<int>* qlod_in = nullptr,
                         const int* qlod_device = nullptr, XPUStream side_stream = nullptr,
                         const std::vector<int>* kvlod_in = nullptr, const int* kvlod_device = nullptr) {
  if (tokens <= 0 || kv_len <= 0 || kv_len == std::numeric_limits<int32_t>::max() ||
      heads <= 0 || kv_lora <= 0 || index_cols <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA shape is empty");
  }
  std::vector<int> owned_qlod;
  std::vector<int> owned_kvlod;
  const std::vector<int>* qlod = qlod_in;
  const std::vector<int>* kvlod = kvlod_in;
  if (qlod == nullptr) {
    owned_qlod = {0, tokens};
    owned_kvlod = {0, kv_len};
    qlod = &owned_qlod;
    kvlod = &owned_kvlod;
  } else if (kvlod == nullptr) {
    kvlod = qlod;
  }
  if (qlod->size() < 2 || qlod->front() != 0 || qlod->back() != tokens) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA qlod does not cover the queries");
  }
  if (kvlod->size() != qlod->size() || kvlod->front() != 0 || kvlod->back() != kv_len) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA kvlod does not cover the kv");
  }
  const int batch = static_cast<int>(qlod->size()) - 1;
  int max_q = 0;
  int max_kv = 0;
  for (int seq = 0; seq < batch; ++seq) {
    max_q = std::max(max_q, (*qlod)[seq + 1] - (*qlod)[seq]);
    max_kv = std::max(max_kv, (*kvlod)[seq + 1] - (*kvlod)[seq]);
  }
  if (max_q <= 0 || max_kv <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA sequence length is empty");
  }

  DsaScratch& scratch = Scratch();
  const size_t float_bytes = static_cast<size_t>(tokens) * heads * sizeof(float);
  const bool same_lod = kvlod == qlod;
  const bool own_lod = qlod_device == nullptr || (!same_lod && kvlod_device == nullptr);
  const size_t lod_bytes = own_lod ? (qlod->size() + (same_lod ? 0 : kvlod->size())) * sizeof(int) : 0;
  const size_t index_bytes = static_cast<size_t>(tokens) * index_cols * sizeof(int32_t);
  const size_t kv_bytes = (static_cast<size_t>(kv_len) + 1) * kv_lora * sizeof(uint16_t);
  STATUS_CHECK_RETURN(EnsureScratch(&scratch, float_bytes, lod_bytes, stream, index_bytes, kv_bytes));
  const int* q_lod_device = qlod_device;
  const int* kv_lod_device = same_lod ? qlod_device : kvlod_device;
  if (own_lod) {
    auto* lod_host_dst = static_cast<int*>(scratch.lod);
    if (xpu_memcpy(lod_host_dst, qlod->data(), qlod->size() * sizeof(int), XPU_HOST_TO_DEVICE) != 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA failed to upload the lod");
    }
    q_lod_device = lod_host_dst;
    if (same_lod) {
      kv_lod_device = q_lod_device;
    } else if (xpu_memcpy(lod_host_dst + qlod->size(), kvlod->data(), kvlod->size() * sizeof(int),
                          XPU_HOST_TO_DEVICE) != 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA failed to upload the kv lod");
    } else {
      kv_lod_device = lod_host_dst + qlod->size();
    }
  }
  // XFA gathers every active column; -1 is not a masked read. Match xsglang's
  // zero-slot contract without changing the paged cache or indexer's output.
  auto* padded_kv = static_cast<::bfloat16*>(scratch.padded_kv);
  if (xdnn::constant<::bfloat16>(ctx, padded_kv, kv_lora, ::bfloat16(0.f)) != 0 ||
      xdnn::copy<::bfloat16>(ctx, reinterpret_cast<const ::bfloat16*>(kv), padded_kv + kv_lora,
                              static_cast<int64_t>(kv_len) * kv_lora) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA could not prepare the zero-slot KV view");
  }
  const int32_t* kernel_indices = indices;
  {
    auto* mapped = static_cast<int32_t*>(scratch.global_indices);
    // Every active column is mapped: the kernel walks the full row width even
    // for a narrow causal window, and XFA dereferences each mapped lane.
    if (XpuMlaGlobalIndices(stream, indices, mapped, q_lod_device, kv_lod_device, tokens, index_cols, batch) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA prefill/global index mapping failed");
    }
    kernel_indices = mapped;
  }
  const int rc =
      XpuDsaPrefill<bfloat16>(ctx, reinterpret_cast<const bfloat16*>(q),
                              reinterpret_cast<const bfloat16*>(padded_kv), kernel_indices,
                              reinterpret_cast<bfloat16*>(out), static_cast<float*>(scratch.max_logits),
                              static_cast<float*>(scratch.lse), batch, max_q, max_kv, heads, kv_lora,
                              /*rope_head_dim=*/0, qlod->data(), q_lod_device, kvlod->data(), kv_lod_device, scale,
                              causal, /*topk=*/index_cols, side_stream);
  if (rc != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA kernel failed");
  }
  return Status();
}

// The layer pointer addresses block 0. Token local of physical block blk is
// blk * block_stride_elems + local * kv_lora uint16 elements later.
Status AttentionBlockStrideElems(int block_size_bytes, int64_t* stride_elems) {
  if (block_size_bytes <= 0 || (static_cast<size_t>(block_size_bytes) % sizeof(uint16_t)) != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA block stride is not a bf16 multiple");
  }
  *stride_elems = static_cast<int64_t>(static_cast<size_t>(block_size_bytes) / sizeof(uint16_t));
  return Status();
}

int64_t CacheElemOffset(int blk, int local, int kv_lora, int64_t block_stride_elems) {
  return static_cast<int64_t>(blk) * block_stride_elems + static_cast<int64_t>(local) * kv_lora;
}

// Resolve this layer's region in the shared DSA cache. Both the prefill store and
// the paged decode path walk the same pointer table, so the walk lives here.
Status ResolveLayerCache(const Tensor* layer_kv_cache, int layer_index, uint16_t** cache) {
  const int64_t cache_index = 1 + static_cast<int64_t>(layer_index) * 2;
  if (layer_kv_cache->location != MemoryLocation::LOCATION_HOST ||
      static_cast<int64_t>(layer_kv_cache->shape[0]) <= cache_index) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA cache pointer table is invalid");
  }
  *cache = reinterpret_cast<uint16_t*>(layer_kv_cache->GetPtr<int64_t>()[cache_index]);
  if (*cache == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA cache pointer is null");
  }
  return Status();
}

Status StorePackedKv(const Tensor* layer_kv_cache, const Tensor* block_table, const int32_t* block_table_host,
                     size_t block_table_host_count, const uint16_t* packed, const std::vector<int>& lod, int kv_lora,
                     int block_token_num, int64_t block_stride_elems, int layer_index, void* stream,
                     const int32_t* lod_device, xdnn::Context* ctx, const int32_t* prefix_host,
                     const uint64_t* prefix_device) {
  if (layer_kv_cache == nullptr || block_table == nullptr || block_table->dtype != TYPE_INT32 ||
      block_table->shape.size() != 2 || block_table->shape[0] < 1 || block_token_num <= 0 || lod.size() < 2) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA prefill requires an int32 block table and a cache");
  }
  const int nseq = static_cast<int>(lod.size()) - 1;
  if (static_cast<int>(block_table->shape[0]) < nseq) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA block table has fewer rows than the prefill batch");
  }
  uint16_t* cache = nullptr;
  STATUS_CHECK_RETURN(ResolveLayerCache(layer_kv_cache, layer_index, &cache));
  const int table_cols = static_cast<int>(block_table->shape[1]);
  // The host block table is a bare pointer, so its length is carried alongside
  // it: the device table's shape says nothing about the host copy.
  if (block_table_host == nullptr || block_table_host_count < static_cast<size_t>(nseq) * table_cols) {
    return Status(RET_INVALID_ARGUMENT,
                  "Kunlun sparse MLA host block table is missing or shorter than batch x table_cols");
  }
  // Read the current table, not a pointer-keyed cache: the same backing storage
  // can contain different blocks and request boundaries on the next step.
  const int64_t num_blocks = layer_kv_cache->GetPtr<int64_t>()[0];
  if (num_blocks <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA cache has no physical blocks");
  }
  // Reference-only switch for A/B against the original page-DMA implementation.
  // It never selects a different numerical path and is off by default.
  static const bool reference_dma = IsEnvEnabled("KSANA_PREFILL_KVSTORE_DMA");
  const size_t elem = static_cast<size_t>(kv_lora) * sizeof(uint16_t);
  // A split-fuse continuation starts at the rows the previous chunks already wrote,
  // so its new rows go to `prefix + local` instead of `local`.
  const bool has_prefix = prefix_host[static_cast<size_t>(nseq)] != 0;
  for (int seq = 0; seq < nseq; ++seq) {
    const int begin = lod[static_cast<size_t>(seq)];
    const int length = lod[static_cast<size_t>(seq) + 1] - begin;
    // prefix_host is the LoD of every request's cached rows, so one request's own
    // prefix is the step between two neighbouring entries.
    const int prefix =
        has_prefix ? prefix_host[static_cast<size_t>(seq) + 1] - prefix_host[static_cast<size_t>(seq)] : 0;
    const int pages = (prefix + length + block_token_num - 1) / block_token_num;
    if (pages > table_cols) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA block table is shorter than the prefill");
    }
    for (int local = 0; local < length;) {
      // A prefix that ends mid-page clamps the first store to that page's end.
      const int pos = prefix + local;
      const int page = pos / block_token_num;
      const int in_page = pos % block_token_num;
      const int ntok = std::min(block_token_num - in_page, length - local);
      const int32_t blk = block_table_host[static_cast<size_t>(seq) * table_cols + static_cast<size_t>(page)];
      if (blk < 0 || blk >= num_blocks || (Glm5Int8KvEnabled() && blk == 0)) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA block id is outside the live cache");
      }
      // The explicit diagnostic switch retains the reference DMA path.
      if (reference_dma) {
        const int64_t off = CacheElemOffset(blk, in_page, kv_lora, block_stride_elems);
        if (xpu_memcpy_async(cache + off, packed + static_cast<size_t>(begin + local) * kv_lora,
                             static_cast<size_t>(ntok) * elem, XPU_DEVICE_TO_DEVICE,
                             static_cast<XPUStream>(stream)) != 0) {
          return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA failed to store a prefill latent");
        }
      }
      local += ntok;
    }
  }
  if (Glm5Int8KvEnabled()) {
    const size_t token_bytes = Glm5Int8MixedTokenBytes(static_cast<size_t>(kv_lora));
    const int64_t num_slots = Glm5Int8NumSlots(num_blocks, block_token_num);
    if (token_bytes == 0 || num_slots <= block_token_num) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA int8 pool has no live slots");
    }
    thread_local Int8LocBuf locs;
    STATUS_CHECK_RETURN(GrowInt8LocBuffer(locs, static_cast<size_t>(lod.back()), stream));
    if (XpuGlm5Int8PrefillLoc(stream, static_cast<int32_t*>(locs.loc), block_table->GetPtr<int32_t>(), lod_device,
                              has_prefix ? prefix_device : nullptr, lod.back(), nseq, num_blocks, table_cols,
                              block_token_num) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA int8 prefill loc failed");
    }
    return StoreInt8Latents(ctx, packed, static_cast<int32_t*>(locs.loc), cache, static_cast<int32_t>(lod.back()),
                            kv_lora, num_slots);
  }
  if (!reference_dma && XpuMlaStorePrefillKv(ctx, packed, cache, block_table->GetPtr<int32_t>(), lod_device, lod.back(),
                                             nseq, num_blocks, table_cols, block_token_num, kv_lora, block_stride_elems,
                                             has_prefix ? prefix_device : nullptr) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA device prefill KV store failed");
  }
  return Status();
}

// One side stream for every INT8 mixed-cache launch. Short queries do not get
// a second stream, and a failed create is a hard error.
//
// Threading contract for this file: the main forward runs on the execute thread and the MTP draft forward on the
// postprocess thread. They are NOT serialized: the draft goes MtpDecoder::ExecuteForward -> DraftModel::ForwardLayer
// and never enters CommonModel::Forward, so it never takes forward_mutex_, and the Waiter that could pair them is
// only enabled when max_pp_batch_num > 1 (default 1). Every data buffer below is therefore thread_local - one copy
// per thread, not one per layer: `mapped` is ~tokens*cols*4B and `xq` ~tokens*heads*kv_lora*2B, so per-layer copies
// would cost gigabytes while a per-thread copy costs one extra in the draft thread. Device streams/events are
// stateless handles and stay process-wide. If a third forward ever runs concurrently, give that path its own
// scratch instead of sharing these.
XPUStream Int8MixedSideStream() {
  static XPUStream created = nullptr;
  if (created == nullptr && xpu_stream_create(&created) != 0) {
    created = nullptr;
  }
  return created;
}

// Split-fuse sets runtime enable_prefix_caching as well. The cache-manager flag
// is the cross-request switch. INT8 mixed cache already reads a prefix by
// physical slot, and KDA restores its snapshot beside that prefix.
Status RejectInt8Unsupported(const RuntimeConfig& runtime_config) {
  if (!Glm5Int8KvEnabled()) {
    return Status();
  }
  if (runtime_config.enable_cuda_graph) {
    return Status(RET_INVALID_ARGUMENT, "kv_cache.dtype=int8 does not support CUDA graph");
  }
  if (runtime_config.enable_flexible_caching) {
    return Status(RET_INVALID_ARGUMENT, "kv_cache.dtype=int8 does not support flexible cache");
  }
  if (runtime_config.separate_prefill_decode) {
    return Status(RET_INVALID_ARGUMENT, "kv_cache.dtype=int8 does not support PD disaggregation");
  }
  if (runtime_config.attn_backend_config.block_token_num != 64) {
    return Status(RET_INVALID_ARGUMENT, "kv_cache.dtype=int8 requires 64-token blocks");
  }
  const char* l3 = std::getenv("XMLIR_D_XPU_L3_SIZE");
  if (l3 == nullptr || std::strcmp(l3, "0") != 0) {
    return Status(RET_INVALID_ARGUMENT,
                  "kv_cache.dtype=int8 requires XMLIR_D_XPU_L3_SIZE=0 before the process starts");
  }
  auto env = Singleton<Environment>::GetInstance();
  CacheManagerConfig cache_cfg;
  STATUS_CHECK_RETURN(env->GetCacheManagerConfig(cache_cfg));
  if (cache_cfg.kunlun_dummy_block_num < 1) {
    return Status(RET_INVALID_ARGUMENT, "kv_cache.dtype=int8 requires kunlun_dummy_block_num >= 1");
  }
  if (cache_cfg.enable_prefix_caching) {
    // int8 KV + prefix cache is only validated for GLM5.3 (KDA snapshot restore). Glm5Int8KvEnabled() is driven
    // purely by kv_cache.dtype, so without this model gate every int8-KV model would silently start on a path
    // those models were never tested against; they have always been rejected here.
    const auto& model_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
    if (model_cfg == nullptr || model_cfg->type != "glm5_next") {
      return Status(RET_INVALID_ARGUMENT, "kv_cache.dtype=int8 does not support prefix cache");
    }
  }
  if (cache_cfg.min_flexible_cache_num > 0) {
    return Status(RET_INVALID_ARGUMENT, "kv_cache.dtype=int8 does not support flexible cache");
  }
  GlobalCacheConnectorConfig global_cache;
  if (env->GetGlobalCacheConnectorConfig(global_cache).OK()) {
    return Status(RET_INVALID_ARGUMENT, "kv_cache.dtype=int8 does not support global cache");
  }
  PdV2RuntimeConfig pd_v2;
  if (env->GetPdV2RuntimeConfig(pd_v2).OK()) {
    return Status(RET_INVALID_ARGUMENT, "kv_cache.dtype=int8 does not support PD v2");
  }
  return Status();
}

// Both sparse MLA layers accept the same configuration and reject the same
// unsupported features, so the rule is stated once.
Status CheckSparseMlaConfig(int qk_rope_head_dim, DataType inter_data_type, int64_t kv_lora_rank, int num_heads,
                            int block_token_num) {
  if (qk_rope_head_dim != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA RoPE is not implemented");
  }
  if (inter_data_type != TYPE_BF16 || kv_lora_rank == 0 || num_heads <= 0 || block_token_num <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA expects bf16 latent");
  }
  return Status();
}

}  // namespace

Status RunInt8MixedPrefill(baidu::xpu::api::Context* ctx, void* stream, const uint16_t* q, const int32_t* indices,
                            uint16_t* out, uint16_t* cache, int tokens, int heads, int kv_lora, int index_cols,
                            float scale, const std::vector<int>& qlod, const int* qlod_device,
                            const std::vector<int>& kvlod, const int* kvlod_device, int batch, int64_t num_blocks,
                            int block_token_num, bool xbf16, bool causal, bool indices_folded = false) {
  struct Buf {
    void* p = nullptr;
    size_t cap = 0;
  };
  thread_local Buf mapped;
  thread_local Buf xq;
  // Contract: `indices_folded` is only valid when the upstream indexer already folded invalid/out-of-range
  // slots to 0 and `index_cols` is even (matching `launch_cols`). `Glm5Int8CanSkipFold` enforces the parity
  // check before skipping `XpuGlm5Int8FoldSlots`.
  const bool skip_fold = Glm5Int8CanSkipFold(indices_folded, index_cols);
  const int launch_cols = skip_fold ? index_cols : (index_cols + (index_cols & 1));
  const int64_t num_slots = Glm5Int8NumSlots(num_blocks, block_token_num);
  const size_t token_bytes = Glm5Int8MixedTokenBytes(static_cast<size_t>(kv_lora));
  const size_t index_bytes = static_cast<size_t>(tokens) * launch_cols * sizeof(int32_t);
  const size_t q_bytes = static_cast<size_t>(tokens) * heads * kv_lora * sizeof(uint16_t);
  if (num_slots <= block_token_num || token_bytes == 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA int8 pool has no live slots");
  }
  int max_q = 0;
  int max_kv = 0;
  for (int seq = 0; seq < batch; ++seq) {
    max_q = std::max(max_q, qlod[seq + 1] - qlod[seq]);
    max_kv = std::max(max_kv, kvlod[seq + 1] - kvlod[seq]);
  }
  if (max_kv <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA int8 kv length is empty");
  }
  const int32_t* kernel_indices = indices;
  if (!skip_fold) {
    STATUS_CHECK_RETURN(GrowDevice(&mapped.p, &mapped.cap, index_bytes, stream));
    if (XpuGlm5Int8FoldSlots(stream, indices, static_cast<int32_t*>(mapped.p), tokens, index_cols, launch_cols,
                             num_slots) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA int8 index fold failed");
    }
    kernel_indices = static_cast<const int32_t*>(mapped.p);
  }
  if (xbf16) {
    STATUS_CHECK_RETURN(GrowDevice(&xq.p, &xq.cap, q_bytes, stream));
    if (XpuBf16ToXbf16<bfloat16, xbfloat16_t>(ctx, reinterpret_cast<const bfloat16*>(q),
                                              static_cast<xbfloat16_t*>(xq.p),
                                              static_cast<int64_t>(tokens) * heads * kv_lora) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA int8 Q cast failed");
    }
  }
  XPUStream side = Int8MixedSideStream();
  if (side == nullptr) {
    return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA int8 side stream failed");
  }
  DsaScratch& scratch = Scratch();
  STATUS_CHECK_RETURN(EnsureScratch(&scratch, static_cast<size_t>(tokens) * heads * sizeof(float), 0, stream));
  const void* q_arg = xbf16 ? xq.p : static_cast<const void*>(q);
  const int rc = (xbf16 ? XpuDsaPrefillMixedCache : XpuDsaPrefillMixedCacheBf16)(
      ctx, q_arg, cache, kernel_indices, out, static_cast<float*>(scratch.max_logits),
      static_cast<float*>(scratch.lse), batch, max_q, max_kv, heads, kv_lora, qlod.data(), qlod_device, kvlod.data(),
      kvlod_device, scale, causal, launch_cols, num_slots, side);
  if (rc != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA int8 mixed prefill failed");
  }
  if (xbf16 &&
      XpuXbf16ToBf16<xbfloat16_t, bfloat16>(ctx, reinterpret_cast<const xbfloat16_t*>(out),
                                            reinterpret_cast<bfloat16*>(out),
                                            static_cast<int64_t>(tokens) * heads * kv_lora) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA int8 output cast failed");
  }
  return Status();
}

Status FlashSparseMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                          std::shared_ptr<Context> context, int rank) {
  max_token_num_ = runtime_config.max_step_token_num;
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));
  // Config invariants: validated once here instead of on every forward.
  STATUS_CHECK_RETURN(CheckSparseMlaConfig(qk_rope_head_dim_, inter_data_type_, static_cast<int64_t>(kv_lora_rank_),
                                          num_heads_, static_cast<int>(block_token_num_)));
  STATUS_CHECK_RETURN(RejectInt8Unsupported(runtime_config));
  if (Glm5Int8KvEnabled() &&
      !Glm5Int8MixedApplies(static_cast<size_t>(kv_lora_rank_), static_cast<size_t>(qk_rope_head_dim_))) {
    return Status(RET_INVALID_ARGUMENT, "kv_cache.dtype=int8 requires rope 0 and a 128-aligned latent");
  }
  return Status();
}

size_t FlashSparseMlaAttentionLayer::GetWorkspaceSize() { return 0; }

Status FlashSparseMlaAttentionLayer::Forward(const FlashSparseMlaAttentionInputs& inputs, Tensor* output) {
  if (inputs.q_nope == nullptr || inputs.compressed_kv == nullptr || inputs.indices == nullptr || output == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA is missing q, kv, indices, or output");
  }
  void* stream = context_->device->GetPrimaryComputeStream().Get();
  if (inputs.prefix_host == nullptr || inputs.prefix_host->location != MemoryLocation::LOCATION_HOST ||
      inputs.prefix_host->dtype != TYPE_INT32) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA prefill requires prefix_host");
  }
  const size_t prefix_n = inputs.prefix_host->GetElementNumber();
  const int32_t* prefix_host = inputs.prefix_host->GetPtr<int32_t>();
  const size_t tokens = inputs.q_nope->shape[0];
  const size_t kv_tokens = inputs.compressed_kv->shape[0];
  if (tokens == 0) {
    return Status();
  }
  if (kv_tokens != tokens || inputs.q_nope->shape[1] != static_cast<size_t>(num_heads_) * kv_lora_rank_ ||
      inputs.compressed_kv->shape[1] != kv_lora_rank_ || inputs.indices->shape[0] < tokens ||
      output->shape[0] < tokens || output->shape[1] != static_cast<size_t>(num_heads_) * kv_lora_rank_) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA prefill shapes do not match the layer");
  }
  if (inputs.qlod_host == nullptr || inputs.qlod_host->location != MemoryLocation::LOCATION_HOST ||
      inputs.qlod_host->dtype != TYPE_INT32 || inputs.qlod_host->GetElementNumber() < 2 ||
      inputs.qlod_host->GetPtr<int32_t>()[0] != 0 ||
      inputs.qlod_host->GetPtr<int32_t>()[inputs.qlod_host->GetElementNumber() - 1] != static_cast<int32_t>(tokens) ||
      inputs.qlod_device == nullptr || inputs.qlod_device->location != MemoryLocation::LOCATION_DEVICE ||
      inputs.qlod_device->dtype != TYPE_INT32 ||
      inputs.qlod_device->GetElementNumber() != inputs.qlod_host->GetElementNumber()) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA prefill requires matching host/device query LoDs");
  }
  const int32_t* host = inputs.qlod_host->GetPtr<int32_t>();
  const std::vector<int> lod(host, host + inputs.qlod_host->GetElementNumber());
  const int* lod_device = inputs.qlod_device->GetPtr<int32_t>();
  const int nseq = static_cast<int>(lod.size()) - 1;
  if (prefix_n < lod.size() || prefix_host[0] != 0 || !std::is_sorted(lod.begin(), lod.end()) ||
      !std::is_sorted(prefix_host, prefix_host + lod.size())) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA prefill LoD is missing or nonmonotonic");
  }
  // A split-fuse continuation or a cross-request hit reports the rows already stored.
  const bool has_prefix = prefix_host[nseq] != 0;
  const uint64_t* prefix_device = nullptr;
  if (has_prefix) {
    if (inputs.prefix_offsets == nullptr || inputs.prefix_offsets->dtype != TYPE_UINT64 ||
        inputs.prefix_offsets->location != MemoryLocation::LOCATION_DEVICE ||
        inputs.prefix_offsets->GetElementNumber() < lod.size()) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA continuation requires device prefix LoD");
    }
    prefix_device = inputs.prefix_offsets->GetPtr<uint64_t>();
  }
  int64_t block_stride_elems = 0;
  STATUS_CHECK_RETURN(AttentionBlockStrideElems(block_size_, &block_stride_elems));
  auto* ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream));
  Status status =
      StorePackedKv(inputs.layer_kv_cache, inputs.block_table, inputs.block_table_host, inputs.block_table_host_count,
                    inputs.compressed_kv->GetPtr<uint16_t>(), lod, static_cast<int>(kv_lora_rank_), block_token_num_,
                    block_stride_elems, layer_index_, stream, lod_device, ctx, prefix_host, prefix_device);
  if (!status.OK()) {
    return status;
  }
  const uint16_t* q = inputs.q_nope->GetPtr<uint16_t>();
  const uint16_t* kv = inputs.compressed_kv->GetPtr<uint16_t>();
  const int32_t* indices = inputs.indices->GetPtr<int32_t>();
  uint16_t* out = output->GetPtr<uint16_t>();
  int max_query_len = 0;
  for (size_t i = 1; i < lod.size(); ++i) {
    max_query_len = std::max(max_query_len, lod[i] - lod[i - 1]);
  }
  const int index_cols = static_cast<int>(inputs.indices->shape[1]);
  if (!has_prefix) {
    if (Glm5Int8KvEnabled()) {
      uint16_t* cache = nullptr;
      STATUS_CHECK_RETURN(ResolveLayerCache(inputs.layer_kv_cache, layer_index_, &cache));
      return RunInt8MixedPrefill(ctx, stream, q, indices, out, cache, static_cast<int>(tokens), num_heads_,
                                 static_cast<int>(kv_lora_rank_), index_cols, attn_scale_, lod, lod_device, lod,
                                 lod_device, nseq, inputs.layer_kv_cache->GetPtr<int64_t>()[0], block_token_num_,
                                 /*xbf16=*/true, /*causal=*/true, inputs.indices_folded);
    }
    return RunDenseSparseMla(ctx, stream, q, kv, indices, out, static_cast<int>(tokens), static_cast<int>(kv_tokens),
                             num_heads_, static_cast<int>(kv_lora_rank_), index_cols, attn_scale_, /*causal=*/true,
                             &lod, lod_device, PrefillSideStream(max_query_len, static_cast<int64_t>(tokens)));
  }
  // The kernel indexes `kv` with request-local token positions, so a continuation needs
  // the rows this request already wrote in the same view: [prefix rows | new rows].
  std::vector<int> kvlod(static_cast<size_t>(nseq) + 1, 0);
  for (int seq = 0; seq < nseq; ++seq) {
    const int prefix = prefix_host[static_cast<size_t>(seq) + 1] - prefix_host[static_cast<size_t>(seq)];
    kvlod[static_cast<size_t>(seq) + 1] =
        kvlod[static_cast<size_t>(seq)] + prefix + (lod[static_cast<size_t>(seq) + 1] - lod[static_cast<size_t>(seq)]);
  }
  const int dense_rows = kvlod.back();
  const size_t row_bytes = static_cast<size_t>(kv_lora_rank_) * sizeof(uint16_t);
  DsaScratch& scratch = Scratch();
  uint16_t* cache = nullptr;
  STATUS_CHECK_RETURN(ResolveLayerCache(inputs.layer_kv_cache, layer_index_, &cache));
  const int table_cols = static_cast<int>(inputs.block_table->shape[1]);
  const int64_t num_blocks = inputs.layer_kv_cache->GetPtr<int64_t>()[0];
  for (int seq = 0; seq < nseq; ++seq) {
    const int total = kvlod[static_cast<size_t>(seq) + 1] - kvlod[static_cast<size_t>(seq)];
    const int pages = (total + block_token_num_ - 1) / block_token_num_;
    if (pages > table_cols) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA prefix block table is shorter than the sequence");
    }
    for (int page = 0; page < pages; ++page) {
      const int32_t blk = inputs.block_table_host[static_cast<size_t>(seq) * table_cols + static_cast<size_t>(page)];
      if (blk < 0 || blk >= num_blocks || (Glm5Int8KvEnabled() && blk == 0)) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA prefix block id is outside the live cache");
      }
    }
  }
  // INT8 reads the sidecar by physical slot, so it does not gather a BF16 copy of
  // the whole history. Only the small KV LoD is uploaded.
  const size_t history_bytes = Glm5Int8KvEnabled() ? 0 : static_cast<size_t>(dense_rows) * row_bytes;
  STATUS_CHECK_RETURN(EnsureScratch(&scratch, 0, lod.size() * sizeof(int32_t), stream, 0, 0, history_bytes));
  auto* kvlod_device = static_cast<int32_t*>(scratch.lod);
  if (xpu_memcpy(kvlod_device, kvlod.data(), kvlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA failed to upload prefill KV LoD");
  }
  if (Glm5Int8KvEnabled()) {
    return RunInt8MixedPrefill(ctx, stream, q, indices, out, cache, static_cast<int>(tokens), num_heads_,
                               static_cast<int>(kv_lora_rank_), index_cols, attn_scale_, lod, lod_device, kvlod,
                               kvlod_device, nseq, num_blocks, block_token_num_, /*xbf16=*/true, /*causal=*/true,
                               inputs.indices_folded);
  }
  auto* dense = static_cast<uint16_t*>(scratch.prefix_kv);
  const int gather_rc = infer_ops::gather_cache_mla<::bfloat16, int32_t>(
      ctx, reinterpret_cast<const ::bfloat16*>(cache), reinterpret_cast<::bfloat16*>(dense),
      inputs.block_table->GetPtr<int32_t>(), kvlod_device, nullptr, block_token_num_, kv_lora_rank_, nseq, table_cols,
      block_stride_elems, kv_lora_rank_, kv_lora_rank_);
  if (gather_rc != 0) {
    return Status(RET_RUNTIME_FAILED, fmt::format("Kunlun sparse MLA prefill gather failed, rc={}", gather_rc));
  }
  // Query and KV LoD differ now; the kernel takes each row's causal bound from them, so
  // this chunk sees every earlier chunk of its own request.
  return RunDenseSparseMla(ctx, stream, q, dense, indices, out, static_cast<int>(tokens), dense_rows, num_heads_,
                           static_cast<int>(kv_lora_rank_), index_cols, attn_scale_, /*causal=*/true, &lod, lod_device,
                           PrefillSideStream(max_query_len, static_cast<int64_t>(tokens)), &kvlod, kvlod_device);
}

Status PagedSparseMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                          std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));
  // Config invariants: validated once here instead of on every forward.
  STATUS_CHECK_RETURN(CheckSparseMlaConfig(qk_rope_head_dim_, inter_data_type_, static_cast<int64_t>(kv_lora_rank_),
                                          num_heads_, static_cast<int>(block_token_num_)));
  STATUS_CHECK_RETURN(RejectInt8Unsupported(runtime_config));
  if (Glm5Int8KvEnabled() &&
      !Glm5Int8MixedApplies(static_cast<size_t>(kv_lora_rank_), static_cast<size_t>(qk_rope_head_dim_))) {
    return Status(RET_INVALID_ARGUMENT, "kv_cache.dtype=int8 requires rope 0 and a 128-aligned latent");
  }
  return Status();
}

struct DecodePlan {
  int last_layer = -1;
  int batch = 0;
  int total_kv = 0;
  std::vector<int> qlod;
  std::vector<int> kvlod;
  int64_t block_stride_elems = 0;
  void* kvlod_dev = nullptr;
  size_t kvlod_cap = 0;
  void* dense = nullptr;
  size_t dense_cap = 0;
};

DecodePlan& Plan() {
  thread_local DecodePlan plan;
  return plan;
}

Status PagedSparseMlaAttentionLayer::RunPagedChain(const PagedSparseMlaAttentionInputs& inputs, Tensor* output,
                                                   int batch, int tokens_per_seq, int q_tokens) {
  if (Glm5Int8KvEnabled()) {
    if (inputs.block_table == nullptr || inputs.block_table->dtype != TYPE_INT32 ||
        inputs.block_table->shape.size() != 2 || inputs.kv_len_host_count < static_cast<size_t>(batch) ||
        inputs.kv_len_host == nullptr || inputs.block_table_host == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA chain requires block-table and length metadata");
    }
    const int table_cols = static_cast<int>(inputs.block_table->shape[1]);
    if (inputs.block_table_host_count < static_cast<size_t>(batch) * table_cols) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA chain block table is short");
    }
    uint16_t* cache = nullptr;
    STATUS_CHECK_RETURN(ResolveLayerCache(inputs.layer_kv_cache, layer_index_, &cache));
    const int64_t num_blocks = inputs.layer_kv_cache->GetPtr<int64_t>()[0];
    // Loc and LoD are identical for every DSA layer of one verify step. Uploading
    // them again with a synchronous copy drained the device 11 times per step.
    struct ChainUpload {
      int layer = std::numeric_limits<int>::max();
      std::vector<int> qlod;
      std::vector<int> kvlod;
      // Per-sequence KV lengths, not their sum: (10,20) and (20,10) share a total but address different slots.
      std::vector<int> kv_len;
      std::vector<int32_t> loc;
      void* loc_dev = nullptr;
      size_t loc_cap = 0;
      void* qlod_dev = nullptr;
      size_t qlod_cap = 0;
      void* kvlod_dev = nullptr;
      size_t kvlod_cap = 0;
    };
    // Per-thread: the draft forward on the postprocess thread and the main forward on the execute thread both
    // reach this path, and a shared cache would hand one of them the other's plan.
    thread_local static ChainUpload up;
    void* stream = context_->device->GetPrimaryComputeStream().Get();
    auto* ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream));
    // The cached plan is only valid for the same geometry: two forwards can interleave (another ModelInput
    // slot, or a retry), and the layer index alone does not identify the step.
    const bool cached_geometry_matches =
        up.qlod.size() == static_cast<size_t>(batch) + 1 && up.kvlod.size() == static_cast<size_t>(batch) + 1 &&
        up.loc.size() == static_cast<size_t>(q_tokens) && up.kv_len.size() == static_cast<size_t>(batch) &&
        std::equal(up.kv_len.begin(), up.kv_len.end(), inputs.kv_len_host);
    const bool fresh = layer_index_ <= up.layer || !cached_geometry_matches;
    if (fresh) {
      up.qlod.assign(batch + 1, 0);
      up.kvlod.assign(batch + 1, 0);
      up.kv_len.assign(inputs.kv_len_host, inputs.kv_len_host + batch);
      up.loc.assign(static_cast<size_t>(q_tokens), -1);
      for (int seq = 0; seq < batch; ++seq) {
        const int len = inputs.kv_len_host[seq];
        if (len < tokens_per_seq || DivRoundUp(static_cast<size_t>(len), static_cast<size_t>(block_token_num_)) >
                                       static_cast<size_t>(table_cols)) {
          up.layer = std::numeric_limits<int>::max();
          return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA chain length does not fit its block table");
        }
        up.qlod[seq + 1] = up.qlod[seq] + tokens_per_seq;
        up.kvlod[seq + 1] = up.kvlod[seq] + len;
        for (int t = 0; t < tokens_per_seq; ++t) {
          const int pos = len - tokens_per_seq + t;
          const int page = pos / block_token_num_;
          const int32_t blk = inputs.block_table_host[static_cast<size_t>(seq) * table_cols + page];
          if (blk <= 0 || blk >= num_blocks) {
            up.layer = std::numeric_limits<int>::max();
            return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA chain block id is outside the live cache");
          }
          up.loc[static_cast<size_t>(seq) * tokens_per_seq + t] = blk * block_token_num_ + (pos % block_token_num_);
        }
      }
      STATUS_CHECK_RETURN(GrowDevice(&up.loc_dev, &up.loc_cap, up.loc.size() * sizeof(int32_t), stream));
      STATUS_CHECK_RETURN(GrowDevice(&up.qlod_dev, &up.qlod_cap, up.qlod.size() * sizeof(int32_t), stream));
      STATUS_CHECK_RETURN(GrowDevice(&up.kvlod_dev, &up.kvlod_cap, up.kvlod.size() * sizeof(int32_t), stream));
      const XPUStream xpu_stream = static_cast<XPUStream>(stream);
      if (xpu_memcpy_async(up.loc_dev, up.loc.data(), up.loc.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE,
                           xpu_stream) != 0 ||
          xpu_memcpy_async(up.qlod_dev, up.qlod.data(), up.qlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE,
                           xpu_stream) != 0 ||
          xpu_memcpy_async(up.kvlod_dev, up.kvlod.data(), up.kvlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE,
                           xpu_stream) != 0) {
        up.layer = std::numeric_limits<int>::max();
        return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA int8 chain loc upload failed");
      }
    }
    up.layer = layer_index_;
    STATUS_CHECK_RETURN(StoreInt8Latents(ctx, inputs.compressed_kv->GetPtr<uint16_t>(),
                                        static_cast<int32_t*>(up.loc_dev), cache, q_tokens,
                                        static_cast<int32_t>(kv_lora_rank_),
                                        Glm5Int8NumSlots(num_blocks, block_token_num_)));
    return RunInt8MixedPrefill(ctx, stream, inputs.q_nope->GetPtr<uint16_t>(), inputs.indices->GetPtr<int32_t>(),
                               output->GetPtr<uint16_t>(), cache, q_tokens, num_heads_,
                               static_cast<int>(kv_lora_rank_), static_cast<int>(inputs.indices->shape[1]), attn_scale_,
                               up.qlod, static_cast<int32_t*>(up.qlod_dev), up.kvlod,
                               static_cast<int32_t*>(up.kvlod_dev), batch, num_blocks, block_token_num_,
                               /*xbf16=*/false, /*causal=*/true, inputs.indices_folded);
  }
  if (inputs.block_table == nullptr || inputs.block_table->dtype != TYPE_INT32 ||
      inputs.block_table->shape.size() != 2 || inputs.kv_len_host_count < static_cast<size_t>(batch) ||
      inputs.kv_len_host == nullptr || inputs.block_table_host == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA chain requires block-table and length metadata");
  }
  const int table_cols = static_cast<int>(inputs.block_table->shape[1]);
  if (inputs.block_table_host_count < static_cast<size_t>(batch) * table_cols) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA chain block table is short");
  }
  uint16_t* cache = nullptr;
  STATUS_CHECK_RETURN(ResolveLayerCache(inputs.layer_kv_cache, layer_index_, &cache));
  int64_t block_stride_elems = 0;
  STATUS_CHECK_RETURN(AttentionBlockStrideElems(block_size_, &block_stride_elems));
  const int64_t num_blocks = inputs.layer_kv_cache->GetPtr<int64_t>()[0];
  // The chain store kernel skips a row whose page would spill past the block stride, which would leave the verify
  // chain short a KV row while attention and sampling carry on. Fail the step here instead, once, with the numbers.
  if (block_stride_elems < static_cast<int64_t>(block_token_num_) * kv_lora_rank_) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("Kunlun sparse MLA chain block stride {} cannot hold {} tokens x {} elements",
                              block_stride_elems, block_token_num_, kv_lora_rank_));
  }
  std::vector<int> qlod(batch + 1, 0);
  std::vector<int> kvlod(batch + 1, 0);
  for (int seq = 0; seq < batch; ++seq) {
    const int len = inputs.kv_len_host[seq];
    if (len < tokens_per_seq ||
        DivRoundUp(static_cast<size_t>(len), static_cast<size_t>(block_token_num_)) > static_cast<size_t>(table_cols)) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA chain length does not fit its block table");
    }
    qlod[seq + 1] = qlod[seq] + tokens_per_seq;
    kvlod[seq + 1] = kvlod[seq] + len;
  }
  void* stream = context_->device->GetPrimaryComputeStream().Get();
  auto* ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream));
  STATUS_CHECK_RETURN(CheckKernel(
      XpuMlaStoreChainKv(ctx, inputs.compressed_kv->GetPtr<uint16_t>(), cache, inputs.block_table->GetPtr<int32_t>(),
                         inputs.kv_seq_len->GetPtr<int32_t>(), tokens_per_seq, batch, num_blocks, table_cols,
                         block_token_num_, kv_lora_rank_, block_stride_elems),
      "sparse MLA chain store"));
  // Keep chain scratch separate from the single-token plan and its per-layer reuse contract.
  struct ChainPlan {
    void* dense = nullptr;
    size_t dense_cap = 0;
    void* kvlod_dev = nullptr;
    size_t kvlod_cap = 0;
  };
  static ChainPlan plan;
  const int total_kv = kvlod.back();
  STATUS_CHECK_RETURN(GrowDevice(&plan.dense, &plan.dense_cap,
                                 static_cast<size_t>(total_kv) * kv_lora_rank_ * sizeof(uint16_t), stream));
  STATUS_CHECK_RETURN(GrowDevice(&plan.kvlod_dev, &plan.kvlod_cap, kvlod.size() * sizeof(int32_t), stream));
  STATUS_CHECK_RETURN(
      CheckKernel(xpu_memcpy(plan.kvlod_dev, kvlod.data(), kvlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE),
                  "sparse MLA chain LoD upload"));
  STATUS_CHECK_RETURN(CheckKernel(
      infer_ops::gather_cache_mla<::bfloat16, int32_t>(
          ctx, reinterpret_cast<const ::bfloat16*>(cache), static_cast<::bfloat16*>(plan.dense),
          inputs.block_table->GetPtr<int32_t>(), static_cast<int32_t*>(plan.kvlod_dev), nullptr, block_token_num_,
          kv_lora_rank_, batch, table_cols, block_stride_elems, kv_lora_rank_, kv_lora_rank_),
      "sparse MLA chain gather"));
  // Query t sees prefix + t + 1 rows. Separate query/KV LoDs preserve that causal window.
  return RunDenseSparseMla(ctx, stream, inputs.q_nope->GetPtr<uint16_t>(), static_cast<uint16_t*>(plan.dense),
                           inputs.indices->GetPtr<int32_t>(), output->GetPtr<uint16_t>(), q_tokens, total_kv,
                           num_heads_, kv_lora_rank_, inputs.indices->shape[1], attn_scale_, true, &qlod, nullptr,
                           nullptr, &kvlod, static_cast<int32_t*>(plan.kvlod_dev));
}

Status PagedSparseMlaAttentionLayer::Forward(const PagedSparseMlaAttentionInputs& inputs, Tensor* output) {
  if (inputs.q_nope == nullptr || inputs.compressed_kv == nullptr || inputs.indices == nullptr ||
      inputs.kv_seq_len == nullptr || inputs.layer_kv_cache == nullptr || output == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA decode is missing q, cache, indices, or output");
  }
  const int q_tokens = static_cast<int>(inputs.q_nope->shape[0]);
  if (inputs.q_seq_len > 1) {
    const int steps = static_cast<int>(inputs.q_seq_len);
    if (q_tokens <= 0 || q_tokens % steps != 0 || inputs.compressed_kv->shape[0] < static_cast<size_t>(q_tokens) ||
        inputs.compressed_kv->shape[1] != kv_lora_rank_ ||
        inputs.q_nope->shape[1] != static_cast<size_t>(num_heads_) * kv_lora_rank_ ||
        inputs.indices->shape[0] < static_cast<size_t>(q_tokens) || output->shape[0] < static_cast<size_t>(q_tokens)) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA chain shapes do not match the layer");
    }
    return RunPagedChain(inputs, output, q_tokens / steps, steps, q_tokens);
  }
  const int batch = q_tokens;
  if (batch < 1 || static_cast<int>(inputs.kv_seq_len->shape[0]) < batch) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA decode batch is empty");
  }
  uint16_t* cache = nullptr;
  STATUS_CHECK_RETURN(ResolveLayerCache(inputs.layer_kv_cache, layer_index_, &cache));
  if (static_cast<int>(inputs.compressed_kv->shape[0]) < batch || inputs.compressed_kv->shape[1] != kv_lora_rank_ ||
      inputs.q_nope->shape[1] != static_cast<size_t>(num_heads_) * kv_lora_rank_ ||
      static_cast<int>(inputs.indices->shape[0]) < batch || static_cast<int>(output->shape[0]) < batch ||
      output->shape[1] != static_cast<size_t>(num_heads_) * kv_lora_rank_) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA decode shapes do not match the layer");
  }
  if (inputs.block_table == nullptr || inputs.block_table->dtype != TYPE_INT32 ||
      inputs.block_table->shape.size() != 2 || static_cast<int>(inputs.block_table->shape[0]) < batch) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA decode requires an int32 block table");
  }
  const int table_cols = static_cast<int>(inputs.block_table->shape[1]);
  void* stream = context_->device->GetPrimaryComputeStream().Get();
  if (inputs.kunlun_decode_meta != nullptr) {
    const auto& meta = *inputs.kunlun_decode_meta;
    const size_t lod_rows = 2 * (static_cast<size_t>(batch) + 1);
    const size_t stat_rows = 2 * static_cast<size_t>(batch) * num_heads_;
    const bool dense_history_ok = Glm5Int8KvEnabled() ||
                                  (meta.dense_kv.shape.size() == 2 &&
                                   meta.dense_kv.shape[0] >= static_cast<size_t>(batch) * meta.max_seq_len + 1 &&
                                   meta.dense_kv.shape[1] == kv_lora_rank_);
    if (meta.max_seq_len == 0 || meta.lod_host.GetElementNumber() != lod_rows ||
        meta.lod_device.GetElementNumber() != lod_rows ||
        meta.seq_lens.GetElementNumber() != static_cast<size_t>(batch) || meta.table.shape.size() != 2 ||
        meta.table.shape[0] != static_cast<size_t>(batch) || !dense_history_ok ||
        meta.stats.GetElementNumber() < stat_rows) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA persistent decode metadata shape is invalid");
    }
    int64_t block_stride_elems = 0;
    STATUS_CHECK_RETURN(AttentionBlockStrideElems(block_size_, &block_stride_elems));
    auto* ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream));
    auto* packed = inputs.compressed_kv->GetPtr<uint16_t>();
    auto* table = meta.table.GetPtr<int32_t>();
    const int64_t fixed_cols = static_cast<int64_t>(meta.table.shape[1]);
    const int32_t* qlod_host = meta.lod_host.GetPtr<int32_t>();
    const int32_t* kvlod_host = qlod_host + batch + 1;
    auto* qlod_dev = meta.lod_device.GetPtr<int32_t>();
    auto* kvlod_dev = qlod_dev + batch + 1;
    if (Glm5Int8KvEnabled()) {
      thread_local Int8LocBuf locs;
      STATUS_CHECK_RETURN(GrowInt8LocBuffer(locs, static_cast<size_t>(batch), stream));
      const int64_t num_blocks = inputs.layer_kv_cache->GetPtr<int64_t>()[0];
      const size_t token_bytes = Glm5Int8MixedTokenBytes(static_cast<size_t>(kv_lora_rank_));
      if (XpuGlm5Int8DecodeLoc(stream, static_cast<int32_t*>(locs.loc), table, meta.seq_lens.GetPtr<int32_t>(), batch,
                               num_blocks, fixed_cols, block_token_num_) != 0) {
        return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA int8 persistent loc failed");
      }
      STATUS_CHECK_RETURN(StoreInt8Latents(ctx, packed, static_cast<int32_t*>(locs.loc), cache, batch,
                                          static_cast<int32_t>(kv_lora_rank_),
                                          Glm5Int8NumSlots(num_blocks, block_token_num_)));
      const std::vector<int> qlod(qlod_host, qlod_host + batch + 1);
      const std::vector<int> kvlod(kvlod_host, kvlod_host + batch + 1);
      return RunInt8MixedPrefill(ctx, stream, inputs.q_nope->GetPtr<uint16_t>(), inputs.indices->GetPtr<int32_t>(),
                                 output->GetPtr<uint16_t>(), cache, batch, num_heads_,
                                 static_cast<int>(kv_lora_rank_), static_cast<int>(inputs.indices->shape[1]),
                                 attn_scale_, qlod, qlod_dev, kvlod, kvlod_dev, batch, num_blocks, block_token_num_,
                                 /*xbf16=*/false, /*causal=*/false, inputs.indices_folded);
    }
    auto* dense_kv = meta.dense_kv.GetPtr<::bfloat16>();
    if (xdnn::constant<::bfloat16>(ctx, dense_kv, kv_lora_rank_, ::bfloat16(0.f)) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA could not clear the zero KV slot");
    }
    if (XpuMlaStorePackedKv(ctx, packed, cache, table, meta.seq_lens.GetPtr<int32_t>(), batch,
                            inputs.layer_kv_cache->GetPtr<int64_t>()[0], fixed_cols, block_token_num_, kv_lora_rank_,
                            block_stride_elems) != 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA device store failed");
    }
    const int gather_rc = infer_ops::gather_cache_mla<::bfloat16, int32_t>(
        ctx, reinterpret_cast<const ::bfloat16*>(cache), dense_kv + kv_lora_rank_, table, kvlod_dev, nullptr,
        block_token_num_, kv_lora_rank_, batch, fixed_cols, block_stride_elems, kv_lora_rank_, kv_lora_rank_);
    if (gather_rc != 0) {
      return Status(RET_INVALID_ARGUMENT,
                    fmt::format("Kunlun sparse MLA persistent gather failed, rc={}", gather_rc));
    }
    const int32_t* kernel_indices = inputs.indices->GetPtr<int32_t>();
    {
      if (meta.global_indices.GetElementNumber() < inputs.indices->GetElementNumber()) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA mapped decode indices buffer is too small");
      }
      if (XpuMlaGlobalIndices(stream, kernel_indices, meta.global_indices.GetPtr<int32_t>(), qlod_dev, kvlod_dev, batch,
                              static_cast<int64_t>(inputs.indices->shape[1]), batch) != 0) {
        return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA decode/global index mapping failed");
      }
      kernel_indices = meta.global_indices.GetPtr<int32_t>();
    }
    // Host mirrors are persistent and refreshed by the graph-external builder.
    // max_seq_kv and all buffers are sized to the configured envelope, not the
    // first captured token. Device LoD controls the real per-step read extent.
    const int attn_rc = XpuDsaPrefill<bfloat16>(
        ctx, inputs.q_nope->GetPtr<bfloat16>(), meta.dense_kv.GetPtr<bfloat16>(), kernel_indices,
        output->GetPtr<bfloat16>(), meta.stats.GetPtr<float>(), meta.stats.GetPtr<float>() + batch * num_heads_,
        batch, /*max_seq_q=*/1, meta.max_seq_len, num_heads_, kv_lora_rank_, /*rope_head_dim=*/0,
        qlod_host, qlod_dev, kvlod_host, kvlod_dev, attn_scale_, /*causal=*/false,
        static_cast<int64_t>(inputs.indices->shape[1]), nullptr);
    if (attn_rc != 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA persistent attention failed");
    }
    return Status();
  }
  DecodePlan& plan = Plan();
  if (plan.batch != batch || layer_index_ <= plan.last_layer) {
    // The module supplies these host metas for the decode path; the write path
    // has no host block table, so this decode plan never needs a device read.
    if (inputs.kv_len_host == nullptr || inputs.block_table_host == nullptr) {
      plan.batch = 0;
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA decode host metas are missing");
    }
    std::vector<int32_t> lens(static_cast<size_t>(batch));
    std::vector<int32_t> table(static_cast<size_t>(batch) * table_cols);
    // The module passes each host array's length with the pointer; require it to
    // cover the rows this step copies. No device readback and no cached table.
    if (inputs.kv_len_host_count < static_cast<size_t>(batch)) {
      plan.batch = 0;
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA decode host kv lengths are shorter than batch");
    }
    if (inputs.block_table_host_count < table.size()) {
      plan.batch = 0;
      return Status(RET_INVALID_ARGUMENT,
                    "Kunlun sparse MLA decode host block table is shorter than batch x table_cols");
    }
    std::copy(inputs.kv_len_host, inputs.kv_len_host + batch, lens.begin());
    std::copy(inputs.block_table_host, inputs.block_table_host + table.size(), table.begin());
    plan.qlod.assign(static_cast<size_t>(batch) + 1, 0);
    plan.kvlod.assign(static_cast<size_t>(batch) + 1, 0);
    int64_t block_stride_elems = 0;
    Status stride = AttentionBlockStrideElems(block_size_, &block_stride_elems);
    if (!stride.OK()) {
      plan.batch = 0;
      return stride;
    }
    plan.block_stride_elems = block_stride_elems;
    for (int seq = 0; seq < batch; ++seq) {
      const int kv_len = lens[static_cast<size_t>(seq)];
      if (kv_len <= 0) {
        plan.batch = 0;
        return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA decode length is empty");
      }
      const int pages = (kv_len + block_token_num_ - 1) / block_token_num_;
      if (pages > table_cols) {
        plan.batch = 0;
        return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA block table is shorter than the decode length");
      }
      plan.qlod[static_cast<size_t>(seq) + 1] = seq + 1;
      plan.kvlod[static_cast<size_t>(seq) + 1] = plan.kvlod[static_cast<size_t>(seq)] + kv_len;
      for (int page = 0; page < pages; ++page) {
        const int32_t blk = table[static_cast<size_t>(seq) * table_cols + static_cast<size_t>(page)];
        if (blk < 0 || (Glm5Int8KvEnabled() && blk == 0)) {
          plan.batch = 0;
          return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA block id is outside the live cache");
        }
      }
    }
    plan.total_kv = plan.kvlod.back();
    Status grown = GrowDevice(&plan.kvlod_dev, &plan.kvlod_cap, plan.kvlod.size() * sizeof(int32_t), stream);
    if (!grown.OK() ||
        xpu_memcpy(plan.kvlod_dev, plan.kvlod.data(), plan.kvlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE) != 0) {
      plan.batch = 0;
      if (!grown.OK()) {
        return grown;
      }
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA failed to upload decode KV LoD");
    }
    plan.batch = batch;
  }
  plan.last_layer = layer_index_;
  const size_t row_bytes = kv_lora_rank_ * sizeof(uint16_t);
  auto* packed = inputs.compressed_kv->GetPtr<uint16_t>();
  auto* ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream));
  // Both eager and graph use the same device-indexed write. The layer's host
  // plan is still used below for dense gather/LoD and for eager validation,
  // but replay no longer needs it to determine this token's write address.
  if (Glm5Int8KvEnabled()) {
    thread_local Int8LocBuf locs;
    STATUS_CHECK_RETURN(GrowInt8LocBuffer(locs, static_cast<size_t>(plan.batch), stream));
    const int64_t num_blocks = inputs.layer_kv_cache->GetPtr<int64_t>()[0];
    const size_t token_bytes = Glm5Int8MixedTokenBytes(static_cast<size_t>(kv_lora_rank_));
    if (XpuGlm5Int8DecodeLoc(stream, static_cast<int32_t*>(locs.loc), inputs.block_table->GetPtr<int32_t>(),
                             inputs.kv_seq_len->GetPtr<int32_t>(), plan.batch, num_blocks, table_cols,
                             block_token_num_) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA int8 decode loc failed");
    }
    STATUS_CHECK_RETURN(StoreInt8Latents(ctx, packed, static_cast<int32_t*>(locs.loc), cache, plan.batch,
                                        static_cast<int32_t>(kv_lora_rank_),
                                        Glm5Int8NumSlots(num_blocks, block_token_num_)));
    struct LodBuf {
      void* p = nullptr;
      size_t cap = 0;
    };
    thread_local LodBuf qlod_dev;
    STATUS_CHECK_RETURN(
        GrowDevice(&qlod_dev.p, &qlod_dev.cap, plan.qlod.size() * sizeof(int32_t), stream));
    if (xpu_memcpy(qlod_dev.p, plan.qlod.data(), plan.qlod.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun sparse MLA int8 decode query LoD upload failed");
    }
    return RunInt8MixedPrefill(
        ctx, stream, inputs.q_nope->GetPtr<uint16_t>(), inputs.indices->GetPtr<int32_t>(), output->GetPtr<uint16_t>(),
        cache, plan.batch, num_heads_, static_cast<int>(kv_lora_rank_),
        static_cast<int>(inputs.indices->shape[1]), attn_scale_, plan.qlod, static_cast<int32_t*>(qlod_dev.p),
        plan.kvlod, static_cast<int32_t*>(plan.kvlod_dev), plan.batch, num_blocks, block_token_num_,
        /*xbf16=*/false, /*causal=*/false, inputs.indices_folded);
  } else if (XpuMlaStorePackedKv(ctx, packed, cache, inputs.block_table->GetPtr<int32_t>(),
                          inputs.kv_seq_len->GetPtr<int32_t>(), plan.batch,
                          inputs.layer_kv_cache->GetPtr<int64_t>()[0], table_cols, block_token_num_, kv_lora_rank_,
                          plan.block_stride_elems) != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA failed to store the new latent");
  }
  STATUS_CHECK_RETURN(
      GrowDevice(&plan.dense, &plan.dense_cap, static_cast<size_t>(plan.total_kv) * row_bytes, stream));
  // The SDK expresses the complete block span explicitly in element units;
  // never reinterpret element offsets as tightly packed512-wide row IDs.
  const int gather_rc = infer_ops::gather_cache_mla<::bfloat16, int32_t>(
      ctx, reinterpret_cast<const ::bfloat16*>(cache), reinterpret_cast<::bfloat16*>(plan.dense),
      inputs.block_table->GetPtr<int32_t>(), static_cast<int32_t*>(plan.kvlod_dev), nullptr,
      block_token_num_, kv_lora_rank_, plan.batch, table_cols, plan.block_stride_elems,
      kv_lora_rank_, kv_lora_rank_);
  if (gather_rc != 0) {
    return Status(RET_INVALID_ARGUMENT, fmt::format("Kunlun sparse MLA SDK decode gather failed, rc={}", gather_rc));
  }
  return RunDenseSparseMla(ctx, stream, inputs.q_nope->GetPtr<uint16_t>(), static_cast<uint16_t*>(plan.dense),
                           inputs.indices->GetPtr<int32_t>(), output->GetPtr<uint16_t>(), plan.batch, plan.total_kv,
                           num_heads_, static_cast<int>(kv_lora_rank_), static_cast<int>(inputs.indices->shape[1]),
                           attn_scale_, /*causal=*/false, &plan.qlod, nullptr, nullptr, &plan.kvlod, nullptr);
}

}  // namespace ksana_llm
