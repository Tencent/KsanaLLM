/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Kunlun sparse MLA for GLM-5.3-Flash (rope dim 0, bf16 latent).
// q is [tokens, heads, kv_lora] and kv is [tokens, kv_lora]. This model has
// rope 0, and that is the width passed to dsa_prefill. Output is the latent
// width only.
// Indices stay on the device. dsa_prefill uses topk as the row stride and then
// gathers every column inside the causal window, with no -1 skip. The shared
// buffer is align64(index_topk + kpool - 1) wide.
// Prefill reads the packed compressed KV (prefix length 0) and is causal.
// Several requests in one step stay separate sequences: qlod/kvlod are the
// per-request prefix sums, and each index is a logical position inside its
// own request. Each packed row is stored into that request's block. The layer
// pointer is block 0 of this layer, so block blk is block_size bytes later,
// not blk * block_token_num rows later. Decode writes the new latent into the
// slot of position kv_len - 1, gathers those rows on device into logical
// order, and attends that sequence without a causal mask. A decode
// step may hold one token from each of several requests. Prefix history is
// not read.

#include <infer_ops.h>
#include <xpu/runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "device/kunlun/kunlun_device_context_impl.h"
#include "layers/flash_sparse_mla_attention_layer.h"
#include "layers/paged_sparse_mla_attention_layer.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"
#include "utils/logger.h"
#include "utils/utils.h"

namespace ksana_llm {
namespace {

// qlod and kvlod are prefix sums. A null qlod is one query span over the whole
// kv (decode). Prefill passes the same per-request sums for both, and every
// index is local to that request's kv.
XPUStream PrefillSideStream() {
  // bf16 multi-stream gather is off unless KSANA_DSA_PREFILL_SIDE=1. xsglang
  // only enables that path for EXTEND when its own flag is set, and a null
  // side stream selects the single-stream gather. Do not point this at the
  // main stream: the 3-slot ring deadlocks if producer and consumer share it.
  static const bool enable = IsEnvEnabled("KSANA_DSA_PREFILL_SIDE");
  static bool logged = false;
  if (!logged) {
    logged = true;
    KLLM_LOG_INFO << "DSA prefill side stream " << (enable ? "on" : "off");
  }
  if (!enable) {
    return nullptr;
  }
  static XPUStream side = nullptr;
  if (side == nullptr && xpu_stream_create(&side) != 0) {
    side = nullptr;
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
};

DsaScratch& Scratch() {
  static DsaScratch scratch;
  return scratch;
}

// A decode step only adds `batch` rows to the gather buffer, so sizing a buffer
// exactly to the current step reallocates on every step. Reserve 1.5x with a
// small floor instead; these buffers stay bounded by the max sequence length.
size_t GrownCapacity(size_t bytes) { return bytes + std::max<size_t>(bytes / 2, 4096); }

Status EnsureScratch(DsaScratch* scratch, size_t float_bytes, size_t lod_bytes, void* stream) {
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
  return Status();
}

Status RunDenseSparseMla(baidu::xpu::api::Context* ctx, void* stream, const uint16_t* q, const uint16_t* kv,
                         const int32_t* indices, uint16_t* out, int tokens, int kv_len, int heads, int kv_lora,
                         int index_cols, float scale, bool causal, const std::vector<int>* qlod_in = nullptr,
                         const int* qlod_device = nullptr, XPUStream side_stream = nullptr,
                         const std::vector<int>* kvlod_in = nullptr, const int* kvlod_device = nullptr) {
  if (tokens <= 0 || kv_len <= 0 || heads <= 0 || kv_lora <= 0 || index_cols <= 0) {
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
  STATUS_CHECK_RETURN(EnsureScratch(&scratch, float_bytes, lod_bytes, stream));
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
  const int rc =
      XpuDsaPrefill<bfloat16>(ctx, reinterpret_cast<const bfloat16*>(q), reinterpret_cast<const bfloat16*>(kv), indices,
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

// Prefix length 0. Rows inside one block are contiguous; the next block is
// block_stride_elems elements past this layer's pointer.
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
                     int block_token_num, int64_t block_stride_elems, int layer_index, void* stream) {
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
  // The caller already has the host block table; use it instead of caching the
  // device copy. The old static cache only worked when layers ran in order and a
  // single step was in flight.
  const size_t elem = static_cast<size_t>(kv_lora) * sizeof(uint16_t);
  for (int seq = 0; seq < nseq; ++seq) {
    const int begin = lod[static_cast<size_t>(seq)];
    const int end = lod[static_cast<size_t>(seq) + 1];
    const int length = end - begin;
    const int pages = (length + block_token_num - 1) / block_token_num;
    if (pages > table_cols) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA block table is shorter than the prefill");
    }
    for (int local = 0; local < length; local += block_token_num) {
      const int ntok = std::min(block_token_num, length - local);
      const int32_t blk =
          block_table_host[static_cast<size_t>(seq) * table_cols + static_cast<size_t>(local / block_token_num)];
      if (blk < 0) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA block id is negative");
      }
      const int64_t off = CacheElemOffset(blk, local % block_token_num, kv_lora, block_stride_elems);
      if (xpu_memcpy_async(cache + off, packed + static_cast<size_t>(begin + local) * kv_lora,
                           static_cast<size_t>(ntok) * elem, XPU_DEVICE_TO_DEVICE, static_cast<XPUStream>(stream)) !=
          0) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA failed to store a prefill latent");
      }
    }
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

Status FlashSparseMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                          std::shared_ptr<Context> context, int rank) {
  max_token_num_ = runtime_config.max_step_token_num;
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));
  // Config invariants: validated once here instead of on every forward.
  STATUS_CHECK_RETURN(CheckSparseMlaConfig(qk_rope_head_dim_, inter_data_type_, static_cast<int64_t>(kv_lora_rank_),
                                          num_heads_, static_cast<int>(block_token_num_)));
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
  if (prefix_n > 0 && inputs.prefix_host->GetPtr<int32_t>()[prefix_n - 1] != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA prefix history is not implemented");
  }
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
  std::vector<int> lod;
  const int* lod_device = nullptr;
  if (inputs.qlod_host != nullptr && inputs.qlod_host->location == MemoryLocation::LOCATION_HOST &&
      inputs.qlod_host->dtype == TYPE_INT32 && inputs.qlod_host->GetElementNumber() >= 2 &&
      inputs.qlod_host->GetPtr<int32_t>()[0] == 0 &&
      inputs.qlod_host->GetPtr<int32_t>()[inputs.qlod_host->GetElementNumber() - 1] == static_cast<int32_t>(tokens)) {
    const int32_t* host = inputs.qlod_host->GetPtr<int32_t>();
    lod.assign(host, host + inputs.qlod_host->GetElementNumber());
    if (inputs.qlod_device != nullptr && inputs.qlod_device->GetElementNumber() == lod.size()) {
      lod_device = inputs.qlod_device->GetPtr<int32_t>();
    }
  } else {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA prefill requires qlod_host");
  }
  int64_t block_stride_elems = 0;
  STATUS_CHECK_RETURN(AttentionBlockStrideElems(block_size_, &block_stride_elems));
  Status status =
      StorePackedKv(inputs.layer_kv_cache, inputs.block_table, inputs.block_table_host,
                    inputs.block_table_host_count,
                    inputs.compressed_kv->GetPtr<uint16_t>(), lod, static_cast<int>(kv_lora_rank_), block_token_num_,
                    block_stride_elems, layer_index_, stream);
  if (!status.OK()) {
    return status;
  }
  auto* ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream));
  const uint16_t* q = inputs.q_nope->GetPtr<uint16_t>();
  const uint16_t* kv = inputs.compressed_kv->GetPtr<uint16_t>();
  const int32_t* indices = inputs.indices->GetPtr<int32_t>();
  uint16_t* out = output->GetPtr<uint16_t>();
  return RunDenseSparseMla(ctx, stream, q, kv, indices, out, static_cast<int>(tokens), static_cast<int>(kv_tokens),
                           num_heads_, static_cast<int>(kv_lora_rank_), static_cast<int>(inputs.indices->shape[1]),
                           attn_scale_, /*causal=*/true, &lod, lod_device, PrefillSideStream());
}

Status PagedSparseMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                          std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));
  // Config invariants: validated once here instead of on every forward.
  STATUS_CHECK_RETURN(CheckSparseMlaConfig(qk_rope_head_dim_, inter_data_type_, static_cast<int64_t>(kv_lora_rank_),
                                          num_heads_, static_cast<int>(block_token_num_)));
  return Status();
}

struct DecodePlan {
  int last_layer = -1;
  int batch = 0;
  int total_kv = 0;
  std::vector<int> qlod;
  std::vector<int> kvlod;
  std::vector<int64_t> new_slots;
  int64_t block_stride_elems = 0;
  void* kvlod_dev = nullptr;
  size_t kvlod_cap = 0;
  void* dense = nullptr;
  size_t dense_cap = 0;
};

DecodePlan& Plan() {
  static DecodePlan plan;
  return plan;
}

Status GrowDevice(void** ptr, size_t* cap, size_t bytes, void* stream) {
  if (*cap >= bytes) {
    return Status();
  }
  // Drain before releasing: the previous step's gather may still be reading the
  // old buffer and the Kunlun runtime has no stream-ordered free. Then grow with a
  // margin, because plan.total_kv increases by `batch` on every decode step.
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

Status PagedSparseMlaAttentionLayer::Forward(const PagedSparseMlaAttentionInputs& inputs, Tensor* output) {
  if (inputs.q_nope == nullptr || inputs.compressed_kv == nullptr || inputs.indices == nullptr ||
      inputs.kv_seq_len == nullptr || inputs.layer_kv_cache == nullptr || output == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA decode is missing q, cache, indices, or output");
  }
  const int batch = static_cast<int>(inputs.q_nope->shape[0]);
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
    plan.new_slots.assign(static_cast<size_t>(batch), 0);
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
        if (table[static_cast<size_t>(seq) * table_cols + static_cast<size_t>(page)] < 0) {
          plan.batch = 0;
          return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA block id is negative");
        }
      }
      // Only the last token's slot is needed, to store the new latent. The
      // per-token offsets were left over from before gather_cache_mla, which
      // reads the cache through the block table itself.
      const int last = kv_len - 1;
      plan.new_slots[static_cast<size_t>(seq)] =
          CacheElemOffset(table[static_cast<size_t>(seq) * table_cols + static_cast<size_t>(last / block_token_num_)],
                          last % block_token_num_, static_cast<int>(kv_lora_rank_), block_stride_elems);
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
  // Same stream as the gather below, matching StorePackedKv. The sync D2D used
  // to drain the compute stream once per DSA layer every decode token.
  for (int seq = 0; seq < plan.batch; ++seq) {
    if (xpu_memcpy_async(cache + plan.new_slots[static_cast<size_t>(seq)],
                         packed + static_cast<size_t>(seq) * kv_lora_rank_, row_bytes, XPU_DEVICE_TO_DEVICE,
                         static_cast<XPUStream>(stream)) != 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun sparse MLA failed to store the new latent");
    }
  }
  STATUS_CHECK_RETURN(
      GrowDevice(&plan.dense, &plan.dense_cap, static_cast<size_t>(plan.total_kv) * row_bytes, stream));
  auto* ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream));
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
