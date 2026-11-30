/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Kunlun prefill indexer.
// LayerNorm on K. RoPE runs only when rope_head_dim > 0; GLM-5.3-Flash is 0.
// The dense path stores page-64 bf16 K and scores with XpuDsaMqaLogits.
// The kpool path (topk 2048, pool 4) compresses closed pools with
// kpool_assemble_compress_write and scatters the tail with
// kpool_scatter_tail_updates. A row whose pool count stays at or under
// block_topk (index_topk / pool_size) keeps every pool and writes token
// positions 0 .. len-1 with -1 after that.
// Longer rows select with fast_topk_transform_expand on an identity page
// table, so the lanes stay positions in this step's packed KV. The shared
// index buffer is wider than the kernel's 2051-wide output; the extra lanes
// are -1. Prefix pools are not read.

#include "layers/flash_sparse_mla_indexer_layer.h"

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "cache_manager/cache_layout/glm5_int8_kv.h"
#include "configure/environment.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/kunlun/kpool_query_rotate.h"
#include "layers/kunlun/kunlun_kernel_check.h"
#include "layers/position_encoding.h"
#include "utils/logger.h"

namespace xpukernel = xpytorch::xpu::api;

namespace ksana_llm {
namespace {

constexpr size_t kAlign = 256;

size_t AlignUp(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

struct IndexerWorkspace {
  float* weights{nullptr};
  float* logits{nullptr};
  int32_t* lod{nullptr};
};

size_t WorkspaceBytes(size_t tokens, int heads) {
  size_t off = 0;
  auto take = [&](size_t bytes) {
    off = AlignUp(off + bytes);
  };
  take(tokens * static_cast<size_t>(heads) * sizeof(float));
  take(tokens * tokens * sizeof(float));
  take(2 * sizeof(int32_t));
  return off == 0 ? kAlign : off;
}

IndexerWorkspace BindWorkspace(void* base, size_t tokens, int heads) {
  auto* cursor = static_cast<uint8_t*>(base);
  IndexerWorkspace ws;
  ws.weights = reinterpret_cast<float*>(cursor);
  cursor += AlignUp(tokens * static_cast<size_t>(heads) * sizeof(float));
  ws.logits = reinterpret_cast<float*>(cursor);
  cursor += AlignUp(tokens * tokens * sizeof(float));
  ws.lod = reinterpret_cast<int32_t*>(cursor);
  return ws;
}

}  // namespace

Status FlashSparseMlaIndexerLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                        std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  if (inter_data_type_ != DataType::TYPE_BF16) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer requires bf16");
  }
  if (parameters.size() < 20) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer Init expects 20 parameters");
  }

  int param_idx = 0;
  n_heads_ = std::any_cast<int>(parameters[param_idx++]);
  head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  rope_head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  index_topk_ = std::any_cast<int>(parameters[param_idx++]);
  if (index_topk_ != 512 && index_topk_ != 1024 && index_topk_ != 2048) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer requires index_topk in {512, 1024, 2048}");
  }
  block_size_ = std::any_cast<int>(parameters[param_idx++]);
  const int quant_block_size = std::any_cast<int>(parameters[param_idx++]);
  if (quant_block_size != 128) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer requires quant_block_size == 128");
  }
  if (n_heads_ <= 0 || n_heads_ % 16 != 0 || head_dim_ <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer requires n_heads to be a positive multiple of 16");
  }
  if (rope_head_dim_ < 0 || rope_head_dim_ > head_dim_ || (rope_head_dim_ % 2) != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer rope_head_dim must be an even slice of head_dim");
  }

  n_heads_inv_sqrt_ = 1.0f / std::sqrt(static_cast<float>(n_heads_));
  softmax_scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));

  const PositionEncoding position_encoding = std::any_cast<PositionEncoding>(parameters[param_idx++]);
  if (position_encoding != PositionEncoding::ROPE && position_encoding != PositionEncoding::NO_ROPE) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer only supports ROPE/NO_ROPE");
  }
  param_idx++;  // rope_theta: the caller supplies the cos/sin cache
  cos_sin_cache_ = std::any_cast<void*>(parameters[param_idx++]);
  const auto rope_scaling = std::any_cast<RoPEScalingFactor>(parameters[param_idx++]);
  if (rope_scaling.type != "yarn" && rope_scaling.type != "default") {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer only supports yarn/default rope scaling");
  }
  param_idx++;  // max_batch_size unused
  rope_max_position_ = std::any_cast<int>(parameters[param_idx++]);
  layer_index_ = std::any_cast<int>(parameters[param_idx++]);
  layer_num_ = std::any_cast<int>(parameters[param_idx++]);
  is_neox_ = !std::any_cast<bool>(parameters[param_idx++]);
  scale_ue8m0_ = (std::any_cast<std::string>(parameters[param_idx++]) == "ue8m0");

  compress_ratio_ = static_cast<size_t>(std::any_cast<uint32_t>(parameters[param_idx++]));
  if (compress_ratio_ != 1 && compress_ratio_ != 2 && compress_ratio_ != 4) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer requires compress_ratio in {1, 2, 4}");
  }
  hierarchical_mode_ = std::any_cast<int>(parameters[param_idx++]);
  hierarchical_topk_blocks_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  hierarchical_block_size_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  if (hierarchical_mode_ != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer hierarchical top-k is not implemented");
  }

  max_seq_len_ = runtime_config.max_seq_len / static_cast<int>(compress_ratio_);
  use_kpool_ = (index_topk_ == 2048 && compress_ratio_ == 4);
  if (use_kpool_) {
    if (block_size_ != 64) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun indexer kpool requires block_size == 64");
    }
    if (head_dim_ != 128) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun indexer kpool requires head_dim == 128");
    }
  } else {
    if (compress_ratio_ == 0 || block_size_ % static_cast<int>(compress_ratio_) != 0) {
      return Status(RET_INVALID_ARGUMENT, "block_size must be divisible by compress_ratio");
    }
    block_size_ /= static_cast<int>(compress_ratio_);
  }
  if (block_size_ <= 0 || (block_size_ & (block_size_ - 1)) != 0 ||
      (block_size_ != 64 && block_size_ != 128 && block_size_ != 256)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer requires block_size in {64, 128, 256}");
  }
  page_bits_ = __builtin_ctz(block_size_);
  max_step_token_num_ = runtime_config.max_step_token_num;
  max_chunked_kv_tokens_ = runtime_config.max_chunked_kv_tokens;
  block_stride_ = static_cast<int>(runtime_config.attn_backend_config.block_size);
  if (rope_head_dim_ > 0 && (cos_sin_cache_ == nullptr || rope_max_position_ <= 0)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer RoPE requires a device cos/sin cache");
  }
  if (!use_kpool_) {
    // The dense top-k maps a column to begin + column through this table, so it
    // only has to hold one entry per token the step can produce.
    const size_t identity_tokens =
        max_step_token_num_ > 0 ? static_cast<size_t>(max_step_token_num_) : static_cast<size_t>(1);
    token_identity_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {identity_tokens});
    std::vector<int32_t> identity_host(identity_tokens);
    std::iota(identity_host.begin(), identity_host.end(), 0);
    if (xpu_memcpy(token_identity_.GetPtr<int32_t>(), identity_host.data(), identity_host.size() * sizeof(int32_t),
                   XPU_HOST_TO_DEVICE) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun indexer could not build the identity page table");
    }
  }
  if (use_kpool_) {
    visible_identity_pages_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kKpoolVisiblePageCount});
    STATUS_CHECK_RETURN(CheckKernel(XpuInitKpoolVisiblePageTable(visible_identity_pages_.GetPtr<int32_t>()),
                                    "kpool identity page table"));
    STATUS_CHECK_RETURN(CheckKernel(kunlun_kpool::InitHadamardMatrix(), "kpool hadamard"));
  }
  return Status();
}

void SetIndexShape(Tensor* output, int q_tokens, int out_cols) {
  output->dtype = DataType::TYPE_INT32;
  if (output->shape.size() < 2 || static_cast<int>(output->shape[1]) < out_cols) {
    output->shape = {static_cast<size_t>(q_tokens), static_cast<size_t>(out_cols)};
  } else {
    output->shape[0] = static_cast<size_t>(q_tokens);
  }
}

// Rows whose pool count stays at or under block_topk keep every visible token:
// lane i is position i and the rest of the shared buffer is -1. The per-row
// payload is the packed lengths the meta builder uploaded once for the step, so
// this layer only launches the expand kernel.
Status WriteVisibleIndices(xdnn::Context* xdnn_ctx, void* stream, const int32_t* identity_pages, int32_t* dst,
                           int dst_stride, int rows, const int32_t* row_data) {
  if (rows <= 0 || dst_stride <= 0) {
    return Status();
  }
  struct VisibleScratch {
    void* base{nullptr};
    size_t cap{0};
  };
  thread_local VisibleScratch vis_scratch;
  const size_t need = XpuKpoolVisibleIndicesWorkspaceSize(static_cast<size_t>(rows), dst_stride);
  if (need > vis_scratch.cap) {
    if (vis_scratch.base != nullptr) {
      if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
        return Status(RET_RUNTIME_FAILED, "Kunlun kpool visible index scratch wait failed");
      }
      xpu_free(vis_scratch.base);
      vis_scratch.base = nullptr;
      vis_scratch.cap = 0;
    }
    if (xpu_malloc(&vis_scratch.base, need) != 0) {
      return Status(RET_OUT_OF_DEVICE_MEMORY, "Kunlun kpool visible index workspace allocation failed");
    }
    vis_scratch.cap = need;
  }
  if (XpuKpoolVisibleIndices(xdnn_ctx, dst, const_cast<int32_t*>(row_data), identity_pages, rows, dst_stride,
                             vis_scratch.base, vis_scratch.cap) != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool visible index kernel failed");
  }
  return Status();
}

// The tail ring is stored per slot with a stride that covers every layer.
// The XPU kernels address [max_req, tail_size, 128] with no stride, so the
// used width is packed for the call and written back afterwards.
// Default 1GiB fp32 (up to 8192x32768 in a single launch); configurable via KSANA_KPOOL_LOGITS_BUDGET_MB.
// Falls back to block_rows slicing beyond the budget, capped at kTopkU16SafeRows for u16 histograms.
constexpr int kTopkU16SafeRows = 65504;

size_t GetRaggedLogitsBudgetCells() {
  static const size_t cells = []() -> size_t {
    constexpr size_t kDefaultCells = size_t{1} << 28;  // 1 GiB of float
    const char* env = std::getenv("KSANA_KPOOL_LOGITS_BUDGET_MB");
    if (env == nullptr || *env == '\0') {
      return kDefaultCells;
    }
    const int64_t mb = std::atoi(env);
    if (mb <= 0) {
      return kDefaultCells;
    }
    return static_cast<size_t>(mb) * (size_t{1} << 18);  // 1 MiB = 2^18 floats
  }();
  return cells;
}

struct KpoolScratch {
  uint8_t* base{nullptr};
  size_t cap{0};
  // Workspace for the dense token top-k launcher, grown for the life of the
  // calling thread like the scratch above.
  void* dense_topk{nullptr};
  size_t dense_topk_cap{0};
  float* logits{nullptr};
  // Bytes actually allocated for `logits`. The scoring loop slices a request's rows so one slice always fits,
  // which is what lets this grow to the step's need instead of reserving the whole budget up front.
  size_t logits_cap{0};
  // Score rows handed to the visible-slot transform. It does not fill them, but the pointer must be a real buffer:
  // sized for the worst case the kernel could touch (q_tokens rows of score_stride floats).
  float* score_pad{nullptr};
  size_t score_cap{0};
  int32_t* block_lod{nullptr};
};

// Main forward and NextN fill both score through here at the same time.
KpoolScratch& Scratch() {
  thread_local KpoolScratch scratch;
  return scratch;
}

uint8_t* Take(uint8_t*& cursor, size_t bytes) {
  uint8_t* out = cursor;
  cursor += AlignUp(bytes);
  return out;
}

namespace {

// What the kpool entry point derives from the parameters before it touches the
// device: the cache pointer triple and the geometry the addressing needs.
struct KpoolChecked {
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
  int64_t buf_rows{0};
};

Status CheckKpoolParams(const FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams& p, Tensor* output, int q_tokens,
                        int dim, int pool_size, int index_topk, int layer_index, bool context_use_dsa, int block_size,
                        int block_bytes, KpoolChecked* c) {
  if (p.gate_score == nullptr || p.gate_score->dtype != DataType::TYPE_BF16 ||
      p.gate_score->shape[0] != static_cast<size_t>(q_tokens) || static_cast<int>(p.gate_score->shape[1]) != dim) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool gate score must be bf16 [tokens, head_dim]");
  }
  if (p.index_kpool_compress_ape == nullptr || p.index_kpool_compress_ape->dtype != DataType::TYPE_FP32 ||
      static_cast<int>(p.index_kpool_compress_ape->shape[0]) != pool_size ||
      static_cast<int>(p.index_kpool_compress_ape->shape[1]) != dim) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool ape must be fp32 [pool_size, head_dim]");
  }
  if (p.kpool_assemble_plan == nullptr || p.kpool_tail_scatter_plan == nullptr || p.kpool_seq_lens == nullptr ||
      p.layer_kpool_state_ptr == nullptr || p.kpool_state_buffer == nullptr || p.layer_kv_cache_ptr == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool is missing its plan, tail, or cache");
  }
  c->out_cols = index_topk + pool_size - 1;
  if (context_use_dsa && output->GetTotalBytes() < static_cast<size_t>(q_tokens) * c->out_cols * sizeof(int32_t)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool topk output is too small");
  }
  c->tail_size = pool_size - 1 + static_cast<int>(GetDecodeTokenNumThreshold());
  if (c->tail_size <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool tail ring is empty");
  }
  const int64_t ptr_index = 1 + static_cast<int64_t>(layer_index) * 2;
  if (p.layer_kpool_state_ptr->location != MemoryLocation::LOCATION_HOST ||
      p.layer_kv_cache_ptr->location != MemoryLocation::LOCATION_HOST ||
      static_cast<int64_t>(p.layer_kpool_state_ptr->shape[0]) <= ptr_index + 1 ||
      static_cast<int64_t>(p.layer_kv_cache_ptr->shape[0]) <= ptr_index) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool pointer tables are invalid");
  }
  c->tail_k = reinterpret_cast<bfloat16*>(p.layer_kpool_state_ptr->GetPtr<int64_t>()[ptr_index]);
  c->tail_score = reinterpret_cast<bfloat16*>(p.layer_kpool_state_ptr->GetPtr<int64_t>()[ptr_index + 1]);
  c->cache = reinterpret_cast<bfloat16*>(p.layer_kv_cache_ptr->GetPtr<int64_t>()[ptr_index]);
  if (c->tail_k == nullptr || c->tail_score == nullptr || c->cache == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool cache pointer is null");
  }
  c->stride_req = static_cast<int>(p.kpool_state_buffer->shape[1] / sizeof(bfloat16));
  c->tail_elems = c->tail_size * dim;
  if (c->stride_req < c->tail_elems) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool state stride is smaller than the tail ring");
  }
  c->slot_capacity = static_cast<int>(p.kpool_state_buffer->shape[0]);
  c->num_blocks = p.layer_kv_cache_ptr->GetPtr<int64_t>()[0];
  // A physical DSA cache block holds every layer's region, so this layer's next
  // block starts block_bytes later, while the pooled cache rows are bf16 [dim]
  // wide. rows_per_block is therefore the row distance between two blocks.
  const int row_bytes = dim * static_cast<int>(sizeof(bfloat16));
  c->rows_per_block = row_bytes > 0 ? static_cast<int>(block_bytes / row_bytes) : 0;
  if (c->slot_capacity <= 0 || c->num_blocks <= 0 || block_size <= 0 || c->rows_per_block <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool cache geometry is empty");
  }
  c->buf_rows = c->num_blocks * c->rows_per_block;
  return Status();
}

// The layer configuration one kpool call needs, grouped so the layout helper
// below takes one argument instead of a dozen scalars.
struct KpoolGeom {
  int q_tokens{0};
  int heads{0};
  int dim{0};
  int pool_size{0};
  int index_topk{0};
  int block_size{0};
  int block_bytes{0};
  bool context_use_dsa{false};
};

// What the seq-lens walk derived for this step, before any device work.
struct KpoolPlanShape {
  int n_pools{0};       // pools this step assembles
  int gather_pools{0};  // pools ranking reads: prefix + assembled
  int n_tail_rows{0};
  int prefill_bs{0};
  int max_pool{0};
  int max_seq{0};
  int block_topk{0};
  int kernel_stride{0};
  int score_stride{0};
  int page_stride{0};
  int buffer_stride{0};
  bool score_pools{false};
};

// Where each piece of this step's scratch starts. Named after the kernels that
// consume them, so the device phase below reads as a list of arguments.
struct KpoolScratchLayout {
  size_t bytes{0};
  bfloat16* pack_k{nullptr};
  bfloat16* pack_score{nullptr};
  int64_t* req64{nullptr};
  int64_t* src64{nullptr};
  int64_t* loc64{nullptr};
  int64_t* tail_req64{nullptr};
  int64_t* tail_src64{nullptr};
  float* scaled_weights{nullptr};
  bfloat16* gathered{nullptr};
  bfloat16* rotated{nullptr};
  xbfloat16_t* xgathered{nullptr};
  xbfloat16_t* xrotated{nullptr};
  int32_t* pages{nullptr};
  int32_t* cu{nullptr};
  int32_t* lod{nullptr};
  int32_t* packed_indices{nullptr};
};

Status LayoutKpoolScratch(const KpoolGeom& g, const KpoolChecked& ck, const KpoolPlanShape& shape, void* stream,
                          KpoolScratchLayout* out) {
  const size_t tail_bytes = static_cast<size_t>(ck.slot_capacity) * ck.tail_elems * sizeof(bfloat16);
  const int plan_rows = std::max(shape.n_pools, shape.gather_pools);
  const size_t assemble_i64 = static_cast<size_t>(std::max(plan_rows, 0)) * 3 * sizeof(int64_t);
  const size_t tail_i64 = static_cast<size_t>(std::max(shape.n_tail_rows, 0)) * 2 * sizeof(int64_t);
  const size_t weight_bytes = shape.score_pools ? static_cast<size_t>(g.q_tokens) * g.heads * sizeof(float) : 0;
  const size_t gathered_bytes =
      shape.score_pools ? static_cast<size_t>(std::max(shape.n_pools, shape.gather_pools)) * g.dim * sizeof(bfloat16)
                        : 0;
  const size_t rotated_bytes =
      shape.score_pools ? static_cast<size_t>(g.q_tokens) * g.heads * g.dim * sizeof(bfloat16) : 0;
  const size_t page_bytes =
      g.context_use_dsa ? static_cast<size_t>(shape.prefill_bs) * shape.page_stride * sizeof(int32_t) : 0;
  const size_t cu_bytes = g.context_use_dsa ? static_cast<size_t>(shape.prefill_bs + 1) * sizeof(int32_t) : 0;
  // The expand op only accepts out_stride == block_topk * ratio + ratio - 1, so a
  // wide output row is published from a packed row: clear the wide row to -1 and
  // copy the packed columns across with one device copy2d. Ranked steps and the
  // INT8 all-visible step both do this. The latter has score_pools false, and
  // omitting the buffer there writes past the scratch.
  const bool wide_row = shape.buffer_stride != shape.kernel_stride;
  const bool int8_visible = Glm5Int8KvEnabled() && g.context_use_dsa && !shape.score_pools;
  const size_t packed_index_bytes =
      (wide_row && (shape.score_pools || int8_visible))
          ? static_cast<size_t>(g.q_tokens) * shape.kernel_stride * sizeof(int32_t)
          : 0;
  out->bytes = AlignUp(tail_bytes) * 2 + AlignUp(assemble_i64) + AlignUp(tail_i64) + AlignUp(weight_bytes) +
               AlignUp(gathered_bytes) * 2 + AlignUp(rotated_bytes) * 2 + AlignUp(page_bytes) + AlignUp(cu_bytes) +
               AlignUp(packed_index_bytes) + kAlign;
  // No device contents outlive this call: the layout below only hands out pointers.
  STATUS_CHECK_RETURN(ReserveScratch(reinterpret_cast<void**>(&Scratch().base), &Scratch().cap, out->bytes, stream));
  uint8_t* cursor = Scratch().base;
  out->pack_k = reinterpret_cast<bfloat16*>(Take(cursor, tail_bytes));
  out->pack_score = reinterpret_cast<bfloat16*>(Take(cursor, tail_bytes));
  out->req64 = reinterpret_cast<int64_t*>(Take(cursor, assemble_i64));
  out->src64 = out->req64 + plan_rows;
  out->loc64 = out->src64 + plan_rows;
  out->tail_req64 = reinterpret_cast<int64_t*>(Take(cursor, tail_i64));
  out->tail_src64 = out->tail_req64 + shape.n_tail_rows;
  out->scaled_weights = reinterpret_cast<float*>(Take(cursor, weight_bytes));
  out->gathered = reinterpret_cast<bfloat16*>(Take(cursor, gathered_bytes));
  out->rotated = reinterpret_cast<bfloat16*>(Take(cursor, rotated_bytes));
  out->xgathered = reinterpret_cast<xbfloat16_t*>(Take(cursor, gathered_bytes));
  out->xrotated = reinterpret_cast<xbfloat16_t*>(Take(cursor, rotated_bytes));
  out->pages = reinterpret_cast<int32_t*>(Take(cursor, page_bytes));
  out->cu = reinterpret_cast<int32_t*>(Take(cursor, cu_bytes));
  out->packed_indices = reinterpret_cast<int32_t*>(Take(cursor, packed_index_bytes));
  return Status();
}

// Tail ring maintenance for one kpool step: pack this layer's tail out of the
// shared cache, let the assemble and scatter kernels update it, then write it
// back. All four stages are guarded by the same two counts, so they belong in one
// place instead of four blocks separated by unrelated device work.
Status MaintainKpoolTail(const FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams& p, const KpoolGeom& g,
                         const KpoolChecked& ck, const KpoolPlanShape& shape, const KpoolScratchLayout& scr,
                         bfloat16* cache_dev, const bfloat16* k, xpukernel::Context* xpu_ctx,
                         xdnn::Context* xdnn_ctx) {
  const int n_pools = shape.n_pools;
  const int n_tail_rows = shape.n_tail_rows;
  const int slot_capacity = ck.slot_capacity;
  const int tail_size = ck.tail_size;
  const int stride_req = ck.stride_req;
  const int tail_elems = ck.tail_elems;
  const int64_t buf_rows = ck.buf_rows;
  const int q_tokens = g.q_tokens;
  auto* tail_k_dev = ck.tail_k;
  auto* tail_score_dev = ck.tail_score;
  auto* pack_k = scr.pack_k;
  auto* pack_score = scr.pack_score;
  auto* req64 = scr.req64;
  auto* src64 = scr.src64;
  auto* loc64 = scr.loc64;
  auto* tail_req64 = scr.tail_req64;
  auto* tail_src64 = scr.tail_src64;
  const auto& assemble = *p.kpool_assemble_plan;
  const auto& tail_plan = *p.kpool_tail_scatter_plan;

  if (n_pools > 0 || n_tail_rows > 0) {
    STATUS_CHECK_RETURN(
        CheckKernel(XpuCopy2d<bfloat16>(xpu_ctx, tail_k_dev, pack_k, slot_capacity, stride_req, tail_elems, tail_elems),
                    "kpool pack tail k"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, tail_score_dev, pack_score, slot_capacity, stride_req, tail_elems, tail_elems),
        "kpool pack tail score"));
  }
  if (n_pools > 0) {
    STATUS_CHECK_RETURN(CheckKernel(XpuCast<int32_t, int64_t>(xpu_ctx, assemble.req.GetPtr<int32_t>(), req64, n_pools),
                                    "kpool cast req"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCast<int32_t, int64_t>(xpu_ctx, assemble.chunk_src_start.GetPtr<int32_t>(), src64, n_pools),
        "kpool cast chunk src"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCast<int32_t, int64_t>(xpu_ctx, assemble.write_loc.GetPtr<int32_t>(), loc64, n_pools), "kpool cast loc"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuKpoolAssembleCompressWrite(xdnn_ctx, cache_dev, k, p.gate_score->GetPtr<bfloat16>(), pack_k, pack_score,
                                      p.index_kpool_compress_ape->GetPtr<float>(), req64,
                                      assemble.n_from_tail.GetPtr<int32_t>(), src64,
                                      assemble.tail_logical_base.GetPtr<int32_t>(), loc64, n_pools, slot_capacity,
                                      tail_size, q_tokens, buf_rows),
        "kpool assemble"));
  }
  if (n_tail_rows > 0) {
    STATUS_CHECK_RETURN(
        CheckKernel(XpuCast<int32_t, int64_t>(xpu_ctx, tail_plan.req.GetPtr<int32_t>(), tail_req64, n_tail_rows),
                    "kpool cast tail req"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCast<int32_t, int64_t>(xpu_ctx, tail_plan.chunk_src_start.GetPtr<int32_t>(), tail_src64, n_tail_rows),
        "kpool cast tail src"));
    STATUS_CHECK_RETURN(
        CheckKernel(XpuKpoolScatterTailUpdates(xdnn_ctx, k, p.gate_score->GetPtr<bfloat16>(), pack_k, pack_score,
                                               tail_req64, tail_plan.dst_logical_start.GetPtr<int32_t>(), tail_src64,
                                               tail_plan.n_write.GetPtr<int32_t>(), n_tail_rows, slot_capacity,
                                               tail_size, q_tokens),
                    "kpool scatter tail"));
  }
  if (n_pools > 0 || n_tail_rows > 0) {
    STATUS_CHECK_RETURN(
        CheckKernel(XpuCopy2d<bfloat16>(xpu_ctx, pack_k, tail_k_dev, slot_capacity, tail_elems, stride_req, tail_elems),
                    "kpool unpack tail k"));
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<bfloat16>(xpu_ctx, pack_score, tail_score_dev, slot_capacity, tail_elems, stride_req, tail_elems),
        "kpool unpack tail score"));
  }
  return Status();
}

}  // namespace

Status RunKpool(void* stream, bfloat16* q, const bfloat16* k,
                const FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams& p, const std::vector<int32_t>& starts,
                int q_tokens, int heads, int dim, int pool_size, int index_topk, int layer_index, float gate_scale,
                bool context_use_dsa, Tensor* output, xpukernel::Context* xpu_ctx, baidu::xpu::api::Context* xdnn_ctx,
                int block_size, int block_bytes, const int32_t* identity_pages) {
  KpoolChecked ck;
  STATUS_CHECK_RETURN(CheckKpoolParams(p, output, q_tokens, dim, pool_size, index_topk, layer_index, context_use_dsa,
                                       block_size, block_bytes, &ck));
  const int out_cols = ck.out_cols;
  const int64_t buf_rows = ck.buf_rows;
  auto* cache_dev = ck.cache;

  const auto& assemble = *p.kpool_assemble_plan;
  const auto& tail_plan = *p.kpool_tail_scatter_plan;
  const int n_pools = static_cast<int>(assemble.req.shape[0]);
  const int n_tail_rows = static_cast<int>(tail_plan.n_write.shape[0]);
  const int prefill_bs = static_cast<int>(starts.size()) - 1;
  if (prefill_bs <= 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool chunk starts are empty");
  }

  std::vector<int32_t> seq_lens;
  std::vector<int32_t> pool_counts(prefill_bs, 0);
  int max_pool = 0;
  int max_seq = 0;
  int pools_needed = 0;
  if (context_use_dsa) {
    // The module builds these request seq lens on the host; no device read needed.
    if (p.kpool_seq_lens_host == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun kpool seq lens host is missing");
    }
    seq_lens = *p.kpool_seq_lens_host;
    if (static_cast<int>(seq_lens.size()) != q_tokens) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun kpool seq lens must have one entry per query token");
    }
    for (int seq = 0; seq < prefill_bs; ++seq) {
      const int begin = starts[seq];
      const int end = starts[seq + 1];
      if (end <= begin) {
        continue;
      }
      const int prefix_pools = (seq_lens[begin] - 1) / pool_size;
      const int last_pools = seq_lens[end - 1] / pool_size;
      if (last_pools < prefix_pools) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun kpool pool count goes backwards inside one request");
      }
      pool_counts[seq] = last_pools;
      pools_needed += last_pools;
      max_pool = std::max(max_pool, last_pools);
      max_seq = std::max(max_seq, seq_lens[end - 1]);
    }
    // The gather plan covers the whole visible range, prefix pools included, so the
    // assembled pools this step are only a suffix of it.
    if (p.kpool_gather_loc == nullptr || pools_needed != p.kpool_gather_pool_num) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun kpool gather plan does not cover the visible pools");
    }
  }

  const bool score_pools = context_use_dsa && max_pool > index_topk / pool_size;
  const int page_size = kKpoolPageSize;
  const int page_stride = std::max((max_seq + page_size - 1) / page_size, 1);
  // kernel_stride is both the selector's output width and the only out_stride the
  // vendor expand kernel accepts (see the publish note further down).
  // The score row is padded to at least kernel_stride because the selector
  // reads up to that width; rows at or under block_topk do not read the scores.
  const int block_topk = std::max(index_topk / pool_size, 1);
  const int kernel_stride = block_topk * pool_size + pool_size - 1;
  const int score_stride = std::max(std::max(max_pool, 1), kernel_stride);
  const int buffer_stride = (output->shape.size() >= 2 && static_cast<int>(output->shape[1]) >= kernel_stride)
                                ? static_cast<int>(output->shape[1])
                                : kernel_stride;

  const KpoolGeom geom{q_tokens, heads, dim, pool_size, index_topk, block_size, block_bytes, context_use_dsa};
  KpoolPlanShape shape;
  shape.n_pools = n_pools;
  // Ranking reads every visible pool, so the loc/gathered buffers must hold the
  // whole prefix too; the assemble kernel still consumes only this step's pools.
  shape.gather_pools = p.kpool_gather_pool_num;
  shape.n_tail_rows = n_tail_rows;
  shape.prefill_bs = prefill_bs;
  shape.max_pool = max_pool;
  shape.max_seq = max_seq;
  shape.block_topk = block_topk;
  shape.kernel_stride = kernel_stride;
  shape.score_stride = score_stride;
  shape.page_stride = page_stride;
  shape.buffer_stride = buffer_stride;
  shape.score_pools = score_pools;
  KpoolScratchLayout scr;
  STATUS_CHECK_RETURN(LayoutKpoolScratch(geom, ck, shape, stream, &scr));
  auto* loc64 = scr.loc64;
  auto* scaled_weights = scr.scaled_weights;
  auto* gathered = scr.gathered;
  auto* rotated = scr.rotated;
  auto* xgathered = scr.xgathered;
  auto* xrotated = scr.xrotated;
  auto* pages = scr.pages;
  auto* packed_indices = scr.packed_indices;

  STATUS_CHECK_RETURN(MaintainKpoolTail(p, geom, ck, shape, scr, cache_dev, k, xpu_ctx, xdnn_ctx));
  // A sequence no longer than index_topk keeps every token, so the lanes are
  // 0..len-1. It still runs the tail/assemble maintenance above, so a later
  // step that crosses the threshold can gather this history (B-1).
  if (!score_pools) {
    if (!context_use_dsa) {
      return Status();
    }
    // INT8 attention reads physical slots. The identity visible table writes
    // 0..len-1, which FoldSlots then treats as slot ids and hits the dummy page.
    // The block-id page table is already on device; rows at or under block_topk
    // do not read scores, so the same expand publishes block*64+offset.
    if (Glm5Int8KvEnabled()) {
      if (p.kpool_visible_lengths == nullptr || p.kpool_tail_lengths == nullptr ||
          static_cast<int64_t>(p.kpool_visible_lengths->shape[0]) < q_tokens ||
          static_cast<int64_t>(p.kpool_tail_lengths->shape[0]) < q_tokens || p.kpool_pages == nullptr ||
          p.kpool_query_starts == nullptr ||
          static_cast<int64_t>(p.kpool_query_starts->shape[0]) < static_cast<int64_t>(starts.size()) ||
          static_cast<int64_t>(p.kpool_pages->shape[0]) < static_cast<int64_t>(prefill_bs) * page_stride) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun kpool int8 visible page table meta is missing or short");
      }
      // The visible-slot transform reads no score element on this path (the lengths and pages drive the mapping),
      // but the pointer must not be a 4-byte placeholder: if any SDK revision does write scores it writes
      // q_tokens rows of score_stride floats, and that would be a heap overrun. Allocate for that worst case.
      KpoolScratch& vis_scratch = Scratch();
      const size_t score_bytes =
          static_cast<size_t>(std::max(q_tokens, 1)) * static_cast<size_t>(score_stride) * sizeof(float);
      if (vis_scratch.score_cap < score_bytes) {
        if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
          return Status(RET_RUNTIME_FAILED, "Kunlun kpool score buffer grow could not drain its stream");
        }
        if (vis_scratch.score_pad != nullptr) {
          xpu_free(vis_scratch.score_pad);
        }
        if (xpu_malloc(reinterpret_cast<void**>(&vis_scratch.score_pad), score_bytes) != 0) {
          vis_scratch.score_pad = nullptr;
          vis_scratch.score_cap = 0;
          return Status(RET_RUNTIME_FAILED, "Kunlun kpool visible score buffer allocation failed");
        }
        vis_scratch.score_cap = score_bytes;
      }
      const bool wide_row = buffer_stride != kernel_stride;
      const bool fold_slots = p.fold_int8_slots && wide_row;
      if (wide_row && !fold_slots) {
        STATUS_CHECK_RETURN(CheckKernel(xdnn::constant<int32_t>(xdnn_ctx, output->GetPtr<int32_t>(),
                                                               static_cast<int64_t>(q_tokens) * buffer_stride, -1),
                                        "kpool index clear"));
      }
      int32_t* index_dst = wide_row ? packed_indices : output->GetPtr<int32_t>();
      STATUS_CHECK_RETURN(CheckKernel(
          XpuFastTopkTransformExpand(xdnn_ctx, vis_scratch.score_pad, p.kpool_visible_lengths->GetPtr<int32_t>(),
                                     p.kpool_tail_lengths->GetPtr<int32_t>(), p.kpool_pages->GetPtr<int32_t>(),
                                     index_dst, q_tokens, prefill_bs, score_stride, page_stride, kernel_stride,
                                     starts.data(), p.kpool_query_starts->GetPtr<int32_t>(), block_topk, pool_size,
                                     page_size),
          "kpool visible physical slots"));
      if (fold_slots) {
        STATUS_CHECK_RETURN(CheckKernel(
            XpuGlm5Int8FoldSlots(stream, packed_indices, output->GetPtr<int32_t>(), q_tokens, kernel_stride,
                                 buffer_stride, Glm5Int8NumSlots(ck.num_blocks, block_size)),
            "kpool index fold"));
      } else if (wide_row) {
        STATUS_CHECK_RETURN(CheckKernel(XpuCopy2d<int32_t>(xpu_ctx, packed_indices, output->GetPtr<int32_t>(), q_tokens,
                                                          kernel_stride, buffer_stride, kernel_stride),
                                        "kpool index pack"));
      }
      SetIndexShape(output, q_tokens, out_cols);
      return Status();
    }
    if (p.kpool_visible_row_data == nullptr || p.kpool_visible_row_data->GetPtr<void>() == nullptr ||
        static_cast<int64_t>(p.kpool_visible_row_data->shape[0]) < KpoolVisibleRowDataElements(q_tokens)) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun kpool visible row data meta is missing or short");
    }
    STATUS_CHECK_RETURN(WriteVisibleIndices(xdnn_ctx, stream, identity_pages, output->GetPtr<int32_t>(),
                                            buffer_stride, q_tokens, p.kpool_visible_row_data->GetPtr<int32_t>()));
    SetIndexShape(output, q_tokens, out_cols);
    return Status();
  }
  STATUS_CHECK_RETURN(CheckKernel(
      kunlun_kpool::RotateQueriesOut(xdnn_ctx, q, rotated, static_cast<int64_t>(q_tokens) * heads),
      "kpool hadamard"));
  STATUS_CHECK_RETURN(CheckKernel(
      XpuMulScalar<float>(xpu_ctx, p.weights->GetPtr<float>(), scaled_weights, gate_scale,
                          static_cast<int64_t>(q_tokens) * heads),
      "kpool weight scale"));
  STATUS_CHECK_RETURN(CheckKernel(
      XpuCast<int32_t, int64_t>(xpu_ctx, p.kpool_gather_loc->GetPtr<int32_t>(), loc64, p.kpool_gather_pool_num),
      "kpool gather loc cast"));
  STATUS_CHECK_RETURN(CheckKernel(
      XpuEmbeddingLookup<bfloat16>(xpu_ctx, loc64, cache_dev, gathered, p.kpool_gather_pool_num, dim, buf_rows),
      "kpool gather"));
  STATUS_CHECK_RETURN(CheckKernel(
      XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xdnn_ctx, rotated, xrotated,
                                            static_cast<int64_t>(q_tokens) * heads * dim),
      "kpool q bf16->xbf16"));
  STATUS_CHECK_RETURN(CheckKernel(
      XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xdnn_ctx, gathered, xgathered,
                                            static_cast<int64_t>(p.kpool_gather_pool_num) * dim),
      "kpool k bf16->xbf16"));
  // The pool count and tail remainder are derived once per step in the attention
  // meta builder, so every layer reads the same device arrays.
  if (p.kpool_visible_lengths == nullptr || p.kpool_tail_lengths == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool visible lengths meta is missing");
  }
  if (static_cast<int64_t>(p.kpool_visible_lengths->shape[0]) < q_tokens ||
      static_cast<int64_t>(p.kpool_tail_lengths->shape[0]) < q_tokens) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool visible lengths meta is shorter than the step");
  }
  int32_t* lengths = p.kpool_visible_lengths->GetPtr<int32_t>();
  int32_t* tail_lengths = p.kpool_tail_lengths->GetPtr<int32_t>();
  if (p.kpool_kvlod_host == nullptr || p.kpool_kvlod == nullptr ||
      static_cast<int>(p.kpool_kvlod_host->size()) < 2 * prefill_bs ||
      static_cast<int64_t>(p.kpool_kvlod->shape[0]) < 2 * static_cast<int64_t>(prefill_bs)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool lod meta is missing or short");
  }
  // The identity page table and the request boundaries are built once per step
  // in the attention meta builder, like the per-token arrays above.
  if (p.kpool_pages == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool page table meta is missing");
  }
  if (static_cast<int64_t>(p.kpool_pages->shape[0]) < static_cast<int64_t>(prefill_bs) * page_stride) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun kpool page table meta is shorter than the step");
  }
  pages = p.kpool_pages->GetPtr<int32_t>();
  // Only the packed stride block_topk * compress_ratio + compress_ratio - 1 was
  // observed to work: 2051 succeeds, 2112 returns rc=1 for every row and
  // prefill_bs, so the ranked branch is kept off a wide stride. Rows at or under
  // block_topk take the identity branch and do not read the scores, which is why
  // short steps hid this.
  // Publish through a packed kernel_stride row: clear the wide row to -1 and copy
  // the packed columns across with one device copy2d, so padding still loses to
  // every real index.
  const bool wide_row = buffer_stride != kernel_stride;
  const bool fold_slots = p.fold_int8_slots && wide_row;
  if (wide_row && !fold_slots) {
    STATUS_CHECK_RETURN(CheckKernel(
        xdnn::constant<int32_t>(xdnn_ctx, output->GetPtr<int32_t>(),
                                static_cast<int64_t>(q_tokens) * buffer_stride, -1),
        "kpool index clear"));
  }
  int32_t* index_dst = wide_row ? packed_indices : output->GetPtr<int32_t>();
  KpoolScratch& logits_scratch = Scratch();
  if (logits_scratch.block_lod == nullptr &&
      xpu_malloc(reinterpret_cast<void**>(&logits_scratch.block_lod), 2 * sizeof(int32_t)) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun scratch allocation failed");
  }
  // Score every visible pool of each request. gather_pool_num covers prefix plus
  // this step's pools in request order, and pool_counts is the same cumulative
  // count, so gathered_pool walks the two in lockstep. A request's rows share
  // its K, so they are scored in blocks that fit the fixed logits buffer.
  int gathered_pool = 0;
  for (int seq = 0; seq < prefill_bs; ++seq) {
    const int begin = starts[seq];
    const int count = pool_counts[seq];
    const int rows = starts[seq + 1] - begin;
    if (count == 0 || rows <= 0) {
      continue;
    }
    const int score_cols = std::max(count, kernel_stride);
    const int width = score_cols == count ? score_cols : score_cols + count;
    // Grow to what this request needs, capped by the per-slice budget the block loop below assumes.
    const size_t budget_cells = GetRaggedLogitsBudgetCells();
    const size_t cells = std::min(static_cast<size_t>(rows) * static_cast<size_t>(width), budget_cells);
    const size_t need_bytes = cells * sizeof(float);
    if (logits_scratch.logits_cap < need_bytes) {
      if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
        return Status(RET_RUNTIME_FAILED, "Kunlun kpool logits scratch grow could not drain its stream");
      }
      if (logits_scratch.logits != nullptr) {
        xpu_free(logits_scratch.logits);
      }
      if (xpu_malloc(reinterpret_cast<void**>(&logits_scratch.logits), need_bytes) != 0) {
        logits_scratch.logits = nullptr;
        logits_scratch.logits_cap = 0;
        return Status(RET_OUT_OF_DEVICE_MEMORY, "Kunlun kpool logits scratch allocation failed");
      }
      logits_scratch.logits_cap = need_bytes;
      static bool logged_large_slab = false;
      constexpr size_t kLegacyBudgetBytes = (size_t{1} << 25) * sizeof(float);  // 128 MiB
      if (!logged_large_slab && need_bytes > kLegacyBudgetBytes) {
        logged_large_slab = true;
        KLLM_LOG_INFO << "Kunlun kpool logits scratch expanded to " << (need_bytes >> 20)
                      << " MiB (budget=" << (budget_cells * sizeof(float) >> 20) << " MiB)";
      }
    }
    const int block_rows = std::min(
        kTopkU16SafeRows,
        std::max(1, static_cast<int>(logits_scratch.logits_cap / (static_cast<size_t>(width) * sizeof(float)))));
    const int32_t* kvlod_host = p.kpool_kvlod_host->data() + 2 * seq;
    const int32_t* kvlod = p.kpool_kvlod->GetPtr<int32_t>() + 2 * seq;
    const xbfloat16_t* q_rows = xrotated + static_cast<int64_t>(begin) * heads * dim;
    const float* weight_rows = scaled_weights + static_cast<int64_t>(begin) * heads;
    const xbfloat16_t* k_pools = xgathered + static_cast<int64_t>(gathered_pool) * dim;
    int32_t* row_index = index_dst + static_cast<int64_t>(begin) * kernel_stride;
    const int32_t* row_lengths = lengths + begin;
    const int32_t* row_tails = tail_lengths + begin;
    const int32_t* row_pages = pages + static_cast<int64_t>(seq) * page_stride;
    int32_t host_lod[2] = {0, 0};
    for (int row0 = 0; row0 < rows; row0 += block_rows) {
      const int n = std::min(block_rows, rows - row0);
      host_lod[1] = n;
      // Two ints on the compute stream. A synchronous H2D drains the XPU queue
      // and deadlocks the decode side, which waits on the H2D stream.
      STATUS_CHECK_RETURN(CheckKernel(xdnn::constant<int32_t>(xdnn_ctx, logits_scratch.block_lod, 1, 0),
                                      "kpool block lod"));
      STATUS_CHECK_RETURN(CheckKernel(xdnn::constant<int32_t>(xdnn_ctx, logits_scratch.block_lod + 1, 1, n),
                                      "kpool block lod"));
      // count < kernel_stride needs a padded score row. The kernel writes count
      // columns and downstream fast_topk_transform_expand masks strictly by row_lengths (<= count),
      // so pre-filling the tail with -inf is redundant.
      const bool pad = score_cols != count;
      float* packed = logits_scratch.logits;
      float* score = pad ? packed + static_cast<size_t>(n) * static_cast<size_t>(count) : packed;
      STATUS_CHECK_RETURN(CheckKernel(
          XpuDsaMqaLogitsXbf16(xdnn_ctx, q_rows + static_cast<int64_t>(row0) * heads * dim,
                               weight_rows + static_cast<int64_t>(row0) * heads, k_pools, pad ? packed : score,
                               /*batch_num=*/1, n, count, heads, dim, host_lod, logits_scratch.block_lod, kvlod_host,
                               kvlod, /*causal=*/false),
          "kpool logits"));
      if (pad) {
        STATUS_CHECK_RETURN(
            CheckKernel(XpuCopy2d<float>(xpu_ctx, packed, score, n, count, score_cols, count), "kpool logit pack"));
      }
      STATUS_CHECK_RETURN(CheckKernel(
          XpuFastTopkTransformExpand(xdnn_ctx, score, row_lengths + row0, row_tails + row0, row_pages,
                                     row_index + static_cast<int64_t>(row0) * kernel_stride, n, /*prefill_bs=*/1,
                                     score_cols, page_stride, kernel_stride, host_lod, logits_scratch.block_lod,
                                     block_topk, pool_size, page_size),
          "kpool topk"));
    }
    gathered_pool += count;
  }
  if (fold_slots) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuGlm5Int8FoldSlots(stream, packed_indices, output->GetPtr<int32_t>(), q_tokens, kernel_stride, buffer_stride,
                             Glm5Int8NumSlots(ck.num_blocks, block_size)),
        "kpool index fold"));
  } else if (wide_row) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuCopy2d<int32_t>(xpu_ctx, packed_indices, output->GetPtr<int32_t>(), q_tokens, kernel_stride, buffer_stride,
                           kernel_stride),
        "kpool index pack"));
  }
  SetIndexShape(output, q_tokens, out_cols);
  return Status();
}

size_t FlashSparseMlaIndexerLayer::GetWorkspaceSize() {
  if (use_kpool_) {
    return 0;
  }
  const size_t tokens = std::max(max_step_token_num_, static_cast<size_t>(1));
  return WorkspaceBytes(tokens, std::max(n_heads_, 1));
}

Status FlashSparseMlaIndexerLayer::Forward(const FlashSparseMlaIndexerParams& p, Tensor* output,
                                           const LayerExecContext& exec_ctx) {
  if (output == nullptr || p.q == nullptr || p.k == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer is missing q, k, or output");
  }
  if (!use_kpool_ && p.total_prefix_tokens != 0) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer prefix history is not implemented");
  }
  const size_t q_tokens = p.q->shape[0];
  const size_t k_tokens = p.k->shape[0];
  if (q_tokens == 0) {
    return Status();
  }
  if (k_tokens != q_tokens || p.q->shape.size() != 3 || p.k->shape.size() != 2 ||
      static_cast<int>(p.q->shape[1]) != n_heads_ || static_cast<int>(p.q->shape[2]) != head_dim_ ||
      static_cast<int>(p.k->shape[1]) != head_dim_) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer q/k shapes do not match the layer");
  }
  if (q_tokens > std::max(max_step_token_num_, static_cast<size_t>(1))) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer token count exceeds the workspace");
  }
  if (p.q->dtype != DataType::TYPE_BF16 || p.k->dtype != DataType::TYPE_BF16) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer q and k must be bf16");
  }
  // Match NVIDIA: empty weights means "store KV only" (short prefill).
  const bool context_use_dsa = (p.weights != nullptr && p.weights->GetPtr<void>() != nullptr);
  if (context_use_dsa &&
      (p.weights->dtype != DataType::TYPE_FP32 || p.weights->shape[0] != q_tokens ||
       static_cast<int>(p.weights->shape[1]) != n_heads_)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer weights must be fp32 [tokens, heads]");
  }
  if (p.k_norm_weight == nullptr || p.k_norm_weight->dtype != DataType::TYPE_BF16 ||
      p.k_norm_weight->shape[0] != static_cast<size_t>(head_dim_)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer k norm weight must be bf16 [head_dim]");
  }
  const bfloat16* bias = nullptr;
  if (p.k_norm_bias != nullptr && p.k_norm_bias->GetElementNumber() != 0) {
    if (p.k_norm_bias->dtype != DataType::TYPE_BF16 || p.k_norm_bias->shape[0] != static_cast<size_t>(head_dim_)) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun indexer k norm bias must be bf16 [head_dim]");
    }
    bias = p.k_norm_bias->GetPtr<bfloat16>();
  }
  const int topk_cols = use_kpool_ ? index_topk_ + static_cast<int>(compress_ratio_) - 1 : index_topk_;
  if (context_use_dsa &&
      output->GetTotalBytes() < q_tokens * static_cast<size_t>(topk_cols) * sizeof(int32_t)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer topk output is too small");
  }
  const size_t ws_need = GetWorkspaceSize();
  if (context_use_dsa && ws_need > 0 &&
      (workspace_buffer_ == nullptr || workspace_buffer_->GetPtr<void>() == nullptr ||
       workspace_buffer_->GetTotalBytes() < ws_need)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer workspace is not set");
  }
  if (rope_head_dim_ > 0 && (p.rotary_embedding_pos == nullptr || p.rotary_embedding_pos->shape[0] < q_tokens)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer positions are missing");
  }

  std::vector<int32_t> starts;
  if (p.chunk_token_starts_host != nullptr && p.chunk_token_starts_host->shape[0] >= 2) {
    if (p.chunk_token_starts_host->location != MemoryLocation::LOCATION_HOST ||
        p.chunk_token_starts_host->dtype != DataType::TYPE_INT32) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun indexer chunk starts must be a host int32 tensor");
    }
    const int32_t* host_starts = p.chunk_token_starts_host->GetPtr<int32_t>();
    starts.assign(host_starts, host_starts + p.chunk_token_starts_host->shape[0]);
  } else if (p.batch_size > 1) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer packed batch requires chunk_token_starts_host");
  } else {
    starts = {0, static_cast<int32_t>(q_tokens)};
  }
  if (starts.front() != 0 || static_cast<size_t>(starts.back()) != q_tokens) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer chunk starts must cover every query token");
  }

  void* stream = GetComputeStream(exec_ctx);
  auto* xpu_ctx = static_cast<xpukernel::Context*>(context_->device->ext->GetXpuKernelContext(stream));
  auto* xdnn_ctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream));

  auto* k = p.k->GetPtr<bfloat16>();
  auto* q = const_cast<bfloat16*>(p.q->GetPtr<bfloat16>());
  STATUS_CHECK_RETURN(CheckKernel(
      XpuLayerNorm<bfloat16, bfloat16>(xpu_ctx, k, k, static_cast<int64_t>(q_tokens), head_dim_, p.k_norm_eps,
                                       p.k_norm_weight->GetPtr<bfloat16>(), bias, nullptr, nullptr),
      "indexer layernorm"));
  if (rope_head_dim_ > 0) {
    STATUS_CHECK_RETURN(CheckKernel(
        XpuRotaryEmbedding<bfloat16>(xdnn_ctx, p.rotary_embedding_pos->GetPtr<int64_t>(), q, k,
                                     static_cast<const bfloat16*>(cos_sin_cache_), rope_head_dim_,
                                     static_cast<int64_t>(n_heads_) * head_dim_, head_dim_, head_dim_, n_heads_,
                                     /*num_kv_heads=*/1, head_dim_, static_cast<int64_t>(q_tokens), rope_max_position_,
                                     is_neox_),
        "indexer rope"));
  }
  if (use_kpool_) {
    if (p.kpool_query_starts_host == nullptr || p.kpool_query_starts_host->size() < 2) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun kpool requires request query boundaries");
    }
    const auto& query_starts = *p.kpool_query_starts_host;
    if (query_starts.front() != 0 || static_cast<size_t>(query_starts.back()) != q_tokens) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun kpool request boundaries must cover every query token");
    }
    for (size_t seq = 1; seq < query_starts.size(); ++seq) {
      if (query_starts[seq] <= query_starts[seq - 1]) {
        return Status(RET_INVALID_ARGUMENT, "Kunlun kpool request boundaries must increase");
      }
    }
    return RunKpool(stream, q, k, p, query_starts, static_cast<int>(q_tokens), n_heads_, head_dim_,
                    static_cast<int>(compress_ratio_), index_topk_, layer_index_, n_heads_inv_sqrt_ * softmax_scale_,
                    context_use_dsa, output, xpu_ctx, xdnn_ctx, block_size_, block_stride_,
                    visible_identity_pages_.GetPtr<int32_t>());
  }

  if (p.store_out_loc != nullptr && p.layer_kv_cache_ptr != nullptr) {
    if (p.store_out_loc->shape[0] < q_tokens || p.layer_kv_cache_ptr->location != MemoryLocation::LOCATION_HOST) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun indexer cache store pointers are invalid");
    }
    const int64_t cache_index = 1 + static_cast<int64_t>(layer_index_) * 2;
    if (static_cast<int64_t>(p.layer_kv_cache_ptr->shape[0]) <= cache_index) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun indexer cache pointer table is too small");
    }
    auto* cache = reinterpret_cast<bfloat16*>(p.layer_kv_cache_ptr->GetPtr<int64_t>()[cache_index]);
    if (cache == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun indexer cache pointer is null");
    }
    std::vector<int32_t> slots(q_tokens);
    if (xpu_wait(static_cast<XPUStream>(stream)) != 0 ||
        xpu_memcpy(slots.data(), p.store_out_loc->GetPtr<int32_t>(), q_tokens * sizeof(int32_t),
                   XPU_DEVICE_TO_HOST) != 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun indexer failed to read slot ids");
    }
    for (size_t token = 0; token < q_tokens; ++token) {
      if (slots[token] < 0) {
        continue;
      }
      STATUS_CHECK_RETURN(CheckKernel(
          XpuCopy<bfloat16>(xpu_ctx, k + token * head_dim_, cache + static_cast<int64_t>(slots[token]) * head_dim_,
                            head_dim_),
          "indexer cache store"));
    }
  }

  if (!context_use_dsa) {
    return Status();
  }

  IndexerWorkspace ws = BindWorkspace(workspace_buffer_->GetPtr<void>(), max_step_token_num_, n_heads_);
  const float gate_scale = n_heads_inv_sqrt_ * softmax_scale_;
  const int64_t weight_count = static_cast<int64_t>(q_tokens) * n_heads_;
  STATUS_CHECK_RETURN(CheckKernel(
      XpuMulScalar<float>(xpu_ctx, p.weights->GetPtr<float>(), ws.weights, gate_scale, weight_count),
      "indexer weight scale"));

  if (p.dense_local_lengths == nullptr || p.dense_local_lengths->GetPtr<void>() == nullptr ||
      static_cast<int64_t>(p.dense_local_lengths->shape[0]) < q_tokens) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer dense top-k needs the per-token prefix lengths");
  }
  if (token_identity_.GetPtr<void>() == nullptr || static_cast<int64_t>(token_identity_.shape[0]) < q_tokens) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun indexer dense top-k needs the identity page table");
  }
  // Every lane starts at -1; the kernel only rewrites the lanes it selects.
  STATUS_CHECK_RETURN(CheckKernel(XpuConstant<int32_t>(xpu_ctx, output->GetPtr<int32_t>(),
                                                       static_cast<int64_t>(q_tokens) * index_topk_, -1),
                                  "indexer topk reset"));
  const size_t dense_bytes = XpuFastTopkTransformFusedWorkspaceSize(q_tokens, index_topk_);
  STATUS_CHECK_RETURN(ReserveScratch(reinterpret_cast<void**>(&Scratch().dense_topk), &Scratch().dense_topk_cap,
                                     dense_bytes, static_cast<XPUStream>(stream)));
  int32_t* identity = token_identity_.GetPtr<int32_t>();
  const int32_t* local_lengths = p.dense_local_lengths->GetPtr<int32_t>();
  int32_t* out = output->GetPtr<int32_t>();
  for (size_t seq = 0; seq + 1 < starts.size(); ++seq) {
    const int32_t begin = starts[seq];
    const int32_t end = starts[seq + 1];
    if (end <= begin) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun indexer chunk starts must increase");
    }
    const int32_t len = end - begin;
    int32_t lod_host[2] = {0, len};
    if (xpu_memcpy(ws.lod, lod_host, sizeof(lod_host), XPU_HOST_TO_DEVICE) != 0) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun indexer failed to upload the sequence lod");
    }
    STATUS_CHECK_RETURN(
        CheckKernel(XpuDsaMqaLogits(xdnn_ctx, q + static_cast<int64_t>(begin) * n_heads_ * head_dim_,
                                    ws.weights + static_cast<int64_t>(begin) * n_heads_,
                                    k + static_cast<int64_t>(begin) * head_dim_, ws.logits, /*batch_num=*/1, len,
                                    len, n_heads_, head_dim_, lod_host, ws.lod, lod_host, ws.lod,
                                    /*causal=*/true),
                    "indexer logits"));
    // Rank each row over its own prefix on device: the identity page table turns
    // a column into begin + col, so no host round trip is needed. The kernel does
    // not promise an order; the consumer reads the ids as a set.
    STATUS_CHECK_RETURN(
        CheckKernel(XpuFastTopkTransformFused<float, int32_t>(
                        xdnn_ctx, ws.logits, local_lengths + begin, identity + begin, out + begin * index_topk_,
                        index_topk_, len, /*input_stride=*/len, /*page_stride=*/len, lod_host, ws.lod,
                        /*prefill_bs=*/1, /*block_size=*/1, /*row_starts=*/nullptr, Scratch().dense_topk,
                        Scratch().dense_topk_cap),
                    "indexer dense topk"));
  }
  output->dtype = DataType::TYPE_INT32;
  output->shape = {q_tokens, static_cast<size_t>(index_topk_)};
  return Status();
}

}  // namespace ksana_llm
