/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/kunlun/dsv4_indexer_layer.h"

#include <flash_api.h>
#include <infer_ops.h>
#include <infer_ops_fusion.h>
#include <infer_ops_rope.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <type_traits>
#include <vector>

#include "configure/context.h"
#include "device/common_device.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/indexer_kernels_launcher.h"
#include "layers/attention_layer.h"
#include "layers/position_encoding.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

namespace {

constexpr size_t kWorkspaceAlignment = 16;

using FlashWorkspace = FlashDsv4IndexerLayer::FlashWorkspace;
using PagedWorkspace = PagedDsv4IndexerLayer::PagedWorkspace;

template <typename Workspace>
size_t GetIndexerWorkspaceSize(size_t tokens, int max_seq_len, Workspace& workspace, size_t gathered_k_bytes = 0) {
  workspace.logits_bytes = RoundUp(tokens * max_seq_len * sizeof(float), kWorkspaceAlignment);
  if constexpr (std::is_same_v<Workspace, FlashWorkspace>) {
    workspace.k_bytes = RoundUp(gathered_k_bytes, kWorkspaceAlignment);
    return workspace.k_bytes + workspace.logits_bytes;
  } else {
    return workspace.logits_bytes;
  }
}

template <typename Workspace>
void BindIndexerWorkspace(Workspace& workspace, uint8_t* base) {
  if constexpr (std::is_same_v<Workspace, FlashWorkspace>) {
    workspace.k_ptr = base;
    base += workspace.k_bytes;
  }
  workspace.logits_ptr = reinterpret_cast<float*>(base);
}

Status ApplyQueryRotaryEmbedding(xdnn::Context* xctx, const Tensor* q, const Tensor* positions,
                                 const kunlun::RotaryEmbedding& rotary_embedding, int n_heads, int head_dim,
                                 int max_position_embeddings, const char* what) {
  const int rotary_dim = rotary_embedding.GetRotaryDim();
  // The fused SDK op supports GPT-J RoPE and writes the full query directly as XB.
  if (!rotary_embedding.GetIsNeox()) {
    const int ret = infer_ops::fused_hy4_indexer_q_split_rope_concat<xdnn_t<bfloat16>, xbfloat16_t, float, int64_t>(
        xctx, xcast(q->GetPtr<bfloat16>()), positions->GetPtr<int64_t>(),
        static_cast<const float*>(rotary_embedding.GetCosSinCache()), q->GetPtr<xbfloat16_t>(),
        static_cast<int64_t>(q->shape[0]), n_heads, head_dim, head_dim - rotary_dim, max_position_embeddings);
    if (ret != 0) {
      return Status(RET_INFER_FAILED,
                    fmt::format("{}: fused query rotation and XB conversion failed, ret={}", what, ret));
    }
    return Status();
  }

  int ret = infer_ops::rotary_embedding<xdnn_t<bfloat16>, int64_t, float>(
      xctx, positions->GetPtr<int64_t>(), xcast_m(q->GetPtr<bfloat16>()), /*key=*/nullptr,
      static_cast<const float*>(rotary_embedding.GetCosSinCache()), rotary_dim, /*query_stride=*/n_heads * head_dim,
      /*key_stride=*/0, /*head_stride=*/head_dim, n_heads, /*num_kv_heads=*/0, head_dim,
      static_cast<int64_t>(q->shape[0]), max_position_embeddings, rotary_embedding.GetIsNeox(),
      /*rot_offset=*/head_dim - rotary_dim, /*inverse=*/false, /*force_sdnn=*/false);
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("{}: query rotation failed, ret={}", what, ret));
  }
  // The BF16 tensor now carries XB-encoded values for all indexer logits calls.
  ret = XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xctx, q->GetPtr<bfloat16>(), q->GetPtr<xbfloat16_t>(),
                                              static_cast<int64_t>(q->shape[0]) * n_heads * head_dim);
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("{}: query XBF16 conversion failed, ret={}", what, ret));
  }
  return Status();
}

Status ScaleHeadWeights(Context* context, const Tensor* weights, int64_t rows, int n_heads, float head_scale,
                        const char* what) {
  auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(
      context->device->ext->GetXpuKernelContext(context->device->GetPrimaryComputeStream().Get()));
  float* weights_ptr = weights->GetPtr<float>();
  const int ret = XpuMulScalar<float>(xpuctx, weights_ptr, weights_ptr, head_scale, rows * n_heads);
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("{}: applying the head scale failed, ret={}", what, ret));
  }
  return Status();
}

Status ComputeMqaLogits(xdnn::Context* xctx, const xbfloat16_t* q, const float* weights, const xbfloat16_t* kv_cache,
                        int32_t* block_table, int64_t pages, const xdnn::VectorParam<int32_t>& q_lod,
                        const xdnn::VectorParam<int32_t>& k_lod, int max_kv_len, const FlashWorkspace& workspace,
                        int n_heads, int head_dim, int block_size, int64_t block_stride, const char* what) {
  const int batch_size = q_lod.len - 1;
  int ret = infer_ops::gather_cache_mla<xbfloat16_t, int32_t>(
      xctx, kv_cache, reinterpret_cast<xbfloat16_t*>(workspace.k_ptr), block_table, k_lod.xpu,
      /*seq_starts=*/nullptr, block_size, head_dim, batch_size, pages, block_stride, head_dim, head_dim);
  if (ret != 0) return Status(RET_INFER_FAILED, fmt::format("{}: chunk KV gather failed, ret={}", what, ret));

  int max_q_len = 0;
  for (int r = 0; r < batch_size; ++r) {
    max_q_len = std::max(max_q_len, q_lod.cpu[r + 1] - q_lod.cpu[r]);
  }
  ret = xfa::dsa_mqa_logits<xbfloat16_t, float, xbfloat16_t, float, int32_t>(
      xctx, q, weights, reinterpret_cast<xbfloat16_t*>(workspace.k_ptr), /*k_scale=*/nullptr, workspace.logits_ptr,
      batch_size, max_q_len, max_kv_len, n_heads, head_dim, /*kv_head_num=*/1, q_lod, k_lod,
      /*is_causal=*/false, /*clean_logits=*/false);
  if (ret != 0) return Status(RET_INFER_FAILED, fmt::format("{}: chunk MQA logits failed, ret={}", what, ret));
  return Status();
}

Status ComputePagedMqaLogits(xdnn::Context* xctx, const Tensor* q, const float* weights, const xbfloat16_t* kv_cache,
                             const Tensor& block_table, const Tensor* cu_seq_len_end,
                             const std::vector<int32_t>& cu_seq_len_end_host, int max_kv_len,
                             const PagedWorkspace& workspace, int n_heads, int head_dim, int block_size,
                             int64_t block_stride, int64_t num_cache_blocks, const char* what) {
  const int64_t rows = q->shape[0];
  const int64_t pages = block_table.shape[1];
  const int32_t* table = block_table.GetPtr<int32_t>();
  KLLM_CHECK_WITH_INFO(
      pages > 0 && num_cache_blocks >= pages,
      fmt::format("{}: KV pool blocks={} must cover one block-table row with pages={}", what, num_cache_blocks, pages));
  // The SDK applies a causal mask assuming one KV entry per query token. Treat
  // every query as a one-token batch; shared metadata already supplies one table row per query.
  // The strided SDK validates (batch_num * pages - 1) * block_stride +
  // block_size * head_dim cache elements. Duplicated query tables do not add
  // physical blocks, so limit each launch to the span covered by the KV pool.
  // Keep the full logits row stride for the subsequent batch-wide top-k.
  const int64_t max_mqa_rows = num_cache_blocks / pages;
  for (int64_t start = 0; start < rows; start += max_mqa_rows) {
    const int64_t chunk_rows = std::min(max_mqa_rows, rows - start);
    xdnn::VectorParam<int32_t> context_lens = {const_cast<int32_t*>(cu_seq_len_end_host.data()) + start,
                                               static_cast<int>(chunk_rows), cu_seq_len_end->GetPtr<int32_t>() + start};
    const int ret = xfa::dsa_paged_mqa_logits_strided<xbfloat16_t, float, xbfloat16_t, float, int32_t>(
        xctx, q->GetPtr<xbfloat16_t>() + start * n_heads * head_dim, weights + start * n_heads, kv_cache,
        /*k_cache_scale=*/nullptr, workspace.logits_ptr + start * max_kv_len,
        /*batch_num=*/chunk_rows, /*max_seq_q=*/1, /*max_context_len=*/max_kv_len, n_heads, head_dim,
        /*kv_head_num=*/1, context_lens, table + start * pages, block_size, pages, block_stride,
        /*clean_logits=*/false, /*qlod=*/{nullptr, 0, nullptr});
    if (ret != 0) {
      return Status(
          RET_INFER_FAILED,
          fmt::format("{}: indexer logits failed, ret={}, rows=[{}, {})/{}, pages={}, cache_blocks={}, "
                      "cache_ptr={}, block_size={}, block_stride={}, max_kv_len={}, heads={}, head_dim={}",
                      what, ret, start, start + chunk_rows, rows, pages, num_cache_blocks,
                      static_cast<const void*>(kv_cache), block_size, block_stride, max_kv_len, n_heads, head_dim));
    }
  }
  return Status();
}

template <typename Workspace>
Status SelectTopK(xdnn::Context* xctx, const Tensor* cu_seq_len_end, int64_t rows, int max_kv_len,
                  const Workspace& workspace, int index_topk, Tensor* output, const char* what) {
  // All visible tokens fit; the transform emits the identity selection without reading indices.
  if (max_kv_len <= index_topk) return Status();
  const int ret = infer_ops::fast_topk_dynamic<float>(xctx, workspace.logits_ptr, output->GetPtr<int32_t>(),
                                                      cu_seq_len_end->GetPtr<int32_t>(), rows, max_kv_len, index_topk);
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("{}: top-k failed, ret={}", what, ret));
  }
  return Status();
}

Status TransformIndexerOutput(Context* context, const Tensor& block_table, const Tensor* lengths, Tensor* output,
                              int64_t rows, int index_topk, int block_size, int page_bits, int64_t block_stride,
                              int attn_head_dim, const char* what, const int32_t* batch_indices = nullptr,
                              int64_t extend_len = 1) {
  KLLM_CHECK_WITH_INFO(attn_head_dim <= 0 || block_stride % attn_head_dim == 0,
                       fmt::format("{}: cache block stride must be divisible by the attention head dimension", what));
  auto* indices = output->GetPtr<int32_t>();
  const int ret = launch_transform_indexer_indices_kernel(
      indices, indices, lengths->GetPtr<int32_t>(), block_table.GetPtr<int32_t>(), batch_indices, block_table.shape[0],
      rows, extend_len, index_topk, block_table.shape[1], block_size, page_bits,
      attn_head_dim > 0 ? block_stride / attn_head_dim : block_size, context->device->GetPrimaryComputeStream().Get());
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("{}: transforming indexer selection failed, ret={}", what, ret));
  }
  return Status();
}

}  // namespace

template <typename Layer>
Status InitDsv4Indexer(Layer& layer, const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                   std::shared_ptr<Context> context, int rank, const char* layer_name) {
  STATUS_CHECK_RETURN(layer.BaseLayer::Init(parameters, runtime_config, context, rank));

  // Parse parameters.
  int param_idx = 0;
  layer.n_heads_ = std::any_cast<int>(parameters[param_idx++]);
  layer.head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  layer.rope_head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  layer.index_topk_ = std::any_cast<int>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(layer.index_topk_ == 512 || layer.index_topk_ == 1024 || layer.index_topk_ == 2048,
                       fmt::format("{} requires index_topk in {{512, 1024, 2048}}", layer_name));
  layer.block_size_ = std::any_cast<int>(parameters[param_idx++]);
  (void)std::any_cast<int>(parameters[param_idx++]);  // quant_block_size is unused by the BF16 path.

  layer.n_heads_inv_sqrt_ = 1.0f / std::sqrt(static_cast<float>(layer.n_heads_));
  layer.softmax_scale_ = 1.0f / std::sqrt(static_cast<float>(layer.head_dim_));
  // Initialize RoPE
  const PositionEncoding position_encoding = std::any_cast<PositionEncoding>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(position_encoding == PositionEncoding::ROPE || position_encoding == PositionEncoding::NO_ROPE,
                       fmt::format("{} only supports ROPE/NO_ROPE, got {}", layer_name, position_encoding));

  // Initialize RoPE using YARN scaling (only for DeepSeek models)
  const float rope_theta = std::any_cast<float>(parameters[param_idx++]);
  void* const cos_sin_cache_ptr = std::any_cast<void*>(parameters[param_idx++]);
  const auto rope_scaling_factor_config = std::any_cast<RoPEScalingFactor>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(
      rope_scaling_factor_config.type == "yarn" || rope_scaling_factor_config.type == "default",
      fmt::format("{} only supports yarn/default, got {}", layer_name, rope_scaling_factor_config.type));
  if constexpr (std::is_same_v<Layer, PagedDsv4IndexerLayer>) {
    layer.max_batch_size_ = std::any_cast<int>(parameters[param_idx++]);
  } else {
    (void)std::any_cast<int>(parameters[param_idx++]);  // max_batch_size is unused by prefill.
  }
  layer.max_position_embeddings_ = std::any_cast<int>(parameters[param_idx++]);
  layer.layer_index_ = std::any_cast<int>(parameters[param_idx++]);
  layer.layer_num_ = std::any_cast<int>(parameters[param_idx++]);
  const bool is_neox = !std::any_cast<bool>(parameters[param_idx++]);
  (void)std::any_cast<std::string>(parameters[param_idx++]);  // scale_fmt is unused by the BF16 path.

  layer.compress_ratio_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(layer.compress_ratio_ == 1 || layer.compress_ratio_ == 2 || layer.compress_ratio_ == 4,
                       fmt::format("{} requires compress_ratio in {{1, 2, 4}}", layer_name));

  layer.hierarchical_mode_ = std::any_cast<int>(parameters[param_idx++]);
  layer.hierarchical_topk_blocks_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  layer.hierarchical_block_size_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(layer.hierarchical_mode_ == 0,
                       fmt::format("{}: the hierarchical top-k is not implemented on Kunlun", layer_name));

  // Initialize compressed KV geometry and workspace limits.
  if constexpr (std::is_same_v<Layer, PagedDsv4IndexerLayer>) {
    layer.max_decode_tokens_per_req_ = std::any_cast<int>(parameters[param_idx++]);
  } else {
    layer.max_step_token_num_ = runtime_config.max_step_token_num;
    layer.max_chunked_kv_tokens_ = runtime_config.max_chunked_kv_tokens > 0
                                       ? runtime_config.max_chunked_kv_tokens
                                       : std::max(runtime_config.max_step_token_num, runtime_config.max_seq_len);
  }
  layer.max_seq_len_ = runtime_config.max_seq_len / layer.compress_ratio_;
  const auto block_bytes = runtime_config.attn_backend_config.block_size;
  KLLM_CHECK_WITH_INFO(block_bytes > 0 && block_bytes % sizeof(bfloat16) == 0,
                       fmt::format("{}: invalid BF16 allocator block size {}", layer_name, block_bytes));
  layer.block_stride_ = block_bytes / sizeof(bfloat16);
  layer.block_size_ /= layer.compress_ratio_;
  KLLM_CHECK_WITH_INFO(layer.block_size_ > 0 && (layer.block_size_ & (layer.block_size_ - 1)) == 0,
                       fmt::format("{}: compressed block size must be a positive power of two", layer_name));
  layer.page_bits_ = __builtin_ctz(static_cast<uint32_t>(layer.block_size_));

  return InitYarnRotaryEmbedding(layer.rotary_embedding_klx_, rope_scaling_factor_config, cos_sin_cache_ptr, rope_theta,
                                 layer.rope_head_dim_, layer.max_position_embeddings_, layer.head_dim_, layer.n_heads_,
                                 is_neox, layer.context_->device->GetPrimaryComputeStream());
}

// ── FlashDsv4IndexerLayer (prefill) ───────────────────────────────────

Status FlashDsv4IndexerLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                        std::shared_ptr<Context> context, int rank) {
  return InitDsv4Indexer(*this, parameters, runtime_config, context, rank, "FlashDsv4IndexerLayer");
}

size_t FlashDsv4IndexerLayer::GetWorkspaceSize() {
  max_chunked_q_tokens_ = ComputeIndexerMaxQChunkSize(max_seq_len_, max_step_token_num_);
  const size_t total_bytes = GetIndexerWorkspaceSize(max_chunked_q_tokens_, max_seq_len_, ws_,
                                                     max_chunked_kv_tokens_ * head_dim_ * sizeof(xbfloat16_t));
  KLLM_LOG_DEBUG << fmt::format("FlashDsv4IndexerLayer GetWorkspaceSize={}", total_bytes);
  return total_bytes;
}

Status FlashDsv4IndexerLayer::Forward(const FlashSparseMlaIndexerParams& p, Tensor* output,
                                           const LayerExecContext&) {
  constexpr const char* what = "FlashDsv4IndexerLayer";
  const size_t rows = p.q->shape[0];
  if (rows == 0) return Status();
  KLLM_CHECK_WITH_INFO(p.q->dtype == TYPE_BF16, "FlashDsv4IndexerLayer: the query must be bf16");
  KLLM_CHECK_WITH_INFO(p.weights->dtype == TYPE_FP32, "FlashDsv4IndexerLayer: weights must be fp32");
  BindIndexerWorkspace(ws_, workspace_buffer_->GetPtr<uint8_t>());
  auto* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));

  // Step 1: Apply RoPE and convert Q to XBF16 in place.
  STATUS_CHECK_RETURN(ApplyQueryRotaryEmbedding(xctx, p.q, p.rotary_embedding_pos, *rotary_embedding_klx_, n_heads_,
                                                head_dim_, max_position_embeddings_, what));

  // Step 2: Scale the FP32 projection output in place for MQA logits.
  STATUS_CHECK_RETURN(
      ScaleHeadWeights(context_.get(), p.weights, rows, n_heads_, softmax_scale_ * n_heads_inv_sqrt_, what));

  // A fully empty bucket skips the chunk loop and directly emits padding.
  const int max_length = *std::max_element(p.cu_seq_len_end_host->begin(), p.cu_seq_len_end_host->end());
  if (max_length == 0) {
    MemsetAsync(output->GetPtr<int32_t>(), 0xff, rows * index_topk_ * sizeof(int32_t),
                context_->device->GetPrimaryComputeStream());
    return Status();
  }

  // Step 3: Resolve the strided XBF16 index-K cache.
  const auto* cache = p.layer_kv_cache_ptr->GetPtr<xbfloat16_t*>()[1 + static_cast<size_t>(layer_index_) * 2];

  // Step 4: Gather KV and compute MQA logits in Q/KV-bounded chunks using each request's Q/K spans.
  const auto* q_starts = p.chunk_token_starts_host->GetPtr<int32_t>();
  const auto* kv_ranges = p.chunk_kv_token_ranges_host->GetPtr<int32_t>();
  const auto* max_kv_lens = p.chunk_max_compressed_kv_lens_host->GetPtr<int32_t>();
  const size_t chunks = p.chunk_token_starts_host->shape[0] - 1;
  const size_t requests = p.block_table->shape[0];
  const size_t pages = p.block_table->shape[1];
  KLLM_CHECK(p.chunk_meta_offsets->size() == chunks + 1);
  KLLM_CHECK(q_starts[0] == 0 && q_starts[chunks] == static_cast<int32_t>(rows));
  for (size_t c = 0; c < chunks; ++c) {
    const size_t q_start = q_starts[c];
    const size_t q_rows = q_starts[c + 1] - q_starts[c];
    const size_t k_rows = kv_ranges[2 * c + 1] - kv_ranges[2 * c];
    if (q_rows == 0 || k_rows == 0) continue;
    const int width = max_kv_lens[c];
    KLLM_CHECK(q_rows <= max_chunked_q_tokens_ && k_rows <= max_chunked_kv_tokens_);
    KLLM_CHECK(width > 0 && width <= max_seq_len_);
    const size_t meta_start = (*p.chunk_meta_offsets)[c];
    const size_t meta_size = (*p.chunk_meta_offsets)[c + 1] - meta_start;
    KLLM_CHECK(meta_size >= 5 && (meta_size - 2) % 3 == 0);
    const size_t chunk_requests = (meta_size - 2) / 3;
    auto* host_meta = const_cast<int32_t*>(p.chunk_meta_host->data()) + meta_start;
    auto* device_meta = p.chunk_meta->GetPtr<int32_t>() + meta_start;
    xdnn::VectorParam<int32_t> q_lod{host_meta, static_cast<int>(chunk_requests + 1), device_meta};
    xdnn::VectorParam<int32_t> k_lod{host_meta + chunk_requests + 1, static_cast<int>(chunk_requests + 1),
                                     device_meta + chunk_requests + 1};
    KLLM_CHECK(host_meta[chunk_requests] == static_cast<int32_t>(q_rows));
    KLLM_CHECK(host_meta[2 * chunk_requests + 1] == static_cast<int32_t>(k_rows));
    // Chunks retain contiguous requests in batch order. KV gather reads the
    // chunk's table rows; Q/K LOD describe its segmented MQA inputs.
    const int32_t first_request = host_meta[2 * (chunk_requests + 1)];
    KLLM_CHECK(first_request >= 0 && static_cast<size_t>(first_request) + chunk_requests <= requests);
    for (size_t r = 0; r < chunk_requests; ++r) {
      KLLM_CHECK(host_meta[2 * (chunk_requests + 1) + r] == first_request + static_cast<int32_t>(r));
    }
    auto* chunk_table = p.block_table->GetPtr<int32_t>() + first_request * pages;
    STATUS_CHECK_RETURN(ComputeMqaLogits(xctx, p.q->GetPtr<xbfloat16_t>() + q_start * n_heads_ * head_dim_,
                                         p.weights->GetPtr<float>() + q_start * n_heads_, cache, chunk_table, pages,
                                         q_lod, k_lod, width, ws_, n_heads_, head_dim_, block_size_, block_stride_,
                                         what));
    Tensor lengths = p.cu_seq_len_end->GetView({q_rows}, q_start);
    Tensor output_chunk = output->GetView({q_rows, static_cast<size_t>(index_topk_)}, q_start * index_topk_);
    // Retain logical compressed-token positions across chunks. Global batch
    // indices allow a single transformation after all chunks have selected top-k.
    STATUS_CHECK_RETURN(SelectTopK(xctx, &lengths, q_rows, width, ws_, index_topk_, &output_chunk, what));
  }
  return TransformIndexerOutput(context_.get(), *p.block_table, p.cu_seq_len_end, output, rows, index_topk_,
                                block_size_, page_bits_, block_stride_, p.attn_head_dim, what,
                                p.batch_indices->GetPtr<int32_t>());
}

// ── PagedDsv4IndexerLayer (decode) ────────────────────────────────────

Status PagedDsv4IndexerLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                        std::shared_ptr<Context> context, int rank) {
  return InitDsv4Indexer(*this, parameters, runtime_config, context, rank, "PagedDsv4IndexerLayer");
}

size_t PagedDsv4IndexerLayer::GetWorkspaceSize() {
  const size_t max_decode_tokens =
      static_cast<size_t>(max_batch_size_) * static_cast<size_t>(max_decode_tokens_per_req_);
  const size_t total_bytes = GetIndexerWorkspaceSize(max_decode_tokens, max_seq_len_, ws_);
  KLLM_LOG_DEBUG << fmt::format("PagedDsv4IndexerLayer GetWorkspaceSize={}", total_bytes);
  return total_bytes;
}

Status PagedDsv4IndexerLayer::Forward(const PagedSparseMlaIndexerParams& p, Tensor* output,
                                           const LayerExecContext&) {
  constexpr const char* what = "PagedDsv4IndexerLayer";
  const int64_t rows = static_cast<int64_t>(p.q->shape[0]);
  if (rows == 0) return Status();
  KLLM_CHECK_WITH_INFO(p.q->dtype == TYPE_BF16, fmt::format("{}: the query must be bf16", what));
  KLLM_CHECK_WITH_INFO(p.weights->dtype == TYPE_FP32, fmt::format("{}: weights must be fp32", what));
  const int64_t extend_len = rows / p.block_table->shape[0];
  // Paged MQA still needs one table row per query; index transformation can
  // read the original request table using row / extend_len.
  const Tensor* table = extend_len == 1 ? p.block_table : p.expanded_block_table;
  BindIndexerWorkspace(ws_, workspace_buffer_->GetPtr<uint8_t>());
  auto* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));

  // Step 1: Apply RoPE and convert Q to XBF16 in place.
  STATUS_CHECK_RETURN(ApplyQueryRotaryEmbedding(xctx, p.q, p.rotary_embedding_pos, *rotary_embedding_klx_, n_heads_,
                                                head_dim_, max_position_embeddings_, what));

  // Step 2: Scale the FP32 projection output in place for MQA logits.
  STATUS_CHECK_RETURN(
      ScaleHeadWeights(context_.get(), p.weights, rows, n_heads_, softmax_scale_ * n_heads_inv_sqrt_, what));

  // Step 3: Resolve the strided XBF16 index-K cache.
  const int64_t num_cache_blocks = p.layer_kv_cache_ptr->GetPtr<int64_t>()[0];
  const auto* kv_cache = p.layer_kv_cache_ptr->GetPtr<xbfloat16_t*>()[1 + static_cast<size_t>(layer_index_) * 2];

  // Step 4: Compute paged MQA logits in cache-bounded chunks using each query's visible prefix.
  const int max_kv_len = *std::max_element(p.cu_seq_len_end_host->begin(), p.cu_seq_len_end_host->end());
  if (max_kv_len == 0) {
    MemsetAsync(output->GetPtr<int32_t>(), 0xff, static_cast<size_t>(rows) * index_topk_ * sizeof(int32_t),
                context_->device->GetPrimaryComputeStream());
  }
  if (max_kv_len > 0) {
    STATUS_CHECK_RETURN(ComputePagedMqaLogits(xctx, p.q, p.weights->GetPtr<float>(), kv_cache, *table, p.cu_seq_len_end,
                                              *p.cu_seq_len_end_host, max_kv_len, ws_, n_heads_, head_dim_, block_size_,
                                              block_stride_, num_cache_blocks, what));

    // Step 5: Select logical tokens, then map them directly into the attention cache.
    STATUS_CHECK_RETURN(SelectTopK(xctx, p.cu_seq_len_end, rows, max_kv_len, ws_, index_topk_, output, what));
    STATUS_CHECK_RETURN(TransformIndexerOutput(context_.get(), *p.block_table, p.cu_seq_len_end, output, rows,
                                               index_topk_, block_size_, page_bits_, block_stride_, p.attn_head_dim,
                                               what, nullptr, extend_len));
  }
  return Status();
}

}  // namespace ksana_llm
