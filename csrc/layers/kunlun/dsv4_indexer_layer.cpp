/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/kunlun/dsv4_indexer_layer.h"
#include "layers/kunlun/dsv4_indexer_meta.h"

#include <flash_api.h>
#include <infer_ops.h>
#include <infer_ops_fusion.h>
#include <infer_ops_rope.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <string>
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
#include "utils/utils.h"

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
                        const xdnn::VectorParam<int32_t>& k_lod, const xdnn::VectorParam<int32_t>& uncompressed_k_lod,
                        int max_q_len, int max_kv_len, const FlashWorkspace& workspace, int n_heads, int head_dim,
                        int block_size, int64_t block_stride, uint32_t compress_ratio, const char* what) {
  const int batch_size = q_lod.len - 1;
  int ret = infer_ops::gather_cache_mla<xbfloat16_t, int32_t>(
      xctx, kv_cache, reinterpret_cast<xbfloat16_t*>(workspace.k_ptr), block_table, k_lod.xpu,
      /*seq_starts=*/nullptr, block_size, head_dim, batch_size, pages, block_stride, head_dim, head_dim);
  if (ret != 0) return Status(RET_INFER_FAILED, fmt::format("{}: chunk KV gather failed, ret={}", what, ret));

  if (compress_ratio == 2) {
    const xdnn::VectorParam<int32_t> compressed_starts{k_lod.cpu, batch_size, k_lod.xpu};
    // floor(max_seq_k / 2) is the output stride; allow an odd uncompressed endpoint.
    ret = xfa::c4a_mqa_logits<xbfloat16_t, float, xbfloat16_t, float, int32_t>(
        xctx, q, weights, reinterpret_cast<xbfloat16_t*>(workspace.k_ptr), nullptr, workspace.logits_ptr, batch_size,
        max_q_len, int64_t{max_kv_len} * 2 + 1, n_heads, head_dim, 1, q_lod, uncompressed_k_lod, compressed_starts,
        /*is_causal=*/true, compress_ratio, /*clean_logits=*/false);
  } else {
    ret = xfa::dsa_mqa_logits<xbfloat16_t, float, xbfloat16_t, float, int32_t>(
        xctx, q, weights, reinterpret_cast<xbfloat16_t*>(workspace.k_ptr), nullptr, workspace.logits_ptr, batch_size,
        max_q_len, max_kv_len, n_heads, head_dim, 1, q_lod, k_lod, /*is_causal=*/true,
        /*clean_logits=*/false);
  }
  if (ret != 0) return Status(RET_INFER_FAILED, fmt::format("{}: chunk MQA logits failed, ret={}", what, ret));
  return Status();
}

Status ComputePagedMqaLogits(xdnn::Context* xctx, const Tensor* q, const float* weights, const xbfloat16_t* kv_cache,
                             const Tensor& block_table, const xdnn::VectorParam<int32_t>& seq_lens, int max_kv_len,
                             const PagedWorkspace& workspace, int n_heads, int head_dim, int block_size,
                             int64_t block_stride, int max_seq_q, const xdnn::VectorParam<int32_t>& q_lod,
                             int64_t& cached_launch_batch_limit, const char* what) {
  const int64_t batch_num = block_table.shape[0];
  const int64_t pages = block_table.shape[1];
  KLLM_CHECK(pages > 0);
  int64_t launch_batch_limit = cached_launch_batch_limit > 0 ? cached_launch_batch_limit : batch_num;
  bool retrying = false;
  // C1 uses variable-length Q LODs and one final length/table per request.
  // C2 uses independent query rows with explicit compressed visible lengths.
  std::vector<int32_t> launch_q_lod;
  for (int64_t first = 0; first < batch_num;) {
    const int64_t count = std::min(launch_batch_limit, batch_num - first);
    const int64_t q_start = q_lod.len > 0 ? q_lod.cpu[first] : first;
    xdnn::VectorParam<int32_t> launch_lod = q_lod;
    if (count != batch_num && q_lod.len > 0) {
      launch_q_lod.resize(count + 1);
      for (int64_t r = 0; r <= count; ++r) launch_q_lod[r] = q_lod.cpu[first + r] - q_start;
      // Rebase with Q/weights/logits to retain request-local causality. This
      // buffer relies on XFA consuming the host source before returning:
      // XHPC 70600921's VectorParam::to_xpu uses do_host2device<SDNN>, which
      // snapshots small LODs into launch parameters or performs a blocking copy.
      launch_lod = {launch_q_lod.data(), static_cast<int>(count + 1), nullptr};
    }
    xdnn::VectorParam<int32_t> context_lens{seq_lens.cpu + first, static_cast<int>(count), seq_lens.xpu + first};
    const int ret = xfa::dsa_paged_mqa_logits_strided<xbfloat16_t, float, xbfloat16_t, float, int32_t>(
        xctx, q->GetPtr<xbfloat16_t>() + q_start * n_heads * head_dim, weights + q_start * n_heads, kv_cache,
        /*k_cache_scale=*/nullptr, workspace.logits_ptr + q_start * max_kv_len, count, max_seq_q,
        /*max_context_len=*/max_kv_len, n_heads, head_dim, /*kv_head_num=*/1, context_lens,
        block_table.GetPtr<int32_t>() + first * pages, block_size, pages, block_stride,
        /*clean_logits=*/false, launch_lod);
    if (ret == xdnn::INVALID_PARAM && count > 1) {
      // Retry only logits with a smaller batch; Q/weights are already prepared.
      launch_batch_limit = (count + 1) / 2;
      retrying = true;
      continue;
    }
    if (ret != 0) {
      return Status(
          RET_INFER_FAILED,
          fmt::format("{}: indexer logits failed, ret={}, batch_num={}, launch_first={}, launch_batch={}, "
                      "max_q_len={}, pages={}, cache_ptr={}, block_size={}, "
                      "block_stride={}, max_kv_len={}, heads={}, head_dim={}",
                      what, ret, batch_num, first, count, max_seq_q, pages, static_cast<const void*>(kv_cache),
                      block_size, block_stride, max_kv_len, n_heads, head_dim));
    }
    if (retrying) {
      // Share a successful retry with later layers of this Forward. Successful
      // final partial launches must not lower the learned limit.
      cached_launch_batch_limit = launch_batch_limit;
      retrying = false;
    }
    first += count;
  }
  return Status();
}

// Precondition: `lengths` and `max_kv_len` are already in compressed KV units
// (`floor((pos + 1) / compress_ratio_)` from Dsv4IndexerRatioMeta). In
// `xdnn::lightning_indexer_topk`, its `compress_ratio` argument divides
// *uncompressed* `lengths` internally (`lengths[i] / compress_ratio`) and only
// supports {1, 4} (passing 2 fails with ret=1). Passing 1 applies top-k 1:1 on
// the pre-compressed lengths for both C1 and C2, matching `infer_ops::fast_topk_dynamic`.
template <typename Workspace>
Status SelectTopK(xdnn::Context* xctx, const Tensor* lengths, int64_t rows, int max_kv_len, const Workspace& workspace,
                  int index_topk, Tensor* output, const char* what) {
  const int ret = xdnn::lightning_indexer_topk<float, int32_t, int32_t>(
      xctx, workspace.logits_ptr, lengths->GetPtr<int32_t>(), output->GetPtr<int32_t>(), rows, max_kv_len, index_topk,
      /*compress_ratio=*/1);
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("{}: Lightning top-k failed, ret={}", what, ret));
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
  KLLM_CHECK_WITH_INFO(
      layer.compress_ratio_ == 1 || layer.compress_ratio_ == 2,
      fmt::format("{} requires compress_ratio in {{1, 2}}, got {}", layer_name, layer.compress_ratio_));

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
  STATUS_CHECK_RETURN(InitDsv4Indexer(*this, parameters, runtime_config, context, rank, "FlashDsv4IndexerLayer"));
  if (Dsv4IndexerShardMeta::SupportsSharding(runtime_config)) {
    // Row partitions and in-place AllGather offsets must use the node BKCL layout.
    const auto& bkcl = context_->device->ext->GetBKCLParam();
    KLLM_CHECK_WITH_INFO(
        static_cast<size_t>(bkcl.world_size) == runtime_config.parallel_basic_config.tensor_parallel_size,
        fmt::format("Indexer TP sharding requires TP == node-wide BKCL world (TP={}, BKCL world={})",
                    runtime_config.parallel_basic_config.tensor_parallel_size, bkcl.world_size));
    KLLM_CHECK_WITH_INFO(
        rank_ >= 0 && rank_ < bkcl.world_size && rank_ == bkcl.rank,
        fmt::format("Indexer TP sharding requires layer rank == BKCL rank (layer rank={}, BKCL rank={})", rank_,
                    bkcl.rank));
  }
  return Status();
}

size_t FlashDsv4IndexerLayer::GetWorkspaceSize() {
  max_chunked_q_tokens_ = ComputeIndexerMaxQChunkSize(max_seq_len_, max_step_token_num_);
  const size_t total_bytes = GetIndexerWorkspaceSize(max_chunked_q_tokens_, max_seq_len_, ws_,
                                                     max_chunked_kv_tokens_ * head_dim_ * sizeof(xbfloat16_t));
  KLLM_LOG_DEBUG << fmt::format("FlashDsv4IndexerLayer GetWorkspaceSize={}", total_bytes);
  return total_bytes;
}

Status FlashDsv4IndexerLayer::Forward(const FlashSparseMlaIndexerParams& p, Tensor* output, const LayerExecContext&) {
  constexpr const char* what = "FlashDsv4IndexerLayer";
  KLLM_CHECK_WITH_INFO(p.indexer_meta != nullptr, "FlashDsv4IndexerLayer: indexer metadata is required");
  const auto& meta = *p.indexer_meta;
  KLLM_CHECK_WITH_INFO(compress_ratio_ >= 1 && compress_ratio_ <= meta.ratio_metas.size(),
                       fmt::format("{}: compress_ratio {} exceeds supported metadata ratios [1, {}]", what,
                                   compress_ratio_, meta.ratio_metas.size()));
  const size_t rows = p.q->shape[0];
  if (rows == 0) return Status();
  const auto& ratio_meta = meta.ratio_metas[compress_ratio_ - 1];
  KLLM_CHECK(static_cast<size_t>(rows) == meta.token_num);
  KLLM_CHECK_WITH_INFO(p.q->dtype == TYPE_BF16, "FlashDsv4IndexerLayer: the query must be bf16");
  KLLM_CHECK_WITH_INFO(p.weights->dtype == TYPE_FP32, "FlashDsv4IndexerLayer: weights must be fp32");
  // All visible tokens fit; no query preparation or logits are needed.
  const int max_length = ratio_meta.max_seq_kv;
  if (max_length == 0) {
    MemsetAsync(output->GetPtr<int32_t>(), 0xff, rows * index_topk_ * sizeof(int32_t),
                context_->device->GetPrimaryComputeStream());
    return Status();
  } else if (max_length <= index_topk_) {
    return TransformIndexerOutput(context_.get(), meta.block_table_tensor, &ratio_meta.seq_lens_tensor, output, rows,
                                  index_topk_, block_size_, page_bits_, block_stride_, meta.attn_head_dim, what,
                                  meta.batch_indices_tensor.GetPtr<int32_t>());
  }
  const auto& shard = ratio_meta.shard;
  Tensor local_output;
  if (shard.enabled) {
    const size_t send_count = shard.padded_rows * index_topk_;
    // BKCL in-place AllGather requires this rank's input at rank * send_count
    // within the complete receive region, using this batch's padded row count.
    local_output = Tensor(LOCATION_DEVICE, TYPE_INT32, {shard.padded_rows, static_cast<size_t>(index_topk_)},
                          output->GetPtr<int32_t>() + rank_ * send_count);
    // Top-k writes long rows; mapping synthesizes short rows. Gather padding
    // follows all real rows and is ignored by downstream consumers.
  } else {
    local_output = *output;
  }
  BindIndexerWorkspace(ws_, workspace_buffer_->GetPtr<uint8_t>());
  auto* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));

  // Step 1: Apply RoPE and convert Q to XBF16 in place.
  STATUS_CHECK_RETURN(ApplyQueryRotaryEmbedding(xctx, p.q, &meta.positions_tensor, *rotary_embedding_klx_, n_heads_,
                                                head_dim_, max_position_embeddings_, what));

  // Step 2: Scale the FP32 projection output in place for MQA logits.
  STATUS_CHECK_RETURN(
      ScaleHeadWeights(context_.get(), p.weights, rows, n_heads_, softmax_scale_ * n_heads_inv_sqrt_, what));

  // Step 3: Resolve the strided XBF16 index-K cache.
  const auto* cache = meta.layer_kv_cache_ptr_tensor.GetPtr<xbfloat16_t*>()[1 + static_cast<size_t>(layer_index_) * 2];

  // Step 4: Gather KV and compute MQA logits in Q/KV-bounded chunks using each request's Q/K spans.
  const size_t pages = meta.block_table_tensor.shape[1];
  auto& stream = context_->device->GetPrimaryComputeStream();
  for (const auto& chunk : ratio_meta.chunks) {
    const size_t q_start = chunk.token_offset;
    const size_t q_rows = chunk.token_num;
    if (chunk.kv_num == 0 || chunk.max_seq_kv <= index_topk_) continue;
    const int width = chunk.max_seq_kv;
    auto* host_lod = const_cast<int32_t*>(ratio_meta.chunk_lod_host.data()) + chunk.lod_offset;
    auto* device_lod = ratio_meta.chunk_lod_tensor.GetPtr<int32_t>() + chunk.lod_offset;
    xdnn::VectorParam<int32_t> q_lod{host_lod, static_cast<int>(chunk.request_num + 1), device_lod};
    xdnn::VectorParam<int32_t> k_lod{host_lod + chunk.request_num + 1, static_cast<int>(chunk.request_num + 1),
                                     device_lod + chunk.request_num + 1};
    const xdnn::VectorParam<int32_t> uncompressed_k_lod =
        compress_ratio_ == 2 ? xdnn::VectorParam<int32_t>{host_lod + 2 * (chunk.request_num + 1),
                                                          static_cast<int>(chunk.request_num + 1),
                                                          device_lod + 2 * (chunk.request_num + 1)}
                             : k_lod;
    auto* chunk_table = meta.block_table_tensor.GetPtr<int32_t>() + chunk.first_request * pages;
    // C1 Q spans end at their gathered K span, so the SDK's right-aligned
    // causal bound matches each query's visible length, including split chunks.
    // C2 uses uncompressed endpoints to retain the odd/even causal boundary.
    STATUS_CHECK_RETURN(ComputeMqaLogits(xctx, p.q->GetPtr<xbfloat16_t>() + q_start * n_heads_ * head_dim_,
                                         p.weights->GetPtr<float>() + q_start * n_heads_, cache, chunk_table, pages,
                                         q_lod, k_lod, uncompressed_k_lod, chunk.max_seq_q, width, ws_, n_heads_,
                                         head_dim_, block_size_, block_stride_, compress_ratio_, what));
    Tensor lengths = ratio_meta.seq_lens_tensor.GetView({q_rows}, q_start);
    Tensor output_chunk =
        local_output.GetView({q_rows, static_cast<size_t>(index_topk_)}, (q_start - shard.token_begin) * index_topk_);
    // Retain logical compressed-token positions across chunks, then transform
    // the local rows once using their global request indices.
    STATUS_CHECK_RETURN(SelectTopK(xctx, &lengths, q_rows, width, ws_, index_topk_, &output_chunk, what));
  }
  const size_t local_rows = shard.token_num;
  if (local_rows > 0) {
    Tensor lengths = ratio_meta.seq_lens_tensor.GetView({local_rows}, shard.token_begin);
    STATUS_CHECK_RETURN(TransformIndexerOutput(context_.get(), meta.block_table_tensor, &lengths, &local_output,
                                               local_rows, index_topk_, block_size_, page_bits_, block_stride_,
                                               meta.attn_head_dim, what,
                                               meta.batch_indices_tensor.GetPtr<int32_t>() + shard.token_begin));
  }
  if (shard.enabled) {
    BKCL_CHECK(bkcl_all_gather(context_->device->ext->GetBKCLParam().bkcl_comm, local_output.GetPtr<int32_t>(),
                               shard.padded_rows * index_topk_, output->GetPtr<int32_t>(), BKCL_INT32, stream.Get()));
  }
  return Status();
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

Status PagedDsv4IndexerLayer::Forward(const PagedSparseMlaIndexerParams& p, Tensor* output, const LayerExecContext&) {
  constexpr const char* what = "PagedDsv4IndexerLayer";
  KLLM_CHECK_WITH_INFO(p.indexer_meta != nullptr, "PagedDsv4IndexerLayer: indexer metadata is required");
  const auto& meta = *p.indexer_meta;
  KLLM_CHECK_WITH_INFO(compress_ratio_ >= 1 && compress_ratio_ <= meta.ratio_metas.size(),
                       fmt::format("{}: compress_ratio {} exceeds supported metadata ratios [1, {}]", what,
                                   compress_ratio_, meta.ratio_metas.size()));
  const size_t rows = p.q->shape[0];
  if (rows == 0) return Status();
  const auto& ratio_meta = meta.ratio_metas[compress_ratio_ - 1];
  KLLM_CHECK(static_cast<size_t>(rows) == meta.token_num);
  KLLM_CHECK_WITH_INFO(p.q->dtype == TYPE_BF16, fmt::format("{}: the query must be bf16", what));
  KLLM_CHECK_WITH_INFO(p.weights->dtype == TYPE_FP32, fmt::format("{}: weights must be fp32", what));
  // All visible tokens fit; map the original request table directly.
  const int max_kv_len = ratio_meta.max_seq_kv;
  if (max_kv_len == 0) {
    MemsetAsync(output->GetPtr<int32_t>(), 0xff, rows * index_topk_ * sizeof(int32_t),
                context_->device->GetPrimaryComputeStream());
    return Status();
  } else if (max_kv_len <= index_topk_) {
    return TransformIndexerOutput(context_.get(), meta.block_table_tensor, &ratio_meta.seq_lens_tensor, output, rows,
                                  index_topk_, block_size_, page_bits_, block_stride_, meta.attn_head_dim, what,
                                  meta.batch_indices_tensor.GetPtr<int32_t>());
  }
  const auto& shard = ratio_meta.shard;
  Tensor local_output;
  if (shard.enabled) {
    const size_t send_count = shard.padded_rows * index_topk_;
    local_output = Tensor(LOCATION_DEVICE, TYPE_INT32, {shard.padded_rows, static_cast<size_t>(index_topk_)},
                          output->GetPtr<int32_t>() + rank_ * send_count);
  } else {
    local_output = *output;
  }
  // Equal-width token shards may split MTP requests. C1 uses fragment Q LODs
  // and clipped KV endpoints; C2 keeps each query's compressed causal boundary.
  const bool merge = compress_ratio_ == 1;
  const size_t begin = shard.token_begin;
  const size_t local_rows = shard.token_num;
  Tensor local_q = p.q->GetView({local_rows, static_cast<size_t>(n_heads_), static_cast<size_t>(head_dim_)},
                                begin * n_heads_ * head_dim_);
  Tensor local_weights = p.weights->GetView({local_rows, static_cast<size_t>(n_heads_)}, begin * n_heads_);
  Tensor local_positions = meta.positions_tensor.GetView({local_rows}, begin);
  Tensor local_lens = ratio_meta.seq_lens_tensor.GetView({local_rows}, begin);
  const size_t first = merge ? shard.request_begin : begin;
  const size_t count = merge ? (shard.enabled ? shard.request_num : meta.block_table_tensor.shape[0]) : local_rows;
  const auto& full_table = merge ? meta.block_table_tensor : meta.expanded_block_table_tensor;
  Tensor local_table = full_table.GetView({count, full_table.shape[1]}, first * full_table.shape[1]);
  BindIndexerWorkspace(ws_, workspace_buffer_->GetPtr<uint8_t>());
  auto& stream = context_->device->GetPrimaryComputeStream();
  auto* xctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream.Get()));

  // Step 1: Apply RoPE and convert Q to XBF16 in place.
  if (local_rows > 0) {
    STATUS_CHECK_RETURN(ApplyQueryRotaryEmbedding(xctx, &local_q, &local_positions, *rotary_embedding_klx_, n_heads_,
                                                  head_dim_, max_position_embeddings_, what));

    // Step 2: Scale the FP32 projection output in place for MQA logits.
    STATUS_CHECK_RETURN(ScaleHeadWeights(context_.get(), &local_weights, local_rows, n_heads_,
                                         softmax_scale_ * n_heads_inv_sqrt_, what));

    // Step 3: Resolve the strided XBF16 index-K cache.
    const auto* kv_cache =
        meta.layer_kv_cache_ptr_tensor.GetPtr<xbfloat16_t*>()[1 + static_cast<size_t>(layer_index_) * 2];

    // Step 4: Reuse this Forward's per-ratio launch batch learned by earlier layers.
    const auto& lod_host = shard.enabled ? ratio_meta.chunk_lod_host : meta.query_lod_host;
    const auto& lod_tensor = shard.enabled ? ratio_meta.chunk_lod_tensor : meta.query_lod_tensor;
    const xdnn::VectorParam<int32_t> q_lod =
        merge ? xdnn::VectorParam<int32_t>{const_cast<int32_t*>(lod_host.data()),
                                           static_cast<int>(shard.enabled ? shard.request_num + 1 : lod_host.size()),
                                           lod_tensor.GetPtr<int32_t>()}
              : xdnn::VectorParam<int32_t>{nullptr, 0, nullptr};
    const auto& full_lens = merge ? meta.request_seq_lens_tensor : ratio_meta.seq_lens_tensor;
    const auto& full_lens_host = merge ? meta.request_seq_lens_host : ratio_meta.seq_lens_host;
    const xdnn::VectorParam<int32_t> scoring_lens =
        merge && shard.enabled
            ? xdnn::VectorParam<int32_t>{q_lod.cpu + q_lod.len, static_cast<int>(count), q_lod.xpu + q_lod.len}
            : xdnn::VectorParam<int32_t>{const_cast<int32_t*>(full_lens_host.data()) + first, static_cast<int>(count),
                                         full_lens.GetPtr<int32_t>() + first};
    STATUS_CHECK_RETURN(ComputePagedMqaLogits(xctx, &local_q, local_weights.GetPtr<float>(), kv_cache, local_table,
                                              scoring_lens, max_kv_len, ws_, n_heads_, head_dim_, block_size_,
                                              block_stride_, merge ? static_cast<int>(meta.extend_len) : 1, q_lod,
                                              ratio_meta.launch_batch_limit, what));

    // Step 5: Select logical tokens and map local rows to physical cache slots.
    STATUS_CHECK_RETURN(SelectTopK(xctx, &local_lens, local_rows, max_kv_len, ws_, index_topk_, &local_output, what));
    STATUS_CHECK_RETURN(TransformIndexerOutput(
        context_.get(), meta.block_table_tensor, &local_lens, &local_output, local_rows, index_topk_, block_size_,
        page_bits_, block_stride_, meta.attn_head_dim, what, meta.batch_indices_tensor.GetPtr<int32_t>() + begin));
  }
  if (shard.enabled) {
    BKCL_CHECK(bkcl_all_gather(context_->device->ext->GetBKCLParam().bkcl_comm, local_output.GetPtr<int32_t>(),
                               shard.padded_rows * index_topk_, output->GetPtr<int32_t>(), BKCL_INT32, stream.Get()));
  }
  return Status();
}

}  // namespace ksana_llm
