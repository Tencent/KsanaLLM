/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/flash_sparse_mla_indexer_layer.h"

#include <fmt/core.h>
#include <torch/torch.h>

#include <limits>

#include "csrc/kernels/nvidia/layernorm/layernorm.h"
#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v32/indexer_k.h"
#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v4/fused_rope_quant_scale.h"
#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v4/rope.h"
#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v4/store.h"
#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/candidate_blocks.h"
#include "kernels/nvidia/deepseek_deepgemm_wrapper.h"
#include "kernels/nvidia/kpool_kernel_wrapper.h"
#include "layers/attention_layer.h"  // For yarn mscale functions and InitYarnRotaryEmbedding
#include "layers/nvidia/dsv4_indexer_meta.h"
#include "layers/nvidia/indexer_gather_prefix.h"
#include "layers/topk_layer.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

// Input data assembled from typed params (avoids vector indexing overhead)
template <typename SCALAR_T>
struct FlashMlaInputData {
  SCALAR_T* q_ptr;
  SCALAR_T* k_ptr;
  const void* k_norm_weight_ptr;
  const void* k_norm_bias_ptr;
  float k_norm_eps;
  void* weights_ptr;
  uint8_t* quant_workspace_ptr;
  const Tensor& rotary_pos;
  const int* store_out_loc_ptr;
  const Tensor& seq_len_offset_tensor;  // compressed seq_len cumsum
  const Tensor* block_table_tensor;
  const Tensor* cu_seq_len_end_tensor;
  const Tensor* cu_seq_len_k_start_tensor;
  const Tensor* cu_seq_len_k_end_tensor;
  const Tensor* batch_indices_tensor;
  const Tensor* kpool_seq_lens_tensor;
  const Tensor* layer_indexer_kv_cache_ptr_tensor;
  const Tensor* chunk_token_starts_host;            // HOST [num_chunks+1]: Q token boundaries
  const Tensor* chunk_kv_token_ranges_host;         // HOST [2*num_chunks]: KV [start, end) per chunk (pairs)
  const Tensor* chunk_max_compressed_kv_lens_host;  // HOST [num_chunks]: per-chunk max(seq_len/compress_ratio)
  bool use_kpool = false;

  size_t total_q_tokens;  // new tokens without prefix
  size_t total_k_tokens;  // k may be compressed
  size_t batch_size;
  size_t total_prefix_tokens;  // prefix tokens
  size_t total_tokens;         // new tokens + prefix tokens
  cudaStream_t stream;
};

Status FlashSparseMlaIndexerLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                        std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  KLLM_CHECK_WITH_INFO(
      inter_data_type_ == DataType::TYPE_BF16,
      fmt::format("FlashSparseMlaIndexerLayer: unsupported inter_data_type {}", GetTypeString(inter_data_type_)));

  // Parse parameters
  int param_idx = 0;
  n_heads_ = std::any_cast<int>(parameters[param_idx++]);
  head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  rope_head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  index_topk_ = std::any_cast<int>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(index_topk_ == 512 || index_topk_ == 1024 || index_topk_ == 2048,
                       "FlashSparseMlaIndexerLayer requires index_topk in {512, 1024, 2048}");
  block_size_ = std::any_cast<int>(parameters[param_idx++]);
  const int quant_block_size = std::any_cast<int>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(quant_block_size == 128, "FlashSparseMlaIndexerLayer requires quant_block_size == 128");

  n_heads_inv_sqrt_ = 1.0f / std::sqrt(static_cast<float>(n_heads_));
  softmax_scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));
  // Initialize RoPE
  PositionEncoding position_encoding = std::any_cast<PositionEncoding>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(position_encoding == PositionEncoding::ROPE || position_encoding == PositionEncoding::NO_ROPE,
                       fmt::format("FlashSparseMlaIndexer only supports ROPE/NO_ROPE, got {}", position_encoding));

  // Initialize RoPE using YARN scaling (only for DeepSeek models)
  float rope_theta = std::any_cast<float>(parameters[param_idx++]);
  void* cos_sin_cache_ptr = std::any_cast<void*>(parameters[param_idx++]);
  auto rope_scaling_factor_config = std::any_cast<RoPEScalingFactor>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(
      rope_scaling_factor_config.type == "yarn" || rope_scaling_factor_config.type == "default",
      fmt::format("FlashSparseMlaIndexer only supports yarn/default, got {}", rope_scaling_factor_config.type));
  param_idx++;  // max_batch_size unused
  const int max_position_embeddings = std::any_cast<int>(parameters[param_idx++]);
  layer_index_ = std::any_cast<int>(parameters[param_idx++]);
  layer_num_ = std::any_cast<int>(parameters[param_idx++]);
  is_neox_ = !(std::any_cast<bool>(parameters[param_idx++]));
  scale_ue8m0_ = (std::any_cast<std::string>(parameters[param_idx++]) == "ue8m0");

  compress_ratio_ = static_cast<size_t>(std::any_cast<uint32_t>(parameters[param_idx++]));
  KLLM_CHECK_WITH_INFO(compress_ratio_ == 1 || compress_ratio_ == 2 || compress_ratio_ == 4,
                       "FlashSparseMlaIndexerLayer requires compress_ratio in {1, 2, 4}");

  hierarchical_mode_ = std::any_cast<int>(parameters[param_idx++]);
  hierarchical_topk_blocks_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  hierarchical_block_size_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(hierarchical_mode_ == 0 || hierarchical_block_size_ == IndexerCandidateKernels::kGroup,
                       "FlashSparseMlaIndexerLayer hierarchical top-k requires hierarchical_block_size == 8");
  KLLM_CHECK_WITH_INFO(hierarchical_mode_ == 0 || hierarchical_topk_blocks_ == IndexerCandidateKernels::kCapacity,
                       "FlashSparseMlaIndexerLayer hierarchical top-k requires topk_blocks == 2048");

  max_seq_len_ = runtime_config.max_seq_len / compress_ratio_;
  // GLM kpool path is inferred from (index_topk == 2048 && compress_ratio == 4);
  // DSV4 C4 keeps index_topk == 512, so the two compress_ratio-4 paths never collide.
  use_kpool_ = (index_topk_ == 2048 && compress_ratio_ == 4);
  reuse_gathered_kv_prefix_ = GetEnvAsPositiveInt("KLLM_INDEXER_REUSE_KV_PREFIX", 0) > 0;
  KLLM_CHECK_WITH_INFO(!reuse_gathered_kv_prefix_ || head_dim_ == 128,
                       "Indexer KV prefix reuse requires the 128-byte paged key layout");
  KLLM_LOG_INFO << "Indexer gathered KV prefix reuse: enabled=" << reuse_gathered_kv_prefix_
                << " layer=" << layer_index_;
  if (use_kpool_) {
    // GLM kpool: the indexer cache keeps FULL block_token_num (64) fp8 slots
    // per block. A pooled page of 64 entries covers 64 * compress_ratio tokens
    // and lives in every compress_ratio-th block's indexer region.
    KLLM_CHECK_WITH_INFO(block_size_ == 64,
                         "PagedSparseMlaIndexerLayer requires block_token_num == 64 for the kpool path");
  } else {
    // DSV4 C4: the compressed KV itself shrinks; one block holds
    // block_token_num / compress_ratio compressed entries.
    KLLM_CHECK_WITH_INFO(block_size_ % compress_ratio_ == 0, "block_size must be divisible by compress_ratio");
    block_size_ /= compress_ratio_;
  }
  KLLM_CHECK(block_size_ > 0 && (block_size_ & (block_size_ - 1)) == 0);
  KLLM_CHECK_WITH_INFO(block_size_ == 64 || block_size_ == 128 || block_size_ == 256,
                       "FlashSparseMlaIndexerLayer requires block_size in {64, 128, 256}");
  page_bits_ = __builtin_ctz(block_size_);

  max_step_token_num_ = runtime_config.max_step_token_num;        // Save max_step_token_num from runtime_config
  max_chunked_kv_tokens_ = runtime_config.max_chunked_kv_tokens;  // Save for k_fp8/k_scale sizing
  block_stride_ = runtime_config.attn_backend_config.block_size;
  // This NVIDIA path is eager-only. CUDA Graph mode disables preparation for all layers.
  if (GetEnvAsPositiveInt("KLLM_INDEXER_CANDIDATE_SCORING", 0) > 0 && hierarchical_mode_ != 0 && compress_ratio_ == 1 &&
      n_heads_ == 32 && head_dim_ == 128 && runtime_config.parallel_basic_config.attn_cp_size == 1 &&
      runtime_config.parallel_basic_config.attn_data_parallel_size == 1 && !runtime_config.enable_cuda_graph &&
      block_stride_ % 4 == 0 && block_stride_ <= std::numeric_limits<int>::max()) {
    cudaDeviceProp properties;
    CUDA_CHECK(cudaGetDeviceProperties(&properties, rank_));
    if (properties.major == 9) {
      const size_t indexer_page_bytes = block_size_ * (head_dim_ + sizeof(float));
      KLLM_CHECK_WITH_INFO(block_stride_ >= indexer_page_bytes, "Indexer KV stride is smaller than its FP8 page");
      candidate_kernels_ = Singleton<TritonWrapper>::GetInstance()->PrepareIndexerCandidateKernels(block_size_);
      // Indexer keys use float32 scale footers independently of the checkpoint's weight scale format.
      if (candidate_kernels_) KLLM_LOG_INFO << "Prepared flash Indexer candidate scoring, layer=" << layer_index_;
    }
  }

  // Initialize TopKLayer for shared topk dispatch
  topk_layer_ = std::make_unique<TopKLayer>();
  topk_layer_->Init(
      {static_cast<uint32_t>(index_topk_), static_cast<uint32_t>(compress_ratio_), static_cast<uint32_t>(block_size_)},
      runtime_config, context, rank);

  // Initialize RoPE based on data type
  if (rope_head_dim_ > 0) {
    DISPATCH_BY_2_DTYPE(inter_data_type_, InitYarnRotaryEmbedding, rotary_embedding_cuda_, rope_scaling_factor_config,
                        cos_sin_cache_ptr, rope_theta, rope_head_dim_, max_position_embeddings, head_dim_, n_heads_,
                        is_neox_, context_->device->GetPrimaryComputeStream().Get());
  }

  return Status();
}

template <typename SCALAR_T>
static Status ComputeMqaLogits(const FlashMlaInputData<SCALAR_T>& input_data,
                               FlashSparseMlaIndexerLayer::FlashWorkspace& workspace, int rank, int n_heads,
                               int head_dim, size_t chunk_start, size_t chunk_size, int64_t chunk_kv_size,
                               int64_t dynamic_aligned_seq_len_kv) {
  constexpr int kBlockQH = 128;
  const int block_q = kBlockQH / n_heads;
  const int64_t aligned_seq_len = RoundUp(chunk_size, block_q);
  const int64_t seq_len_kv = chunk_kv_size;

  const auto device = torch::Device(torch::kCUDA, rank);

  // Create torch tensors from workspace pointers
  auto q_torch = torch::from_blob(
      const_cast<uint8_t*>(workspace.q_fp8_ptr + chunk_start * n_heads * head_dim),
      {static_cast<int64_t>(chunk_size), static_cast<int64_t>(n_heads), static_cast<int64_t>(head_dim)},
      torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(device));

  auto weights_torch = torch::from_blob(workspace.q_scale_ptr + chunk_start * n_heads,
                                        {static_cast<int64_t>(chunk_size), static_cast<int64_t>(n_heads)},
                                        torch::TensorOptions().dtype(torch::kFloat32).device(device));

  auto cu_seq_len_k_start_torch = torch::from_blob(
      const_cast<int32_t*>(input_data.cu_seq_len_k_start_tensor->template GetPtr<int32_t>() + chunk_start),
      {static_cast<int64_t>(chunk_size)}, torch::TensorOptions().dtype(torch::kInt32).device(device));

  auto cu_seq_len_k_end_torch = torch::from_blob(
      const_cast<int32_t*>(input_data.cu_seq_len_k_end_tensor->template GetPtr<int32_t>() + chunk_start),
      {static_cast<int64_t>(chunk_size)}, torch::TensorOptions().dtype(torch::kInt32).device(device));

  auto logits_torch_aligned =
      torch::from_blob(workspace.logits_ptr, std::vector<int64_t>{aligned_seq_len, dynamic_aligned_seq_len_kv},
                       torch::TensorOptions().dtype(torch::kFloat32).device(device));

  auto k_fp8_torch =
      torch::from_blob(const_cast<uint8_t*>(workspace.k_fp8_ptr), {seq_len_kv, static_cast<int64_t>(head_dim)},
                       torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(device));

  auto k_scale_torch = torch::from_blob(workspace.k_scale_ptr, {seq_len_kv},
                                        torch::TensorOptions().dtype(torch::kFloat32).device(device));

  auto kv_fp8 = std::make_pair(k_fp8_torch, k_scale_torch);

  // Call DeepGEMM wrapper — max_seqlen_k must match logits column count
  auto wrapper = ksana_llm::nvidia::DeepSeekDeepGEMMWrapper::GetInstance();
  wrapper->Fp8MqaLogits(q_torch, kv_fp8, weights_torch, cu_seq_len_k_start_torch, cu_seq_len_k_end_torch,
                        logits_torch_aligned, dynamic_aligned_seq_len_kv, input_data.stream);

  return Status();
}

template <typename SCALAR_T>
static Status SelectTopK(BaseLayer* topk_layer, const FlashMlaInputData<SCALAR_T>& input_data,
                         FlashSparseMlaIndexerLayer::FlashWorkspace& workspace, Tensor& topk_indices, int index_topk,
                         size_t chunk_start, size_t chunk_size, int64_t dynamic_aligned_seq_len_kv, bool use_kpool) {
  Tensor scores(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
                {chunk_size, static_cast<size_t>(dynamic_aligned_seq_len_kv)}, workspace.logits_ptr);
  Tensor row_ends_chunk = input_data.cu_seq_len_end_tensor->GetView({chunk_size}, chunk_start);
  Tensor topk_indices_chunk =
      topk_indices.GetView({chunk_size, topk_indices.shape[1]}, chunk_start * topk_indices.shape[1]);
  Tensor batch_indices_chunk = input_data.batch_indices_tensor->GetView({chunk_size}, chunk_start);
  auto* typed = static_cast<TopKLayer*>(topk_layer);

  if (use_kpool) {
    Tensor kpool_seq_lens_chunk = input_data.kpool_seq_lens_tensor->GetView({chunk_size}, chunk_start);
    return typed->ForwardKPool(&scores, &row_ends_chunk, &kpool_seq_lens_chunk, input_data.block_table_tensor,
                               &topk_indices_chunk, &batch_indices_chunk);
  }

  Tensor topkv2_metadata(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32,
                         {chunk_size + 1, kTopkV2MetadataIntsPerBatch}, workspace.topkv2_metadata_ptr);

  STATUS_CHECK_RETURN(typed->Forward(&scores, &row_ends_chunk, input_data.block_table_tensor, &topkv2_metadata,
                                     &topk_indices_chunk, &batch_indices_chunk, /*exec_ctx=*/{}));

  return Status();
}

template <typename SCALAR_T>
Status FlashSparseMlaIndexerLayer::ForwardT(const FlashSparseMlaIndexerParams& params, Tensor* output) {
  auto p = params;
  if (p.indexer_meta != nullptr) {
    const auto& meta = *p.indexer_meta;
    KLLM_CHECK_WITH_INFO(
        meta.prepared && meta.token_num == p.q->shape[0] && compress_ratio_ >= 1 && compress_ratio_ <= 2,
        "V4.1 indexer layer requires prepared metadata matching its Q rows");
    const auto& ratio = meta.ratio_metas[compress_ratio_ - 1];
    p.rotary_embedding_pos = &meta.positions_tensor;
    p.store_out_loc = &meta.store_out_loc_tensor;
    p.block_table = &meta.block_table_tensor;
    p.cu_seq_len_end = &ratio.seq_lens_tensor;
    p.cu_seq_len_blocks = &ratio.cu_seq_len_blocks_tensor;
    p.layer_kv_cache_ptr = &meta.layer_kv_cache_ptr_tensor;
    p.seq_len_offset = &ratio.compressed_seq_len_offset_tensor;
    p.cu_seq_len_k_start = &ratio.cu_seq_len_k_start_tensor;
    p.cu_seq_len_k_end = &ratio.cu_seq_len_k_end_tensor;
    p.batch_indices = &meta.batch_indices_tensor;
    p.chunk_token_starts_host = &ratio.chunk_token_starts_host;
    p.chunk_kv_token_ranges_host = &ratio.chunk_kv_token_ranges_host;
    p.chunk_max_compressed_kv_lens_host = &ratio.chunk_max_compressed_kv_lens_host;
    p.batch_size = meta.requests.size();
  }

  // Step 1: Build input data directly from typed params (no vector indexing)
  FlashMlaInputData<SCALAR_T> input_data{
      .q_ptr = p.q->GetPtr<SCALAR_T>(),
      .k_ptr = p.k->GetPtr<SCALAR_T>(),
      .k_norm_weight_ptr = p.k_norm_weight ? p.k_norm_weight->GetPtr<void>() : nullptr,
      .k_norm_bias_ptr = p.k_norm_bias ? p.k_norm_bias->GetPtr<void>() : nullptr,
      .k_norm_eps = p.k_norm_eps,
      .weights_ptr = p.weights->GetPtr<void>(),
      .quant_workspace_ptr = p.quant_workspace->GetPtr<uint8_t>(),
      .rotary_pos = *p.rotary_embedding_pos,
      .store_out_loc_ptr = p.store_out_loc ? p.store_out_loc->GetPtr<int>() : nullptr,
      .seq_len_offset_tensor = *p.seq_len_offset,
      .block_table_tensor = p.block_table,
      .cu_seq_len_end_tensor = p.cu_seq_len_end,
      .cu_seq_len_k_start_tensor = p.cu_seq_len_k_start,
      .cu_seq_len_k_end_tensor = p.cu_seq_len_k_end,
      .batch_indices_tensor = p.batch_indices,
      .kpool_seq_lens_tensor = p.kpool_seq_lens,
      .layer_indexer_kv_cache_ptr_tensor = p.layer_kv_cache_ptr,
      .chunk_token_starts_host = p.chunk_token_starts_host,
      .chunk_kv_token_ranges_host = p.chunk_kv_token_ranges_host,
      .chunk_max_compressed_kv_lens_host = p.chunk_max_compressed_kv_lens_host,
      .use_kpool = use_kpool_,
      .total_q_tokens = p.q->shape[0],
      .total_k_tokens = p.k->shape[0],
      .batch_size = static_cast<size_t>(p.batch_size),
      .total_prefix_tokens = static_cast<size_t>(p.total_prefix_tokens),
      .total_tokens = static_cast<size_t>(p.total_prefix_tokens) + p.q->shape[0],
      .stream = context_->device->GetPrimaryComputeStream().Get(),
  };
  Tensor& topk_indices = *output;

  // When context_use_dsa is false, only the KV needs to be stored
  const bool context_use_dsa = (input_data.weights_ptr != nullptr);

  // Step 2: Re-base the workspace pointers.
  FlashWorkspace& workspace = ws_;
  uint8_t* base = reinterpret_cast<uint8_t*>(workspace_buffer_->GetPtr<float>());
  workspace.topkv2_metadata_ptr = base;
  workspace.k_fp8_ptr = base;
  workspace.k_scale_ptr = reinterpret_cast<float*>(base + workspace.k_fp8_bytes);
  if (hierarchical_mode_ == 2) {
    workspace.hierarchical_flags_ptr = base + workspace.head_bytes;
  }
  workspace.logits_ptr = reinterpret_cast<float*>(base + workspace.head_bytes + workspace.hier_bytes);

  size_t q_fp8_bytes = input_data.total_q_tokens * n_heads_ * head_dim_;
  workspace.q_fp8_ptr = input_data.quant_workspace_ptr;
  workspace.q_scale_ptr = reinterpret_cast<float*>(input_data.quant_workspace_ptr + q_fp8_bytes);

  // Step 3: K processing
  if (input_data.total_k_tokens > 0) {
    if (compress_ratio_ == 1) {
      // DSA: fused LayerNorm(k) + RoPE(k) + FP8 quant + paged store
      void* cache_ptr = input_data.layer_indexer_kv_cache_ptr_tensor->template GetPtr<void*>()[1 + layer_index_ * 2];

      CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::fused_k_indexer_norm_rope_store(
          /*k_input=*/input_data.k_ptr,
          /*cache=*/cache_ptr,
          /*indices=*/input_data.store_out_loc_ptr,
          /*weight=*/input_data.k_norm_weight_ptr,
          /*bias=*/input_data.k_norm_bias_ptr,
          /*freqs_cis=*/rope_head_dim_ > 0 ? rotary_embedding_cuda_->cos_sin_cache_ : nullptr,
          /*positions=*/input_data.rotary_pos.template GetPtr<int64_t>(),
          /*k_input_stride_batch=*/static_cast<int64_t>(head_dim_),
          /*batch_size=*/static_cast<uint32_t>(input_data.total_k_tokens),
          /*page_bits=*/static_cast<uint32_t>(page_bits_),
          /*page_stride=*/static_cast<int64_t>(block_stride_),
          /*eps=*/input_data.k_norm_eps, input_data.stream, is_neox_));
    } else if (use_kpool_) {
      // DSAKpool: k needs LayerNorm first.
      llm_kernels::nvidia::InvokeLayerNorm<__nv_bfloat16>(
          /*out=*/reinterpret_cast<__nv_bfloat16*>(input_data.k_ptr),
          /*input=*/reinterpret_cast<const __nv_bfloat16*>(input_data.k_ptr),
          /*gamma=*/reinterpret_cast<const __nv_bfloat16*>(input_data.k_norm_weight_ptr),
          /*beta=*/reinterpret_cast<const __nv_bfloat16*>(input_data.k_norm_bias_ptr),
          /*layernorm_eps=*/input_data.k_norm_eps,
          /*m=*/static_cast<int32_t>(input_data.total_k_tokens),
          /*n=*/static_cast<int32_t>(head_dim_), input_data.stream);

      // K-pool extend: assemble + softmax + FP8 quant + write cache
      KpoolGeometry pool;
      pool.pool_size = static_cast<int>(compress_ratio_);
      pool.tail_size = static_cast<int>(compress_ratio_) - 1 + static_cast<int>(GetDecodeTokenNumThreshold());
      pool.head_dim = head_dim_;
      pool.slots_per_page = block_size_;
      pool.buf_numel_per_page = block_stride_;

      int64_t* kpool_meta = p.layer_kpool_state_ptr->template GetPtr<int64_t>();
      KpoolTailBuffer tail;
      tail.k = reinterpret_cast<void*>(kpool_meta[1 + layer_index_ * 2]);
      tail.score = reinterpret_cast<void*>(kpool_meta[1 + layer_index_ * 2 + 1]);
      tail.stride_req = static_cast<int>(p.kpool_state_buffer->shape[1] / sizeof(__nv_bfloat16));  // element stride
      tail.stride_slot = head_dim_;

      KpoolChunkBuffer chunk;
      chunk.k = reinterpret_cast<void*>(input_data.k_ptr);
      chunk.score = p.gate_score->GetPtr<void>();

      KpoolAssembleScatterParams assemble;
      assemble.buf = input_data.layer_indexer_kv_cache_ptr_tensor->template GetPtr<void*>()[1 + layer_index_ * 2];
      assemble.chunk = chunk;
      assemble.tail = tail;
      assemble.ape = p.index_kpool_compress_ape->GetPtr<void>();
      assemble.req_pool_idx = p.kpool_assemble_plan->req.GetPtr<void>();
      assemble.n_from_tail = p.kpool_assemble_plan->n_from_tail.GetPtr<void>();
      assemble.chunk_src_start = p.kpool_assemble_plan->chunk_src_start.GetPtr<void>();
      assemble.tail_logical_base = p.kpool_assemble_plan->tail_logical_base.GetPtr<void>();
      assemble.loc = p.kpool_assemble_plan->write_loc.GetPtr<void>();
      assemble.n_pools = static_cast<int>(p.kpool_assemble_plan->req.shape[0]);
      assemble.pool = pool;
      InvokeKpoolAssembleScatter(assemble, input_data.stream);

      // K-pool extend: scatter tail updates (residual slots carried to next chunk)
      KpoolScatterTailUpdatesParams scatter;
      scatter.chunk = chunk;
      scatter.tail = tail;
      scatter.req_pool_idx = p.kpool_tail_scatter_plan->req.GetPtr<void>();
      scatter.dst_logical_start = p.kpool_tail_scatter_plan->dst_logical_start.GetPtr<void>();
      scatter.chunk_src_start = p.kpool_tail_scatter_plan->chunk_src_start.GetPtr<void>();
      scatter.n_write = p.kpool_tail_scatter_plan->n_write.GetPtr<void>();
      scatter.n_rows = static_cast<int>(p.kpool_tail_scatter_plan->n_write.shape[0]);
      scatter.pool = pool;
      InvokeScatterKpoolTailUpdates(scatter, input_data.stream);
    }
  }

  if (context_use_dsa) {
    // Step 5: Fused RoPE + FP8 quantization + weight scaling for Q
    // rope_offset: DSA (V3.2) has the [rope, nope] layout (offset=0) at ratio 1; every
    // other path — C4, and V4.1 at any ratio — keeps the checkpoint's [nope, rope] layout.
    const uint32_t rope_offset =
        (compress_ratio_ == 1 && hierarchical_mode_ == 0) ? 0u : static_cast<uint32_t>(head_dim_ - rope_head_dim_);
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::fused_rope_quant_scale(
        /*q=*/input_data.q_ptr,
        /*weights=*/input_data.weights_ptr,
        /*freqs_cis=*/rope_head_dim_ > 0 ? rotary_embedding_cuda_->cos_sin_cache_ : nullptr,
        /*positions=*/input_data.rotary_pos.template GetPtr<int64_t>(),
        /*output_q_fp8=*/workspace.q_fp8_ptr,
        /*output_scale=*/workspace.q_scale_ptr, n_heads_inv_sqrt_, softmax_scale_, static_cast<uint32_t>(n_heads_),
        static_cast<uint32_t>(input_data.total_q_tokens), rope_offset, input_data.stream, is_neox_));

    // Step 6: Per-chunk loop — gather KV, compute MQA, select TopK
    const int* token_starts = input_data.chunk_token_starts_host->template GetPtr<int>();
    const int* kv_token_ranges = input_data.chunk_kv_token_ranges_host->template GetPtr<int>();
    const int32_t* chunk_max_kv_lens = input_data.chunk_max_compressed_kv_lens_host->template GetPtr<int32_t>();
    const size_t num_chunks = input_data.chunk_token_starts_host->shape[0] - 1;

    void* cache = input_data.layer_indexer_kv_cache_ptr_tensor->template GetPtr<void*>()[1 + layer_index_ * 2];
    const int32_t max_num_blocks_per_seq = static_cast<int32_t>(input_data.block_table_tensor->shape[1]);
    IndexerGatherPrefix gathered_prefix(max_chunked_kv_tokens_);

    for (size_t c = 0; c < num_chunks; ++c) {
      const size_t chunk_q_start = static_cast<size_t>(token_starts[c]);
      const size_t chunk_q_tokens = token_starts[c + 1] - chunk_q_start;
      const int64_t chunk_kv_tokens = static_cast<int64_t>(kv_token_ranges[2 * c + 1] - kv_token_ranges[2 * c]);
      const int64_t chunk_max_kv = static_cast<int64_t>(chunk_max_kv_lens[c]);
      const bool candidate_eligible = candidate_kernels_ && chunk_max_kv >= IndexerCandidateKernels::kMinVisibleTokens;
      const bool candidate_scoring = candidate_eligible && hierarchical_mode_ == 2;

      // 6a. Preserve an immutable gathered prefix and append only its new suffix.
      if (chunk_kv_tokens > 0 && !candidate_scoring) {
        // Candidate scoring reads paged K directly and must not advance the gathered-prefix state.
        const auto gather =
            gathered_prefix.Prepare(kv_token_ranges[2 * c], kv_token_ranges[2 * c + 1], reuse_gathered_kv_prefix_);
        // kv_token_ranges stores [start, end) pairs: [offset0, end0, offset1, end1, ...]
        if (gather.rows > 0) {
          DISPATCH_STORE_BY_PAGE_BITS(page_bits_, llm_kernels::nvidia::fused_gather_indexer_cache,
                                      workspace.k_fp8_ptr + gather.destination_rows * head_dim_,
                                      workspace.k_scale_ptr + gather.destination_rows, cache,
                                      input_data.block_table_tensor->template GetPtr<void>(),
                                      input_data.seq_len_offset_tensor.template GetPtr<size_t>(),
                                      static_cast<uint32_t>(input_data.batch_size), gather.rows,
                                      static_cast<int64_t>(block_stride_), max_num_blocks_per_seq, gather.source_start,
                                      input_data.stream);
        }
      }

      // 6b. Compute MQA logits
      // Use per-chunk dynamic max compressed kv len (aligned to 256) instead of static max
      constexpr int64_t kBlockKV = 256;
      const int64_t dynamic_aligned_seq_len_kv = RoundUp(chunk_max_kv, kBlockKV);
      if (candidate_scoring) {
        if (!candidate_scoring_logged_) {
          candidate_scoring_logged_ = true;
          KLLM_LOG_INFO << "Active flash Indexer candidate scoring, layer=" << layer_index_
                        << ", width=" << dynamic_aligned_seq_len_kv;
        }
        TritonWrapper::ScoreIndexerCandidates(
            *candidate_kernels_, workspace.q_fp8_ptr + chunk_q_start * n_heads_ * head_dim_, cache,
            workspace.q_scale_ptr + chunk_q_start * n_heads_, input_data.block_table_tensor->template GetPtr<int32_t>(),
            input_data.cu_seq_len_end_tensor->template GetPtr<int32_t>() + chunk_q_start,
            p.hierarchical_candidate_blocks->template GetPtr<int32_t>() + chunk_q_start * hierarchical_topk_blocks_,
            input_data.batch_indices_tensor->template GetPtr<int32_t>() + chunk_q_start, workspace.logits_ptr,
            static_cast<int>(chunk_q_tokens), static_cast<int>(dynamic_aligned_seq_len_kv), max_num_blocks_per_seq,
            static_cast<int>(block_stride_), 0, input_data.stream);
      } else {
        STATUS_CHECK_RETURN(ComputeMqaLogits<SCALAR_T>(input_data, workspace, rank_, n_heads_, head_dim_, chunk_q_start,
                                                       chunk_q_tokens, chunk_kv_tokens, dynamic_aligned_seq_len_kv));
      }

      // TopK plans previously clobbered K's head. This Q slice has no readers after its GEMM.
      workspace.topkv2_metadata_ptr =
          reuse_gathered_kv_prefix_ && chunk_q_tokens > 0
              ? workspace.q_fp8_ptr + IndexerConsumedQMetadataOffset(
                                          chunk_q_start, chunk_q_tokens, input_data.total_q_tokens,
                                          static_cast<size_t>(n_heads_) * head_dim_, kTopkV2MetadataIntsPerBatch)
              : base;

      auto select = [&]() {
        return SelectTopK<SCALAR_T>(topk_layer_.get(), input_data, workspace, topk_indices, index_topk_, chunk_q_start,
                                    chunk_q_tokens, dynamic_aligned_seq_len_kv, use_kpool_);
      };
      if (hierarchical_mode_ != 0 && !candidate_scoring) {
        CandidateFilterArgs cargs{
            .logits = workspace.logits_ptr,
            .seq_lens = input_data.cu_seq_len_end_tensor->template GetPtr<int32_t>() + chunk_q_start,
            .candidate_blocks = p.hierarchical_candidate_blocks->template GetPtr<int32_t>() +
                                static_cast<int64_t>(chunk_q_start) * hierarchical_topk_blocks_,
            .row_lens = p.cu_seq_len_blocks->template GetPtr<int32_t>() + chunk_q_start,
            .flags = workspace.hierarchical_flags_ptr,
            .metadata = reinterpret_cast<int32_t*>(workspace.topkv2_metadata_ptr),
            .rows = static_cast<int>(chunk_q_tokens),
            .width = static_cast<int>(dynamic_aligned_seq_len_kv),
            .block_size = hierarchical_block_size_,
            .topk_blocks = hierarchical_topk_blocks_,
            .is_source = (hierarchical_mode_ == 1),
            .candidate_kernels = candidate_eligible ? candidate_kernels_.get() : nullptr,
            .stream = input_data.stream,
        };
        STATUS_CHECK_RETURN(SelectTopKWithCandidateFilter(cargs, select));
      } else {
        STATUS_CHECK_RETURN(select());
      }
    }
  }

  return Status();
}

size_t FlashSparseMlaIndexerLayer::GetWorkspaceSize() {
  // Workspace layout: [k_fp8 | k_scale (overlapping topkv2_metadata) |
  // hierarchical scratch | logits], logits pinned at the end, every region at
  // its static upper bound. The region sizes are cached for ForwardT to
  // re-base the ws_ pointers.
  constexpr int64_t kBlockQH = 128;
  constexpr int64_t kBlockKV = 256;
  // Compute max_chunked_q_tokens_ via shared utility (respects env override).
  max_chunked_q_tokens_ = ComputeIndexerMaxQChunkSize(static_cast<size_t>(max_seq_len_), max_step_token_num_);
  const int64_t aligned_q = RoundUp(static_cast<int64_t>(max_chunked_q_tokens_), kBlockQH / n_heads_);
  const int64_t aligned_kv = RoundUp(static_cast<int64_t>(max_seq_len_), kBlockKV);
  const size_t k_fp8_bytes = max_chunked_kv_tokens_ * head_dim_;
  const size_t k_scale_bytes = max_chunked_kv_tokens_ * sizeof(float);
  const size_t metadata_bytes = (max_step_token_num_ + 1) * kTopkV2MetadataIntsPerBatch * sizeof(int32_t);
  // Round up to 16 B so logits_ptr keeps its 16 B alignment (the raw max of
  // the two regions only guarantees 8 B when the metadata side wins).
  const size_t head_bytes = RoundUp(std::max(k_fp8_bytes + k_scale_bytes, metadata_bytes), size_t{16});
  ws_.k_fp8_bytes = k_fp8_bytes;
  ws_.head_bytes = head_bytes;

  const size_t logits_bytes = static_cast<size_t>(aligned_q * aligned_kv) * sizeof(float);

  // Hierarchical top-k: only the consumer keeps scratch here (block flags
  // [aligned_q, blocks + 1] uint8). Round up to 16B so logits_ptr keeps its 16B alignment.
  const int64_t blocks =
      hierarchical_block_size_ > 0 ? DivRoundUp(aligned_kv, static_cast<int64_t>(hierarchical_block_size_)) : 0;
  const size_t hier_bytes_raw =
      hierarchical_mode_ == 2 ? static_cast<size_t>(aligned_q) * static_cast<size_t>(blocks + 1) : 0;
  ws_.hier_bytes = RoundUp(hier_bytes_raw, size_t{16});

  const size_t total_bytes = head_bytes + ws_.hier_bytes + logits_bytes;
  KLLM_LOG_DEBUG << fmt::format("FlashSparseMlaIndexerLayer GetWorkspaceSize={}", total_bytes);
  return total_bytes;
}

Status FlashSparseMlaIndexerLayer::Forward(const FlashSparseMlaIndexerParams& p, Tensor* output,
                                           const LayerExecContext& exec_ctx) {
  return ForwardT<__nv_bfloat16>(p, output);
}

}  // namespace ksana_llm
