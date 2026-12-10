/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/paged_sparse_mla_indexer_layer.h"

#include <fmt/core.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <vector>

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
#include "layers/topk_layer.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"  // For DivRoundUp

namespace ksana_llm {

// Number of math warp groups used by the indexer GEMM; the logits rows are
// padded to a multiple of it so every warp group gets an equal share.
constexpr int kNumMathWarpGroups = 4;

template <typename SCALAR_T>
struct PagedMlaInputData {
  SCALAR_T* q_ptr;
  SCALAR_T* k_ptr;
  const void* k_norm_weight_ptr;
  const void* k_norm_bias_ptr;
  float k_norm_eps;
  void* weights_ptr;
  uint8_t* quant_workspace_ptr;
  const Tensor& rotary_pos;
  const int* store_out_loc_ptr;
  const Tensor* block_table_tensor;
  const Tensor* expanded_block_table_tensor;
  const Tensor* cu_seq_len_start_tensor;
  const Tensor* cu_seq_len_end_tensor;
  const Tensor* kpool_seq_lens_tensor;
  const Tensor* layer_indexer_kv_cache_ptr_tensor;
  const Tensor& schedule_meta_tensor;
  bool sched_meta_initialized;

  size_t total_q_tokens;  // new tokens without prefix
  size_t total_k_tokens;  // k may be compressed
  size_t batch_size;
  int64_t max_compressed_seq_len;  // max(seq_len / compress_ratio) across decode requests in this group
  cudaStream_t stream;
};

// FP8 量化工作空间布局
struct PagedQuantWorkspace {
  uint8_t* q_fp8_ptr;
  float* q_scale_ptr;
  float* logits_ptr;
  uint8_t* topkv2_ws_ptr;
  uint8_t* topkv2_metadata_ptr;
  int64_t dynamic_aligned_max_seq_len;
};

Status PagedSparseMlaIndexerLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                        std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  KLLM_CHECK_WITH_INFO(
      inter_data_type_ == DataType::TYPE_BF16,
      fmt::format("PagedSparseMlaIndexerLayer: unsupported inter_data_type {}", GetTypeString(inter_data_type_)));

  // Parse parameters
  int param_idx = 0;
  n_heads_ = std::any_cast<int>(parameters[param_idx++]);
  head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  rope_head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  index_topk_ = std::any_cast<int>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(index_topk_ == 512 || index_topk_ == 1024 || index_topk_ == 2048,
                       "PagedSparseMlaIndexerLayer requires index_topk in {512, 1024, 2048}");
  block_size_ = std::any_cast<int>(parameters[param_idx++]);
  const int quant_block_size = std::any_cast<int>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(quant_block_size == 128, "PagedSparseMlaIndexerLayer requires quant_block_size == 128");

  n_heads_inv_sqrt_ = 1.0f / std::sqrt(static_cast<float>(n_heads_));
  softmax_scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));
  // Initialize RoPE
  PositionEncoding position_encoding = std::any_cast<PositionEncoding>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(position_encoding == PositionEncoding::ROPE || position_encoding == PositionEncoding::NO_ROPE,
                       fmt::format("PagedSparseMlaIndexer only supports ROPE/NO_ROPE, got {}", position_encoding));

  // Initialize RoPE using YARN scaling (only for DeepSeek models)
  float rope_theta = std::any_cast<float>(parameters[param_idx++]);
  void* cos_sin_cache_ptr = std::any_cast<void*>(parameters[param_idx++]);
  auto rope_scaling_factor_config = std::any_cast<RoPEScalingFactor>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(
      rope_scaling_factor_config.type == "yarn" || rope_scaling_factor_config.type == "default",
      fmt::format("FlashSparseMlaIndexer only supports yarn/default, got {}", rope_scaling_factor_config.type));
  max_batch_size_ = std::any_cast<int>(parameters[param_idx++]);
  int max_position_embeddings = std::any_cast<int>(parameters[param_idx++]);
  layer_index_ = std::any_cast<int>(parameters[param_idx++]);  // Add layer_index initialization
  layer_num_ = std::any_cast<int>(parameters[param_idx++]);
  is_neox_ = !(std::any_cast<bool>(parameters[param_idx++]));
  scale_ue8m0_ = (std::any_cast<std::string>(parameters[param_idx++]) == "ue8m0");

  compress_ratio_ = static_cast<size_t>(std::any_cast<uint32_t>(parameters[param_idx++]));
  KLLM_CHECK_WITH_INFO(compress_ratio_ == 1 || compress_ratio_ == 2 || compress_ratio_ == 4,
                       "PagedSparseMlaIndexerLayer requires compress_ratio in {1, 2, 4}");

  hierarchical_mode_ = std::any_cast<int>(parameters[param_idx++]);
  hierarchical_topk_blocks_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  hierarchical_block_size_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(hierarchical_mode_ == 0 || hierarchical_block_size_ == IndexerCandidateKernels::kGroup,
                       "PagedSparseMlaIndexerLayer hierarchical top-k requires hierarchical_block_size == 8");
  KLLM_CHECK_WITH_INFO(hierarchical_mode_ == 0 || hierarchical_topk_blocks_ == IndexerCandidateKernels::kCapacity,
                       "PagedSparseMlaIndexerLayer hierarchical top-k requires topk_blocks == 2048");

  max_seq_len_ = runtime_config.max_seq_len / compress_ratio_;
  // GLM kpool path is inferred from (index_topk == 2048 && compress_ratio == 4);
  // DSV4 C4 keeps index_topk == 512, so the two compress_ratio-4 paths never collide.
  use_kpool_ = (index_topk_ == 2048 && compress_ratio_ == 4);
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
                       "PagedSparseMlaIndexerLayer requires block_size in {64, 128, 256}");
  page_bits_ = __builtin_ctz(block_size_);

  // Paged only params
  max_decode_tokens_per_req_ = std::any_cast<int>(parameters[param_idx++]);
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
      if (candidate_kernels_) KLLM_LOG_INFO << "Prepared paged Indexer candidate scoring, layer=" << layer_index_;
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

static void PrepareQuantWorkspace(size_t total_q_tokens, PagedQuantWorkspace& workspace, uint8_t* quant_workspace_ptr,
                                  float* layer_workspace_ptr, int n_heads, int head_dim, int max_seq_len,
                                  int64_t max_compressed_seq_len, int block_size) {
  // Calculate FP8 quantization buffer sizes
  size_t q_fp8_bytes = total_q_tokens * n_heads * head_dim;

  // Setup workspace pointers
  workspace.topkv2_ws_ptr = quant_workspace_ptr;
  workspace.q_fp8_ptr = quant_workspace_ptr;
  workspace.q_scale_ptr = reinterpret_cast<float*>(quant_workspace_ptr + q_fp8_bytes);
  uint8_t* layer_base = reinterpret_cast<uint8_t*>(layer_workspace_ptr);
  workspace.topkv2_metadata_ptr = layer_base;
  size_t topkv2_metadata_bytes = (total_q_tokens + 1) * kTopkV2MetadataIntsPerBatch * sizeof(int32_t);
  workspace.logits_ptr = reinterpret_cast<float*>(layer_base + topkv2_metadata_bytes);

  constexpr int num_math_warp_groups = 4;
  workspace.dynamic_aligned_max_seq_len =
      RoundUp(max_compressed_seq_len, static_cast<int64_t>(num_math_warp_groups * block_size));
}

template <typename SCALAR_T>
static Status ComputeMqaLogits(const PagedMlaInputData<SCALAR_T>& input_data,
                               PagedSparseMlaIndexerLayer::PagedWorkspace& workspace, int rank, int n_heads,
                               int head_dim, int block_size, int64_t block_stride, int layer_index, int max_seq_len) {
  const int next_n = input_data.total_q_tokens / input_data.batch_size;
  const Tensor* block_table_tensor = next_n > ksana_llm::nvidia::kDeepGemmMaxQSeqLen
                                         ? input_data.expanded_block_table_tensor
                                         : input_data.block_table_tensor;
  const int64_t expanded_batch_size = block_table_tensor->shape[0];
  const int64_t expanded_next_n = input_data.total_q_tokens / expanded_batch_size;

  // Prepare 2D context_lens tensor
  auto context_lens_torch = torch::from_blob(
      const_cast<void*>(input_data.cu_seq_len_end_tensor->template GetPtr<void>()),
      {expanded_batch_size, expanded_next_n}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, rank));

  // Prepare schedule_meta tensor
  auto schedule_meta_torch =
      torch::from_blob(const_cast<void*>(input_data.schedule_meta_tensor.template GetPtr<void>()),
                       {static_cast<int64_t>(input_data.schedule_meta_tensor.shape[0]),
                        static_cast<int64_t>(input_data.schedule_meta_tensor.shape[1])},
                       torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, rank));

  // Prepare Q tensor: reshape [total_q_tokens, n_heads, head_dim] to [batch_size, next_n, n_heads, head_dim]
  auto q_torch = torch::from_blob(workspace.q_fp8_ptr, {expanded_batch_size, expanded_next_n, n_heads, head_dim},
                                  torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(torch::kCUDA, rank));

  // Prepare fused_kv_cache tensor
  const int num_heads_kv = 1;
  const int head_dim_with_sf = head_dim + sizeof(float);
  const int num_kv_blocks = input_data.layer_indexer_kv_cache_ptr_tensor->template GetPtr<int64_t>()[0];

  auto fused_kv_cache_torch =
      torch::from_blob(input_data.layer_indexer_kv_cache_ptr_tensor->template GetPtr<void*>()[1 + layer_index * 2],
                       {num_kv_blocks, block_size, num_heads_kv, head_dim_with_sf},
                       {block_stride, num_heads_kv * head_dim_with_sf, head_dim_with_sf, 1},
                       torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA, rank));

  // Prepare weights tensor (combined scale from fused_rope_quant_scale)
  auto weights_torch =
      torch::from_blob(workspace.q_scale_ptr, {static_cast<int64_t>(input_data.total_q_tokens), n_heads},
                       torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, rank));

  // Prepare block_table tensor
  auto block_table_torch = torch::from_blob(block_table_tensor->template GetPtr<int>(),
                                            {expanded_batch_size, static_cast<int64_t>(block_table_tensor->shape[1])},
                                            torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, rank));

  // Prepare logits tensor — use dynamic max_compressed_seq_len instead of static max
  auto logits_torch = torch::from_blob(
      workspace.logits_ptr, {static_cast<int64_t>(input_data.total_q_tokens), workspace.dynamic_aligned_max_seq_len},
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, rank));

  auto deepseek_deepgemm_wrapper = ksana_llm::nvidia::DeepSeekDeepGEMMWrapper::GetInstance();

  // Initialize schedule_meta on first call
  if (!input_data.sched_meta_initialized) {
    deepseek_deepgemm_wrapper->PagedMqaLogitsMetadata(context_lens_torch, schedule_meta_torch, expanded_batch_size,
                                                      block_size, input_data.stream);
  }

  // Call DeepGEMM MQA
  deepseek_deepgemm_wrapper->Fp8PagedMqaLogits(q_torch, fused_kv_cache_torch, weights_torch, context_lens_torch,
                                               block_table_torch, schedule_meta_torch, logits_torch,
                                               workspace.dynamic_aligned_max_seq_len, input_data.stream);

  return Status();
}

template <typename SCALAR_T>
static Status SelectTopK(BaseLayer* topk_layer, const PagedMlaInputData<SCALAR_T>& input_data,
                         PagedSparseMlaIndexerLayer::PagedWorkspace& workspace, Tensor& topk_indices, int index_topk,
                         bool use_kpool) {
  Tensor scores(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
                {input_data.total_q_tokens, static_cast<size_t>(workspace.dynamic_aligned_max_seq_len)},
                workspace.logits_ptr);
  auto* typed = static_cast<TopKLayer*>(topk_layer);

  if (use_kpool) {
    // DCP does not support the kpool (index_kpool > 1) path -- see MultiHeadLatentAttention's guard.
    return typed->ForwardKPool(&scores, input_data.cu_seq_len_end_tensor, input_data.kpool_seq_lens_tensor,
                               input_data.block_table_tensor, &topk_indices);
  }

  Tensor topkv2_metadata(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32,
                         {input_data.total_q_tokens + 1, kTopkV2MetadataIntsPerBatch}, workspace.topkv2_metadata_ptr);

  STATUS_CHECK_RETURN(typed->ForwardDispatch(&scores, input_data.cu_seq_len_start_tensor,
                                             input_data.cu_seq_len_end_tensor, input_data.block_table_tensor,
                                             &topkv2_metadata, &topkv2_metadata, &topk_indices,
                                             /*batch_indices=*/nullptr, /*exec_ctx=*/{}));
  return Status();
}

template <typename SCALAR_T>
Status PagedSparseMlaIndexerLayer::ForwardT(const PagedSparseMlaIndexerParams& params, Tensor* output) {
  auto p = params;
  if (p.indexer_meta != nullptr) {
    const auto& meta = *p.indexer_meta;
    KLLM_CHECK_WITH_INFO(
        meta.prepared && meta.token_num == p.q->shape[0] && compress_ratio_ >= 1 && compress_ratio_ <= 2,
        "V4.1 indexer layer requires prepared metadata matching its Q rows");
    const auto& ratio = meta.ratio_metas[compress_ratio_ - 1];
    p.rotary_embedding_pos = &meta.positions_tensor;
    p.store_out_loc = &meta.store_out_loc_tensor;
    // V4.1 flattens all decode queries to B=T, Q=1. Top-k uses the same
    // per-query page table as logits, so physical slots stay request-local.
    p.block_table = &meta.block_table_tensor;
    p.cu_seq_len_end = &ratio.seq_lens_tensor;
    p.cu_seq_len_blocks = &ratio.cu_seq_len_blocks_tensor;
    p.layer_kv_cache_ptr = &meta.layer_kv_cache_ptr_tensor;
    p.expanded_block_table = nullptr;
    p.schedule_meta = &ratio.schedule_meta_tensor;
    p.max_compressed_seq_len = ratio.max_seq_kv;
    p.sched_meta_initialized = ratio.sched_meta_initialized;
  }

  PagedMlaInputData<SCALAR_T> input_data{
      .q_ptr = p.q->GetPtr<SCALAR_T>(),
      .k_ptr = p.k->GetPtr<SCALAR_T>(),
      .k_norm_weight_ptr = p.k_norm_weight ? p.k_norm_weight->GetPtr<void>() : nullptr,
      .k_norm_bias_ptr = p.k_norm_bias ? p.k_norm_bias->GetPtr<void>() : nullptr,
      .k_norm_eps = p.k_norm_eps,
      .weights_ptr = p.weights->GetPtr<void>(),
      .quant_workspace_ptr = p.quant_workspace->GetPtr<uint8_t>(),
      .rotary_pos = *p.rotary_embedding_pos,
      .store_out_loc_ptr = p.store_out_loc ? p.store_out_loc->GetPtr<int>() : nullptr,
      .block_table_tensor = p.block_table,
      .expanded_block_table_tensor = p.expanded_block_table,
      .cu_seq_len_start_tensor = p.cu_seq_len_start,
      .cu_seq_len_end_tensor = p.cu_seq_len_end,
      .kpool_seq_lens_tensor = p.kpool_seq_lens,
      .layer_indexer_kv_cache_ptr_tensor = p.layer_kv_cache_ptr,
      .schedule_meta_tensor = *p.schedule_meta,
      .sched_meta_initialized = p.sched_meta_initialized,
      .total_q_tokens = p.q->shape[0],
      .total_k_tokens = p.k->shape[0],
      .batch_size = p.block_table->shape[0],
      .max_compressed_seq_len = p.max_compressed_seq_len,
      .stream = context_->device->GetPrimaryComputeStream().Get(),
  };
  Tensor& topk_indices = *output;

  // Step 2: Re-base the workspace pointers.
  PagedWorkspace& workspace = ws_;
  uint8_t* base = reinterpret_cast<uint8_t*>(workspace_buffer_->GetPtr<float>());
  workspace.topkv2_metadata_ptr = base;
  if (hierarchical_mode_ == 2) {
    workspace.hierarchical_flags_ptr = base + workspace.head_bytes;
  }
  workspace.logits_ptr = reinterpret_cast<float*>(base + workspace.head_bytes + workspace.hier_bytes);

  size_t q_fp8_bytes = input_data.total_q_tokens * n_heads_ * head_dim_;
  workspace.q_fp8_ptr = input_data.quant_workspace_ptr;
  workspace.q_scale_ptr = reinterpret_cast<float*>(input_data.quant_workspace_ptr + q_fp8_bytes);
  workspace.dynamic_aligned_max_seq_len =
      RoundUp(input_data.max_compressed_seq_len, static_cast<int64_t>(kNumMathWarpGroups * block_size_));

  // K processing
  if (input_data.total_k_tokens > 0) {
    void* cache_ptr = input_data.layer_indexer_kv_cache_ptr_tensor->template GetPtr<void*>()[1 + layer_index_ * 2];
    if (compress_ratio_ == 1) {
      // DSA: fused LayerNorm(k) + RoPE(k) + FP8 quant + paged store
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
      CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeLayerNorm<__nv_bfloat16>(
          /*out=*/reinterpret_cast<__nv_bfloat16*>(input_data.k_ptr),
          /*input=*/reinterpret_cast<const __nv_bfloat16*>(input_data.k_ptr),
          /*gamma=*/reinterpret_cast<const __nv_bfloat16*>(input_data.k_norm_weight_ptr),
          /*beta=*/reinterpret_cast<const __nv_bfloat16*>(input_data.k_norm_bias_ptr),
          /*layernorm_eps=*/input_data.k_norm_eps,
          /*m=*/static_cast<int32_t>(input_data.total_k_tokens),
          /*n=*/static_cast<int32_t>(head_dim_), input_data.stream));

      int64_t* kpool_meta = p.layer_kpool_state_ptr->template GetPtr<int64_t>();
      KpoolTailBuffer tail;
      tail.k = reinterpret_cast<void*>(kpool_meta[1 + layer_index_ * 2]);
      tail.score = reinterpret_cast<void*>(kpool_meta[1 + layer_index_ * 2 + 1]);
      tail.stride_req = static_cast<int>(p.kpool_state_buffer->shape[1] / sizeof(__nv_bfloat16));  // element stride
      tail.stride_slot = head_dim_;
      KpoolChunkBuffer chunk;
      chunk.k = reinterpret_cast<void*>(input_data.k_ptr);
      chunk.score = p.gate_score->GetPtr<void>();
      KpoolGeometry pool;
      pool.pool_size = static_cast<int>(compress_ratio_);
      pool.tail_size = static_cast<int>(compress_ratio_) - 1 + max_decode_tokens_per_req_;
      pool.head_dim = head_dim_;
      pool.slots_per_page = block_size_;
      pool.buf_numel_per_page = block_stride_;

      if (input_data.total_k_tokens == input_data.batch_size) {
        KpoolDecodeUpdateParams params;
        params.buf = cache_ptr;
        params.tail = tail;
        params.key = chunk.k;
        params.slot_score = chunk.score;
        params.ape = p.index_kpool_compress_ape->GetPtr<void>();
        params.block_tables = input_data.block_table_tensor->template GetPtr<void>();
        params.req_pool_indices = p.kpool_state_indices->GetPtr<void>();
        params.seq_lens = input_data.kpool_seq_lens_tensor->template GetPtr<void>();
        params.block_tables_stride0 = static_cast<int>(input_data.block_table_tensor->shape[1]);
        params.block_tables_stride1 = 1;
        params.req_pool_size = static_cast<int>(kpool_meta[0]);
        params.block_table_cols = static_cast<int>(input_data.block_table_tensor->shape[1]);
        params.batch = static_cast<int>(input_data.batch_size);
        params.pool = pool;
        CUDA_CHECK_LAST_ERROR(InvokeKpoolDecodeUpdate(params, input_data.stream));
      } else {
        const auto& plan = *p.kpool_write_plan;
        KpoolWriteTailParams params;
        params.buf = cache_ptr;
        params.chunk = chunk;
        params.tail = tail;
        params.ape = p.index_kpool_compress_ape->GetPtr<void>();
        params.req_pool_indices = plan.req.GetPtr<void>();
        params.write_start = plan.write_start.GetPtr<void>();
        params.write_loc = plan.write_loc.GetPtr<void>();
        params.write_loc_stride = static_cast<int>(plan.write_loc.shape[1]);
        params.batch = static_cast<int>(input_data.batch_size);
        KLLM_CHECK_WITH_INFO(
            input_data.batch_size > 0 && input_data.total_k_tokens % input_data.batch_size == 0,
            fmt::format("kpool write-tail requires uniform tokens per request, got total_k_tokens={} batch_size={}",
                        input_data.total_k_tokens, input_data.batch_size));
        const int num_tokens = static_cast<int>(input_data.total_k_tokens / input_data.batch_size);
        KLLM_CHECK_WITH_INFO(num_tokens >= kKpoolWriteTailMinNumTokens && num_tokens <= max_decode_tokens_per_req_ &&
                                 max_decode_tokens_per_req_ <= kKpoolWriteTailMaxNumTokens,
                             fmt::format("kpool write-tail AOT N must be in [2, P] with P in [2, {}], got N={} P={}",
                                         kKpoolWriteTailMaxNumTokens, num_tokens, max_decode_tokens_per_req_));
        params.num_tokens = num_tokens;
        params.pool = pool;
        CUDA_CHECK_LAST_ERROR(InvokeKpoolWriteTailAndMaybeCompress(params, input_data.stream));
      }
    }
  }

  // Step 3: Fused RoPE + FP8 quantization + weight scaling for Q (both paths)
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

  // Step 4: Compute MQA logits
  const bool candidate_eligible =
      candidate_kernels_ && input_data.max_compressed_seq_len >= IndexerCandidateKernels::kMinVisibleTokens;
  const bool candidate_scoring = candidate_eligible && hierarchical_mode_ == 2;
  if (candidate_scoring) {
    if (!candidate_scoring_logged_) {
      candidate_scoring_logged_ = true;
      KLLM_LOG_INFO << "Active paged Indexer candidate scoring, layer=" << layer_index_
                    << ", width=" << workspace.dynamic_aligned_max_seq_len;
    }
    KLLM_CHECK(input_data.batch_size > 0 && input_data.total_q_tokens % input_data.batch_size == 0);
    TritonWrapper::ScoreIndexerCandidates(
        *candidate_kernels_, workspace.q_fp8_ptr,
        input_data.layer_indexer_kv_cache_ptr_tensor->template GetPtr<void*>()[1 + layer_index_ * 2],
        workspace.q_scale_ptr, input_data.block_table_tensor->template GetPtr<int32_t>(),
        input_data.cu_seq_len_end_tensor->template GetPtr<int32_t>(),
        p.hierarchical_candidate_blocks->template GetPtr<int32_t>(), nullptr, workspace.logits_ptr,
        static_cast<int>(input_data.total_q_tokens), static_cast<int>(workspace.dynamic_aligned_max_seq_len),
        static_cast<int>(input_data.block_table_tensor->shape[1]), static_cast<int>(block_stride_),
        static_cast<int>(input_data.total_q_tokens / input_data.batch_size), input_data.stream);
  } else {
    STATUS_CHECK_RETURN(ComputeMqaLogits<SCALAR_T>(input_data, workspace, rank_, n_heads_, head_dim_, block_size_,
                                                   block_stride_, layer_index_, max_seq_len_));
    if (p.indexer_meta != nullptr) {
      p.indexer_meta->ratio_metas[compress_ratio_ - 1].sched_meta_initialized = true;
    }
  }

  auto select = [&]() {
    return SelectTopK<SCALAR_T>(topk_layer_.get(), input_data, workspace, topk_indices, index_topk_, use_kpool_);
  };
  if (hierarchical_mode_ != 0 && !candidate_scoring) {
    CandidateFilterArgs cargs{
        .logits = workspace.logits_ptr,
        .seq_lens = input_data.cu_seq_len_end_tensor->template GetPtr<int32_t>(),
        .candidate_blocks = p.hierarchical_candidate_blocks->template GetPtr<int32_t>(),
        .row_lens = p.cu_seq_len_blocks->template GetPtr<int32_t>(),
        .flags = workspace.hierarchical_flags_ptr,
        .metadata = reinterpret_cast<int32_t*>(workspace.topkv2_metadata_ptr),
        .rows = static_cast<int>(input_data.total_q_tokens),
        .width = static_cast<int>(workspace.dynamic_aligned_max_seq_len),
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

  return Status();
}

size_t PagedSparseMlaIndexerLayer::GetWorkspaceSize() {
  // Workspace layout: [topkv2_metadata | hierarchical scratch | logits],
  // logits pinned at the end, every region at its static upper bound. The
  // region sizes are cached for ForwardT to re-base the ws_ pointers.
  const size_t max_decode_tokens =
      static_cast<size_t>(max_batch_size_) * static_cast<size_t>(max_decode_tokens_per_req_);
  const int64_t aligned_max_seq_len =
      RoundUp(static_cast<int64_t>(max_seq_len_), static_cast<int64_t>(kNumMathWarpGroups * block_size_));
  const size_t metadata_bytes = (max_decode_tokens + 1) * kTopkV2MetadataIntsPerBatch * sizeof(int32_t);
  // Round up to 16 B so logits_ptr keeps its 16 B alignment (metadata rows
  // alone are only 8 B aligned).
  ws_.head_bytes = RoundUp(metadata_bytes, size_t{16});

  const size_t logits_bytes = max_decode_tokens * static_cast<size_t>(aligned_max_seq_len) * sizeof(float);

  // Hierarchical top-k: only the consumer keeps scratch here (block flags
  // [max_decode_tokens, blocks + 1] uint8). Round up to 16B so logits_ptr keeps its 16B alignment.
  const int64_t blocks = hierarchical_block_size_ > 0
                             ? DivRoundUp(aligned_max_seq_len, static_cast<int64_t>(hierarchical_block_size_))
                             : 0;
  const size_t hier_bytes_raw = hierarchical_mode_ == 2 ? max_decode_tokens * static_cast<size_t>(blocks + 1) : 0;
  ws_.hier_bytes = RoundUp(hier_bytes_raw, size_t{16});

  const size_t total_bytes = ws_.head_bytes + ws_.hier_bytes + logits_bytes;
  KLLM_LOG_DEBUG << fmt::format("PagedSparseMlaIndexerLayer GetWorkspaceSize={}", total_bytes);
  return total_bytes;
}

Status PagedSparseMlaIndexerLayer::Forward(const PagedSparseMlaIndexerParams& p, Tensor* output,
                                           const LayerExecContext& exec_ctx) {
  return ForwardT<__nv_bfloat16>(p, output);
}

}  // namespace ksana_llm
