/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/paged_sparse_mla_attention_layer.h"

#include <algorithm>

#include "csrc/kernels/nvidia/concat/concat.h"
#include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#include "csrc/kernels/nvidia/paged_attention/cache_copy_flash_attn_layout.h"
#include "csrc/kernels/nvidia/paged_attention/mla_cache_copy.h"
#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/kernel_wrapper.h"
#include "layers/nvidia/dcp_topk_merge.h"
#include "models/communicator/dcp_communicator.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

// FlashMLA (fp8_ds_mla) only supports num_heads >= 64; see the non-DCP path's kMinNumHeads.
constexpr int kSparseMinNumHeads = 64;
// Upper bound on the indexer's index_topk (validated at PagedSparseMlaIndexerLayer::Init to be one
// of 512/1024/2048); dcp_local_indices_/dcp_topk_length_ are sized against this constant instead of
// a per-model value, since this layer's Init parameters do not carry index_topk.
constexpr size_t kMaxIndexTopk = 2048;

Status PagedSparseMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                          std::shared_ptr<Context> context, int rank) {
  // Same SM90a-only gate as PagedMlaAttentionLayer::Init.
  if (!llm_kernels::nvidia::IsFlashSparseMlaSupported()) {
    KLLM_THROW(
        "Sparse MLA (DSA) paged decode requires the sparse FlashMLA kernels, which are only built for SM90a (Hopper). "
        "This build does not contain them, so running a DSA model (e.g. DeepSeek-V3.2 / DeepSeek-V4 / GLM-MoE-DSA) on "
        "this GPU would silently produce garbage output. This is not a configuration error -- the kernels do not exist "
        "for this architecture.");
  }

  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));

  // index 25 is max_batch_size -- PagedSparseMlaAttentionLayer and PagedMlaAttentionLayer are both
  // Init'd from the exact same positional vector (see PagedMlaAttention's constructor), so the same
  // index applies; see PagedMlaAttentionLayer::Init's identical comment.
  const size_t max_batch_size = std::any_cast<const size_t>(parameters[25]);
  const size_t dcp_size = runtime_config.parallel_basic_config.dcp_size;
  dcp_size_ = static_cast<int>(dcp_size);
  if (dcp_size_ > 1) {
    dcp_gather_layer_ = std::make_shared<GatherFirstDimLayer>();
    dcp_gather_layer_->Init({}, runtime_config, context, rank);
    dcp_compacted_compressed_kv_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_, {max_batch_size, static_cast<size_t>(kv_lora_rank_)});
    dcp_compacted_k_pe_ = Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
                                 {max_batch_size, static_cast<size_t>(qk_rope_head_dim_)});

    // Every head-dependent DCP buffer below is sized against the whole group's head set
    // (this rank's num_heads_ * dcp_size), not num_heads_. dcp_size == 1 makes this branch unused.
    const size_t expanded_heads = static_cast<size_t>(this->num_heads_) * dcp_size;
    dcp_gathered_q_nope_ = Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
                                  {max_batch_size, expanded_heads, static_cast<size_t>(kv_lora_rank_)});
    dcp_gathered_q_pe_ = Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
                                {max_batch_size, expanded_heads, static_cast<size_t>(qk_rope_head_dim_)});
    dcp_expanded_output_ = Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
                                  {max_batch_size, expanded_heads, static_cast<size_t>(kv_lora_rank_)});
    dcp_local_indices_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {max_batch_size, kMaxIndexTopk});
    dcp_topk_length_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {max_batch_size});

    // Combined workspace: q-side scratch (fp8 quant or kMinNumHeads head-padding, whichever the
    // non-DCP path would have used workspace_buffer_ for) followed by FlashSparseMla's own internal
    // workspace (lse + lse_accum + o_accum, mirroring flash_sparse_mla.cu's exact layout). sizeof(float)
    // is used as a safe upper bound on the element width across bf16/fp8/float scratch uses.
    const size_t head_size_q = static_cast<size_t>(kv_lora_rank_) + static_cast<size_t>(qk_rope_head_dim_);
    const size_t safe_heads = std::max(expanded_heads, static_cast<size_t>(kSparseMinNumHeads));
    dcp_sparse_q_scratch_bytes_ = 2 * max_batch_size * safe_heads * head_size_q * sizeof(float);

    const int num_sm_parts = llm_kernels::nvidia::GetNumSmParts(static_cast<int>(expanded_heads), /*seqlen_q*/ 1);
    const size_t total_num_splits = max_batch_size + static_cast<size_t>(num_sm_parts);
    const size_t head_size_v = static_cast<size_t>(kv_lora_rank_);
    auto align64 = [](size_t n) { return (n + 63) & ~static_cast<size_t>(63); };
    const size_t kernel_internal_bytes = align64(max_batch_size * expanded_heads) * sizeof(float) +
                                         align64(total_num_splits * expanded_heads) * sizeof(float) +
                                         total_num_splits * expanded_heads * head_size_v * sizeof(float) + 1024;
    dcp_sparse_workspace_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_UINT8,
                                   {dcp_sparse_q_scratch_bytes_ + kernel_internal_bytes});
  }

  return Status();
}

Status PagedSparseMlaAttentionLayer::Forward(const PagedSparseMlaAttentionInputs& inputs, Tensor* output) {
#define DISPATCH_PAGED_SPARSE_MLA_BY_KVTYPE(dtype, kv_cache_dtype, func, ...)                                 \
  switch (kv_cache_dtype) {                                                                                   \
    case TYPE_FP8_DS_MLA:                                                                                     \
      return func<dtype, uint8_t, llm_kernels::utils::KVCacheType::kFp8DsMla>(__VA_ARGS__);                   \
    case TYPE_FP8_E4M3:                                                                                       \
      return func<dtype, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3>(__VA_ARGS__);                    \
    default:                                                                                                  \
      KLLM_THROW(fmt::format("{}: Unsupported KVCacheDtype type: {}.", __PRETTY_FUNCTION__, kv_cache_dtype)); \
  }
  switch (inter_data_type_) {
    case DataType::TYPE_BF16:
      DISPATCH_PAGED_SPARSE_MLA_BY_KVTYPE(bfloat16, kv_cache_dtype_, ForwardT, inputs, output);
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, inter_data_type_));
  }
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status PagedSparseMlaAttentionLayer::ForwardT(const PagedSparseMlaAttentionInputs& inputs, Tensor* output) {
  int64_t* rotary_embedding_pos_ptr = inputs.rotary_embedding_pos->GetPtr<int64_t>();
  int64_t* rotary_embedding_mask_ptr = inputs.rotary_embedding_mask->GetPtr<int64_t>();
  const Tensor& q_pe_tensor = *inputs.q_pe;
  void* q_pe_ptr = q_pe_tensor.GetPtr<void>();
  void* k_pe_ptr = inputs.k_pe->GetPtr<void>();
  void* q_nope_ptr = inputs.q_nope->GetPtr<void>();
  void* q_ptr = inputs.q->GetPtr<void>();
  SCALAR_T* compressed_kv_ptr = inputs.compressed_kv->GetPtr<SCALAR_T>();
  const Tensor& kv_list_tensor = *inputs.kv_list;
  int* seqlens_k_ptr = inputs.kv_seq_len->GetPtr<int>();
  const Tensor& block_offsets_tensor = *inputs.cache_offset;
  int* block_offsets_ptr = block_offsets_tensor.GetPtr<int>();
  const Tensor& layer_kv_cache_ptr_tensor = *inputs.layer_kv_cache;
  const Tensor& tile_scheduler_metadata_tensor = *inputs.tile_scheduler_metadata;
  int* tile_scheduler_metadata_ptr = tile_scheduler_metadata_tensor.GetPtr<int>();
  int* num_splits_ptr = inputs.num_splits->GetPtr<int>();
  const Tensor& indices_tensor = *inputs.indices;
  int* indices_ptr = indices_tensor.GetPtr<int>();

  SCALAR_T* out_ptr = output->GetPtr<SCALAR_T>();

  const size_t token_num = q_pe_tensor.shape[0];
  const size_t batch_size = block_offsets_tensor.shape[0] - 1;
  const size_t q_seq_len = token_num / batch_size;
  void** const k_list_ptr = kv_list_tensor.GetPtr<void*>() + this->layer_index_ * kv_list_tensor.shape[1];
  CACHE_T* const kcache_ptr =
      reinterpret_cast<CACHE_T*>(layer_kv_cache_ptr_tensor.GetPtr<void*>()[1 + this->layer_index_ * 2]);
  const int64_t num_blocks = *(layer_kv_cache_ptr_tensor.GetPtr<int64_t>());
  const int topk = indices_tensor.shape[1];

  auto stream = this->context_->device->GetPrimaryComputeStream().Get();

  // Apply rotary to q_pe [token_num, num_heads_q, qk_rope_head_dim] and k_pe [token_num, num_heads_k,
  // qk_rope_head_dim]. Always the full batch: DCP only restricts *which rows get written*, not
  // which rows are rotated (mirrors PagedMlaAttentionLayer).
  if (this->rotary_embedding_cuda_.has_value()) {
    this->rotary_embedding_cuda_->SetInput(rotary_embedding_pos_ptr, rotary_embedding_mask_ptr, q_pe_ptr, k_pe_ptr,
                                           token_num, stream);
    CUDA_CHECK_LAST_ERROR(this->rotary_embedding_cuda_->Forward<SCALAR_T>());
  }

  // Concat q_nope and q_pe to q [token_num, num_heads_q, qk_nope_head_dim + qk_rope_head_dim]. This
  // rank's own (non-expanded) head count, unconditionally -- under DCP this is also the input to
  // GatherQueryForDcp below (via inputs.q_nope/q_pe directly, not this concatenated q).
  const size_t outer_q_dim_size = token_num * this->num_heads_;
  const int head_size_q = this->kv_lora_rank_ + this->qk_rope_head_dim_;
  void* q_src_ptr = q_ptr;
  if (this->qk_rope_head_dim_ > 0) {
    constexpr size_t kInnerDimSize = 1;
    Concat<SCALAR_T>(q_nope_ptr, q_pe_ptr, this->kv_lora_rank_, this->qk_rope_head_dim_, outer_q_dim_size,
                     kInnerDimSize, q_ptr, stream);
  } else {
    q_src_ptr = q_nope_ptr;
  }

  if (inputs.dcp_size <= 1) {
    // Store compressed_kv [token_num, num_heads_k, kv_lora_rank] and k_pe [token_num, num_heads_k,
    // qk_rope_head_dim] to the kv cache.
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::MlaPagedKVCacheCopy<SCALAR_T, CACHE_T, KV_DTYPE>(
        compressed_kv_ptr, reinterpret_cast<SCALAR_T*>(k_pe_ptr), k_list_ptr, seqlens_k_ptr, block_offsets_ptr,
        this->block_token_num_, batch_size, q_seq_len, this->kv_lora_rank_, this->qk_rope_head_dim_, this->k_scale_,
        stream));

    constexpr int kMinNumHeads = 64;  // flashmla (fp8_ds_mla) only supports num_heads >= 64
    void* expanded_q_ptr = q_src_ptr;
    SCALAR_T* expanded_out_ptr = out_ptr;
    int num_heads = this->num_heads_;

    uint8_t* workspace_ptr = workspace_buffer_->GetPtr<uint8_t>();
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
      // Quant bf16 q_ptr into fp8 quant_q_ptr
      void* const quant_q_ptr = workspace_ptr;
      workspace_ptr += outer_q_dim_size * head_size_q * sizeof(CACHE_T);
      llm_kernels::nvidia::ConvertToCacheType<SCALAR_T, CACHE_T, KV_DTYPE>(
          /*q_src*/ reinterpret_cast<SCALAR_T*>(q_src_ptr), /*q_dst*/ reinterpret_cast<CACHE_T*>(quant_q_ptr),
          token_num, this->num_heads_, head_size_q, this->num_heads_ * head_size_q, /*q_scale*/ 1.f, stream);
      expanded_q_ptr = quant_q_ptr;
    } else if (this->num_heads_ < kMinNumHeads) {
      num_heads = kMinNumHeads;
      // Expand q_ptr to expanded_q_ptr
      using Q_DTYPE = std::conditional_t<KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8DsMla, SCALAR_T, CACHE_T>;
      const size_t dst_pitch = kMinNumHeads * head_size_q * sizeof(Q_DTYPE);
      const size_t src_pitch = this->num_heads_ * head_size_q * sizeof(Q_DTYPE);
      expanded_q_ptr = workspace_ptr;
      Memcpy2DAsync(expanded_q_ptr, dst_pitch, q_src_ptr, src_pitch, src_pitch, token_num, MEMCPY_DEVICE_TO_DEVICE,
                    this->context_->device->GetPrimaryComputeStream());
      workspace_ptr += token_num * dst_pitch;
      expanded_out_ptr = reinterpret_cast<SCALAR_T*>(workspace_ptr);
      workspace_ptr += token_num * dst_pitch;
    }
    // Invoke sparse mla kernel to compute the output [token_num, num_heads_q, kv_lora_rank]
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<SCALAR_T, CACHE_T, KV_DTYPE>(
        expanded_q_ptr, kcache_ptr, indices_ptr, tile_scheduler_metadata_ptr, num_splits_ptr,
        /*sched_meta_initialized, shape[2] is the init flag*/ tile_scheduler_metadata_tensor.shape[2] != 0, batch_size,
        q_seq_len, num_heads, head_size_q, num_blocks, this->block_token_num_,
        /*num_heads_k*/ 1,
        /*kcache_batch_stride*/ this->block_size_, topk, this->kv_lora_rank_, this->attn_scale_, stream,
        reinterpret_cast<float*>(workspace_ptr), expanded_out_ptr));
    if (KV_DTYPE != llm_kernels::utils::KVCacheType::kFp8E4M3 && this->num_heads_ < kMinNumHeads) {
      const size_t dst_pitch = this->num_heads_ * this->kv_lora_rank_ * sizeof(SCALAR_T);
      const size_t src_pitch = kMinNumHeads * this->kv_lora_rank_ * sizeof(SCALAR_T);
      // Squeeze expanded_out_ptr to out_ptr
      Memcpy2DAsync(out_ptr, dst_pitch, expanded_out_ptr, src_pitch, dst_pitch, token_num, MEMCPY_DEVICE_TO_DEVICE,
                    this->context_->device->GetPrimaryComputeStream());
    }
    return Status();
  }

  // ---------------------------------------------------------------------------------------------
  // DCP (dcp_size > 1): write only the rows this rank owns this step, run the read over the whole
  // DCP group's head set against this rank's own KV shard using this rank's localized subset of the
  // globally-merged top-K, and merge across ranks. Mirrors PagedMlaAttentionLayer's DCP branch;
  // see that class's comment and DcpCommunicator's class comment for the shared algorithm.
  // ---------------------------------------------------------------------------------------------
  KLLM_CHECK_WITH_INFO(q_seq_len == 1, "DCP does not support multi-token (MTP/speculative) decode steps yet");

  const Tensor& write_row_indices = *inputs.dcp_write_row_indices;
  const int write_batch_size = static_cast<int>(write_row_indices.shape[0]);
  if (write_batch_size > 0) {
    Tensor gathered_compressed_kv = dcp_compacted_compressed_kv_;
    Tensor gathered_k_pe = dcp_compacted_k_pe_;
    STATUS_CHECK_RETURN(dcp_gather_layer_->Forward(inputs.compressed_kv, &write_row_indices, &gathered_compressed_kv));
    STATUS_CHECK_RETURN(dcp_gather_layer_->Forward(inputs.k_pe, &write_row_indices, &gathered_k_pe));
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::MlaPagedKVCacheCopy<SCALAR_T, CACHE_T, KV_DTYPE>(
        gathered_compressed_kv.GetPtr<SCALAR_T>(), gathered_k_pe.GetPtr<SCALAR_T>(), k_list_ptr,
        inputs.dcp_write_input_length->GetPtr<int>(), inputs.dcp_write_cache_offset->GetPtr<int>(),
        this->block_token_num_, write_batch_size, static_cast<int>(q_seq_len), this->kv_lora_rank_,
        this->qk_rope_head_dim_, this->k_scale_, stream));
  }

  KLLM_CHECK_WITH_INFO(inputs.dcp_communicator != nullptr,
                       "PagedSparseMlaAttentionInputs::dcp_communicator must be set when dcp_size > 1");
  const size_t expanded_heads = static_cast<size_t>(this->num_heads_) * static_cast<size_t>(dcp_size_);

  // 1. AllGather this rank's Query across the DCP group (head axis). Uses inputs.q_nope/q_pe
  //    directly (not the concatenated q above), matching GatherQueryForDcp's contract.
  Tensor gathered_q_nope = dcp_gathered_q_nope_;
  Tensor gathered_q_pe = dcp_gathered_q_pe_;
  gathered_q_nope.shape = {token_num, expanded_heads, static_cast<size_t>(this->kv_lora_rank_)};
  gathered_q_pe.shape = {token_num, expanded_heads, static_cast<size_t>(this->qk_rope_head_dim_)};
  STATUS_CHECK_RETURN(inputs.dcp_communicator->GatherQueryForDcp(
      const_cast<Tensor&>(*inputs.q_nope), const_cast<Tensor&>(*inputs.q_pe), gathered_q_nope, gathered_q_pe, token_num,
      static_cast<size_t>(this->num_heads_), static_cast<size_t>(this->kv_lora_rank_),
      static_cast<size_t>(this->qk_rope_head_dim_)));

  // 2. Filter the exact global top-K (inputs.indices, GLOBAL LOGICAL positions from the cross-rank
  //    indexer merge) down to this rank's own physical cache slots, compacted to the front of each
  //    row -- see InvokeFilterDcpTopKToLocalSlots. page_bits matches the indexer's own convention
  //    (both share the same block/page granularity, see DsaBlockCacheLayout).
  int32_t* local_indices_ptr = dcp_local_indices_.GetPtr<int32_t>();
  int32_t* topk_length_ptr = dcp_topk_length_.GetPtr<int32_t>();
  const int page_bits = __builtin_ctz(static_cast<unsigned>(this->block_token_num_));
  InvokeFilterDcpTopKToLocalSlots(indices_ptr, inputs.block_table->GetPtr<int32_t>(), local_indices_ptr,
                                  topk_length_ptr, static_cast<int64_t>(inputs.block_table->shape[1]),
                                  static_cast<int>(batch_size), topk, dcp_size_, inputs.dcp_rank, page_bits, stream);

  // 3. Partial attention over the expanded head set against this rank's KV shard, using the
  //    localized indices/topk_length from step 2. Output is layer-owned scratch (this pass's head
  //    count exceeds what the shared workspace_buffer_/output fit).
  uint8_t* dcp_workspace_ptr = dcp_sparse_workspace_.GetPtr<uint8_t>();
  void* q_concat_ptr = dcp_workspace_ptr;
  const size_t outer_q_dim_size_dcp = token_num * expanded_heads;
  void* expanded_q_src_ptr = q_concat_ptr;
  if (this->qk_rope_head_dim_ > 0) {
    constexpr size_t kInnerDimSize = 1;
    Concat<SCALAR_T>(gathered_q_nope.GetPtr<void>(), gathered_q_pe.GetPtr<void>(), this->kv_lora_rank_,
                     this->qk_rope_head_dim_, outer_q_dim_size_dcp, kInnerDimSize, q_concat_ptr, stream);
  } else {
    expanded_q_src_ptr = gathered_q_nope.GetPtr<void>();
  }
  // Fixed budget for the concat output regardless of whether it was actually written above (skipped
  // when qk_rope_head_dim_ == 0) -- keeps the quant/pad scratch below at a known offset, well within
  // dcp_sparse_q_scratch_bytes_'s generous (2x, float-width) sizing.
  uint8_t* dcp_scratch_ptr = dcp_workspace_ptr + outer_q_dim_size_dcp * head_size_q * sizeof(SCALAR_T);

  void* expanded_q_ptr = expanded_q_src_ptr;
  SCALAR_T* expanded_out_ptr = dcp_expanded_output_.GetPtr<SCALAR_T>();
  int num_heads_dcp = static_cast<int>(expanded_heads);
  if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
    void* const quant_q_ptr = dcp_scratch_ptr;
    llm_kernels::nvidia::ConvertToCacheType<SCALAR_T, CACHE_T, KV_DTYPE>(
        reinterpret_cast<SCALAR_T*>(expanded_q_src_ptr), reinterpret_cast<CACHE_T*>(quant_q_ptr), token_num,
        num_heads_dcp, head_size_q, num_heads_dcp * head_size_q, /*q_scale*/ 1.f, stream);
    expanded_q_ptr = quant_q_ptr;
  } else if (expanded_heads < static_cast<size_t>(kSparseMinNumHeads)) {
    num_heads_dcp = kSparseMinNumHeads;
    using Q_DTYPE = std::conditional_t<KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8DsMla, SCALAR_T, CACHE_T>;
    const size_t dst_pitch = static_cast<size_t>(kSparseMinNumHeads) * head_size_q * sizeof(Q_DTYPE);
    const size_t src_pitch = expanded_heads * head_size_q * sizeof(Q_DTYPE);
    expanded_q_ptr = dcp_scratch_ptr;
    Memcpy2DAsync(expanded_q_ptr, dst_pitch, expanded_q_src_ptr, src_pitch, src_pitch, token_num,
                  MEMCPY_DEVICE_TO_DEVICE, this->context_->device->GetPrimaryComputeStream());
    dcp_scratch_ptr += token_num * dst_pitch;
    expanded_out_ptr = reinterpret_cast<SCALAR_T*>(dcp_scratch_ptr);
  }

  // FlashSparseMla's own internal workspace (lse + lse_accum + o_accum) starts at a FIXED offset
  // (dcp_sparse_q_scratch_bytes_ from dcp_sparse_workspace_'s start), regardless of how much of the
  // q-scratch sub-region above was actually used -- see Init's sizing comment.
  float* kernel_workspace_ptr =
      reinterpret_cast<float*>(dcp_sparse_workspace_.GetPtr<uint8_t>() + dcp_sparse_q_scratch_bytes_);
  CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<SCALAR_T, CACHE_T, KV_DTYPE>(
      expanded_q_ptr, kcache_ptr, local_indices_ptr, inputs.dcp_tile_scheduler_metadata->GetPtr<int>(), num_splits_ptr,
      /*sched_meta_initialized*/ inputs.dcp_tile_scheduler_metadata->shape[2] != 0, static_cast<int>(batch_size),
      static_cast<int>(q_seq_len), num_heads_dcp, head_size_q, num_blocks, this->block_token_num_,
      /*num_heads_k*/ 1,
      /*kcache_batch_stride*/ this->block_size_, topk, this->kv_lora_rank_, this->attn_scale_, stream,
      kernel_workspace_ptr, expanded_out_ptr, topk_length_ptr));

  // lse_ptr is exactly kernel_workspace_ptr (see flash_sparse_mla.cu: "float* lse_ptr =
  // workspace_ptr;"), shaped [batch_size, seqlen_q(1), num_heads_dcp] -- squeeze it down to
  // [batch_size, expanded_heads] first when head-padding was applied, mirroring the output squeeze.
  Tensor expanded_lse =
      Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, {static_cast<size_t>(batch_size), expanded_heads});
  if (KV_DTYPE != llm_kernels::utils::KVCacheType::kFp8E4M3 &&
      expanded_heads < static_cast<size_t>(kSparseMinNumHeads)) {
    const size_t dst_pitch = expanded_heads * sizeof(float);
    const size_t src_pitch = static_cast<size_t>(kSparseMinNumHeads) * sizeof(float);
    // Squeeze expanded_out_ptr to dcp_expanded_output_, and the padded LSE to expanded_lse's own
    // scratch (reusing the tail of dcp_sparse_workspace_'s q-scratch region: safe because the
    // kernel call above has already fully consumed it).
    Memcpy2DAsync(dcp_expanded_output_.GetPtr<void>(), this->kv_lora_rank_ * sizeof(SCALAR_T), expanded_out_ptr,
                  this->kv_lora_rank_ * sizeof(SCALAR_T), this->kv_lora_rank_ * sizeof(SCALAR_T), token_num,
                  MEMCPY_DEVICE_TO_DEVICE, this->context_->device->GetPrimaryComputeStream());
    expanded_lse = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, {batch_size, expanded_heads},
                          dcp_sparse_workspace_.GetPtr<uint8_t>());
    Memcpy2DAsync(expanded_lse.GetPtr<void>(), dst_pitch, kernel_workspace_ptr, src_pitch, dst_pitch, batch_size,
                  MEMCPY_DEVICE_TO_DEVICE, this->context_->device->GetPrimaryComputeStream());
  } else {
    dcp_expanded_output_.shape = {token_num, expanded_heads, static_cast<size_t>(this->kv_lora_rank_)};
    expanded_lse = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, {batch_size, expanded_heads},
                          kernel_workspace_ptr);
  }

  // 4. AllGather the (small) LSE, rescale, and ReduceScatter along the head axis back to this rank's
  //    own heads -- the result is exactly what a non-DCP run's O_PROJ would have consumed.
  STATUS_CHECK_RETURN(inputs.dcp_communicator->CombineDcpAttention(dcp_expanded_output_, expanded_lse, *output,
                                                                   static_cast<size_t>(batch_size), expanded_heads,
                                                                   static_cast<size_t>(this->kv_lora_rank_)));
  return Status();
}

}  // namespace ksana_llm
