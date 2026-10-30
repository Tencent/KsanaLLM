/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/paged_mla_attention_layer.h"

#include <cuda_runtime.h>

#include <cstdint>

#include "csrc/kernels/nvidia/concat/concat.h"
#include "csrc/kernels/nvidia/flash_mla/flash_mla.h"
#include "csrc/kernels/nvidia/paged_attention/cache_copy_flash_attn_layout.h"
#include "csrc/kernels/nvidia/paged_attention/mla_cache_copy.h"
#include "csrc/utils/nvidia/cuda_fp8_utils.h"
#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/kernel_wrapper.h"
#include "models/communicator/dcp_communicator.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

// Adapted from
// [DeepSeek-V3 Project]
// https://github.com/vllm-project/vllm/blob/ed6e9075d31e32c8548b480a47d1ffb77da1f54c/vllm/attention/backends/triton_mla.py#L698

// Rotates q_pe/k_pe in place (shared position embedding). Must run once, before both the KV-cache
// write (needs the rotated k_pe) and the attention read (needs the rotated q_pe), and always over
// the full decode batch -- DCP only restricts *which rows get written*, not which rows are rotated.
template <typename SCALAR_T>
void ApplyMlaDecodeRotary(void* q_pe_ptr, void* k_pe_ptr, void* rotary_embedding_pos, void* rotary_embedding_mask,
                          int total_tokens, cudaStream_t stream,
                          std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda>& rotary_embedding_cuda) {
  if (rotary_embedding_cuda.has_value()) {
    rotary_embedding_cuda->SetInput(reinterpret_cast<int64_t*>(rotary_embedding_pos),
                                    reinterpret_cast<int64_t*>(rotary_embedding_mask), q_pe_ptr, k_pe_ptr, total_tokens,
                                    stream);
    CUDA_CHECK_LAST_ERROR(rotary_embedding_cuda->Forward<SCALAR_T>());
  }
}

// Writes new-token KV into the paged cache for `batch_size` rows. Callers pass either the full
// decode batch (DCP disabled) or a DCP write-batch compaction restricted to the rows this rank owns
// this step (PagedMlaAttentionInputs::dcp_write_row_indices/dcp_write_cache_offset/
// dcp_write_input_length) -- see ForwardT.
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void InvokeMlaKVCacheWrite(void* compressed_kv_ptr, void* k_pe_ptr, void** key_cache_ptrs, void* context_lens_ptr,
                           void* cache_offsets_ptr, int block_size, int batch_size, int q_seq_len, int kv_lora_rank,
                           int qk_rope_head_dim, float k_scale, cudaStream_t stream) {
  if (batch_size <= 0) {
    return;
  }
  CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::MlaPagedKVCacheCopy<SCALAR_T, CACHE_T, KV_DTYPE>(
      reinterpret_cast<SCALAR_T*>(compressed_kv_ptr), reinterpret_cast<SCALAR_T*>(k_pe_ptr), key_cache_ptrs,
      reinterpret_cast<int*>(context_lens_ptr), reinterpret_cast<int*>(cache_offsets_ptr), block_size, batch_size,
      q_seq_len, kv_lora_rank, qk_rope_head_dim, k_scale, stream));
}

// Concatenates q_nope/q_pe (already RoPE'd), quantizes for FP8 KV cache when needed, then reads
// historical KV via block_table_ptr/context_lens_ptr and runs FlashMLA. Always the full batch: DCP
// substitutes context_lens_ptr's *values* upstream (each row's local dense KV length on this rank),
// but every rank participates in the read for every row, regardless of which rank wrote it.
// out_softmax_lse_ptr: optional (nullptr skips it, the default cost). See
// llm_kernels::nvidia::InvokeFlashMla's own doc comment -- non-null gets this batch's [batch_size,
// num_heads] float32 softmax log-sum-exp copied out, for KsanaLLM's DCP cross-rank attention merge.
// scratch_base: the caller's concat+workspace buffer, which must be at least
// total_tokens*num_heads*(kv_lora_rank+qk_rope_head_dim)*sizeof(SCALAR_T) for the concat region plus
// FlashMLA's own workspace demand (both grow with num_heads). Defaults to hidden_buffer_1, whose
// fixed max_batch_size * head_num_per_tp sizing only fits the non-DCP head count -- DCP passes its
// own, expanded-head buffer (see PagedMlaAttentionLayer::dcp_mla_workspace_).
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void InvokeMlaPagedAttentionRead(void* hidden_buffer_1, void* output_ptr, void* q_nope_ptr, void* q_pe_ptr,
                                 void* context_lens_ptr, cudaStream_t stream, int num_heads, int qk_rope_head_dim,
                                 int kv_lora_rank, int block_size, float k_scale, float v_scale, int batch_size,
                                 int total_tokens, float attn_scale, void* tile_scheduler_metadata_ptr,
                                 void* num_splits_ptr, int rank, void* k_cache_ptr, int32_t* block_table_ptr,
                                 int64_t kv_cache_block_num, int max_blocks_per_seq, int q_seq_len,
                                 float* out_softmax_lse_ptr = nullptr, void* scratch_base = nullptr) {
  void* const scratch = (scratch_base != nullptr) ? scratch_base : hidden_buffer_1;
  void* q_concat_ptr = scratch;
  constexpr size_t kInnerDimSize = 1;
  const size_t outer_q_dim_size = total_tokens * num_heads;
  Concat<SCALAR_T>(q_nope_ptr, q_pe_ptr, kv_lora_rank, qk_rope_head_dim, outer_q_dim_size, kInnerDimSize, q_concat_ptr,
                   stream);

  void* qkv_workspace =
      static_cast<char*>(scratch) + outer_q_dim_size * (kv_lora_rank + qk_rope_head_dim) * sizeof(SCALAR_T);

  if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
    KLLM_THROW("Flash MLA not support fp8_e5m2 KV Cache. Please use fp8_e4m3.");
  } else if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
    KLLM_LOG_DEBUG << "FP8 kv cache and flash mla enabled, using FP8 inference, quantizing q tensor.";
    const float q_scale = k_scale;
    // Quant q_concat and store into qkv_workspace (cannot be done in-place)
    void* const quant_q_tensor_ptr = qkv_workspace;
    qkv_workspace =
        static_cast<char*>(qkv_workspace) + outer_q_dim_size * (kv_lora_rank + qk_rope_head_dim) * sizeof(CACHE_T);
    llm_kernels::nvidia::ConvertToCacheType<SCALAR_T, CACHE_T, KV_DTYPE>(
        /*q_src*/ reinterpret_cast<SCALAR_T*>(q_concat_ptr), /*q_dst*/ reinterpret_cast<CACHE_T*>(quant_q_tensor_ptr),
        batch_size * q_seq_len, num_heads, kv_lora_rank + qk_rope_head_dim,
        num_heads * (kv_lora_rank + qk_rope_head_dim), q_scale, stream);
    q_concat_ptr = quant_q_tensor_ptr;
  }

  // Flash mla accepts CACHE_T type input. If KV_DTYPE is auto, SCALAR_T equals CACHE_T.
  // If KV_DTYPE is e4m3, flash mla calculates at fp8 precision and outputs at bf16 precision.
  llm_kernels::nvidia::InvokeFlashMla<SCALAR_T, CACHE_T, KV_DTYPE>(
      static_cast<CACHE_T*>(q_concat_ptr), static_cast<CACHE_T*>(k_cache_ptr), q_seq_len, attn_scale, block_table_ptr,
      context_lens_ptr, tile_scheduler_metadata_ptr, num_splits_ptr, qkv_workspace,
      /*attn_out*/ output_ptr, batch_size, num_heads, kv_lora_rank, qk_rope_head_dim, block_size, k_scale, v_scale,
      max_blocks_per_seq, rank, kv_cache_block_num, stream, out_softmax_lse_ptr);
}

// DCP-disabled path: rotate, write the full batch, then read the full batch. Equivalent to calling
// ApplyMlaDecodeRotary + InvokeMlaKVCacheWrite + InvokeMlaPagedAttentionRead in sequence with the
// same (unrestricted) batch for both the write and the read.
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void InvokeAbsorbMlaPagedAttention(void* hidden_buffer_1, void* output_ptr, void* q_nope_ptr, void* q_pe_ptr,
                                   void* compressed_kv_ptr, void* k_pe_ptr, void** key_cache_ptrs,
                                   void* context_lens_ptr, cudaStream_t stream, void* cache_offsets_ptr, int num_heads,
                                   int qk_rope_head_dim, int kv_lora_rank, int block_size, float k_scale, float v_scale,
                                   int batch_size, void* rotary_embedding_pos, void* rotary_embedding_mask,
                                   int total_tokens, float attn_scale,
                                   std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda>& rotary_embedding_cuda,
                                   void* tile_scheduler_metadata_ptr, void* num_splits_ptr, int rank, void* k_cache_ptr,
                                   int32_t* block_table_ptr, int64_t kv_cache_block_num, int max_blocks_per_seq,
                                   int q_seq_len) {
  ApplyMlaDecodeRotary<SCALAR_T>(q_pe_ptr, k_pe_ptr, rotary_embedding_pos, rotary_embedding_mask, total_tokens, stream,
                                 rotary_embedding_cuda);
  InvokeMlaKVCacheWrite<SCALAR_T, CACHE_T, KV_DTYPE>(compressed_kv_ptr, k_pe_ptr, key_cache_ptrs, context_lens_ptr,
                                                     cache_offsets_ptr, block_size, batch_size, q_seq_len, kv_lora_rank,
                                                     qk_rope_head_dim, k_scale, stream);
  InvokeMlaPagedAttentionRead<SCALAR_T, CACHE_T, KV_DTYPE>(
      hidden_buffer_1, output_ptr, q_nope_ptr, q_pe_ptr, context_lens_ptr, stream, num_heads, qk_rope_head_dim,
      kv_lora_rank, block_size, k_scale, v_scale, batch_size, total_tokens, attn_scale, tile_scheduler_metadata_ptr,
      num_splits_ptr, rank, k_cache_ptr, block_table_ptr, kv_cache_block_num, max_blocks_per_seq, q_seq_len);
}

#define RUN_ABSORB_MLA_PAGED_ATTENTION(SCALAR_T, CACHE_T, KV_DTYPE)                                                    \
  template void InvokeAbsorbMlaPagedAttention<SCALAR_T, CACHE_T, KV_DTYPE>(                                            \
      void* hidden_buffer_1, void* output_ptr, void* q_nope_ptr, void* q_pe_ptr, void* compressed_kv_ptr,              \
      void* k_pe_ptr, void** key_cache_ptrs, void* context_lens_ptr, cudaStream_t stream, void* cache_offsets_ptr,     \
      int num_heads, int qk_rope_head_dim, int kv_lora_rank, int block_size, float k_scale, float v_scale,             \
      int batch_size, void* rotary_embedding_pos, void* rotary_embedding_mask, int total_tokens, float attn_scale,     \
      std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda>& rotary_embedding_cuda,                                  \
      void* tile_scheduler_metadata_ptr, void* num_splits_ptr, int rank, void* k_cache_ptr, int32_t* block_table_ptr,  \
      int64_t kv_cache_block_num, int max_blocks_per_seq, int q_seq_len);                                              \
  template void InvokeMlaKVCacheWrite<SCALAR_T, CACHE_T, KV_DTYPE>(                                                    \
      void* compressed_kv_ptr, void* k_pe_ptr, void** key_cache_ptrs, void* context_lens_ptr, void* cache_offsets_ptr, \
      int block_size, int batch_size, int q_seq_len, int kv_lora_rank, int qk_rope_head_dim, float k_scale,            \
      cudaStream_t stream);                                                                                            \
  template void InvokeMlaPagedAttentionRead<SCALAR_T, CACHE_T, KV_DTYPE>(                                              \
      void* hidden_buffer_1, void* output_ptr, void* q_nope_ptr, void* q_pe_ptr, void* context_lens_ptr,               \
      cudaStream_t stream, int num_heads, int qk_rope_head_dim, int kv_lora_rank, int block_size, float k_scale,       \
      float v_scale, int batch_size, int total_tokens, float attn_scale, void* tile_scheduler_metadata_ptr,            \
      void* num_splits_ptr, int rank, void* k_cache_ptr, int32_t* block_table_ptr, int64_t kv_cache_block_num,         \
      int max_blocks_per_seq, int q_seq_len, float* out_softmax_lse_ptr, void* scratch_base)
RUN_ABSORB_MLA_PAGED_ATTENTION(float, float, llm_kernels::utils::KVCacheType::kAuto);
RUN_ABSORB_MLA_PAGED_ATTENTION(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
RUN_ABSORB_MLA_PAGED_ATTENTION(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
RUN_ABSORB_MLA_PAGED_ATTENTION(half, half, llm_kernels::utils::KVCacheType::kAuto);
RUN_ABSORB_MLA_PAGED_ATTENTION(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
RUN_ABSORB_MLA_PAGED_ATTENTION(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
RUN_ABSORB_MLA_PAGED_ATTENTION(__nv_bfloat16, __nv_bfloat16, llm_kernels::utils::KVCacheType::kAuto);
#if defined(ENABLE_FP8)
RUN_ABSORB_MLA_PAGED_ATTENTION(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
RUN_ABSORB_MLA_PAGED_ATTENTION(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
#endif
#undef RUN_ABSORB_MLA_PAGED_ATTENTION

#define RUN_MLA_DECODE_ROTARY(SCALAR_T)                                                                          \
  template void ApplyMlaDecodeRotary<SCALAR_T>(                                                                  \
      void* q_pe_ptr, void* k_pe_ptr, void* rotary_embedding_pos, void* rotary_embedding_mask, int total_tokens, \
      cudaStream_t stream, std::optional<llm_kernels::nvidia::RotaryEmbeddingCuda>& rotary_embedding_cuda)
RUN_MLA_DECODE_ROTARY(float);
RUN_MLA_DECODE_ROTARY(half);
RUN_MLA_DECODE_ROTARY(__nv_bfloat16);
#undef RUN_MLA_DECODE_ROTARY

void SetMlaMetadataKernelAttribute(const int max_batch_size, cudaStream_t stream) {
  llm_kernels::nvidia::SetFlashMlaAttribute(max_batch_size, stream);
}

Status PagedMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                    std::shared_ptr<Context> context, int rank) {
  AttentionLayer::Init(parameters, runtime_config, context, rank);

  // FlashMLA is SM90a-only; other archs compile empty bodies. Fail at init, not per-token.
  if (!llm_kernels::nvidia::IsFlashMlaSupported()) {
    KLLM_THROW(
        "MLA paged decode requires the FlashMLA kernels, which are only built for SM90a (Hopper). This build does not "
        "contain them, so running an MLA model (e.g. DeepSeek-V2/V3) on this GPU would silently produce garbage "
        "output. This is not a configuration error -- the kernels do not exist for this architecture.");
  }

  // index 25 is max_batch_size in PagedMlaAttention, disgusting code, be careful.
  const size_t max_batch_size = std::any_cast<const size_t>(parameters[25]);
  SetMlaMetadataKernelAttribute(max_batch_size, context->device->GetPrimaryComputeStream().Get());

  // DCP scratch (see ForwardT); allocate only when DCP is active. The expanded-head buffers are
  // ~25 MiB/layer, i.e. ~680 MiB across a 27-layer V2 model when reserved unconditionally (they
  // stay unused at dcp_size == 1). Mirror PagedSparseMlaAttentionLayer::Init's dcp_size_ > 1 guard.
  const size_t dcp_size = runtime_config.parallel_basic_config.dcp_size;
  dcp_size_ = static_cast<int>(dcp_size);
  if (dcp_size_ > 1) {
    dcp_gather_layer_ = std::make_shared<GatherFirstDimLayer>();
    dcp_gather_layer_->Init({}, runtime_config, context, rank);
    dcp_compacted_compressed_kv_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_, {max_batch_size, this->kv_lora_rank_});
    dcp_compacted_k_pe_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_, {max_batch_size, this->qk_rope_head_dim_});

    // DCP expands the head count it feeds FlashMLA to the whole group's head set (this rank's
    // num_heads_ * dcp_size), so every head-dependent buffer below is sized against that, not
    // num_heads_.
    const size_t expanded_heads = static_cast<size_t>(this->num_heads_) * dcp_size;
    dcp_gathered_q_nope_ = Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
                                  {max_batch_size, expanded_heads, this->kv_lora_rank_});
    dcp_gathered_q_pe_ = Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
                                {max_batch_size, expanded_heads, this->qk_rope_head_dim_});
    dcp_expanded_output_ = Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
                                  {max_batch_size, expanded_heads, this->kv_lora_rank_});
    dcp_local_lse_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, {max_batch_size, expanded_heads});

    // FlashMLA's workspace demand grows with num_heads (ApplyWorkspaceBuffer), so size this for the
    // expanded head count. Mirrors InvokeFlashMla's own layout exactly: softmax_lse, then
    // softmax_lse_accum over total_num_splits = batch_size + num_sm_parts, then out_accum over the
    // same split count times head_size_v, each 1024-byte aligned.
    {
      llm_kernels::nvidia::FlashMlaWorkspaceMap workspace_param;
      // decode: q_seq_per_hk = seqlen_q(1) * num_heads_per_hk(num_heads_k == 1) == expanded_heads.
      llm_kernels::nvidia::GetNumSmParts(workspace_param, static_cast<int>(expanded_heads), /*num_heads_k*/ 1, rank);
      const size_t total_num_splits = max_batch_size + static_cast<size_t>(workspace_param.num_sm_parts);
      const size_t head_size_v = this->kv_lora_rank_;
      auto align_1k = [](size_t bytes) { return (bytes + 1023) & ~static_cast<size_t>(1023); };
      const size_t workspace_bytes = align_1k(sizeof(float) * max_batch_size * expanded_heads) +
                                     align_1k(sizeof(float) * total_num_splits * expanded_heads) +
                                     align_1k(sizeof(float) * total_num_splits * expanded_heads * head_size_v) +
                                     1024;  // +1024 for alignment
      dcp_mla_workspace_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_UINT8, {workspace_bytes});
    }
  }

  return Status();
}

Status PagedMlaAttentionLayer::Forward(const PagedMlaAttentionInputs& inputs, Tensor* output) {
  DISPATCH_BY_DTYPE_AND_KVTYPE(inter_data_type_, kv_cache_dtype_, ForwardT, inputs, output);
}

/*
kv_list  [layers_num * (total_blocks * 2)]
|              layer1               |
| bs1 |     bs2   | bs1 |     bs2   |
|k|k|k|k|k|k|k|k|k|v|v|v|v|v|v|v|v|v|
每个k,v代表一个指针,存储的数据个数为一个block块能存的token个数
需要在model中将block按kv分开存储指针，方便后续计算
*/
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status PagedMlaAttentionLayer::ForwardT(const PagedMlaAttentionInputs& inputs, Tensor* output) {
  const Tensor& hidden_buffer_1 = *inputs.hidden_buffer_1;
  const Tensor& kv_seq_len = *inputs.kv_seq_len;
  const Tensor& kv_list = *inputs.kv_list;
  const Tensor& cache_offset = *inputs.cache_offset;
  const Tensor& rotary_embedding_pos = *inputs.rotary_embedding_pos;
  const Tensor& rotary_embedding_mask = *inputs.rotary_embedding_mask;
  const Tensor& layer_kv_cache = *inputs.layer_kv_cache;
  const Tensor& block_table = *inputs.block_table;
  const Tensor& q_nope_tensor = *inputs.q_nope;
  const Tensor& q_pe_tensor = *inputs.q_pe;
  const Tensor& compressed_kv_tensor = *inputs.compressed_kv;
  const Tensor& k_pe_tensor = *inputs.k_pe;
  const Tensor& tile_scheduler_metadata_tensor = *inputs.tile_scheduler_metadata;
  const Tensor& num_splits_tensor = *inputs.num_splits;

  const size_t batch_size = kv_seq_len.shape[0];
  const size_t total_tokens = k_pe_tensor.shape[0];
  const size_t q_seq_len = total_tokens / batch_size;

  void** const k_list = kv_list.GetPtr<void*>() + this->layer_index_ * kv_list.shape[1];
  const int64_t kv_cache_block_num = *(layer_kv_cache.GetPtr<int64_t>());
  void* const k_cache_ptr = layer_kv_cache.GetPtr<void*>()[1 + this->layer_index_ * 2];  // block中每层layer的起始地址
  int32_t* const block_table_ptr = block_table.GetPtr<int32_t>();  // block id，加上k_cache_ptr后就是对应的cache block
  const int max_blocks_per_seq = block_table.shape[1];             // shape: [bs, max_num_blocks_per_query]

  cudaStream_t stream = this->context_->device->GetPrimaryComputeStream().Get();

  if (inputs.dcp_size <= 1) {
    InvokeAbsorbMlaPagedAttention<SCALAR_T, CACHE_T, KV_DTYPE>(
        hidden_buffer_1.GetPtr<void>(), output->GetPtr<void>(), q_nope_tensor.GetPtr<void>(),
        q_pe_tensor.GetPtr<void>(), compressed_kv_tensor.GetPtr<void>(), k_pe_tensor.GetPtr<void>(), k_list,
        kv_seq_len.GetPtr<void>(), stream, cache_offset.GetPtr<void>(), this->num_heads_, this->qk_rope_head_dim_,
        this->kv_lora_rank_, this->block_token_num_, this->k_scale_, this->v_scale_, batch_size,
        rotary_embedding_pos.GetPtr<void>(), rotary_embedding_mask.GetPtr<void>(), total_tokens, this->attn_scale_,
        this->rotary_embedding_cuda_, tile_scheduler_metadata_tensor.GetPtr<void>(), num_splits_tensor.GetPtr<void>(),
        this->rank_, k_cache_ptr, block_table_ptr, kv_cache_block_num, max_blocks_per_seq, q_seq_len);
  } else {
    // DCP: rotate the full batch, write only the rows this rank owns this step (gathered via
    // dcp_write_row_indices into the compacted scratch), then run the read over the whole DCP
    // group's head set against this rank's own KV shard, and merge across ranks. kv_seq_len already
    // holds this rank's local dense KV length for every row (see ComputeDcpLocalDenseLen in
    // paged_attention_meta_builder.cpp), so the read needs no filtering.
    KLLM_CHECK_WITH_INFO(q_seq_len == 1, "DCP does not support multi-token (MTP/speculative) decode steps yet");
    ApplyMlaDecodeRotary<SCALAR_T>(q_pe_tensor.GetPtr<void>(), k_pe_tensor.GetPtr<void>(),
                                   rotary_embedding_pos.GetPtr<void>(), rotary_embedding_mask.GetPtr<void>(),
                                   total_tokens, stream, this->rotary_embedding_cuda_);

    const Tensor& write_row_indices = *inputs.dcp_write_row_indices;
    const int write_batch_size = static_cast<int>(write_row_indices.shape[0]);
    if (write_batch_size > 0) {
      Tensor gathered_compressed_kv = dcp_compacted_compressed_kv_;
      Tensor gathered_k_pe = dcp_compacted_k_pe_;
      STATUS_CHECK_RETURN(
          dcp_gather_layer_->Forward(&compressed_kv_tensor, &write_row_indices, &gathered_compressed_kv));
      STATUS_CHECK_RETURN(dcp_gather_layer_->Forward(&k_pe_tensor, &write_row_indices, &gathered_k_pe));

      InvokeMlaKVCacheWrite<SCALAR_T, CACHE_T, KV_DTYPE>(
          gathered_compressed_kv.GetPtr<void>(), gathered_k_pe.GetPtr<void>(), k_list,
          inputs.dcp_write_input_length->GetPtr<void>(), inputs.dcp_write_cache_offset->GetPtr<void>(),
          this->block_token_num_, write_batch_size, q_seq_len, this->kv_lora_rank_, this->qk_rope_head_dim_,
          this->k_scale_, stream);
    }

    KLLM_CHECK_WITH_INFO(inputs.dcp_communicator != nullptr,
                         "PagedMlaAttentionInputs::dcp_communicator must be set when dcp_size > 1");
    const size_t expanded_heads = static_cast<size_t>(this->num_heads_) * static_cast<size_t>(dcp_size_);

    // 1. AllGather this rank's Query across the DCP group (head axis), so the pass below can compute
    //    the whole group's head set from this rank's own KV shard.
    Tensor gathered_q_nope = dcp_gathered_q_nope_;
    Tensor gathered_q_pe = dcp_gathered_q_pe_;
    gathered_q_nope.shape = {total_tokens, expanded_heads, static_cast<size_t>(this->kv_lora_rank_)};
    gathered_q_pe.shape = {total_tokens, expanded_heads, static_cast<size_t>(this->qk_rope_head_dim_)};
    STATUS_CHECK_RETURN(inputs.dcp_communicator->GatherQueryForDcp(
        const_cast<Tensor&>(q_nope_tensor), const_cast<Tensor&>(q_pe_tensor), gathered_q_nope, gathered_q_pe,
        total_tokens, static_cast<size_t>(this->num_heads_), static_cast<size_t>(this->kv_lora_rank_),
        static_cast<size_t>(this->qk_rope_head_dim_)));

    // 2. Partial attention over the expanded head set against this rank's KV shard. Output and LSE
    //    are layer-owned scratch (this pass's head count exceeds what the shared buffers fit).
    Tensor expanded_output = dcp_expanded_output_;
    expanded_output.shape = {total_tokens, expanded_heads, static_cast<size_t>(this->kv_lora_rank_)};
    Tensor expanded_lse = dcp_local_lse_;
    expanded_lse.shape = {static_cast<size_t>(batch_size), expanded_heads};
    // The DCP wakeup for the query AllGather's result and the write above must both be visible before
    // FlashMLA reads them; the communicator's own stream ordering handles the collective, and this
    // read is issued on the same stream the layer already uses for the non-DCP path.
    InvokeMlaPagedAttentionRead<SCALAR_T, CACHE_T, KV_DTYPE>(
        nullptr, expanded_output.GetPtr<void>(), gathered_q_nope.GetPtr<void>(), gathered_q_pe.GetPtr<void>(),
        kv_seq_len.GetPtr<void>(), stream, static_cast<int>(expanded_heads), this->qk_rope_head_dim_,
        this->kv_lora_rank_, this->block_token_num_, this->k_scale_, this->v_scale_, batch_size, total_tokens,
        this->attn_scale_,
        (inputs.dcp_tile_scheduler_metadata != nullptr) ? inputs.dcp_tile_scheduler_metadata->GetPtr<void>()
                                                        : tile_scheduler_metadata_tensor.GetPtr<void>(),
        num_splits_tensor.GetPtr<void>(), this->rank_, k_cache_ptr, block_table_ptr, kv_cache_block_num,
        max_blocks_per_seq, q_seq_len, expanded_lse.GetPtr<float>(), dcp_mla_workspace_.GetPtr<void>());

    // 3. AllGather the (small) LSE, rescale, and ReduceScatter along the head axis back to this
    //    rank's own heads -- the result is exactly what a non-DCP run's O_PROJ would have consumed.
    STATUS_CHECK_RETURN(inputs.dcp_communicator->CombineDcpAttention(expanded_output, expanded_lse, *output,
                                                                     static_cast<size_t>(batch_size), expanded_heads,
                                                                     static_cast<size_t>(this->kv_lora_rank_)));
  }

  // Correctly set the shape for the following bmm
  output->shape = {total_tokens, static_cast<size_t>(num_heads_), static_cast<size_t>(kv_lora_rank_)};
  return Status();
}

}  // namespace ksana_llm
