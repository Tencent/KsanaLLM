/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/flash_dsv4_attention_layer.h"

#include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v4/rope.h"
#include "csrc/kernels/nvidia/others/vllm/main/deepseek_v4/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.h"
#include "device/nvidia/cuda_utils.h"
#include "device/nvidia/nccl_utils.h"
#include "layers/nvidia/dcp_topk_merge.h"
#include "models/communicator/dcp_communicator.h"
#include "utils/logger.h"

namespace ksana_llm {

Status FlashDsv4AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context, int rank) {
  max_token_num_ = runtime_config.max_step_token_num;
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));

  KLLM_CHECK_WITH_INFO(num_kv_heads_ == 1, "FlashDsv4AttentionLayer expects num_kv_heads == 1");

  // InvokeFusedQNormRopeKVInsert's q_out scratch is 64 heads wide under BOTH KV dtypes and requires
  // num_heads_q <= 64; check here so every path (incl. ForwardAttendOnlyT's kFp8E4M3 branch) is guarded.
  constexpr int kMinNumHeads = 64;
  KLLM_CHECK_WITH_INFO(num_heads_ <= kMinNumHeads, "num_heads of dsv4 must be <= 64");

  // Compute page_bits = ctz(block_token_num / compress_ratio)
  KLLM_CHECK(block_token_num_ > 0 && (block_token_num_ & (block_token_num_ - 1)) == 0);
  page_bits_ = __builtin_ctz(block_token_num_);
  KLLM_CHECK_WITH_INFO(page_bits_ == 1 || page_bits_ == 6 || page_bits_ == 8,
                       "FlashDsv4AttentionLayer expects page_bits in {1, 6, 8}");
  const uint32_t compress_ratio = std::any_cast<const uint32_t>(parameters.back());
  KLLM_CHECK(compress_ratio == 0 || compress_ratio == 1u || compress_ratio == 2u || compress_ratio == 4u ||
             compress_ratio == 128u);
  compressed_block_token_num_ = static_cast<uint32_t>(block_token_num_) / (compress_ratio == 0 ? 1u : compress_ratio);
  KLLM_CHECK(compressed_block_token_num_ > 0 && (compressed_block_token_num_ & (compressed_block_token_num_ - 1)) == 0);

  dcp_size_ = static_cast<int>(runtime_config.parallel_basic_config.dcp_size);
  if (dcp_size_ > 1) {
    constexpr int kMinNumHeadsLocal = 64;
    constexpr size_t kMaxIndexTopk = 2048;
    const size_t expanded_heads = static_cast<size_t>(this->num_heads_) * static_cast<size_t>(dcp_size_);
    // parameters[25] is max_batch_size (same layout as PagedDsv4AttentionLayer). These DCP scratch
    // buffers are sized by max_batch_size, not max_step_token_num/max_token_num_ -- a flash call's
    // token_num can far exceed max_batch_size (many tokens per request), so ForwardT's DCP branch
    // runs in max_batch_size-sized chunks reusing this same small scratch; see dcp_max_batch_'s doc
    // comment in the header for why.
    dcp_max_batch_ = std::any_cast<const size_t>(parameters[25]);
    const size_t max_batch = dcp_max_batch_;
    const size_t head_dim = static_cast<size_t>(this->head_size_);
    dcp_local_q_normed_ = Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
                                 {max_batch, static_cast<size_t>(this->num_heads_), head_dim});
    dcp_gathered_q_nope_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_, {max_batch, expanded_heads, head_dim});
    dcp_expanded_output_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_, {max_batch, expanded_heads, head_dim});
    dcp_local_indices_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {max_batch, kMaxIndexTopk});
    dcp_topk_length_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {max_batch});
    const size_t safe_heads = std::max(expanded_heads, static_cast<size_t>(kMinNumHeadsLocal));
    dcp_sparse_q_scratch_bytes_ = 2 * max_batch * safe_heads * head_dim * sizeof(float);
    // Flash's DCP chunking loop calls InvokeFlashSparseMlaWithKVCache with batch_size=1,
    // seqlen_q=chunk_size (<= max_batch) -- NOT batch_size=chunk_size, seqlen_q=1 like
    // PagedDsv4AttentionLayer's per-decode-row model. batch_size MUST stay 1: the kernel's
    // kcache_batch_stride (see flash_sparse_mla.cu's SparseAttnDecodeParams construction) offsets
    // the KV cache pool by batch index, but every token in one Flash call's chunk shares the SAME
    // physical SWA/extra KV region (one real request, or requests already localized through
    // block_table/dcp_batch_indices) -- treating each token as its own batch row (as a first
    // attempt did) made every token past the first read KV from an unrelated, nonexistent batch
    // slot.
    //
    // num_sm_parts safety cap: flash_sparse_mla.cu recomputes impl_meta.num_sm_parts from the
    // ACTUAL seqlen_q passed at Forward time (any chunk_size <= max_batch, including a final
    // partial chunk), not from a single Init-time sample -- GetNumSmParts(expanded_heads,
    // max_batch) here is only one data point and get_meta's relationship between seqlen_q and
    // num_sm_parts is not known to be monotonic (smaller seqlen_q can mean MORE SM partitions, to
    // keep the GPU saturated on a smaller unit of work). A prior version trusted max_batch's value
    // exactly and under-allocated dcp_tile_scheduler_metadata_/dcp_num_splits_/the lse_accum/
    // o_accum scratch below for a smaller chunk_size's larger num_sm_parts, corrupting unrelated
    // GPU memory (surfaced many kernels later as "illegal memory access" on an unrelated
    // nccl_all_reduce_sum_layer stream sync). Over-allocate to a generous, hardware-agnostic cap
    // instead of trusting the single sample.
    const int num_sm_parts = llm_kernels::nvidia::GetNumSmParts(static_cast<int>(expanded_heads),
                                                                static_cast<int>(max_batch));
    // Sample seqlen_q=1 too: smaller seqlen_q generally means MORE SM partitions (more parallelism
    // squeezed out of less work per partition), so this is a second, larger-or-equal data point
    // bracketing the range of chunk_size this layer is ever called with (1..max_batch) -- a tighter,
    // better-grounded bound than an arbitrary hardware-agnostic constant (a flat 256 blew up this
    // workspace enough per-layer, times ~20 C4 layers, to exhaust the block pool at engine init).
    const int num_sm_parts_seqlen1 = llm_kernels::nvidia::GetNumSmParts(static_cast<int>(expanded_heads), 1);
    const int safe_num_sm_parts = std::max(num_sm_parts, num_sm_parts_seqlen1);
    const size_t total_num_splits = 1 + static_cast<size_t>(safe_num_sm_parts);  // batch_size is always 1
    auto align64 = [](size_t n) { return (n + 63) & ~static_cast<size_t>(63); };
    const size_t kernel_internal_bytes = align64(max_batch * safe_heads) * sizeof(float) +
                                         align64(total_num_splits * max_batch * safe_heads) * sizeof(float) +
                                         total_num_splits * max_batch * safe_heads * head_dim * sizeof(float) + 1024;
    dcp_sparse_workspace_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_UINT8,
                                   {dcp_sparse_q_scratch_bytes_ + kernel_internal_bytes});
    const size_t sched_meta_elems =
        static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / static_cast<int>(sizeof(int)));
    dcp_tile_scheduler_metadata_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32,
                                          {static_cast<size_t>(safe_num_sm_parts), sched_meta_elems});
    dcp_num_splits_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {2});  // batch_size(1) + 1
    dcp_expanded_attn_sink_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, {expanded_heads});
    dcp_squeezed_lse_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
                               {max_batch, static_cast<size_t>(kMinNumHeadsLocal)});
  }

  return Status();
}

size_t FlashDsv4AttentionLayer::GetWorkspaceSize() {
  constexpr int kMinNumHeads = 64;
  const size_t num_sms = llm_kernels::utils::GetSMCount();
  const size_t workspace_size = (/*lse*/ max_token_num_ * kMinNumHeads + /*lse_accum*/ num_sms * kMinNumHeads +
                                 /*o_accum*/ num_sms * kMinNumHeads * head_size_) *
                                sizeof(float);
  if (kv_cache_dtype_ == TYPE_FP8_DS_MLA && num_heads_ < kMinNumHeads) {
    // [expanded_q (bf16)] [expanded_out (bf16)] [float workspace]
    const size_t expanded_q_size = max_token_num_ * kMinNumHeads * head_size_ * GetTypeSize(inter_data_type_);
    const size_t expanded_out_size = max_token_num_ * kMinNumHeads * head_size_ * GetTypeSize(inter_data_type_);
    return expanded_q_size + expanded_out_size + workspace_size;
  }
  if (kv_cache_dtype_ == TYPE_FP8_E4M3) {
    // [q_out (fp8)] [float workspace]
    const size_t q_out_size = max_token_num_ * kMinNumHeads * head_size_;  // fp8 = 1 byte/elem
    return q_out_size + workspace_size;
  }
  return workspace_size;
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status FlashDsv4AttentionLayer::ForwardWriteOnlyT(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out) {
  int64_t* rotary_embedding_pos_ptr = inputs.rotary_embedding_pos->GetPtr<int64_t>();
  const Tensor& q_tensor = *inputs.q;
  void* q_ptr = q_tensor.GetPtr<void>();
  void* kv_ptr = inputs.kv->GetPtr<void>();
  const Tensor& layer_swa_kv_cache_ptr_tensor = *inputs.layer_swa_kv_cache;
  int* raw_out_loc_ptr = inputs.raw_out_loc->GetPtr<int>();

  const size_t token_num = q_tensor.shape[0];
  CACHE_T* const kcache_ptr =
      reinterpret_cast<CACHE_T*>(layer_swa_kv_cache_ptr_tensor.GetPtr<void*>()[2 + this->layer_index_]);
  const int64_t swa_block_size = layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[1];

  auto stream = this->context_->device->GetPrimaryComputeStream().Get();

  constexpr int kMinNumHeads = 64;  // q_out scratch is 64 heads wide under both KV dtypes
  KLLM_CHECK_WITH_INFO(this->num_heads_ <= kMinNumHeads, "num_heads of dsv4 must be <= 64");
  // expanded_q_out is caller-owned scratch, sized [token_num, kMinNumHeads, head_size_] -- NOT
  // workspace_buffer_, since ForwardAttendOnlyT (called later, on a different row subset) reuses
  // that for its own scratch and would otherwise clobber this. Must persist between this call and
  // the caller's ScatterToLocal + ForwardAttendOnlyT.
  void* expanded_q_ptr = expanded_q_out->GetPtr<void>();

  KLLM_CHECK_WITH_INFO(this->rotary_embedding_cuda_.has_value(), "rotary_embedding_cuda must be set!");
  llm_kernels::nvidia::InvokeFusedQNormRopeKVInsert<KV_DTYPE>(
      reinterpret_cast<const SCALAR_T*>(q_ptr), reinterpret_cast<const SCALAR_T*>(kv_ptr), expanded_q_ptr, kcache_ptr,
      rotary_embedding_pos_ptr, reinterpret_cast<const SCALAR_T*>(this->rotary_embedding_cuda_->cos_sin_cache_),
      raw_out_loc_ptr, this->layernorm_eps_, token_num, this->num_heads_, swa_block_size, this->page_bits_,
      /*q_head_norm=*/this->use_qk_norm_, stream);

  return Status();
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status FlashDsv4AttentionLayer::ForwardAttendOnlyT(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in,
                                                   Tensor* output) {
  const Tensor& layer_swa_kv_cache_ptr_tensor = *inputs.layer_swa_kv_cache;
  const Tensor& tile_scheduler_metadata_tensor = *inputs.tile_scheduler_metadata;
  int* tile_scheduler_metadata_ptr = tile_scheduler_metadata_tensor.GetPtr<int>();
  int* num_splits_ptr = inputs.num_splits->GetPtr<int>();
  float* attn_sink_ptr = inputs.attn_sink->GetPtr<float>();
  const Tensor& indices_tensor = *inputs.swa_indices;
  int* indices_ptr = indices_tensor.GetPtr<int>();

  SCALAR_T* out_ptr = output->GetPtr<SCALAR_T>();

  const size_t token_num = expanded_q_in.shape[0];
  CACHE_T* const kcache_ptr =
      reinterpret_cast<CACHE_T*>(layer_swa_kv_cache_ptr_tensor.GetPtr<void*>()[2 + this->layer_index_]);
  const int64_t num_blocks = layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[0];
  const int64_t swa_block_size = layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[1];
  const int topk = indices_tensor.shape[1];

  int* extra_indices_ptr = nullptr;
  CACHE_T* extra_kcache_ptr = nullptr;
  int64_t extra_num_blocks = 0;
  int extra_topk = 0;
  int* extra_topk_length_ptr = nullptr;
  if (inputs.layer_extra_kv_cache != nullptr) {
    const Tensor& layer_extra_kv_cache_ptr_tensor = *inputs.layer_extra_kv_cache;
    const Tensor& extra_indices_tensor = *inputs.extra_indices;
    extra_indices_ptr = extra_indices_tensor.GetPtr<int>();
    if (inputs.extra_topk_length != nullptr) {
      extra_topk_length_ptr = inputs.extra_topk_length->GetPtr<int>();
    }
    extra_kcache_ptr =
        reinterpret_cast<CACHE_T*>(layer_extra_kv_cache_ptr_tensor.GetPtr<void*>()[1 + this->layer_index_ * 2]);
    extra_num_blocks = *(layer_extra_kv_cache_ptr_tensor.GetPtr<int64_t>());
    extra_topk = extra_indices_tensor.shape[1];
  }

  auto stream = this->context_->device->GetPrimaryComputeStream().Get();

  constexpr int kMinNumHeads = 64;
  void* expanded_q_ptr = expanded_q_in.GetPtr<void>();
  SCALAR_T* expanded_out_ptr = out_ptr;
  uint8_t* workspace_ptr = workspace_buffer_->GetPtr<uint8_t>();
  // num_heads passed to the attend kernel. MUST mirror ForwardT's identical decision, which keys off
  // KV_DTYPE: only the kFp8DsMla path expands Q to kMinNumHeads (and therefore needs a wide scratch
  // to squeeze from). Under kFp8E4M3 the write kernel emits DENSE fp8 Q at the true num_heads_ width
  // (see fused_deepseek_v4_qnorm_rope_kv_insert_kernel.h's q_out contract: "kFp8E4M3: fp8_e4m3 dense
  // Q"), so the kernel must be told num_heads_ and writes straight into out_ptr at that width --
  // exactly what ForwardT does. Hardcoding kMinNumHeads here (and unconditionally squeezing) made the
  // CP attend disagree with the non-CP fused call for the same inputs on an fp8_e4m3 KV cache: the
  // kernel read a 64-head Q that was never written and wrote 64-wide rows the caller squeezed from
  // the wrong offsets.
  int attend_num_heads = this->num_heads_;
  bool squeeze_from_scratch = false;
  if constexpr (KV_DTYPE != llm_kernels::utils::KVCacheType::kFp8E4M3) {
    // kFp8DsMla: Q was expanded to kMinNumHeads by the write phase.
    //
    // NOTE: this must key off kMinNumHeads, not `num_heads_ < kMinNumHeads`. An earlier version used
    // the latter, which silently took the "no squeeze needed" branch for num_heads_ == 64 while the
    // kernel still wrote 64-wide rows into a buffer the caller had sized for num_heads_ rows -- the
    // row pitch matched but every row past the expected width overran the caller's allocation,
    // yielding NaN in the real model (and reproducible in-process with head_num_per_tp == 64, which
    // is exactly what CP produces: tp/cp == 2/2 == 1, so all 64 heads land on one rank).
    attend_num_heads = kMinNumHeads;
    if (this->num_heads_ > kMinNumHeads) {
      // Rejected at Init (KLLM_CHECK num_heads_ <= kMinNumHeads); unreachable belt-and-braces.
      KLLM_THROW(fmt::format("{}: num_heads_ ({}) must not exceed kMinNumHeads ({})", __PRETTY_FUNCTION__,
                             this->num_heads_, kMinNumHeads));
    }
    if (this->num_heads_ != kMinNumHeads) {
      squeeze_from_scratch = true;
      expanded_out_ptr = reinterpret_cast<SCALAR_T*>(workspace_ptr);
      workspace_ptr += token_num * kMinNumHeads * this->head_size_ * sizeof(SCALAR_T);
    }
  }

  CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<SCALAR_T, CACHE_T, KV_DTYPE>(
      expanded_q_ptr, kcache_ptr, indices_ptr, tile_scheduler_metadata_ptr, num_splits_ptr,
      /*sched_meta_initialized, shape[2] is the init flag*/ tile_scheduler_metadata_tensor.shape[2] != 0,
      /*batch_size*/ 1, token_num, attend_num_heads, this->head_size_, num_blocks, this->block_token_num_,
      /*num_heads_k*/ 1,
      /*kcache_batch_stride*/ static_cast<int>(swa_block_size), topk, this->head_size_, this->attn_scale_, stream,
      reinterpret_cast<float*>(workspace_ptr), expanded_out_ptr,
      /*topk_length_ptr*/ nullptr, attn_sink_ptr, extra_kcache_ptr, extra_indices_ptr, extra_topk_length_ptr,
      extra_num_blocks, this->compressed_block_token_num_, extra_topk,
      /*extra_kcache_batch_stride*/ this->block_size_));
  if (squeeze_from_scratch) {
    const size_t dst_pitch = this->num_heads_ * this->head_size_ * sizeof(SCALAR_T);
    const size_t src_pitch = kMinNumHeads * this->head_size_ * sizeof(SCALAR_T);
    Memcpy2DAsync(out_ptr, dst_pitch, expanded_out_ptr, src_pitch, dst_pitch, token_num, MEMCPY_DEVICE_TO_DEVICE,
                  this->context_->device->GetPrimaryComputeStream());
  }

  // out_ptr [token_num, num_heads, head_dim], apply **inverse** RoPE on [..., -qk_rope_head_dim:]
  SCALAR_T* out_rope_ptr = out_ptr + this->qk_nope_head_dim_;
  llm_kernels::nvidia::fused_qk_rope(
      /*q=*/out_rope_ptr, /*k=*/nullptr,
      /*freqs_cis=*/this->rotary_embedding_cuda_->cos_sin_cache_,
      /*positions=*/inputs.rotary_embedding_pos->GetPtr<int64_t>(),
      /*q_stride_batch=*/static_cast<int64_t>(this->num_heads_ * this->head_size_) * sizeof(SCALAR_T),
      /*k_stride_batch=*/0,
      /*q_stride_head=*/static_cast<int64_t>(this->head_size_) * sizeof(SCALAR_T),
      /*k_stride_head=*/0,
      /*num_q_heads=*/static_cast<uint32_t>(this->num_heads_),
      /*num_k_heads=*/0u,
      /*batch_size=*/static_cast<uint32_t>(token_num), stream, /*inverse=*/true);

  return Status();
}

Status FlashDsv4AttentionLayer::ForwardWriteOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out) {
#define DISPATCH_FLASH_DSV4_WRITE_BY_KVTYPE(dtype, kv_cache_dtype, func, ...)                                 \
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
      DISPATCH_FLASH_DSV4_WRITE_BY_KVTYPE(bfloat16, kv_cache_dtype_, ForwardWriteOnlyT, inputs, expanded_q_out);
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, inter_data_type_));
  }
#undef DISPATCH_FLASH_DSV4_WRITE_BY_KVTYPE
}

Status FlashDsv4AttentionLayer::ForwardAttendOnly(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in,
                                                  Tensor* output) {
#define DISPATCH_FLASH_DSV4_ATTEND_BY_KVTYPE(dtype, kv_cache_dtype, func, ...)                                \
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
      DISPATCH_FLASH_DSV4_ATTEND_BY_KVTYPE(bfloat16, kv_cache_dtype_, ForwardAttendOnlyT, inputs, expanded_q_in,
                                           output);
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, inter_data_type_));
  }
#undef DISPATCH_FLASH_DSV4_ATTEND_BY_KVTYPE
}

Status FlashDsv4AttentionLayer::Forward(const Dsv4AttentionInputs& inputs, Tensor* output) {
// Dispatch by inter_data_type_ and kv_cache_dtype_
#define DISPATCH_FLASH_DSV4_ATTENTION_BY_KVTYPE(dtype, kv_cache_dtype, func, ...)                             \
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
      DISPATCH_FLASH_DSV4_ATTENTION_BY_KVTYPE(bfloat16, kv_cache_dtype_, ForwardT, inputs, output);
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, inter_data_type_));
  }
#undef DISPATCH_FLASH_DSV4_ATTENTION_BY_KVTYPE
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status FlashDsv4AttentionLayer::ForwardT(const Dsv4AttentionInputs& inputs, Tensor* output) {
  int64_t* rotary_embedding_pos_ptr = inputs.rotary_embedding_pos->GetPtr<int64_t>();
  const Tensor& q_tensor = *inputs.q;
  void* q_ptr = q_tensor.GetPtr<void>();
  void* kv_ptr = inputs.kv->GetPtr<void>();
  const Tensor& layer_swa_kv_cache_ptr_tensor = *inputs.layer_swa_kv_cache;
  const Tensor& tile_scheduler_metadata_tensor = *inputs.tile_scheduler_metadata;
  int* tile_scheduler_metadata_ptr = tile_scheduler_metadata_tensor.GetPtr<int>();
  int* num_splits_ptr = inputs.num_splits->GetPtr<int>();
  float* attn_sink_ptr = inputs.attn_sink->GetPtr<float>();
  int* raw_out_loc_ptr = inputs.raw_out_loc->GetPtr<int>();
  const Tensor& indices_tensor = *inputs.swa_indices;
  int* indices_ptr = indices_tensor.GetPtr<int>();

  SCALAR_T* out_ptr = output->GetPtr<SCALAR_T>();

  const size_t token_num = q_tensor.shape[0];
  // layer_swa_kv_cache_ptr_tensor layout:
  //   slot 0       : device_block_num (int64) — SWA pool 总 block 数 (kernel indices 上限校验)
  //   slot 1       : swa_block_size   (int64) — SWA pool 单 block 字节数 (primary stride)
  //   slot 2..2+N-1: 每层 SWA base ptr (void*)
  CACHE_T* const kcache_ptr =
      reinterpret_cast<CACHE_T*>(layer_swa_kv_cache_ptr_tensor.GetPtr<void*>()[2 + this->layer_index_]);
  const int64_t num_blocks = layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[0];
  const int64_t swa_block_size = layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[1];
  const int topk = indices_tensor.shape[1];

  int* extra_indices_ptr = nullptr;
  CACHE_T* extra_kcache_ptr = nullptr;
  int64_t extra_num_blocks = 0;
  int extra_topk = 0;
  int* extra_topk_length_ptr = nullptr;
  // Extra parameters required only when compress_ratio > 0
  if (inputs.layer_extra_kv_cache != nullptr) {
    const Tensor& layer_extra_kv_cache_ptr_tensor = *inputs.layer_extra_kv_cache;
    const Tensor& extra_indices_tensor = *inputs.extra_indices;
    extra_indices_ptr = extra_indices_tensor.GetPtr<int>();
    // extra_topk_length is optional (provided for c128, not for c1/c2/c4)
    if (inputs.extra_topk_length != nullptr) {
      extra_topk_length_ptr = inputs.extra_topk_length->GetPtr<int>();
    }
    extra_kcache_ptr =
        reinterpret_cast<CACHE_T*>(layer_extra_kv_cache_ptr_tensor.GetPtr<void*>()[1 + this->layer_index_ * 2]);
    extra_num_blocks = *(layer_extra_kv_cache_ptr_tensor.GetPtr<int64_t>());
    extra_topk = extra_indices_tensor.shape[1];
  }

  auto stream = this->context_->device->GetPrimaryComputeStream().Get();

  // ── Fused Q-Norm + RoPE + KV Store + Q Expand ────────────────────────────
  constexpr int kMinNumHeads = 64;  // flashmla (fp8_ds_mla) only supports num_heads >= 64
  KLLM_CHECK_WITH_INFO(this->num_heads_ <= kMinNumHeads, "num_heads of dsv4 must be <= 64");
  int num_heads = this->num_heads_;

  uint8_t* workspace_ptr = workspace_buffer_->GetPtr<uint8_t>();
  void* expanded_q_ptr = q_ptr;
  SCALAR_T* expanded_out_ptr = out_ptr;
  if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
    expanded_q_ptr = workspace_ptr;
    const size_t expanded_q_bytes = token_num * kMinNumHeads * this->head_size_;  // fp8 = 1 byte/elem
    workspace_ptr += expanded_q_bytes;
  } else {
    if (this->num_heads_ < kMinNumHeads) {
      num_heads = kMinNumHeads;
      expanded_q_ptr = workspace_ptr;
      const size_t expanded_q_bytes = token_num * kMinNumHeads * this->head_size_ * sizeof(SCALAR_T);
      workspace_ptr += expanded_q_bytes;
      expanded_out_ptr = reinterpret_cast<SCALAR_T*>(workspace_ptr);
      workspace_ptr += expanded_q_bytes;  // expanded_out_bytes == expanded_q_bytes
    }
  }

  KLLM_CHECK_WITH_INFO(this->rotary_embedding_cuda_.has_value(), "rotary_embedding_cuda must be set!");
  llm_kernels::nvidia::InvokeFusedQNormRopeKVInsert<KV_DTYPE>(
      reinterpret_cast<const SCALAR_T*>(q_ptr), reinterpret_cast<const SCALAR_T*>(kv_ptr), expanded_q_ptr, kcache_ptr,
      rotary_embedding_pos_ptr, reinterpret_cast<const SCALAR_T*>(this->rotary_embedding_cuda_->cos_sin_cache_),
      raw_out_loc_ptr, this->layernorm_eps_, token_num, this->num_heads_, swa_block_size, this->page_bits_,
      /*q_head_norm=*/this->use_qk_norm_, stream);

  // Invoke sparse mla kernel to compute the output [token_num, num_heads_q, head_dim]
  // primary stride = swa_block_size (SWA pool); extra stride = main KV block_size_ (compressed KV in main pool)
  if (inputs.dcp_communicator != nullptr) {
    // Mirrors PagedDsv4AttentionLayer's DCP branch exactly, just run in dcp_max_batch_-sized
    // chunks (batch_size=chunk_size, q_seq_len=1 per chunk) instead of once over the whole
    // token_num -- see dcp_max_batch_'s doc comment in the header for why a flash call's token_num
    // (many tokens per request) cannot be passed directly to DcpCommunicator's collectives (sized
    // for max_batch_size) or to this layer's own DCP scratch (same sizing).
    KLLM_CHECK_WITH_INFO(KV_DTYPE != llm_kernels::utils::KVCacheType::kFp8E4M3,
                         "DCP flash/prefill requires an fp8_ds_mla (or bf16) KV cache, not fp8_e4m3");
    const size_t expanded_heads = static_cast<size_t>(this->num_heads_) * static_cast<size_t>(dcp_size_);
    auto* dcp_comm = const_cast<DcpCommunicator*>(inputs.dcp_communicator);
    constexpr size_t kQElementBytes = sizeof(SCALAR_T);
    const size_t local_row_bytes = static_cast<size_t>(this->num_heads_) * this->head_size_ * kQElementBytes;
    const size_t wide_row_bytes = static_cast<size_t>(num_heads) * this->head_size_ * kQElementBytes;
    const size_t out_row_elems = static_cast<size_t>(this->num_heads_) * this->head_size_;
    const int32_t* batch_indices_ptr =
        (inputs.dcp_batch_indices != nullptr && inputs.dcp_batch_indices->GetElementNumber() > 0)
            ? inputs.dcp_batch_indices->GetPtr<int32_t>()
            : nullptr;
    const int dcp_page_bits = __builtin_ctz(static_cast<unsigned>(this->compressed_block_token_num_));

    // Widen this rank's attention-sink weight to the DCP group's head set. Depends only on model
    // weights (token-count-independent), so hoisted outside the chunking loop -- unlike
    // PagedDsv4AttentionLayer, which redoes this every decode step (a separate ForwardT call per
    // step), doing it per-chunk here would repeat the identical AllGather for no reason.
    {
      const NCCLSubComm& dcp_comm_sub = this->context_->device->ext->GetNCCLParam().dcp_comm;
      if (dcp_comm_sub.comm != nullptr && dcp_comm_sub.world_size > 1) {
        NCCL_CHECK(ncclGroupStart());
        ncclResult_t sink_error = ncclAllGather(
            attn_sink_ptr, dcp_expanded_attn_sink_.GetPtr<float>(), static_cast<size_t>(this->num_heads_),
            GetNcclDataType(DataType::TYPE_FP32), dcp_comm_sub.comm, stream);
        if (sink_error != ncclSuccess) {
          return Status(RetCode::RET_INFER_FAILED,
                        fmt::format("DCP attn_sink AllGather NCCL error: {}", ncclGetErrorString(sink_error)));
        }
        NCCL_CHECK(ncclGroupEnd());
      }
    }
    float* effective_sink_ptr =
        (dcp_expanded_attn_sink_.GetElementNumber() > 0 ? dcp_expanded_attn_sink_.GetPtr<float>() : attn_sink_ptr);

    for (size_t chunk_start = 0; chunk_start < token_num; chunk_start += dcp_max_batch_) {
      const size_t chunk_size = std::min(dcp_max_batch_, token_num - chunk_start);

      // Step 0: compact this chunk's Q to the local (per-rank) head width -- GatherQueryForDcp
      // requires row-contiguous [tokens, heads_per_rank * dim], but expanded_q_ptr may be padded
      // to kMinNumHeads (see the expand step above this DCP branch).
      Tensor local_q_2d;
      if (expanded_q_ptr == q_ptr) {
        local_q_2d = q_tensor.GetView(
            {chunk_size, static_cast<size_t>(this->num_heads_), static_cast<size_t>(this->head_size_)},
            chunk_start * static_cast<size_t>(this->num_heads_) * this->head_size_);
      } else {
        local_q_2d = dcp_local_q_normed_.GetView(
            {chunk_size, static_cast<size_t>(this->num_heads_), static_cast<size_t>(this->head_size_)}, 0);
        const uint8_t* chunk_expanded_q =
            reinterpret_cast<const uint8_t*>(expanded_q_ptr) + chunk_start * wide_row_bytes;
        Memcpy2DAsync(local_q_2d.GetPtr<void>(), local_row_bytes, chunk_expanded_q, wide_row_bytes, local_row_bytes,
                      chunk_size, MEMCPY_DEVICE_TO_DEVICE, this->context_->device->GetPrimaryComputeStream());
      }

      // Step 1: AllGather this rank's Q across DCP ranks.
      Tensor gathered_q_nope_view =
          dcp_gathered_q_nope_.GetView({chunk_size, expanded_heads, static_cast<size_t>(this->head_size_)}, 0);
      Tensor dummy_pe_local;
      dummy_pe_local.shape = {0};
      Tensor dummy_pe_gathered;
      dummy_pe_gathered.shape = {0};
      STATUS_CHECK_RETURN(dcp_comm->GatherQueryForDcp(local_q_2d, dummy_pe_local, gathered_q_nope_view,
                                                      dummy_pe_gathered, chunk_size,
                                                      static_cast<size_t>(this->num_heads_),
                                                      static_cast<size_t>(this->head_size_), 0));

      // Step 2: filter this chunk's global DCP positions to this rank's physical cache slots.
      // dcp_batch_indices lets the kernel look up each TOKEN's owning request row in
      // extra_block_table (one row per REQUEST) -- see InvokeFilterDcpTopKToLocalSlots's doc
      // comment and StandardAttentionMeta::dcp_batch_indices.
      int dcp_extra_topk = 0;
      const int32_t* chunk_global_positions = nullptr;
      if (inputs.dcp_extra_global_positions != nullptr && inputs.extra_block_table != nullptr &&
          extra_kcache_ptr != nullptr) {
        dcp_extra_topk = static_cast<int>(inputs.dcp_extra_global_positions->shape[1]);
        KLLM_CHECK_WITH_INFO(static_cast<size_t>(dcp_extra_topk) <= dcp_local_indices_.shape[1],
                             fmt::format("DCP compressed-KV index width {} exceeds dcp_local_indices_ capacity {}",
                                         dcp_extra_topk, dcp_local_indices_.shape[1]));
        chunk_global_positions = inputs.dcp_extra_global_positions->GetPtr<int32_t>() + chunk_start * dcp_extra_topk;
        const int32_t* chunk_batch_indices =
            (batch_indices_ptr != nullptr) ? (batch_indices_ptr + chunk_start) : nullptr;
        // InvokeFilterDcpTopKToLocalSlots only writes the first out_topk_length[row] slots of each
        // row (compacted via atomicAdd, in whatever order threads finish); slots past that are left
        // untouched, i.e. stale leftovers from a previous call. Because batch_size is pinned to 1
        // below (see Init's comment on why), InvokeFlashSparseMlaWithKVCache's extra_topk_length_ptr
        // (shape batch_size, not batch_size*seqlen_q) can no longer carry a per-TOKEN valid count --
        // so every row's unwritten tail must be a real -1 for the kernel's own "-1 = skip" scanning
        // to work, matching the convention the non-DCP path already relies on for its indices.
        //
        // Byte count is chunk_size * dcp_local_indices_.shape[1] (the tensor's real row pitch),
        // not chunk_size * dcp_extra_topk: dcp_local_indices_ is a 2D {max_batch, kMaxIndexTopk}
        // tensor and dcp_extra_topk can be narrower than kMaxIndexTopk, in which case
        // chunk_size*dcp_extra_topk consecutive int32s zero fewer than chunk_size whole rows (see
        // PagedDsv4AttentionLayer's identical fix/comment for the paged-side manifestation of this).
        // Harmless here while chunk_size==1, but kept in sync so this call stays correct if that
        // ever changes.
        cudaMemsetAsync(dcp_local_indices_.GetPtr<int32_t>(), 0xFF,
                        chunk_size * dcp_local_indices_.shape[1] * sizeof(int32_t), stream);
        InvokeFilterDcpTopKToLocalSlots(chunk_global_positions, inputs.extra_block_table->GetPtr<int32_t>(),
                                        dcp_local_indices_.GetPtr<int32_t>(), dcp_topk_length_.GetPtr<int32_t>(),
                                        static_cast<int64_t>(inputs.extra_block_table->shape[1]),
                                        static_cast<int>(chunk_size), dcp_extra_topk, dcp_size_, inputs.dcp_rank,
                                        dcp_page_bits, stream, chunk_batch_indices);
      }

      // Step 3: pad Q/output buffers to kMinNumHeads if expanded_heads < threshold.
      uint8_t* dcp_workspace_ptr = dcp_sparse_workspace_.GetPtr<uint8_t>();
      int dcp_num_heads = static_cast<int>(expanded_heads);
      void* dcp_q_ptr = gathered_q_nope_view.GetPtr<void>();
      SCALAR_T* dcp_out_ptr = dcp_expanded_output_.GetPtr<SCALAR_T>();
      if (expanded_heads < static_cast<size_t>(kMinNumHeads)) {
        dcp_num_heads = kMinNumHeads;
        const size_t padded_q_bytes = chunk_size * kMinNumHeads * this->head_size_ * sizeof(SCALAR_T);
        cudaMemsetAsync(dcp_workspace_ptr, 0, padded_q_bytes, stream);
        Memcpy2DAsync(dcp_workspace_ptr, static_cast<size_t>(kMinNumHeads) * this->head_size_ * sizeof(SCALAR_T),
                      gathered_q_nope_view.GetPtr<void>(), expanded_heads * this->head_size_ * sizeof(SCALAR_T),
                      expanded_heads * this->head_size_ * sizeof(SCALAR_T), chunk_size, MEMCPY_DEVICE_TO_DEVICE,
                      this->context_->device->GetPrimaryComputeStream());
        dcp_q_ptr = dcp_workspace_ptr;
        dcp_out_ptr = reinterpret_cast<SCALAR_T*>(dcp_workspace_ptr + dcp_sparse_q_scratch_bytes_ / 2);
      }
      float* dcp_kernel_workspace = reinterpret_cast<float*>(dcp_workspace_ptr + dcp_sparse_q_scratch_bytes_);

      // Step 4: run sparse MLA with DCP-filtered indices. batch_size=1, seqlen_q=chunk_size (NOT
      // batch_size=chunk_size, seqlen_q=1): InvokeFlashSparseMlaWithKVCache's kcache_batch_stride
      // offsets kcache_ptr/extra_kcache_ptr by batch index (see flash_sparse_mla.cu's
      // SparseAttnDecodeParams), but every token in this chunk shares the SAME physical SWA/extra
      // KV region (already localized per-request via block_table/dcp_batch_indices), not one
      // region per token -- an earlier version that used batch_size=chunk_size made every token
      // past the first in a chunk read KV from a nonexistent, unrelated batch slot, corrupting
      // that token's hidden state (which then propagated into this and later layers' own KV
      // writes, surfacing as decode-time garbage even though the very first token looked fine).
      // indices_ptr/raw_out_loc_ptr are [token_num, ...] row-major over the WHOLE flash call,
      // unlike kcache_ptr/attn_sink/the DCP scratch below -- each chunk must offset into its own
      // rows or every chunk past the first silently reads chunk 0's SWA candidates.
      //
      // attn_sink is intentionally NOT passed here (nullptr), unlike the non-DCP branch below:
      // this per-rank call only attends over this rank's own round-robin KV shard, so its local
      // lse/output must stay the RAW, sink-uncorrected values CombineDcpAttention's
      // DcpAttentionRescaleKernel expects (see that kernel's doc comment in
      // dcp_attention_combine.cu). Passing effective_sink_ptr in here instead would fold a full
      // copy of the sink correction into every one of the dcp_size ranks' local outputs
      // independently (each using that rank's own local lse rather than the true cross-rank global
      // lse), so the combine below would count the sink's probability mass dcp_size times over
      // instead of once. The actual sink correction is applied once in CombineDcpAttention below,
      // against the true global lse (effective_sink_ptr is passed there, not here).
      CACHE_T* dcp_eff_extra_kcache = (dcp_extra_topk > 0) ? extra_kcache_ptr : nullptr;
      int64_t dcp_eff_extra_num_blocks = (dcp_extra_topk > 0) ? extra_num_blocks : 0;
      int* chunk_indices_ptr = indices_ptr + chunk_start * topk;
      CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<SCALAR_T, CACHE_T, KV_DTYPE>(
          dcp_q_ptr, kcache_ptr, chunk_indices_ptr, dcp_tile_scheduler_metadata_.GetPtr<int>(),
          dcp_num_splits_.GetPtr<int>(),
          /*sched_meta_initialized=*/false, /*batch_size=*/1, /*seqlen_q=*/static_cast<int>(chunk_size),
          dcp_num_heads, this->head_size_, num_blocks, this->block_token_num_,
          /*num_heads_k*/ 1, static_cast<int>(swa_block_size), topk, this->head_size_, this->attn_scale_, stream,
          dcp_kernel_workspace, dcp_out_ptr,
          /*topk_length_ptr*/ nullptr, /*attn_sink_ptr*/ nullptr, dcp_eff_extra_kcache,
          (dcp_eff_extra_kcache != nullptr ? dcp_local_indices_.GetPtr<int>() : nullptr),
          // extra_topk_length_ptr: shape is batch_size (not batch_size*seqlen_q), so with
          // batch_size pinned to 1 it cannot carry a per-TOKEN valid count -- always nullptr here;
          // the memset above Step 2's InvokeFilterDcpTopKToLocalSlots call makes every unwritten
          // dcp_local_indices_ slot a real -1, which the kernel's own index scan already treats as
          // "skip" (the same convention the non-DCP branch below relies on for its indices).
          /*extra_topk_length_ptr=*/nullptr, dcp_eff_extra_num_blocks, this->compressed_block_token_num_,
          dcp_extra_topk,
          /*extra_kcache_batch_stride*/ this->block_size_));

      // Step 5: squeeze output back from kMinNumHeads to expanded_heads (if padded).
      SCALAR_T* final_dcp_out_ptr = dcp_expanded_output_.GetPtr<SCALAR_T>();
      float* final_lse_ptr = dcp_kernel_workspace;
      if (expanded_heads < static_cast<size_t>(kMinNumHeads)) {
        Memcpy2DAsync(final_dcp_out_ptr, expanded_heads * this->head_size_ * sizeof(SCALAR_T), dcp_out_ptr,
                      static_cast<size_t>(kMinNumHeads) * this->head_size_ * sizeof(SCALAR_T),
                      expanded_heads * this->head_size_ * sizeof(SCALAR_T), chunk_size, MEMCPY_DEVICE_TO_DEVICE,
                      this->context_->device->GetPrimaryComputeStream());
        final_lse_ptr = dcp_squeezed_lse_.GetPtr<float>();
        Memcpy2DAsync(final_lse_ptr, expanded_heads * sizeof(float), dcp_kernel_workspace,
                      static_cast<size_t>(kMinNumHeads) * sizeof(float), expanded_heads * sizeof(float), chunk_size,
                      MEMCPY_DEVICE_TO_DEVICE, this->context_->device->GetPrimaryComputeStream());
      }

      // Step 6: AllGather LSE + ReduceScatter output across DCP ranks, written straight into this
      // chunk's slice of *output at the TRUE (non-expanded) head width -- no separate squeeze step
      // needed afterward, unlike the non-DCP branch below.
      Tensor dcp_expanded_output_view = dcp_expanded_output_;
      dcp_expanded_output_view.shape = {chunk_size, expanded_heads, static_cast<size_t>(this->head_size_)};
      Tensor dcp_lse_view(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, {chunk_size, expanded_heads},
                          static_cast<void*>(final_lse_ptr));
      Tensor output_chunk = output->GetView({chunk_size, out_row_elems}, chunk_start * out_row_elems);
      STATUS_CHECK_RETURN(dcp_comm->CombineDcpAttention(dcp_expanded_output_view, dcp_lse_view, output_chunk,
                                                        chunk_size, expanded_heads,
                                                        static_cast<size_t>(this->head_size_), effective_sink_ptr));
    }
  } else {
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<SCALAR_T, CACHE_T, KV_DTYPE>(
        expanded_q_ptr, kcache_ptr, indices_ptr, tile_scheduler_metadata_ptr, num_splits_ptr,
        /*sched_meta_initialized, shape[2] is the init flag*/ tile_scheduler_metadata_tensor.shape[2] != 0,
        /*batch_size*/ 1, token_num, num_heads, this->head_size_, num_blocks, this->block_token_num_,
        /*num_heads_k*/ 1,
        /*kcache_batch_stride*/ static_cast<int>(swa_block_size), topk, this->head_size_, this->attn_scale_, stream,
        reinterpret_cast<float*>(workspace_ptr), expanded_out_ptr,
        /*topk_length_ptr*/ nullptr, attn_sink_ptr, extra_kcache_ptr, extra_indices_ptr, extra_topk_length_ptr,
        extra_num_blocks, this->compressed_block_token_num_, extra_topk,
        /*extra_kcache_batch_stride*/ this->block_size_));
    if constexpr (KV_DTYPE != llm_kernels::utils::KVCacheType::kFp8E4M3) {
      if (this->num_heads_ < kMinNumHeads) {
        const size_t dst_pitch = this->num_heads_ * this->head_size_ * sizeof(SCALAR_T);
        const size_t src_pitch = kMinNumHeads * this->head_size_ * sizeof(SCALAR_T);
        // Squeeze expanded_out_ptr to out_ptr
        Memcpy2DAsync(out_ptr, dst_pitch, expanded_out_ptr, src_pitch, dst_pitch, token_num, MEMCPY_DEVICE_TO_DEVICE,
                      this->context_->device->GetPrimaryComputeStream());
      }
    }
  }

  // out_ptr [token_num, num_heads, head_dim], apply **inverse** RoPE on [..., -qk_rope_head_dim:]
  SCALAR_T* out_rope_ptr = out_ptr + this->qk_nope_head_dim_;
  llm_kernels::nvidia::fused_qk_rope(
      /*q=*/out_rope_ptr, /*k=*/nullptr,
      /*freqs_cis=*/this->rotary_embedding_cuda_->cos_sin_cache_,
      /*positions=*/rotary_embedding_pos_ptr,
      /*q_stride_batch=*/static_cast<int64_t>(this->num_heads_ * this->head_size_) * sizeof(SCALAR_T),
      /*k_stride_batch=*/0,
      /*q_stride_head=*/static_cast<int64_t>(this->head_size_) * sizeof(SCALAR_T),
      /*k_stride_head=*/0,
      /*num_q_heads=*/static_cast<uint32_t>(this->num_heads_),
      /*num_k_heads=*/0u,
      /*batch_size=*/static_cast<uint32_t>(token_num), stream, /*inverse=*/true);

  return Status();
}

}  // namespace ksana_llm
