/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/paged_dsv4_attention_layer.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <vector>

#include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v4/rope.h"
#include "csrc/kernels/nvidia/others/vllm/main/deepseek_v4/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.h"
#include "device/nvidia/cuda_utils.h"
#include "device/nvidia/nccl_utils.h"
#include "layers/nvidia/dcp_topk_merge.h"
#include "models/communicator/dcp_communicator.h"
#include "utils/logger.h"

namespace ksana_llm {

Status PagedDsv4AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));

  KLLM_CHECK_WITH_INFO(num_kv_heads_ == 1, "PagedDsv4AttentionLayer expects num_kv_heads == 1");

  // Compute page_bits = ctz(block_token_num / compress_ratio)
  KLLM_CHECK(block_token_num_ > 0 && (block_token_num_ & (block_token_num_ - 1)) == 0);
  page_bits_ = __builtin_ctz(block_token_num_);
  KLLM_CHECK_WITH_INFO(page_bits_ == 1 || page_bits_ == 6 || page_bits_ == 8,
                       "PagedDsv4AttentionLayer expects page_bits in {1, 6, 8}");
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
    // parameters[25] is max_batch_size (same layout as PagedSparseMlaAttentionLayer)
    const size_t max_batch = std::any_cast<const size_t>(parameters[25]);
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
    // Must be sized from safe_heads, not expanded_heads: ForwardT pads dcp_num_heads up to
    // kMinNumHeads whenever expanded_heads is smaller (see Step 3), and the kernel derives its own
    // num_sm_parts from that padded head count. Sizing the tile-scheduler metadata / workspace /
    // num_splits scratch from the smaller un-padded count would under-allocate for every
    // expanded_heads < 64 configuration, and the sched-meta kernel would then write past the end of
    // these buffers. expanded_heads == 64 (e.g. tp=2/dcp=2) makes the two identical, which is why
    // this only bites at other parallel configurations.
    const int num_sm_parts = llm_kernels::nvidia::GetNumSmParts(static_cast<int>(safe_heads), 1);
    const size_t total_num_splits = max_batch + static_cast<size_t>(num_sm_parts);
    auto align64 = [](size_t n) { return (n + 63) & ~static_cast<size_t>(63); };
    const size_t kernel_internal_bytes = align64(max_batch * safe_heads) * sizeof(float) +
                                         align64(total_num_splits * safe_heads) * sizeof(float) +
                                         total_num_splits * safe_heads * head_dim * sizeof(float) + 1024;
    dcp_sparse_workspace_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_UINT8,
                                   {dcp_sparse_q_scratch_bytes_ + kernel_internal_bytes});
    const size_t sched_meta_elems =
        static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / static_cast<int>(sizeof(int)));
    dcp_tile_scheduler_metadata_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32,
                                          {static_cast<size_t>(num_sm_parts), sched_meta_elems});
    dcp_num_splits_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {max_batch + 1});
    dcp_expanded_attn_sink_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, {expanded_heads});
  }

  return Status();
}

Status PagedDsv4AttentionLayer::Forward(const Dsv4AttentionInputs& inputs, Tensor* output) {
// Dispatch by inter_data_type_ and kv_cache_dtype_
#define DISPATCH_PAGED_DSV4_ATTENTION_BY_KVTYPE(dtype, kv_cache_dtype, func, ...)                             \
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
      DISPATCH_PAGED_DSV4_ATTENTION_BY_KVTYPE(bfloat16, kv_cache_dtype_, ForwardT, inputs, output);
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, inter_data_type_));
  }
#undef DISPATCH_PAGED_DSV4_ATTENTION_BY_KVTYPE
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status PagedDsv4AttentionLayer::ForwardWriteOnlyT(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out) {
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

  constexpr int kMinNumHeads = 64;  // InvokeFusedQNormRopeKVInsert always expands q_out to this width
  KLLM_CHECK_WITH_INFO(this->num_heads_ <= kMinNumHeads, "num_heads of dsv4 must be <= 64");
  // expanded_q_out is caller-owned scratch, sized [token_num, kMinNumHeads, head_size_] -- NOT
  // workspace_buffer_, since ForwardAttendOnlyT (called later, after every split in the group has
  // written its own KV) reuses that for its own scratch. Must persist between this call and the
  // caller's later ForwardAttendOnly call for the SAME split.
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
Status PagedDsv4AttentionLayer::ForwardAttendOnlyT(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in,
                                                   Tensor* output) {
  KLLM_CHECK_WITH_INFO(inputs.dcp_communicator != nullptr,
                       "ForwardAttendOnlyT only implements the DCP attend path");
  KLLM_CHECK_WITH_INFO(KV_DTYPE != llm_kernels::utils::KVCacheType::kFp8E4M3,
                       "DCP decode requires an fp8_ds_mla (or bf16) KV cache, not fp8_e4m3");
  const Tensor& layer_swa_kv_cache_ptr_tensor = *inputs.layer_swa_kv_cache;
  float* attn_sink_ptr = inputs.attn_sink->GetPtr<float>();
  const Tensor& indices_tensor = *inputs.swa_indices;
  int* indices_ptr = indices_tensor.GetPtr<int>();

  SCALAR_T* out_ptr = output->GetPtr<SCALAR_T>();

  // Every DCP+DSpark split meta carries exactly one request's one token (see
  // AttentionMetaCreator::BuildAttentionMetas's dcp_mtp_token_index branch), so this call is
  // always batch_size == 1, q_seq_len == 1 -- the same per-row granularity ForwardT's DCP branch
  // already assumes (see its KLLM_CHECK_WITH_INFO(q_seq_len == 1, ...)).
  const size_t batch_size = expanded_q_in.shape[0];
  const size_t q_seq_len = 1;
  const size_t token_num = batch_size * q_seq_len;

  CACHE_T* const kcache_ptr =
      reinterpret_cast<CACHE_T*>(layer_swa_kv_cache_ptr_tensor.GetPtr<void*>()[2 + this->layer_index_]);
  const int64_t num_blocks = layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[0];
  const int64_t swa_block_size = layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[1];
  const int topk = indices_tensor.shape[1];

  int* extra_indices_ptr = nullptr;
  CACHE_T* extra_kcache_ptr = nullptr;
  int64_t extra_num_blocks = 0;
  int extra_topk = 0;
  if (inputs.layer_extra_kv_cache != nullptr) {
    const Tensor& layer_extra_kv_cache_ptr_tensor = *inputs.layer_extra_kv_cache;
    const Tensor& extra_indices_tensor = *inputs.extra_indices;
    extra_indices_ptr = extra_indices_tensor.GetPtr<int>();
    extra_kcache_ptr =
        reinterpret_cast<CACHE_T*>(layer_extra_kv_cache_ptr_tensor.GetPtr<void*>()[1 + this->layer_index_ * 2]);
    extra_num_blocks = *(layer_extra_kv_cache_ptr_tensor.GetPtr<int64_t>());
    extra_topk = extra_indices_tensor.shape[1];
  }
  (void)extra_indices_ptr;  // unused on the DCP path (see dcp_eff_extra_kcache below)

  auto stream = this->context_->device->GetPrimaryComputeStream().Get();
  constexpr int kMinNumHeads = 64;

  const size_t expanded_heads = static_cast<size_t>(this->num_heads_) * static_cast<size_t>(dcp_size_);
  auto* dcp_comm = const_cast<DcpCommunicator*>(inputs.dcp_communicator);

  // Step 1: compact expanded_q_in (always kMinNumHeads-wide -- see ForwardWriteOnlyT) down to the
  // local (per-rank) head width GatherQueryForDcp requires, then AllGather this rank's post-QNorm
  // +RoPE Q across DCP ranks.
  Tensor local_q_2d;
  if (this->num_heads_ == kMinNumHeads) {
    local_q_2d = expanded_q_in;
    local_q_2d.shape = {token_num, static_cast<size_t>(this->num_heads_), static_cast<size_t>(this->head_size_)};
  } else {
    constexpr size_t kQElementBytes = sizeof(SCALAR_T);
    const size_t local_row_bytes = static_cast<size_t>(this->num_heads_) * this->head_size_ * kQElementBytes;
    const size_t wide_row_bytes = static_cast<size_t>(kMinNumHeads) * this->head_size_ * kQElementBytes;
    local_q_2d = dcp_local_q_normed_;
    local_q_2d.shape = {token_num, static_cast<size_t>(this->num_heads_), static_cast<size_t>(this->head_size_)};
    Memcpy2DAsync(local_q_2d.GetPtr<void>(), local_row_bytes, expanded_q_in.GetPtr<void>(), wide_row_bytes,
                  local_row_bytes, token_num, MEMCPY_DEVICE_TO_DEVICE,
                  this->context_->device->GetPrimaryComputeStream());
  }

  Tensor gathered_q_nope_view = dcp_gathered_q_nope_;
  gathered_q_nope_view.shape = {token_num, expanded_heads, static_cast<size_t>(this->head_size_)};
  Tensor dummy_pe_local;
  dummy_pe_local.shape = {0};
  Tensor dummy_pe_gathered;
  dummy_pe_gathered.shape = {0};
  STATUS_CHECK_RETURN(dcp_comm->GatherQueryForDcp(local_q_2d, dummy_pe_local, gathered_q_nope_view, dummy_pe_gathered,
                                                  token_num, static_cast<size_t>(this->num_heads_),
                                                  static_cast<size_t>(this->head_size_), 0));

  // Step 1b: widen this rank's attention-sink weight to the DCP group's head set (see ForwardT's
  // identical step for the rationale).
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

  // Step 2: filter global DCP positions to this rank's physical cache slots (see ForwardT's
  // identical step for the memset-before-filter rationale).
  int dcp_extra_topk = 0;
  if (inputs.dcp_extra_global_positions != nullptr && inputs.extra_block_table != nullptr &&
      extra_kcache_ptr != nullptr) {
    dcp_extra_topk = static_cast<int>(inputs.dcp_extra_global_positions->shape[1]);
    KLLM_CHECK_WITH_INFO(static_cast<size_t>(dcp_extra_topk) <= dcp_local_indices_.shape[1],
                         fmt::format("DCP compressed-KV index width {} exceeds dcp_local_indices_ capacity {}",
                                     dcp_extra_topk, dcp_local_indices_.shape[1]));
    const int dcp_page_bits = __builtin_ctz(static_cast<unsigned>(compressed_block_token_num_));
    cudaMemsetAsync(dcp_local_indices_.GetPtr<int32_t>(), 0xFF,
                    static_cast<size_t>(batch_size) * dcp_local_indices_.shape[1] * sizeof(int32_t), stream);
    InvokeFilterDcpTopKToLocalSlots(
        inputs.dcp_extra_global_positions->GetPtr<int32_t>(), inputs.extra_block_table->GetPtr<int32_t>(),
        dcp_local_indices_.GetPtr<int32_t>(), dcp_topk_length_.GetPtr<int32_t>(),
        static_cast<int64_t>(inputs.extra_block_table->shape[1]), static_cast<int>(batch_size), dcp_extra_topk,
        dcp_size_, inputs.dcp_rank, dcp_page_bits, stream);
  }

  // Step 3: pad Q/output buffers to kMinNumHeads if expanded_heads < threshold
  uint8_t* dcp_workspace_ptr = dcp_sparse_workspace_.GetPtr<uint8_t>();
  int dcp_num_heads = static_cast<int>(expanded_heads);
  void* dcp_q_ptr = gathered_q_nope_view.GetPtr<void>();
  SCALAR_T* dcp_out_ptr = dcp_expanded_output_.GetPtr<SCALAR_T>();
  if (expanded_heads < static_cast<size_t>(kMinNumHeads)) {
    dcp_num_heads = kMinNumHeads;
    const size_t padded_q_bytes = token_num * kMinNumHeads * this->head_size_ * sizeof(SCALAR_T);
    cudaMemsetAsync(dcp_workspace_ptr, 0, padded_q_bytes, stream);
    Memcpy2DAsync(dcp_workspace_ptr, static_cast<size_t>(kMinNumHeads) * this->head_size_ * sizeof(SCALAR_T),
                  gathered_q_nope_view.GetPtr<void>(), expanded_heads * this->head_size_ * sizeof(SCALAR_T),
                  expanded_heads * this->head_size_ * sizeof(SCALAR_T), token_num, MEMCPY_DEVICE_TO_DEVICE,
                  this->context_->device->GetPrimaryComputeStream());
    dcp_q_ptr = dcp_workspace_ptr;
    dcp_out_ptr = reinterpret_cast<SCALAR_T*>(dcp_workspace_ptr + dcp_sparse_q_scratch_bytes_ / 2);
  }
  float* dcp_kernel_workspace = reinterpret_cast<float*>(dcp_workspace_ptr + dcp_sparse_q_scratch_bytes_);

  // Step 4: run sparse MLA with DCP-filtered indices (see ForwardT's identical step for why
  // attn_sink is nullptr here and sched_meta_initialized is always false).
  CACHE_T* dcp_eff_extra_kcache = (dcp_extra_topk > 0) ? extra_kcache_ptr : nullptr;
  int64_t dcp_eff_extra_num_blocks = (dcp_extra_topk > 0) ? extra_num_blocks : 0;
  CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<SCALAR_T, CACHE_T, KV_DTYPE>(
      dcp_q_ptr, kcache_ptr, indices_ptr, dcp_tile_scheduler_metadata_.GetPtr<int>(), dcp_num_splits_.GetPtr<int>(),
      /*sched_meta_initialized=*/false, batch_size, q_seq_len, dcp_num_heads, this->head_size_, num_blocks,
      this->block_token_num_,
      /*num_heads_k*/ 1, static_cast<int>(swa_block_size), topk, this->head_size_, this->attn_scale_, stream,
      dcp_kernel_workspace, dcp_out_ptr,
      /*topk_length_ptr*/ nullptr,
      /*attn_sink_ptr*/ nullptr, dcp_eff_extra_kcache,
      (dcp_eff_extra_kcache != nullptr ? dcp_local_indices_.GetPtr<int>() : nullptr),
      (dcp_eff_extra_kcache != nullptr ? dcp_topk_length_.GetPtr<int>() : nullptr), dcp_eff_extra_num_blocks,
      this->compressed_block_token_num_, dcp_extra_topk,
      /*extra_kcache_batch_stride*/ this->block_size_));

  // Step 5: squeeze output back from kMinNumHeads to expanded_heads (if padded)
  SCALAR_T* final_dcp_out_ptr = dcp_expanded_output_.GetPtr<SCALAR_T>();
  float* final_lse_ptr = dcp_kernel_workspace;
  if (expanded_heads < static_cast<size_t>(kMinNumHeads)) {
    Memcpy2DAsync(final_dcp_out_ptr, expanded_heads * this->head_size_ * sizeof(SCALAR_T), dcp_out_ptr,
                  static_cast<size_t>(kMinNumHeads) * this->head_size_ * sizeof(SCALAR_T),
                  expanded_heads * this->head_size_ * sizeof(SCALAR_T), token_num, MEMCPY_DEVICE_TO_DEVICE,
                  this->context_->device->GetPrimaryComputeStream());
    final_lse_ptr = reinterpret_cast<float*>(dcp_sparse_workspace_.GetPtr<uint8_t>());
    Memcpy2DAsync(final_lse_ptr, expanded_heads * sizeof(float), dcp_kernel_workspace,
                  static_cast<size_t>(kMinNumHeads) * sizeof(float), expanded_heads * sizeof(float), batch_size,
                  MEMCPY_DEVICE_TO_DEVICE, this->context_->device->GetPrimaryComputeStream());
  }

  // Step 6: AllGather LSE + ReduceScatter output across DCP ranks
  Tensor dcp_expanded_output_view = dcp_expanded_output_;
  dcp_expanded_output_view.shape = {token_num, expanded_heads, static_cast<size_t>(this->head_size_)};
  Tensor dcp_lse_view(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, {batch_size, expanded_heads},
                      static_cast<void*>(final_lse_ptr));
  STATUS_CHECK_RETURN(dcp_comm->CombineDcpAttention(
      dcp_expanded_output_view, dcp_lse_view, *output, batch_size, expanded_heads,
      static_cast<size_t>(this->head_size_),
      (dcp_expanded_attn_sink_.GetElementNumber() > 0 ? dcp_expanded_attn_sink_.GetPtr<float>() : attn_sink_ptr)));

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

Status PagedDsv4AttentionLayer::ForwardWriteOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out) {
#define DISPATCH_PAGED_DSV4_WRITE_BY_KVTYPE(dtype, kv_cache_dtype, func, ...)                                   \
  switch (kv_cache_dtype) {                                                                                     \
    case TYPE_FP8_DS_MLA:                                                                                       \
      return func<dtype, uint8_t, llm_kernels::utils::KVCacheType::kFp8DsMla>(__VA_ARGS__);                     \
    case TYPE_FP8_E4M3:                                                                                         \
      return func<dtype, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3>(__VA_ARGS__);                      \
    default:                                                                                                    \
      KLLM_THROW(fmt::format("{}: Unsupported KVCacheDtype type: {}.", __PRETTY_FUNCTION__, kv_cache_dtype));   \
  }
  switch (inter_data_type_) {
    case DataType::TYPE_BF16:
      DISPATCH_PAGED_DSV4_WRITE_BY_KVTYPE(bfloat16, kv_cache_dtype_, ForwardWriteOnlyT, inputs, expanded_q_out);
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, inter_data_type_));
  }
#undef DISPATCH_PAGED_DSV4_WRITE_BY_KVTYPE
}

Status PagedDsv4AttentionLayer::ForwardAttendOnly(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in,
                                                  Tensor* output) {
#define DISPATCH_PAGED_DSV4_ATTEND_BY_KVTYPE(dtype, kv_cache_dtype, func, ...)                                  \
  switch (kv_cache_dtype) {                                                                                     \
    case TYPE_FP8_DS_MLA:                                                                                       \
      return func<dtype, uint8_t, llm_kernels::utils::KVCacheType::kFp8DsMla>(__VA_ARGS__);                     \
    case TYPE_FP8_E4M3:                                                                                         \
      return func<dtype, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3>(__VA_ARGS__);                      \
    default:                                                                                                    \
      KLLM_THROW(fmt::format("{}: Unsupported KVCacheDtype type: {}.", __PRETTY_FUNCTION__, kv_cache_dtype));   \
  }
  switch (inter_data_type_) {
    case DataType::TYPE_BF16:
      DISPATCH_PAGED_DSV4_ATTEND_BY_KVTYPE(bfloat16, kv_cache_dtype_, ForwardAttendOnlyT, inputs, expanded_q_in,
                                           output);
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, inter_data_type_));
  }
#undef DISPATCH_PAGED_DSV4_ATTEND_BY_KVTYPE
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status PagedDsv4AttentionLayer::ForwardT(const Dsv4AttentionInputs& inputs, Tensor* output) {
  int64_t* rotary_embedding_pos_ptr = inputs.rotary_embedding_pos->GetPtr<int64_t>();
  const Tensor& q_tensor = *inputs.q;
  void* q_ptr = q_tensor.GetPtr<void>();
  const Tensor& kv_tensor = *inputs.kv;
  void* kv_ptr = kv_tensor.GetPtr<void>();
  const Tensor& layer_swa_kv_cache_ptr_tensor = *inputs.layer_swa_kv_cache;
  const Tensor& tile_scheduler_metadata_tensor = *inputs.tile_scheduler_metadata;
  int* tile_scheduler_metadata_ptr = tile_scheduler_metadata_tensor.GetPtr<int>();
  const Tensor& num_splits_tensor = *inputs.num_splits;
  int* num_splits_ptr = num_splits_tensor.GetPtr<int>();
  float* attn_sink_ptr = inputs.attn_sink->GetPtr<float>();
  int* raw_out_loc_ptr = inputs.raw_out_loc->GetPtr<int>();
  const Tensor& indices_tensor = *inputs.swa_indices;
  int* indices_ptr = indices_tensor.GetPtr<int>();

  SCALAR_T* out_ptr = output->GetPtr<SCALAR_T>();

  const size_t token_num = q_tensor.shape[0];
  const size_t batch_size = num_splits_tensor.shape[0] - 1;
  const size_t q_seq_len = token_num / batch_size;
  // layer_swa_kv_cache_ptr_tensor layout:
  //   slot 0       : device_block_num (int64) — SWA pool 总 block 数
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
    KLLM_CHECK_WITH_INFO(q_seq_len == 1, "DCP does not support multi-token decode steps");
    // DCP gathers Q through GatherQueryForDcp, which only handles the bf16 Q layout. The fp8_e4m3
    // path packs Q as dense one-byte elements with a different stride, so it has no valid gather
    // source here; fail loudly instead of gathering reinterpreted bytes.
    KLLM_CHECK_WITH_INFO(KV_DTYPE != llm_kernels::utils::KVCacheType::kFp8E4M3,
                         "DCP decode requires an fp8_ds_mla (or bf16) KV cache, not fp8_e4m3");
    const size_t expanded_heads = static_cast<size_t>(this->num_heads_) * static_cast<size_t>(dcp_size_);
    auto* dcp_comm = const_cast<DcpCommunicator*>(inputs.dcp_communicator);

    // Step 1: AllGather this rank's post-QNorm+RoPE Q across DCP ranks.
    //
    // The source MUST be expanded_q_ptr (the fused qnorm/rope kernel's output), not inputs.q: the
    // latter is wq_b's raw projection, which still needs RMSNorm and RoPE. Where num_heads_ ==
    // kMinNumHeads the two alias and the distinction is invisible, but under TP the heads are
    // sharded below 64, so the fused kernel writes at kMinNumHeads pitch into workspace and
    // inputs.q is a different (unnormalized) buffer. Compact it to the local head width first --
    // GatherQueryForDcp flattens each rank's heads into one contiguous [tokens, heads*dim] range.
    constexpr size_t kQElementBytes = sizeof(SCALAR_T);
    const size_t local_row_bytes = static_cast<size_t>(this->num_heads_) * this->head_size_ * kQElementBytes;
    Tensor local_q_2d;
    if (expanded_q_ptr == q_ptr) {
      // num_heads_ == kMinNumHeads: the fused kernel wrote in place and inputs.q already IS the
      // normed/rotated Q at a compact row pitch -- gather straight from it.
      local_q_2d = *inputs.q;
      local_q_2d.shape = {token_num, static_cast<size_t>(this->num_heads_), static_cast<size_t>(this->head_size_)};
    } else {
      local_q_2d = dcp_local_q_normed_;
      local_q_2d.shape = {token_num, static_cast<size_t>(this->num_heads_), static_cast<size_t>(this->head_size_)};
      Memcpy2DAsync(local_q_2d.GetPtr<void>(), local_row_bytes, expanded_q_ptr,
                    static_cast<size_t>(num_heads) * this->head_size_ * kQElementBytes, local_row_bytes, token_num,
                    MEMCPY_DEVICE_TO_DEVICE, this->context_->device->GetPrimaryComputeStream());
    }

    Tensor gathered_q_nope_view = dcp_gathered_q_nope_;
    gathered_q_nope_view.shape = {token_num, expanded_heads, static_cast<size_t>(this->head_size_)};
    Tensor dummy_pe_local;
    dummy_pe_local.shape = {0};
    Tensor dummy_pe_gathered;
    dummy_pe_gathered.shape = {0};
    STATUS_CHECK_RETURN(dcp_comm->GatherQueryForDcp(local_q_2d, dummy_pe_local, gathered_q_nope_view,
                                                    dummy_pe_gathered, token_num, static_cast<size_t>(this->num_heads_),
                                                    static_cast<size_t>(this->head_size_), 0));

    // Step 1b: Widen this rank's attention-sink weight to the DCP group's head set. The sparse
    // kernel indexes attn_sink by num_heads_q, which here is expanded_heads, so the plain
    // num_heads_-wide weight would be read out of bounds (silent garbage past its end). The
    // AllGather below concatenates every rank's own slice in rank order, matching the rank-major
    // expanded-head layout GatherQueryForDcp produces.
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

    // Step 2: Filter global DCP positions to this rank's physical cache slots
    int dcp_extra_topk = 0;
    if (inputs.dcp_extra_global_positions != nullptr && inputs.extra_block_table != nullptr &&
        extra_kcache_ptr != nullptr) {
      dcp_extra_topk = static_cast<int>(inputs.dcp_extra_global_positions->shape[1]);
      KLLM_CHECK_WITH_INFO(static_cast<size_t>(dcp_extra_topk) <= dcp_local_indices_.shape[1],
                           fmt::format("DCP compressed-KV index width {} exceeds dcp_local_indices_ capacity {}",
                                       dcp_extra_topk, dcp_local_indices_.shape[1]));
      const int dcp_page_bits = __builtin_ctz(static_cast<unsigned>(compressed_block_token_num_));
      // InvokeFilterDcpTopKToLocalSlots only writes the first out_topk_length[row] slots of each
      // row (compacted via atomicAdd, in whatever order threads finish); every slot past that is
      // left untouched, i.e. stale leftovers from a previous decode step -- possibly a DIFFERENT
      // request's row. The sparse kernel scans each row up to `topk` and treats only a real -1 as
      // "skip", so without this memset an unwritten tail silently points at another request's /
      // another step's physical cache slot and gets attended as if it were this token's context.
      // That is non-deterministic by construction (depends on history), which matches the observed
      // symptom exactly: identical prompts producing different outputs within one batch,
      // single-request decode correct, and the error rate growing with concurrent request count.
      // Mirrors FlashDsv4AttentionLayer's identical memset before its own
      // InvokeFilterDcpTopKToLocalSlots call.
      //
      // The byte count MUST be batch_size * dcp_local_indices_.shape[1] (the tensor's real row
      // pitch, kMaxIndexTopk), not batch_size * dcp_extra_topk: dcp_local_indices_ is a 2D
      // {max_batch, kMaxIndexTopk} tensor, and dcp_extra_topk (the current step's actual topk
      // width) is routinely narrower than kMaxIndexTopk. Memset-ing batch_size*dcp_extra_topk
      // CONSECUTIVE int32s against a tensor whose real row stride is wider than that only zeroes
      // floor(batch_size*dcp_extra_topk / kMaxIndexTopk) whole rows -- far fewer than batch_size
      // rows -- leaving the remaining rows' [0, dcp_extra_topk) span (exactly what the sparse
      // kernel below reads) full of whatever an earlier decode step or a different request's row
      // last wrote there. This reproduced as a silent, non-deterministic correctness regression
      // that scaled with concurrency (0% wrong at concurrency=1, ~97% at concurrency=64) even with
      // prefix caching and MTP both disabled -- i.e. pure DCP alone, not a DCP+feature interaction.
      cudaMemsetAsync(dcp_local_indices_.GetPtr<int32_t>(), 0xFF,
                      static_cast<size_t>(batch_size) * dcp_local_indices_.shape[1] * sizeof(int32_t),
                      stream);
      InvokeFilterDcpTopKToLocalSlots(
          inputs.dcp_extra_global_positions->GetPtr<int32_t>(), inputs.extra_block_table->GetPtr<int32_t>(),
          dcp_local_indices_.GetPtr<int32_t>(), dcp_topk_length_.GetPtr<int32_t>(),
          static_cast<int64_t>(inputs.extra_block_table->shape[1]), static_cast<int>(batch_size), dcp_extra_topk,
          dcp_size_, inputs.dcp_rank, dcp_page_bits, stream);
    }

    // Step 3: Pad Q/output buffers to kMinNumHeads if expanded_heads < threshold
    uint8_t* dcp_workspace_ptr = dcp_sparse_workspace_.GetPtr<uint8_t>();
    int dcp_num_heads = static_cast<int>(expanded_heads);
    void* dcp_q_ptr = gathered_q_nope_view.GetPtr<void>();
    SCALAR_T* dcp_out_ptr = dcp_expanded_output_.GetPtr<SCALAR_T>();
    if (expanded_heads < static_cast<size_t>(kMinNumHeads)) {
      dcp_num_heads = kMinNumHeads;
      const size_t padded_q_bytes = token_num * kMinNumHeads * this->head_size_ * sizeof(SCALAR_T);
      cudaMemsetAsync(dcp_workspace_ptr, 0, padded_q_bytes, stream);
      Memcpy2DAsync(dcp_workspace_ptr, static_cast<size_t>(kMinNumHeads) * this->head_size_ * sizeof(SCALAR_T),
                    gathered_q_nope_view.GetPtr<void>(), expanded_heads * this->head_size_ * sizeof(SCALAR_T),
                    expanded_heads * this->head_size_ * sizeof(SCALAR_T), token_num, MEMCPY_DEVICE_TO_DEVICE,
                    this->context_->device->GetPrimaryComputeStream());
      dcp_q_ptr = dcp_workspace_ptr;
      dcp_out_ptr = reinterpret_cast<SCALAR_T*>(dcp_workspace_ptr + dcp_sparse_q_scratch_bytes_ / 2);
    }
    float* dcp_kernel_workspace = reinterpret_cast<float*>(dcp_workspace_ptr + dcp_sparse_q_scratch_bytes_);

    // Step 4: Run sparse MLA with DCP-filtered indices
    // dcp_local_indices_/dcp_topk_length_ are only valid when InvokeFilterDcpTopKToLocalSlots ran
    // (dcp_extra_topk > 0). When it was skipped, passing a non-null extra_kcache_ptr with
    // uninitialized index buffers causes OOB; zero out the extra cache pointers instead.
    CACHE_T* dcp_eff_extra_kcache = (dcp_extra_topk > 0) ? extra_kcache_ptr : nullptr;
    int64_t dcp_eff_extra_num_blocks = (dcp_extra_topk > 0) ? extra_num_blocks : 0;
    // sched_meta_initialized is always false: the schedule (tile/block counts per row) depends on
    // topk_length (here, the extra/compressed-KV length via dcp_eff_extra_topk, and the SWA length
    // implicit in indices_ptr's -1 padding), which grows every decode step. See dcp_tile_scheduler_
    // metadata_'s doc comment in paged_dsv4_attention_layer.h for why this must never be cached
    // across calls the way a stale dcp_sched_initialized_ member previously did.
    //
    // attn_sink is intentionally NOT passed here (nullptr): this per-rank call only attends over
    // this rank's own round-robin KV shard, so its own local lse/output must stay the RAW,
    // sink-uncorrected values CombineDcpAttention's DcpAttentionRescaleKernel expects (see that
    // kernel's doc comment). Passing this rank's widened attn_sink in here instead would fold a
    // full copy of the sink correction into every one of the dcp_size ranks' local outputs
    // independently (each using that rank's own local lse rather than the true cross-rank global
    // lse), so the combine would count the sink's probability mass dcp_size times over instead of
    // once -- every decode step producing a systematically sink-dominated, context-blind output.
    // The actual sink correction is applied once below, in CombineDcpAttention, against the true
    // global lse.
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<SCALAR_T, CACHE_T, KV_DTYPE>(
        dcp_q_ptr, kcache_ptr, indices_ptr, dcp_tile_scheduler_metadata_.GetPtr<int>(), dcp_num_splits_.GetPtr<int>(),
        /*sched_meta_initialized=*/false, batch_size, q_seq_len, dcp_num_heads, this->head_size_, num_blocks,
        this->block_token_num_,
        /*num_heads_k*/ 1, static_cast<int>(swa_block_size), topk, this->head_size_, this->attn_scale_, stream,
        dcp_kernel_workspace, dcp_out_ptr,
        /*topk_length_ptr*/ nullptr,
        /*attn_sink_ptr*/ nullptr, dcp_eff_extra_kcache,
        (dcp_eff_extra_kcache != nullptr ? dcp_local_indices_.GetPtr<int>() : nullptr),
        (dcp_eff_extra_kcache != nullptr ? dcp_topk_length_.GetPtr<int>() : nullptr), dcp_eff_extra_num_blocks,
        this->compressed_block_token_num_, dcp_extra_topk,
        /*extra_kcache_batch_stride*/ this->block_size_));

    // Step 5: Squeeze output back from kMinNumHeads to expanded_heads (if padded)
    SCALAR_T* final_dcp_out_ptr = dcp_expanded_output_.GetPtr<SCALAR_T>();
    float* final_lse_ptr = dcp_kernel_workspace;
    if (expanded_heads < static_cast<size_t>(kMinNumHeads)) {
      Memcpy2DAsync(final_dcp_out_ptr, expanded_heads * this->head_size_ * sizeof(SCALAR_T), dcp_out_ptr,
                    static_cast<size_t>(kMinNumHeads) * this->head_size_ * sizeof(SCALAR_T),
                    expanded_heads * this->head_size_ * sizeof(SCALAR_T), token_num, MEMCPY_DEVICE_TO_DEVICE,
                    this->context_->device->GetPrimaryComputeStream());
      // Squeeze the padded LSE into this layer's DCP-dedicated scratch, NOT workspace_buffer_:
      // that generic buffer already holds the expanded Q this Forward wrote above, and reusing its
      // head as the LSE destination makes correctness depend on an implicit ordering assumption
      // (the Q must already be consumed by the time this runs) that nothing enforces. The
      // q-scratch region of dcp_sparse_workspace_ is safe here instead -- the kernel call above has
      // already fully consumed it, which is exactly the argument FlashDsv4AttentionLayer's own
      // identical squeeze makes for reusing the same region.
      final_lse_ptr = reinterpret_cast<float*>(dcp_sparse_workspace_.GetPtr<uint8_t>());
      Memcpy2DAsync(final_lse_ptr, expanded_heads * sizeof(float), dcp_kernel_workspace,
                    static_cast<size_t>(kMinNumHeads) * sizeof(float), expanded_heads * sizeof(float), batch_size,
                    MEMCPY_DEVICE_TO_DEVICE, this->context_->device->GetPrimaryComputeStream());
    }

    // Step 6: AllGather LSE + ReduceScatter output across DCP ranks
    Tensor dcp_expanded_output_view = dcp_expanded_output_;
    dcp_expanded_output_view.shape = {token_num, expanded_heads, static_cast<size_t>(this->head_size_)};
    Tensor dcp_lse_view(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, {batch_size, expanded_heads},
                        static_cast<void*>(final_lse_ptr));
    STATUS_CHECK_RETURN(dcp_comm->CombineDcpAttention(
        dcp_expanded_output_view, dcp_lse_view, *output, batch_size, expanded_heads,
        static_cast<size_t>(this->head_size_),
        (dcp_expanded_attn_sink_.GetElementNumber() > 0 ? dcp_expanded_attn_sink_.GetPtr<float>() : attn_sink_ptr)));
  } else {
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<SCALAR_T, CACHE_T, KV_DTYPE>(
        expanded_q_ptr, kcache_ptr, indices_ptr, tile_scheduler_metadata_ptr, num_splits_ptr,
        /*sched_meta_initialized*/ tile_scheduler_metadata_tensor.shape[2] != 0, batch_size, q_seq_len, num_heads,
        this->head_size_, num_blocks, this->block_token_num_, /*num_heads_k*/ 1,
        /*kcache_batch_stride*/ static_cast<int>(swa_block_size), topk, this->head_size_, this->attn_scale_, stream,
        reinterpret_cast<float*>(workspace_ptr), expanded_out_ptr,
        /*topk_length_ptr*/ nullptr, attn_sink_ptr, extra_kcache_ptr, extra_indices_ptr, extra_topk_length_ptr,
        extra_num_blocks, this->compressed_block_token_num_, extra_topk,
        /*extra_kcache_batch_stride*/ this->block_size_));
    if constexpr (KV_DTYPE != llm_kernels::utils::KVCacheType::kFp8E4M3) {
      if (this->num_heads_ < kMinNumHeads) {
        const size_t dst_pitch = this->num_heads_ * this->head_size_ * sizeof(SCALAR_T);
        const size_t src_pitch = kMinNumHeads * this->head_size_ * sizeof(SCALAR_T);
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
