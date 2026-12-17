/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/flash_dsv4_attention_layer.h"

#include <algorithm>
#include <limits>
#include <type_traits>

#include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v4/rope.h"
#include "csrc/kernels/nvidia/others/vllm/main/deepseek_v4/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.h"
#include "device/nvidia/cuda_utils.h"
#include "device/nvidia/nccl_utils.h"
#include "utils/logger.h"
#if (defined(HAS_SM120) || defined(HAS_SM120A))
#  include "csrc/kernels/nvidia/dsv4_sparse_idx/dsv4_sparse_idx.h"
#  include "csrc/kernels/nvidia/others/flashinfer/main/v2/sparse_mla_sm120/llm_sm120_dense_mla.h"
#  include "layers/nvidia/dsv4_cake_attention.h"
#endif

namespace ksana_llm {

Status FlashDsv4AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context, int rank) {
  max_token_num_ = runtime_config.max_step_token_num;
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));

  KLLM_CHECK_WITH_INFO(num_kv_heads_ == 1, "FlashDsv4AttentionLayer expects num_kv_heads == 1");

  // InvokeFusedQNormRopeKVInsert's q_out scratch is 64 heads wide under BOTH KV dtypes and requires
  // num_heads_q <= 64; check here so every path (incl. ForwardAttendOnlyT's kFp8E4M3 branch) is guarded.
  constexpr int kMaxNumHeads = 64;
  KLLM_CHECK_WITH_INFO(num_heads_ <= kMaxNumHeads, "num_heads of dsv4 must be <= 64");

  // Compute page_bits = ctz(block_token_num / compress_ratio)
  KLLM_CHECK(block_token_num_ > 0 && (block_token_num_ & (block_token_num_ - 1)) == 0);
  page_bits_ = __builtin_ctz(block_token_num_);
  KLLM_CHECK_WITH_INFO(page_bits_ == 1 || page_bits_ == 6 || page_bits_ == 8,
                       "FlashDsv4AttentionLayer expects page_bits in {1, 6, 8}");
  const uint32_t compress_ratio = std::any_cast<const uint32_t>(parameters.back());
  has_compressed_cache_ = compress_ratio > 0;
  KLLM_CHECK(compress_ratio == 0 || compress_ratio == 1u || compress_ratio == 2u || compress_ratio == 4u ||
             compress_ratio == 128u);
  compressed_block_token_num_ = static_cast<uint32_t>(block_token_num_) / (compress_ratio == 0 ? 1u : compress_ratio);
  KLLM_CHECK(compressed_block_token_num_ > 0 && (compressed_block_token_num_ & (compressed_block_token_num_ - 1)) == 0);

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  int major = 0;
  int minor = 0;
  const int device_id = context_->device->GetDeviceId();
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_id));
  is_sm120_sparse_mla_ = major == 12 && minor == 0 &&
                         (kv_cache_dtype_ == TYPE_FP8_DS_MLA || kv_cache_dtype_ == TYPE_FP8_E4M3 ||
                          kv_cache_dtype_ == TYPE_NVFP4_DS_MLA) &&
                         llm_kernels::nvidia::IsFlashSparseMlaSupported();
  KLLM_CHECK_WITH_INFO(kv_cache_dtype_ != TYPE_NVFP4_DS_MLA || is_sm120_sparse_mla_,
                       "nvfp4_ds_mla requires the SM120a sparse MLA build");
  if (is_sm120_sparse_mla_) {
    if (kv_cache_dtype_ == TYPE_NVFP4_DS_MLA) {
      KLLM_CHECK_WITH_INFO((num_heads_ == 8 || num_heads_ == 16) && head_size_ == 512 && qk_nope_head_dim_ == 448 &&
                               qk_rope_head_dim_ == 64 && inter_data_type_ == TYPE_BF16 &&
                               llm_kernels::nvidia::IsSm120CakeMlaSupported(),
                           "Cake NVFP4 requires BF16 native H8/H16 448+64");
      sm120_capacity_ = std::any_cast<Dsv4AttentionCapacity>(parameters[parameters.size() - 2]);
      KLLM_CHECK(sm120_capacity_.tokens == max_token_num_);
      int sms = 0;
      CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_id));
      sm120_q_workspace_bytes_ =
          Dsv4AttentionCapacity::Align(max_token_num_ * num_heads_ * 512 * sizeof(__nv_bfloat16), 256);
      sm120_kernel_workspace_bytes_ = llm_kernels::nvidia::Sm120CakeMlaMaxWorkspaceBytes(
          static_cast<int>(sm120_capacity_.tokens), num_heads_, static_cast<int>(sm120_capacity_.swa_topk),
          static_cast<int>(sm120_capacity_.extra_topk), sms);
      KLLM_LOG_INFO << fmt::format("Cake MLA workspace layer={} H={} capacity=({},{},{}) BF16_Q={} kernel={}",
                                   layer_index_, num_heads_, sm120_capacity_.tokens, sm120_capacity_.swa_topk,
                                   sm120_capacity_.extra_topk, sm120_q_workspace_bytes_, sm120_kernel_workspace_bytes_);
      return Status();
    }
    if (kv_cache_dtype_ == TYPE_FP8_E4M3) {
      KLLM_CHECK_WITH_INFO((num_heads_ == 8 || num_heads_ == 16) && head_size_ == 512 && qk_nope_head_dim_ == 448 &&
                               qk_rope_head_dim_ == 64 && llm_kernels::nvidia::IsSm120DenseMlaSupported(),
                           "SM120 dense512 requires native 8/16 heads and 448+64 geometry");
    }
    sm120_capacity_ = std::any_cast<Dsv4AttentionCapacity>(parameters[parameters.size() - 2]);
    KLLM_CHECK_WITH_INFO(sm120_capacity_.tokens == max_token_num_ && sm120_capacity_.swa_topk > 0 &&
                             max_token_num_ <= std::numeric_limits<int>::max() &&
                             sm120_capacity_.swa_topk <= std::numeric_limits<int>::max() &&
                             sm120_capacity_.extra_topk <= std::numeric_limits<int>::max(),
                         "SM120 sparse MLA capacity must match the initialized runtime and kernel integer range");
    const size_t decode_bytes = llm_kernels::nvidia::GetFlashSparseMlaSm120DecodeWorkspaceBytes(
        static_cast<int>(sm120_capacity_.DecodeTokens()), num_heads_, static_cast<int>(sm120_capacity_.swa_topk),
        static_cast<int>(sm120_capacity_.extra_topk));
    const size_t dense_decode_bytes = llm_kernels::nvidia::Sm120DenseMlaMaxWorkspaceBytes(
        static_cast<int>(sm120_capacity_.tokens), num_heads_,
        static_cast<int>(sm120_capacity_.swa_topk + sm120_capacity_.extra_topk));
    sm120_q_workspace_bytes_ = kv_cache_dtype_ == TYPE_FP8_E4M3
                                   ? Dsv4AttentionCapacity::Align(max_token_num_ * num_heads_ * 512,
                                                                  Dsv4AttentionCapacity::kWorkspaceAlignment)
                                   : 0;
    const size_t prefill_lse_bytes = max_token_num_ * num_heads_ * sizeof(float);
    sm120_kernel_workspace_bytes_ = Dsv4AttentionCapacity::Align(
        kv_cache_dtype_ == TYPE_FP8_E4M3 ? dense_decode_bytes : std::max(decode_bytes, prefill_lse_bytes),
        Dsv4AttentionCapacity::kWorkspaceAlignment);
  }

#endif
  return Status();
}

size_t FlashDsv4AttentionLayer::GetWorkspaceSize() {
#if defined(HAS_SM120) || defined(HAS_SM120A)
  if (is_sm120_sparse_mla_) {
    return sm120_q_workspace_bytes_ + sm120_kernel_workspace_bytes_ +
           (kv_cache_dtype_ == TYPE_NVFP4_DS_MLA ? 0 : sm120_capacity_.ScratchBytes());
  }
#endif
#if defined(HAS_SM90) || defined(HAS_SM90A)
  constexpr int kMinNumHeads = 64;
  const size_t workspace_size =
      Dsv4Sm90SparseWorkspaceBytes(max_token_num_, kMinNumHeads, head_size_, llm_kernels::utils::GetSMCount());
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
#else
  return 0;
#endif
}

#if defined(HAS_SM120) || defined(HAS_SM120A)
Status FlashDsv4AttentionLayer::PrepareSm120Indices(const Dsv4AttentionInputs& inputs, size_t tokens, int*& indices,
                                                    int*& swa_lengths, int*& extra_lengths) {
  const auto stream = context_->device->GetPrimaryComputeStream().Get();
  uint8_t* scratch = workspace_buffer_->GetPtr<uint8_t>() + sm120_q_workspace_bytes_ + sm120_kernel_workspace_bytes_;
  auto* local_indices = reinterpret_cast<int32_t*>(scratch);
  auto* local_lengths = reinterpret_cast<int32_t*>(scratch + sm120_capacity_.SwaLengthsOffset());
  if (inputs.prepared_swa_indices) {
    KLLM_CHECK_WITH_INFO(inputs.prepared_swa_lengths &&
                             inputs.prepared_swa_indices->shape == inputs.swa_indices->shape &&
                             inputs.prepared_swa_lengths->GetElementNumber() == tokens,
                         "SM120 per-forward SWA views must match the current query group");
    indices = inputs.prepared_swa_indices->GetPtr<int32_t>();
    swa_lengths = inputs.prepared_swa_lengths->GetPtr<int32_t>();
  } else {
    const size_t width = inputs.swa_indices->shape[1];
    CUDA_CHECK_LAST_ERROR(cudaMemcpyAsync(local_indices, inputs.swa_indices->GetPtr<void>(),
                                          tokens * width * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    llm_kernels::nvidia::ConvertSwaIndicesToPrefixValid(local_indices, tokens, width, local_lengths, stream);
    indices = local_indices;
    swa_lengths = local_lengths;
  }
  extra_lengths = nullptr;
  if (inputs.layer_extra_kv_cache && inputs.extra_indices) {
    auto* local_extra_lengths = reinterpret_cast<int32_t*>(scratch + sm120_capacity_.ExtraLengthsOffset());
    llm_kernels::nvidia::ComputePrefixValidLengths(inputs.extra_indices->GetPtr<int32_t>(), tokens,
                                                   inputs.extra_indices->shape[1], local_extra_lengths, stream);
    extra_lengths = local_extra_lengths;
  }
  return Status();
}
#endif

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

  constexpr int kMaxNumHeads = 64;  // q_out scratch is 64 heads wide under both KV dtypes
  KLLM_CHECK_WITH_INFO(this->num_heads_ <= kMaxNumHeads, "num_heads of dsv4 must be <= 64");
  // expanded_q_out is caller-owned scratch, sized [token_num, kMaxNumHeads, head_size_] -- NOT
  // workspace_buffer_, since ForwardAttendOnlyT (called later, on a different row subset) reuses
  // that for its own scratch and would otherwise clobber this. Must persist between this call and
  // the caller's ScatterToLocal + ForwardAttendOnlyT.
  void* expanded_q_ptr = expanded_q_out->GetPtr<void>();

  KLLM_CHECK_WITH_INFO(this->rotary_embedding_cuda_.has_value(), "rotary_embedding_cuda must be set!");
  llm_kernels::nvidia::InvokeFusedQNormRopeKVInsert<KV_DTYPE>(
      reinterpret_cast<const SCALAR_T*>(q_ptr), reinterpret_cast<const SCALAR_T*>(kv_ptr), expanded_q_ptr, kcache_ptr,
      rotary_embedding_pos_ptr, reinterpret_cast<const SCALAR_T*>(this->rotary_embedding_cuda_->cos_sin_cache_),
      raw_out_loc_ptr, this->layernorm_eps_, token_num, this->num_heads_, swa_block_size, this->page_bits_,
#if defined(HAS_SM120) || defined(HAS_SM120A)
      /*q_head_norm=*/this->use_qk_norm_, stream, GetExpandedQueryHeadCount());
#else
      /*q_head_norm=*/this->use_qk_norm_, stream);
#endif

  return Status();
}

#ifndef ENABLE_KUNLUN
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status FlashDsv4AttentionLayer::ForwardKVInsertOnlyT(const Dsv4AttentionInputs& inputs) {
  // KV-only phase: num_heads_q == 0 makes the fused kernel launch one warp per token and never touch
  // q_in/q_out (see fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu), so the caller does not need a
  // full-sequence Q or Q scratch. Everything else is byte-identical to ForwardWriteOnlyT's write.
  KLLM_CHECK_WITH_INFO(
      inputs.kv != nullptr && inputs.layer_swa_kv_cache != nullptr && inputs.rotary_embedding_pos != nullptr &&
          inputs.raw_out_loc != nullptr,
      "ForwardKVInsertOnly requires non-null kv, layer_swa_kv_cache, rotary_embedding_pos, and raw_out_loc");
  const Tensor& kv_tensor = *inputs.kv;
  const Tensor& layer_swa_kv_cache_ptr_tensor = *inputs.layer_swa_kv_cache;
  CACHE_T* const kcache_ptr =
      reinterpret_cast<CACHE_T*>(layer_swa_kv_cache_ptr_tensor.GetPtr<void*>()[2 + this->layer_index_]);
  const int64_t swa_block_size = layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[1];
  const size_t token_num = kv_tensor.shape[0];

  auto stream = this->context_->device->GetPrimaryComputeStream().Get();
  KLLM_CHECK_WITH_INFO(this->rotary_embedding_cuda_.has_value(), "rotary_embedding_cuda must be set!");
  llm_kernels::nvidia::InvokeFusedQNormRopeKVInsert<KV_DTYPE>(
      /*q_in=*/nullptr, reinterpret_cast<const SCALAR_T*>(kv_tensor.GetPtr<void>()), /*q_out=*/nullptr, kcache_ptr,
      inputs.rotary_embedding_pos->GetPtr<int64_t>(),
      reinterpret_cast<const SCALAR_T*>(this->rotary_embedding_cuda_->cos_sin_cache_),
      inputs.raw_out_loc->GetPtr<int>(), this->layernorm_eps_, token_num, /*num_heads_q=*/0, swa_block_size,
      this->page_bits_,
#if defined(HAS_SM120) || defined(HAS_SM120A)
      /*q_head_norm=*/this->use_qk_norm_, stream, this->num_heads_, /*insert_kv=*/true);
#else
      /*q_head_norm=*/this->use_qk_norm_, stream, /*insert_kv=*/true);
#endif
  return Status();
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status FlashDsv4AttentionLayer::ForwardQNormRopeOnlyT(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out) {
  // Q-only phase of ForwardWriteOnlyT: same normalization, RoPE and expansion/quantization on the
  // same Q rows, with the KV warp suppressed so the caller can restrict Q work to this rank's rows.
  const Tensor& q_tensor = *inputs.q;
  const size_t token_num = q_tensor.shape[0];
  constexpr int kMaxNumHeads = 64;
  const int num_heads_q = static_cast<int>(this->num_heads_);
  KLLM_CHECK_WITH_INFO(num_heads_q > 0 && num_heads_q <= kMaxNumHeads, "num_heads of dsv4 must be in (0, 64]");
  // Row pitch the fused kernel writes: GetExpandedQueryHeadCount() heads in the format's element
  // size (dense fp8 at the true head count for kFp8E4M3, 64 heads bf16 otherwise).
  const size_t out_elem_bytes = KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3 ? 1 : sizeof(SCALAR_T);
  const size_t out_bytes = token_num * GetExpandedQueryHeadCount() * this->head_size_ * out_elem_bytes;
  KLLM_CHECK_WITH_INFO(expanded_q_out != nullptr && expanded_q_out->GetTotalBytes() >= out_bytes,
                       fmt::format("ForwardQNormRopeOnly needs {} bytes of Q scratch ({} rows x {} heads x {}), got {}",
                                   out_bytes, token_num, GetExpandedQueryHeadCount(), out_elem_bytes,
                                   expanded_q_out == nullptr ? 0 : expanded_q_out->GetTotalBytes()));
  KLLM_CHECK_WITH_INFO(expanded_q_out->GetPtr<void>() != q_tensor.GetPtr<void>(),
                       "ForwardQNormRopeOnly writes Q out of place; pass a distinct scratch buffer");

  auto stream = this->context_->device->GetPrimaryComputeStream().Get();
  KLLM_CHECK_WITH_INFO(this->rotary_embedding_cuda_.has_value(), "rotary_embedding_cuda must be set!");
  llm_kernels::nvidia::InvokeFusedQNormRopeKVInsert<KV_DTYPE>(
      reinterpret_cast<const SCALAR_T*>(q_tensor.GetPtr<void>()), /*kv_in=*/nullptr, expanded_q_out->GetPtr<void>(),
      /*swa_kv_cache=*/nullptr, inputs.rotary_embedding_pos->GetPtr<int64_t>(),
      reinterpret_cast<const SCALAR_T*>(this->rotary_embedding_cuda_->cos_sin_cache_),
      /*raw_out_loc=*/nullptr, this->layernorm_eps_, token_num, num_heads_q, /*page_stride=*/0, this->page_bits_,
#if defined(HAS_SM120) || defined(HAS_SM120A)
      /*q_head_norm=*/this->use_qk_norm_, stream, GetExpandedQueryHeadCount(), /*insert_kv=*/false);
#else
      /*q_head_norm=*/this->use_qk_norm_, stream, /*insert_kv=*/false);
#endif
  return Status();
}
#endif  // ENABLE_KUNLUN

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status FlashDsv4AttentionLayer::ForwardAttendOnlyT(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in,
                                                   Tensor* output) {
#if defined(HAS_SM120) || defined(HAS_SM120A)
  if (is_sm120_sparse_mla_) {
    auto attend_inputs = inputs;
    attend_inputs.q = &expanded_q_in;
    STATUS_CHECK_RETURN(ValidateDsv4Sm120AttentionCapacity(attend_inputs, sm120_capacity_));
    KLLM_CHECK_WITH_INFO(workspace_buffer_ && workspace_buffer_->GetTotalBytes() >= GetWorkspaceSize(),
                         "SM120 PCP attention requires the reserved shared workspace");
    KLLM_CHECK_WITH_INFO(expanded_q_in.shape[1] == num_heads_ * head_size_,
                         "SM120 PCP query rows must use native heads");
  }
#endif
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

  constexpr int kMaxNumHeads = 64;
  void* expanded_q_ptr = expanded_q_in.GetPtr<void>();
  SCALAR_T* expanded_out_ptr = out_ptr;
  uint8_t* workspace_ptr = workspace_buffer_->GetPtr<uint8_t>();
  // num_heads passed to the attend kernel. MUST mirror ForwardT's identical decision, which keys off
  // KV_DTYPE: only the kFp8DsMla path expands Q to kMaxNumHeads (and therefore needs a wide scratch
  // to squeeze from). Under kFp8E4M3 the write kernel emits DENSE fp8 Q at the true num_heads_ width
  // (see fused_deepseek_v4_qnorm_rope_kv_insert_kernel.h's q_out contract: "kFp8E4M3: fp8_e4m3 dense
  // Q"), so the kernel must be told num_heads_ and writes straight into out_ptr at that width --
  // exactly what ForwardT does. Hardcoding kMaxNumHeads here (and unconditionally squeezing) made the
  // CP attend disagree with the non-CP fused call for the same inputs on an fp8_e4m3 KV cache: the
  // kernel read a 64-head Q that was never written and wrote 64-wide rows the caller squeezed from
  // the wrong offsets.
  int attend_num_heads = this->num_heads_;
  bool squeeze_from_scratch = false;
#if defined(HAS_SM120) || defined(HAS_SM120A)
  if (!is_sm120_sparse_mla_) {
#endif
    if constexpr (KV_DTYPE != llm_kernels::utils::KVCacheType::kFp8E4M3) {
      // kFp8DsMla: Q was expanded to kMaxNumHeads by the write phase.
      //
      // NOTE: this must key off kMaxNumHeads, not `num_heads_ < kMaxNumHeads`. An earlier version used
      // the latter, which silently took the "no squeeze needed" branch for num_heads_ == 64 while the
      // kernel still wrote 64-wide rows into a buffer the caller had sized for num_heads_ rows -- the
      // row pitch matched but every row past the expected width overran the caller's allocation,
      // yielding NaN in the real model (and reproducible in-process with head_num_per_tp == 64, which
      // is exactly what CP produces: tp/cp == 2/2 == 1, so all 64 heads land on one rank).
      attend_num_heads = kMaxNumHeads;
      if (this->num_heads_ > kMaxNumHeads) {
        // Rejected at Init (KLLM_CHECK num_heads_ <= kMaxNumHeads); unreachable belt-and-braces.
        KLLM_THROW(fmt::format("{}: num_heads_ ({}) must not exceed kMaxNumHeads ({})", __PRETTY_FUNCTION__,
                               this->num_heads_, kMaxNumHeads));
      }
      if (this->num_heads_ != kMaxNumHeads) {
        squeeze_from_scratch = true;
        expanded_out_ptr = reinterpret_cast<SCALAR_T*>(workspace_ptr);
        workspace_ptr += token_num * kMaxNumHeads * this->head_size_ * sizeof(SCALAR_T);
      }
    }
#if defined(HAS_SM120) || defined(HAS_SM120A)
  }
  int* swa_topk_length_ptr = nullptr;
  int* sm120_extra_lengths = nullptr;
  if (is_sm120_sparse_mla_) {
    STATUS_CHECK_RETURN(PrepareSm120Indices(inputs, token_num, indices_ptr, swa_topk_length_ptr, sm120_extra_lengths));
    extra_topk_length_ptr = sm120_extra_lengths;
    workspace_ptr += sm120_q_workspace_bytes_;
  }
#endif

  auto invoke_sparse_mla = [&](auto swap_ab_tag) {
    constexpr bool kUseSwapAb = decltype(swap_ab_tag)::value;
    CUDA_CHECK_LAST_ERROR((
        llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<SCALAR_T, CACHE_T, KV_DTYPE, kUseSwapAb>(
        expanded_q_ptr, kcache_ptr, indices_ptr, tile_scheduler_metadata_ptr, num_splits_ptr,
        /*sched_meta_initialized, shape[2] is the init flag*/ tile_scheduler_metadata_tensor.shape[2] != 0,
        /*batch_size*/ 1, token_num, attend_num_heads, this->head_size_, num_blocks, this->block_token_num_,
        /*num_heads_k*/ 1,
        /*kcache_batch_stride*/ static_cast<int>(swa_block_size), topk, this->head_size_, this->attn_scale_, stream,
        reinterpret_cast<float*>(workspace_ptr), expanded_out_ptr,
#if defined(HAS_SM120) || defined(HAS_SM120A)
        swa_topk_length_ptr,
#else
        /*topk_length_ptr*/ nullptr,
#endif
        attn_sink_ptr, extra_kcache_ptr, extra_indices_ptr, extra_topk_length_ptr, extra_num_blocks,
        this->compressed_block_token_num_, extra_topk,
        /*extra_kcache_batch_stride*/ this->block_size_)));
  };
  if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
#if defined(HAS_SM120) || defined(HAS_SM120A)
    const bool use_swap_ab = !is_sm120_sparse_mla_ && attend_num_heads == 16;
#else
    const bool use_swap_ab = attend_num_heads == 16;
#endif
    if (use_swap_ab) {
      invoke_sparse_mla(std::true_type{});
    } else {
      invoke_sparse_mla(std::false_type{});
    }
  } else {
    invoke_sparse_mla(std::false_type{});
  }
  if (squeeze_from_scratch) {
    const size_t dst_pitch = this->num_heads_ * this->head_size_ * sizeof(SCALAR_T);
    const size_t src_pitch = kMaxNumHeads * this->head_size_ * sizeof(SCALAR_T);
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

#ifndef ENABLE_KUNLUN
Status FlashDsv4AttentionLayer::ForwardKVInsertOnly(const Dsv4AttentionInputs& inputs) {
#define DISPATCH_FLASH_DSV4_KVINSERT_BY_KVTYPE(dtype, kv_cache_dtype, func, ...)                              \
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
      DISPATCH_FLASH_DSV4_KVINSERT_BY_KVTYPE(bfloat16, kv_cache_dtype_, ForwardKVInsertOnlyT, inputs);
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, inter_data_type_));
  }
#undef DISPATCH_FLASH_DSV4_KVINSERT_BY_KVTYPE
}

Status FlashDsv4AttentionLayer::ForwardQNormRopeOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out) {
#define DISPATCH_FLASH_DSV4_QNORM_BY_KVTYPE(dtype, kv_cache_dtype, func, ...)                                 \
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
      DISPATCH_FLASH_DSV4_QNORM_BY_KVTYPE(bfloat16, kv_cache_dtype_, ForwardQNormRopeOnlyT, inputs, expanded_q_out);
    default:
      KLLM_THROW(fmt::format("{}: Unsupported Dtype type: {}.", __PRETTY_FUNCTION__, inter_data_type_));
  }
#undef DISPATCH_FLASH_DSV4_QNORM_BY_KVTYPE
}
#endif  // ENABLE_KUNLUN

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
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  if (kv_cache_dtype_ == TYPE_NVFP4_DS_MLA) {
    KLLM_CHECK(is_sm120_sparse_mla_ && rotary_embedding_cuda_.has_value());
    return ForwardDsv4Cake(inputs, output, sm120_capacity_, workspace_buffer_.get(), sm120_q_workspace_bytes_,
                           sm120_kernel_workspace_bytes_, layer_index_, num_heads_, page_bits_,
                           compressed_block_token_num_, block_size_, rotary_embedding_cuda_->cos_sin_cache_,
                           use_qk_norm_, layernorm_eps_, attn_scale_,
                           context_->device->GetPrimaryComputeStream().Get());
  }
#endif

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
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  if (is_sm120_sparse_mla_) {
    STATUS_CHECK_RETURN(ValidateDsv4Sm120AttentionCapacity(inputs, sm120_capacity_));
    KLLM_CHECK_WITH_INFO(workspace_buffer_ != nullptr && workspace_buffer_->GetTotalBytes() >= GetWorkspaceSize(),
                         "SM120 sparse MLA shared workspace must be reserved before Forward");
  }
#endif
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
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  constexpr int kMaxNumHeads = 64;  // SM90 FlashMLA requires at least 64 heads.
#else
  constexpr int kMaxNumHeads = 64;  // flashmla (fp8_ds_mla) only supports num_heads >= 64
#endif
  KLLM_CHECK_WITH_INFO(this->num_heads_ <= kMaxNumHeads, "num_heads of dsv4 must be <= 64");
  int num_heads = this->num_heads_;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  const bool expand_heads = !is_sm120_sparse_mla_ && this->num_heads_ < kMaxNumHeads;
#endif

  uint8_t* workspace_ptr = workspace_buffer_->GetPtr<uint8_t>();
  void* expanded_q_ptr = q_ptr;
  SCALAR_T* expanded_out_ptr = out_ptr;
  if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
    expanded_q_ptr = workspace_ptr;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    const size_t expanded_q_bytes =
        is_sm120_sparse_mla_ ? sm120_q_workspace_bytes_ : token_num * kMaxNumHeads * this->head_size_;
#else
    const size_t expanded_q_bytes = token_num * kMaxNumHeads * this->head_size_;
#endif
    workspace_ptr += expanded_q_bytes;
  } else {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    if (expand_heads) {
#else
    if (this->num_heads_ < kMaxNumHeads) {
#endif
      num_heads = kMaxNumHeads;
      expanded_q_ptr = workspace_ptr;
      const size_t expanded_q_bytes = token_num * kMaxNumHeads * this->head_size_ * sizeof(SCALAR_T);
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
#if (defined(HAS_SM120) || defined(HAS_SM120A))
      /*q_head_norm=*/this->use_qk_norm_, stream, expand_heads ? kMaxNumHeads : this->num_heads_);

  int* swa_topk_length_ptr = nullptr;
  int* extra_topk_length_sm120_ptr = nullptr;
  if (is_sm120_sparse_mla_) {
    STATUS_CHECK_RETURN(
        PrepareSm120Indices(inputs, token_num, indices_ptr, swa_topk_length_ptr, extra_topk_length_sm120_ptr));
  }
#else
      /*q_head_norm=*/this->use_qk_norm_, stream);
#endif

  // Invoke sparse mla kernel to compute the output [token_num, num_heads_q, head_dim]
  // primary stride = swa_block_size (SWA pool); extra stride = main KV block_size_ (compressed KV in main pool)
  auto invoke_sparse_mla = [&](auto swap_ab_tag) {
    constexpr bool kUseSwapAb = decltype(swap_ab_tag)::value;
    CUDA_CHECK_LAST_ERROR((
        llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<SCALAR_T, CACHE_T, KV_DTYPE, kUseSwapAb>(
        expanded_q_ptr, kcache_ptr, indices_ptr, tile_scheduler_metadata_ptr, num_splits_ptr,
        /*sched_meta_initialized, shape[2] is the init flag*/ tile_scheduler_metadata_tensor.shape[2] != 0,
        /*batch_size*/ 1, token_num, num_heads, this->head_size_, num_blocks, this->block_token_num_,
        /*num_heads_k*/ 1,
        /*kcache_batch_stride*/ static_cast<int>(swa_block_size), topk, this->head_size_, this->attn_scale_, stream,
        reinterpret_cast<float*>(workspace_ptr), expanded_out_ptr,

#if (defined(HAS_SM120) || defined(HAS_SM120A))
        /*topk_length_ptr*/ swa_topk_length_ptr, attn_sink_ptr, extra_kcache_ptr, extra_indices_ptr,
        extra_topk_length_sm120_ptr != nullptr ? extra_topk_length_sm120_ptr : extra_topk_length_ptr,
#else
        /*topk_length_ptr*/ nullptr, attn_sink_ptr, extra_kcache_ptr, extra_indices_ptr, extra_topk_length_ptr,
#endif
        extra_num_blocks, this->compressed_block_token_num_, extra_topk,
        /*extra_kcache_batch_stride*/ this->block_size_)));
  };
  if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E4M3) {
#if defined(HAS_SM120) || defined(HAS_SM120A)
    const bool use_swap_ab = !is_sm120_sparse_mla_ && num_heads == 16;
#else
    const bool use_swap_ab = num_heads == 16;
#endif
    if (use_swap_ab) {
      invoke_sparse_mla(std::true_type{});
    } else {
      invoke_sparse_mla(std::false_type{});
    }
  } else {
    invoke_sparse_mla(std::false_type{});
  }
  if constexpr (KV_DTYPE != llm_kernels::utils::KVCacheType::kFp8E4M3) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    if (expand_heads) {
#else
    if (this->num_heads_ < kMaxNumHeads) {
#endif
      const size_t dst_pitch = this->num_heads_ * this->head_size_ * sizeof(SCALAR_T);
      const size_t src_pitch = kMaxNumHeads * this->head_size_ * sizeof(SCALAR_T);
      // Squeeze expanded_out_ptr to out_ptr
      Memcpy2DAsync(out_ptr, dst_pitch, expanded_out_ptr, src_pitch, dst_pitch, token_num, MEMCPY_DEVICE_TO_DEVICE,
                    this->context_->device->GetPrimaryComputeStream());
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
