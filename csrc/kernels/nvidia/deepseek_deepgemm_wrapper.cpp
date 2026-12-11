/*
 * Copyright 2025 Tencent Inc.  All rights reserved.
 */

#include "kernels/nvidia/deepseek_deepgemm_wrapper.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <fmt/format.h>
#include <limits>

#include <vector>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "device/nvidia/cuda_utils.h"
#include "utils/memory_utils.h"
#include "utils/tensor.h"

namespace ksana_llm {
namespace nvidia {

// Major-ness stuffs
// Adapted from:
// https://github.com/deepseek-ai/DeepGEMM/blob/main/csrc/utils/layout.hpp
static void MajorCheck(const torch::Tensor& t) {
  const auto dim = t.dim();
  KLLM_CHECK(dim == 2 or dim == 3);
  if (dim == 3) {
    KLLM_CHECK(t.stride(0) == t.size(-2) * t.size(-1));
  }
  KLLM_CHECK(t.stride(-2) == 1 or t.stride(-1) == 1);
}

// Tensor utils
// Adapted from:
// https://github.com/deepseek-ai/DeepGEMM/blob/main/csrc/utils/layout.hpp
template <int N>
static auto GetShape(const torch::Tensor& t) {
  KLLM_CHECK(t.dim() == N);
  return [&t]<size_t... Is>(std::index_sequence<Is...>) { return std::make_tuple(static_cast<int>(t.sizes()[Is])...); }
  (std::make_index_sequence<N>());
}

DeepSeekDeepGEMMWrapper* DeepSeekDeepGEMMWrapper::GetInstance() {
#if ENABLE_DEEPSEEK_DEEPGEMM
  static DeepSeekDeepGEMMWrapper instance;
  return &instance;
#else
  KLLM_KERNEL_THROW("ENABLE_DEEPSEEK_DEEPGEMM=0, cannot create DeepSeekDeepGEMMWrapper instance.");
#endif
}

DeepSeekDeepGEMMWrapper::DeepSeekDeepGEMMWrapper() {
#if ENABLE_DEEPSEEK_DEEPGEMM
  num_device_sms_ = llm_kernels::utils::GetSMCount();

  int current_device = -1;
  cudaGetDevice(&current_device);
  KLLM_LOG_DEBUG << "Initializing DeepSeekDeepGEMMWrapper on device " << current_device << " with " << num_device_sms_
                 << " SMs";

  deepseek::InitializeDeepGemm(num_device_sms_);
  KLLM_LOG_DEBUG << "DeepSeekDeepGEMMWrapper initialized successfully on device " << current_device;
#else
  KLLM_KERNEL_THROW("ENABLE_DEEPSEEK_DEEPGEMM=0, skipping DeepSeek DeepGEMM kernel.");
#endif
}

void DeepSeekDeepGEMMWrapper::Fp8MqaLogits(const torch::Tensor& q_fp8,
                                           const std::pair<torch::Tensor, torch::Tensor>& kv_fp8,
                                           const torch::Tensor& weights, const torch::Tensor& cu_seq_len_k_start,
                                           const torch::Tensor& cu_seq_len_k_end, torch::Tensor& logits,
                                           int max_seqlen_k, cudaStream_t stream) {
  // Return early if kv is empty
  if (kv_fp8.first.numel() == 0) {
    return;
  }

#if ENABLE_DEEPSEEK_DEEPGEMM
  // Restore both the caller device and its thread-local stream on exceptions.
  const c10::cuda::CUDAStreamGuard stream_guard(at::cuda::getStreamFromExternal(stream, q_fp8.get_device()));

  KLLM_CHECK_WITH_INFO(q_fp8.dim() == 3, "Expect q tensor of shape [seq_len, num_heads, head_dim]");
  KLLM_CHECK_WITH_INFO(kv_fp8.first.dim() == 2, "Expect kv tensor of shape [seq_len_kv, head_dim]");
  KLLM_CHECK_WITH_INFO(kv_fp8.second.dim() == 1 || kv_fp8.second.dim() == 2, "Expect kv scales tensor of rank 1 or 2");
  KLLM_CHECK_WITH_INFO(weights.dim() == 2, "Expect weights tensor of shape [seq_len, num_heads]");
  KLLM_CHECK_WITH_INFO(cu_seq_len_k_start.dim() == 1, "Expect cu_seq_len_k_start rank 1 tensor");
  KLLM_CHECK_WITH_INFO(cu_seq_len_k_end.dim() == 1, "Expect cu_seq_len_k_end rank 1 tensor");

  const int seq_len = q_fp8.size(0);
  const int num_heads = q_fp8.size(1);
  const int head_dim = q_fp8.size(2);
  const int seq_len_kv = kv_fp8.first.size(0);
  const int head_dim_kv = kv_fp8.first.size(1);

  KLLM_CHECK_WITH_INFO(head_dim_kv == head_dim, "KV head dim must match query head dim");
  KLLM_CHECK_WITH_INFO(static_cast<int>(weights.size(0)) == seq_len, "Weights first dimension must equal seq_len");
  KLLM_CHECK_WITH_INFO(static_cast<int>(weights.size(1)) == num_heads, "Weights second dimension must equal num_heads");
  KLLM_CHECK_WITH_INFO(static_cast<int>(cu_seq_len_k_start.size(0)) == seq_len,
                       "cu_seq_len_k_start length must equal seq_len");
  KLLM_CHECK_WITH_INFO(static_cast<int>(cu_seq_len_k_end.size(0)) == seq_len,
                       "cu_seq_len_k_end length must equal seq_len");

  KLLM_CHECK_WITH_INFO(q_fp8.is_contiguous(), "q tensor must be contiguous");
  KLLM_CHECK_WITH_INFO(kv_fp8.first.is_contiguous(), "kv tensor must be contiguous");
  KLLM_CHECK_WITH_INFO(kv_fp8.second.is_contiguous(), "kv scales tensor must be contiguous");
  KLLM_CHECK_WITH_INFO(weights.is_contiguous(), "weights tensor must be contiguous");
  KLLM_CHECK_WITH_INFO(cu_seq_len_k_start.is_contiguous(), "cu_seq_len_k_start must be contiguous");
  KLLM_CHECK_WITH_INFO(cu_seq_len_k_end.is_contiguous(), "cu_seq_len_k_end must be contiguous");

  KLLM_CHECK_WITH_INFO(q_fp8.scalar_type() == torch::kFloat8_e4m3fn, "q tensor must be float8 e4m3");
  KLLM_CHECK_WITH_INFO(kv_fp8.first.scalar_type() == torch::kFloat8_e4m3fn, "kv tensor must be float8 e4m3");
  KLLM_CHECK_WITH_INFO(kv_fp8.second.scalar_type() == torch::kFloat, "kv scales tensor must be float32");
  KLLM_CHECK_WITH_INFO(weights.scalar_type() == torch::kFloat, "weights tensor must be float32");
  KLLM_CHECK_WITH_INFO(cu_seq_len_k_start.scalar_type() == torch::kInt, "cu_seq_len_k_start tensor must be int32");
  KLLM_CHECK_WITH_INFO(cu_seq_len_k_end.scalar_type() == torch::kInt, "cu_seq_len_k_end tensor must be int32");

  constexpr int block_qh = 128;
  constexpr int block_kv = 256;
  KLLM_CHECK_WITH_INFO(num_heads > 0 && block_qh % num_heads == 0, "num_heads must divide block_qh");
  const int block_q = block_qh / num_heads;
  const int aligned_seq_len = RoundUp(seq_len, block_q);
  KLLM_CHECK_WITH_INFO(max_seqlen_k > 0, "max_seqlen_k must be positive for compressed logits mode");
  const int stride_logits = RoundUp(max_seqlen_k, block_kv);

  KLLM_CHECK_WITH_INFO(logits.device() == q_fp8.device(), "logits tensor must be on the same device as q");
  KLLM_CHECK_WITH_INFO(logits.scalar_type() == torch::kFloat || logits.scalar_type() == torch::kBFloat16,
                       "logits tensor must be float32 or bfloat16");
  KLLM_CHECK_WITH_INFO(logits.dim() == 2, "logits tensor must have rank 2");
  KLLM_CHECK_WITH_INFO(static_cast<int>(logits.size(0)) >= aligned_seq_len,
                       "logits rows must be at least the aligned sequence length");
  KLLM_CHECK_WITH_INFO(static_cast<int>(logits.size(1)) >= stride_logits,
                       "logits cols must be at least the aligned kv length");
  KLLM_CHECK_WITH_INFO(logits.stride(1) == 1, "logits tensor must be contiguous on the last dimension");
  KLLM_CHECK_WITH_INFO(logits.stride(0) <= std::numeric_limits<int>::max(), "logits row stride exceeds kernel ABI");
  // Narrow to actual data range [seq_len, max_seqlen_k]; underlying stride remains stride_logits (aligned to block_kv).
  logits = logits.narrow(0, 0, seq_len).narrow(1, 0, max_seqlen_k);
  CUDA_CHECK_LAST_ERROR(deepseek::SmxxFp8MqaLogits(
      q_fp8, kv_fp8.first, kv_fp8.second, weights, cu_seq_len_k_start, cu_seq_len_k_end, logits, seq_len, seq_len_kv,
      max_seqlen_k, stride_logits, num_heads, head_dim, block_q, block_kv));

#else
  KLLM_KERNEL_THROW("ENABLE_DEEPSEEK_DEEPGEMM=0, skipping DeepSeek DeepGEMM kernel.");
#endif
}

void DeepSeekDeepGEMMWrapper::Fp8PagedMqaLogits(const torch::Tensor& q_fp8, const torch::Tensor& fused_kv_cache,
                                                const torch::Tensor& weights, const torch::Tensor& context_lens,
                                                const torch::Tensor& block_table, const torch::Tensor& schedule_meta,
                                                torch::Tensor& logits, int max_context_len, cudaStream_t stream) {
#if ENABLE_DEEPSEEK_DEEPGEMM
  // Restore both the caller device and its thread-local stream on exceptions.
  const c10::cuda::CUDAStreamGuard stream_guard(at::cuda::getStreamFromExternal(stream, q_fp8.get_device()));

  KLLM_CHECK_WITH_INFO(q_fp8.dim() == 4, "Expect q tensor of shape [batch_size, next_n, num_heads, head_dim]");
  KLLM_CHECK_WITH_INFO(fused_kv_cache.dim() == 4, "Expect fused_kv_cache tensor of rank 4");
  KLLM_CHECK_WITH_INFO(weights.dim() == 2, "Expect weights tensor of rank 2");
  KLLM_CHECK_WITH_INFO(context_lens.dim() == 2, "Expect context_lens tensor of rank 2");
  const bool is_context_lens_2d = true;
  KLLM_CHECK_WITH_INFO(block_table.dim() == 2, "Expect block_table tensor of rank 2");
  KLLM_CHECK_WITH_INFO(schedule_meta.dim() == 2, "Expect schedule_meta tensor of rank 2");

  const int batch_size = static_cast<int>(q_fp8.size(0));
  const int next_n = static_cast<int>(q_fp8.size(1));
  const int num_heads = static_cast<int>(q_fp8.size(2));
  const int head_dim = static_cast<int>(q_fp8.size(3));

  const int num_kv_blocks = static_cast<int>(fused_kv_cache.size(0));
  const int block_kv = static_cast<int>(fused_kv_cache.size(1));
  const int num_heads_kv = static_cast<int>(fused_kv_cache.size(2));
  const int head_dim_with_sf = static_cast<int>(fused_kv_cache.size(3));

  KLLM_CHECK_WITH_INFO(static_cast<int>(weights.size(0)) == batch_size * next_n,
                       "weights first dimension must equal batch_size * next_n");
  KLLM_CHECK_WITH_INFO(static_cast<int>(weights.size(1)) == num_heads, "weights second dimension must equal num_heads");
  KLLM_CHECK_WITH_INFO(static_cast<int>(context_lens.size(0)) == batch_size,
                       "context_lens first dimension must equal batch_size");
  KLLM_CHECK_WITH_INFO(static_cast<int>(context_lens.size(1)) == next_n,
                       "context_lens second dimension must equal next_n");
  KLLM_CHECK_WITH_INFO(static_cast<int>(block_table.size(0)) == batch_size,
                       "block_table first dimension must equal batch_size");
  KLLM_CHECK_WITH_INFO(num_heads_kv == 1, "Expect num_heads_kv == 1 in fused_kv_cache");
  KLLM_CHECK_WITH_INFO(head_dim_with_sf == head_dim + static_cast<int>(sizeof(float)),
                       "Expect fused_kv_cache last dim to equal head_dim + sizeof(float)");

  const int num_sms = num_device_sms_;
  KLLM_CHECK_WITH_INFO(static_cast<int>(schedule_meta.size(0)) == num_sms + 1,
                       "schedule_meta rows must equal num_sms + 1");
  KLLM_CHECK_WITH_INFO(static_cast<int>(schedule_meta.size(1)) == 2, "schedule_meta cols must equal 2");

  KLLM_CHECK_WITH_INFO(q_fp8.is_contiguous(), "q tensor must be contiguous");
  KLLM_CHECK_WITH_INFO(weights.is_contiguous(), "weights tensor must be contiguous");
  KLLM_CHECK_WITH_INFO(context_lens.is_contiguous(), "context_lens tensor must be contiguous");
  KLLM_CHECK_WITH_INFO(schedule_meta.is_contiguous(), "schedule_meta tensor must be contiguous");

  KLLM_CHECK_WITH_INFO(q_fp8.scalar_type() == torch::kFloat8_e4m3fn, "q tensor must be float8 e4m3");
  KLLM_CHECK_WITH_INFO(fused_kv_cache.scalar_type() == torch::kByte, "fused_kv_cache tensor must be uint8");
  KLLM_CHECK_WITH_INFO(weights.scalar_type() == torch::kFloat, "weights tensor must be float32");
  KLLM_CHECK_WITH_INFO(context_lens.scalar_type() == torch::kInt, "context_lens tensor must be int32");
  KLLM_CHECK_WITH_INFO(block_table.scalar_type() == torch::kInt, "block_table tensor must be int32");
  KLLM_CHECK_WITH_INFO(schedule_meta.scalar_type() == torch::kInt, "schedule_meta tensor must be int32");

  KLLM_CHECK_WITH_INFO(fused_kv_cache.stride(1) == head_dim_with_sf,
                       "fused_kv_cache stride(1) must equal head_dim + sizeof(float)");
  KLLM_CHECK_WITH_INFO(fused_kv_cache.stride(2) == head_dim_with_sf,
                       "fused_kv_cache stride(2) must equal head_dim + sizeof(float)");
  KLLM_CHECK_WITH_INFO(fused_kv_cache.stride(3) == 1, "fused_kv_cache stride(3) must equal 1");
  KLLM_CHECK_WITH_INFO(block_table.stride(1) == 1, "block_table stride(1) must equal 1");

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  const auto f32_options = torch::TensorOptions().dtype(torch::kFloat32).device(fused_kv_cache.device());
#else
  const auto device = fused_kv_cache.device();
  const auto fp8_options = torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(device);
  const auto f32_options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
#endif

  const int64_t kv_cache_stride_bytes = fused_kv_cache.stride(0);
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // The bridge derives the non-owning FP8 value view from the fused uint8 cache;
  // scales below are also a non-owning view. Neither view allocates CUDA storage.
#else
  auto kv_cache = torch::from_blob(fused_kv_cache.data_ptr(), {num_kv_blocks, block_kv, head_dim},
                                   {kv_cache_stride_bytes, static_cast<int64_t>(head_dim), 1}, fp8_options);
#endif
  auto kv_cache_scales =
      torch::from_blob(fused_kv_cache.data_ptr<uint8_t>() + block_kv * head_dim, {num_kv_blocks, block_kv},
                       {kv_cache_stride_bytes / static_cast<int64_t>(sizeof(float)), 1}, f32_options);

  const int block_table_stride = static_cast<int>(block_table.stride(0));

  constexpr int split_kv = 256;
  const int aligned_max_context_len = RoundUp(max_context_len, split_kv);

  KLLM_CHECK_WITH_INFO(logits.device() == q_fp8.device(), "logits tensor must be on the same device as q");
  KLLM_CHECK_WITH_INFO(logits.scalar_type() == torch::kFloat || logits.scalar_type() == torch::kBFloat16,
                       "logits tensor must be float32 or bfloat16");
  KLLM_CHECK_WITH_INFO(logits.dim() == 2, "logits tensor must have rank 2");
  KLLM_CHECK_WITH_INFO(static_cast<int>(logits.size(0)) >= batch_size * next_n,
                       "logits rows must be at least batch_size * next_n");
  KLLM_CHECK_WITH_INFO(static_cast<int>(logits.size(1)) >= aligned_max_context_len,
                       "logits cols must be at least the aligned max context length");
  KLLM_CHECK_WITH_INFO(logits.stride(1) == 1, "logits tensor must be contiguous on the last dimension");
  KLLM_CHECK_WITH_INFO(logits.stride(0) <= std::numeric_limits<int>::max(), "logits row stride exceeds kernel ABI");
  logits = logits.narrow(-1, 0, max_context_len);
  CUDA_CHECK_LAST_ERROR(deepseek::SmxxFp8PagedMqaLogits(
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
      q_fp8, fused_kv_cache, kv_cache_scales, weights, context_lens, logits, block_table, schedule_meta, batch_size,
      next_n,
#  else
      q_fp8, kv_cache, kv_cache_scales, weights, context_lens, logits, block_table, schedule_meta, batch_size, next_n,
#  endif
      num_heads, head_dim, num_kv_blocks, block_kv, is_context_lens_2d, aligned_max_context_len, block_table_stride,
      num_sms, split_kv));

#else
  KLLM_KERNEL_THROW("ENABLE_DEEPSEEK_DEEPGEMM=0, skipping DeepSeek DeepGEMM kernel.");
#endif
}

void DeepSeekDeepGEMMWrapper::PagedMqaLogitsMetadata(const torch::Tensor& context_lens,
                                                     torch::Tensor& schedule_metadata, int batch_size, int block_kv,
                                                     cudaStream_t stream) {
#if ENABLE_DEEPSEEK_DEEPGEMM
  // Restore both the caller device and its thread-local stream on exceptions.
  const c10::cuda::CUDAStreamGuard stream_guard(at::cuda::getStreamFromExternal(stream, context_lens.get_device()));

  // NOTE(jinxcwu)
  // https://github.com/deepseek-ai/DeepGEMM/pull/231/files#diff-59e30829961e1b429bc12115673562f6f15d2ed347cac8d27a879bf101e977cbL125
  const bool is_context_lens_2d = context_lens.dim() == 2;
  int batch_size_ = 0, next_n = 0;
  if (is_context_lens_2d) {
    batch_size_ = context_lens.size(0);
    next_n = context_lens.size(1);
  } else {
    KLLM_CHECK_WITH_INFO(context_lens.dim() == 1, "context_lens must be rank 1");
    batch_size_ = context_lens.size(0);
  }
  KLLM_CHECK_WITH_INFO(context_lens.scalar_type() == torch::kInt, "context_lens tensor must be int32");
  KLLM_CHECK_WITH_INFO(context_lens.is_contiguous(), "context_lens must be contiguous");
  KLLM_CHECK_WITH_INFO(batch_size_ == batch_size, "context_lens size(0) must equal batch_size");

  KLLM_CHECK_WITH_INFO(schedule_metadata.scalar_type() == torch::kInt, "schedule_metadata tensor must be int32");
  KLLM_CHECK_WITH_INFO(schedule_metadata.dim() == 2, "schedule_metadata must be rank 2");
  KLLM_CHECK_WITH_INFO(static_cast<int>(schedule_metadata.size(0)) == num_device_sms_ + 1,
                       "schedule_metadata rows must equal num_sms + 1");
  KLLM_CHECK_WITH_INFO(static_cast<int>(schedule_metadata.size(1)) == 2, "schedule_metadata cols must equal 2");

  CUDA_CHECK_LAST_ERROR(deepseek::SmxxPagedMqaLogitsMetadata(context_lens, schedule_metadata, batch_size, next_n,
                                                             block_kv, num_device_sms_, is_context_lens_2d));

#else
  KLLM_KERNEL_THROW("ENABLE_DEEPSEEK_DEEPGEMM=0, skipping DeepSeek DeepGEMM kernel.");
#endif
}

void DeepSeekDeepGEMMWrapper::Tf32HcPreNormGemm(const Tensor& a_tensor, const Tensor& b_tensor, Tensor& d_tensor,
                                                Tensor& sqr_sum_tensor, const int num_splits, const int rank,
                                                cudaStream_t stream) {
#if ENABLE_DEEPSEEK_DEEPGEMM
  // Save current torch CUDA stream and set to the passed-in stream
  auto original_stream = at::cuda::getCurrentCUDAStream();
  at::cuda::setCurrentCUDAStream(at::cuda::getStreamFromExternal(stream, original_stream.device_index()));

  // Convert Ksana tensor to torch tensor
  auto device = torch::Device(torch::kCUDA, rank);
  auto a = torch::from_blob(a_tensor.GetPtr<bfloat16*>(),
                            {static_cast<int64_t>(a_tensor.shape[0]), static_cast<int64_t>(a_tensor.shape[1])},
                            torch::TensorOptions().dtype(torch::kBFloat16).device(device));
  auto b = torch::from_blob(b_tensor.GetPtr<float*>(),
                            {static_cast<int64_t>(b_tensor.shape[0]), static_cast<int64_t>(b_tensor.shape[1])},
                            torch::TensorOptions().dtype(torch::kFloat32).device(device));
  auto d_shape = num_splits > 1 ? std::vector<int64_t>{num_splits, static_cast<int64_t>(d_tensor.shape[1]),
                                                       static_cast<int64_t>(d_tensor.shape[2])}
                                : std::vector<int64_t>{static_cast<int64_t>(d_tensor.shape[1]),
                                                       static_cast<int64_t>(d_tensor.shape[2])};
  auto d = torch::from_blob(d_tensor.GetPtr<float*>(), d_shape,
                            torch::TensorOptions().dtype(torch::kFloat32).device(device));
  auto sqr_sum_shape = num_splits > 1 ? std::vector<int64_t>{num_splits, static_cast<int64_t>(sqr_sum_tensor.shape[1])}
                                      : std::vector<int64_t>{static_cast<int64_t>(sqr_sum_tensor.shape[1])};
  auto sqr_sum = torch::from_blob(sqr_sum_tensor.GetPtr<float*>(), sqr_sum_shape,
                                  torch::TensorOptions().dtype(torch::kFloat32).device(device));

  // A and B must be K-major, D must be N-major
  MajorCheck(a);
  MajorCheck(b);
  MajorCheck(d);
  KLLM_CHECK_WITH_INFO(a.stride(-1) == 1, "Tensor a must be row-major");
  KLLM_CHECK_WITH_INFO(b.stride(-1) == 1, "Tensor b must be row-major");
  KLLM_CHECK_WITH_INFO(d.stride(-1) == 1, "Tensor d must be row-major");

  // S must be contiguous
  KLLM_CHECK_WITH_INFO(sqr_sum.is_contiguous(), "Tensor sqr_sum must be contiguous");

  // Type and shape checks
  const auto& [m, k] = GetShape<2>(a);
  const auto& [n, k_] = GetShape<2>(b);
  if (num_splits > 1) {
    const auto& [num_splits_, m_, n_] = GetShape<3>(d);
    const auto& [num_splits__, m__] = GetShape<2>(sqr_sum);
    KLLM_CHECK(num_splits == num_splits_ and num_splits == num_splits__);
    KLLM_CHECK_WITH_INFO(m == m_ and m == m__ and n == n_ and k == k_, "Shape mismatch for num_splits > 0");
  } else {
    const auto& [m_, n_] = GetShape<2>(d);
    const auto& [m__] = GetShape<1>(sqr_sum);
    KLLM_CHECK_WITH_INFO(m == m_ and m == m__ and n == n_ and k == k_, "Shape mismatch for num_splits = 1");
  }
  KLLM_CHECK(n > 0 and k > 0);
  KLLM_CHECK_WITH_INFO(a.scalar_type() == torch::kBFloat16, "Tensor a must be bfloat16");
  KLLM_CHECK_WITH_INFO(b.scalar_type() == torch::kFloat, "Tensor b must be float");
  KLLM_CHECK_WITH_INFO(d.scalar_type() == torch::kFloat, "Tensor d must be float");
  KLLM_CHECK_WITH_INFO(sqr_sum.scalar_type() == torch::kFloat, "Tensor sqr_sum must be float");

  // Do nothing if the problem is empty
  if (m == 0) {
    // Restore original CUDA stream before early return
    at::cuda::setCurrentCUDAStream(original_stream);
    return;
  }

  // Dispatch into different implements
  CUDA_CHECK_LAST_ERROR(deepseek::Sm90Tf32HcPreNormGemm(a, b, d, sqr_sum, m, n, k, num_splits));

  // Restore original CUDA stream
  at::cuda::setCurrentCUDAStream(original_stream);
#else
  KLLM_KERNEL_THROW("ENABLE_DEEPSEEK_DEEPGEMM=0, skipping DeepSeek DeepGEMM kernel.");
#endif
}

void DeepSeekDeepGEMMWrapper::Fp8BlockGemm(void* a_q, void* a_s, void* b, void* b_s, void* out, int m, int n, int k,
                                           cudaStream_t stream, int block_size, const torch::Tensor* packed_b_s,
                                           int b_outer_stride, int b_s_outer_stride, int d_outer_stride,
                                           int a_s_pitch) {
#if ENABLE_DEEPSEEK_DEEPGEMM
  auto original_stream = at::cuda::getCurrentCUDAStream();
  const auto consumer_stream = at::cuda::getStreamFromExternal(stream, original_stream.device_index());
  if (packed_b_s != nullptr) {
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
    const auto* properties = at::cuda::getDeviceProperties(original_stream.device_index());
    KLLM_CHECK_WITH_INFO(properties->major == 12 && properties->minor == 0,
                         "Prepacked block32 weight scales require runtime SM120");
#  else
    KLLM_THROW("Prepacked block32 weight scales require the SM120 bridge build");
#  endif
    KLLM_CHECK_WITH_INFO(block_size == 32 && n > 0 && n % 8 == 0 && k > 0 && k % 32 == 0,
                         "Prepacked weight scales require block32, N % 8 == 0 and K % 32 == 0");
    KLLM_CHECK_WITH_INFO(packed_b_s->defined() && packed_b_s->is_cuda() && packed_b_s->scalar_type() == torch::kInt &&
                             packed_b_s->get_device() == original_stream.device_index(),
                         "Prepacked weight scales must be CUDA INT32 on the current device");
    KLLM_CHECK_WITH_INFO(packed_b_s->dim() == 2 && packed_b_s->size(0) == n && packed_b_s->size(1) == (k + 127) / 128,
                         "Prepacked weight scales must have shape [N, ceil(K / 128)]");
    KLLM_CHECK_WITH_INFO(packed_b_s->stride(0) == 1 && packed_b_s->stride(1) == ((n + 3) / 4) * 4,
                         "Prepacked weight scales must be MN-major with a TMA-aligned stride");
    // The consumer may outlive the caller's tensor handle (including partial
    // enqueue before an exception). Defer allocator reuse until this stream
    // has finished reading the packed scales; producer sync only covers publication.
    c10::cuda::CUDACachingAllocator::recordStream(packed_b_s->storage().data_ptr(), consumer_stream);
  }
  c10::cuda::CUDAStreamGuard stream_guard(consumer_stream);

  // Do nothing if the problem is empty: m=0 passes the m%4==0 guard below but
  // cuTensorMapEncodeTiled rejects zero-size dimensions with CUDA_ERROR_INVALID_VALUE.
  if (m == 0) {
    at::cuda::setCurrentCUDAStream(original_stream);
    return;
  }

  // DeepGEMM builds the A-scale TMA descriptor with a row pitch of align(m, 4), so either the
  // caller hands in a tight m (m % 4 == 0) or an explicitly pitched scale buffer with exactly
  // that pitch; the GEMM itself may store fewer rows than the scale buffer holds.
  const int ld_sfa = a_s_pitch > 0 ? a_s_pitch : m;
  const int aligned_m = ((m + 3) / 4) * 4;
  if (a_s_pitch > 0) {
    KLLM_CHECK_WITH_INFO(a_s_pitch == aligned_m,
                         fmt::format("A strided A-scale buffer needs a pitch of align(M, 4) = {}, got {}", aligned_m,
                                     a_s_pitch));
    KLLM_CHECK_WITH_INFO((reinterpret_cast<uintptr_t>(a_s) & 15) == 0,
                         fmt::format("A strided A-scale buffer needs a 16-byte aligned base, got {}",
                                     reinterpret_cast<uintptr_t>(a_s)));
  } else {
    KLLM_CHECK_WITH_INFO(m % 4 == 0, "M must be a multiple of 4 for TMA alignment");
  }

  // D may be one column of a wider output (the grouped Bmm's [T, G, N]): only `m` rows are
  // stored, and every stored row starts `ld_d` bf16 elements apart.
  const int ld_d = d_outer_stride > 0 ? d_outer_stride : n;
  if (d_outer_stride > 0) {
    KLLM_CHECK_WITH_INFO(ld_d >= n && (ld_d * 2) % 16 == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0,
                         fmt::format("A strided D needs ld_d {} >= N {}, a 16-byte multiple row and an aligned base, "
                                     "got out={}",
                                     ld_d, n, reinterpret_cast<uintptr_t>(out)));
  }

  const int k_groups = k / block_size;
  const int n_groups = (n + block_size - 1) / block_size;

  // `b` may be a zero-copy column shard of a wider checkpoint tensor: its rows are then `ld_b`
  // elements apart while this GEMM only reads the first `k` of them, and the 2D scales keep the
  // matching `ld_sfb` row pitch. Both are read through the TMA descriptor / the scale indexing, so
  // the shard is consumed in place instead of a materialized pitched copy.
  const int ld_b = b_outer_stride > 0 ? b_outer_stride : k;
  const int ld_sfb = b_s_outer_stride > 0 ? b_s_outer_stride : k_groups;
  if (b_outer_stride > 0) {
    // A TMA global stride must be a 16-byte multiple and so must the base of the shard; the pitch
    // of a block-quantized weight is itself block aligned, keep that invariant explicit.
    KLLM_CHECK_WITH_INFO(ld_b >= k && ld_b % 16 == 0 && ld_b % block_size == 0,
                         fmt::format("Strided B needs ld_b {} to be a {}-aligned multiple of 16 >= K {}", ld_b,
                                     block_size, k));
    KLLM_CHECK_WITH_INFO((reinterpret_cast<uintptr_t>(b) & 15) == 0,
                         fmt::format("Strided B needs a 16-byte aligned base pointer, got {}", b));
  }
  if (b_s_outer_stride > 0) {
    KLLM_CHECK_WITH_INFO(ld_sfb >= k_groups,
                         fmt::format("Strided B scales need ld_sfb {} >= ceil(K / block_size) {}", ld_sfb, k_groups));
  }

  const auto device = torch::Device(torch::kCUDA, original_stream.device_index());
  const auto fp8_opts = torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(device);
  const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  const auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

  auto a_tensor = torch::from_blob(a_q, {m, k}, {k, 1}, fp8_opts);
  auto sfa_tensor = torch::from_blob(a_s, {m, k_groups}, {1, ld_sfa}, f32_opts);
  auto b_tensor = torch::from_blob(b, {n, k}, {ld_b, 1}, fp8_opts);
  auto sfb_tensor = packed_b_s != nullptr ? *packed_b_s
                                          : torch::from_blob(b_s, {n_groups, k_groups}, {ld_sfb, 1}, f32_opts);
  auto d_tensor = torch::from_blob(out, {m, n}, {ld_d, 1}, bf16_opts);

  CUDA_CHECK_LAST_ERROR(
      deepseek::Sm90Fp8Gemm1D2D(a_tensor, sfa_tensor, b_tensor, sfb_tensor, d_tensor, m, n, k, "nk", block_size));

#else
  KLLM_KERNEL_THROW("ENABLE_DEEPSEEK_DEEPGEMM=0, skipping DeepSeek DeepGEMM kernel.");
#endif
}

void DeepSeekDeepGEMMWrapper::Fp8BlockGroupedGemmMasked(void* a_q, void* a_s, void* b, void* b_s, void* out,
                                                        void* masked_m, int num_groups, int m, int m_pad, int n, int k,
                                                        cudaStream_t stream, int block_size) {
#if ENABLE_DEEPSEEK_DEEPGEMM
  KLLM_CHECK_WITH_INFO(block_size == 32 and num_groups > 0 and m > 0 and m_pad > 0 and n > 0 and k > 0,
                       fmt::format("Masked grouped FP8 GEMM needs block32 and positive shapes, "
                                   "got G={}, m={}, m_pad={}, "
                                   "n={}, k={}, block={}",
                                   num_groups, m, m_pad, n, k, block_size));
  KLLM_CHECK_WITH_INFO(n % 8 == 0 and k % 32 == 0 and m <= m_pad,
                       fmt::format("Masked grouped FP8 GEMM needs N % 8 == 0, K % 32 == 0 and m <= m_pad, got m={}, "
                                   "m_pad={}, n={}, k={}",
                                   m, m_pad, n, k));
  // The masked grouped kernel stores whole BLOCK_M tiles per group and the tallest masked tile is
  // 128 rows: a capacity that is not a multiple of it would let a padded store run into the next
  // group's rows instead of being clipped by the tensor bounds.
  KLLM_CHECK_WITH_INFO(m_pad % 128 == 0, fmt::format("Masked grouped FP8 GEMM needs a 128-row aligned capacity, got {}",
                                                     m_pad));
  KLLM_CHECK_WITH_INFO((reinterpret_cast<uintptr_t>(a_q) & 15) == 0 &&
                           (reinterpret_cast<uintptr_t>(a_s) & 15) == 0 &&
                           (reinterpret_cast<uintptr_t>(b) & 15) == 0 &&
                           (reinterpret_cast<uintptr_t>(b_s) & 15) == 0 &&
                           (reinterpret_cast<uintptr_t>(out) & 15) == 0 &&
                           (reinterpret_cast<uintptr_t>(masked_m) & 3) == 0,
                       "Masked grouped FP8 GEMM needs 16-byte aligned buffers and a 4-byte aligned masked_m");

  auto original_stream = at::cuda::getCurrentCUDAStream();
  c10::cuda::CUDAStreamGuard stream_guard(at::cuda::getStreamFromExternal(stream, original_stream.device_index()));

  const int k_groups = k / block_size;
  const int n_groups = (n + block_size - 1) / block_size;
  const auto device = torch::Device(torch::kCUDA, original_stream.device_index());
  const auto fp8_opts = torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(device);
  const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  const auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  const auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(device);

  auto a_tensor = torch::from_blob(a_q, {num_groups, m_pad, k}, {m_pad * k, k, 1}, fp8_opts);
  // Activation scales are MN-major over the per-group capacity, one row per 32-element K slice;
  // the kernel derives that pitch as align(m_pad, 4), so a_tensor and sfa stay consistent.
  auto sfa_tensor = torch::from_blob(a_s, {num_groups, k_groups, m_pad}, {k_groups * m_pad, m_pad, 1}, f32_opts);
  auto b_tensor = torch::from_blob(b, {num_groups, n, k}, {n * k, k, 1}, fp8_opts);
  auto sfb_tensor =
      torch::from_blob(b_s, {num_groups, n_groups, k_groups}, {n_groups * k_groups, k_groups, 1}, f32_opts);
  auto d_tensor = torch::from_blob(out, {num_groups, m_pad, n}, {m_pad * n, n, 1}, bf16_opts);
  auto masked_tensor = torch::from_blob(masked_m, {num_groups}, {1}, i32_opts);

  // `expected_m` only feeds the heuristic, and the heuristic picks the compiled-in tile config, so
  // tuning it for the capacity keeps one JIT kernel alive for every step instead of one per M.
  CUDA_CHECK_LAST_ERROR(deepseek::Sm90MGroupedFp8GemmMasked1D2D(a_tensor, sfa_tensor, b_tensor, sfb_tensor, d_tensor,
                                                               masked_tensor, num_groups, m_pad, n, k, m_pad, "nk",
                                                               block_size));
#else
  KLLM_KERNEL_THROW("ENABLE_DEEPSEEK_DEEPGEMM=0, skipping DeepSeek DeepGEMM kernel.");
#endif
}

void DeepSeekDeepGEMMWrapper::BuildFp8BlockGroupedGemmMaskedKernel(int num_groups, int m, int m_pad, int n, int k,
                                                                  int block_size, cudaStream_t stream) {
#if ENABLE_DEEPSEEK_DEEPGEMM
  const int k_groups = k / block_size;
  const int n_groups = (n + block_size - 1) / block_size;
  int device = -1;
  cudaGetDevice(&device);
  const auto opts = [&](torch::ScalarType dtype) {
    return torch::TensorOptions().dtype(dtype).device(torch::Device(torch::kCUDA, device));
  };
  auto a_q = torch::zeros({num_groups, m_pad, k}, opts(torch::kFloat8_e4m3fn));
  auto a_s = torch::ones({num_groups, k_groups, m_pad}, opts(torch::kFloat32));
  auto b = torch::zeros({num_groups, n, k}, opts(torch::kFloat8_e4m3fn));
  auto b_s = torch::ones({num_groups, n_groups, k_groups}, opts(torch::kFloat32));
  auto out = torch::empty({num_groups, m_pad, n}, opts(torch::kBFloat16));
  auto masked_m = torch::full({num_groups}, m, opts(torch::kInt32));

  Fp8BlockGroupedGemmMasked(a_q.data_ptr(), a_s.data_ptr(), b.data_ptr(), b_s.data_ptr(), out.data_ptr(),
                            masked_m.data_ptr(), num_groups, m, m_pad, n, k, stream, block_size);
  // The dummies die at scope exit; wait for the launch so their memory is not
  // recycled while the kernel still reads it.
  cudaStreamSynchronize(stream);
#else
  KLLM_KERNEL_THROW("ENABLE_DEEPSEEK_DEEPGEMM=0, skipping DeepSeek DeepGEMM kernel.");
#endif
}

torch::Tensor DeepSeekDeepGEMMWrapper::PrepareSm120Fp8BlockWeightScales(void* scales, int n, int k, int block_size,
                                                                        cudaStream_t stream) {
#if ENABLE_DEEPSEEK_DEEPGEMM && (defined(HAS_SM120) || defined(HAS_SM120A))
  KLLM_CHECK_WITH_INFO(llm_kernels::utils::GetSMVersion() == 120,
                       "Prepacked block32 weight scales require runtime SM120");
  KLLM_CHECK_WITH_INFO(scales != nullptr && block_size == 32 && n > 0 && n % 8 == 0 && k > 0 && k % 32 == 0,
                       "Prepacked weight scales require non-null FP32 scales, block32, N % 8 and K % 32 alignment");
  const auto current = at::cuda::getCurrentCUDAStream();
  c10::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromExternal(stream, current.device_index()));
  const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, current.device_index());
  auto sf = torch::from_blob(scales, {(n + block_size - 1) / block_size, k / block_size}, options);
  auto packed = deepseek::Sm120PrepareFp8BlockWeightScales(sf, n, k, block_size);
  // Forward can consume this immutable tensor on either model compute stream.
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return packed;
#else
  return {};
#endif
}

void DeepSeekDeepGEMMWrapper::BuildFp8BlockGemmKernel(int m, int n, int k, int block_size, cudaStream_t stream) {
#if ENABLE_DEEPSEEK_DEEPGEMM
  const int k_groups = k / block_size;
  const int n_groups = (n + block_size - 1) / block_size;

  int device = -1;
  cudaGetDevice(&device);
  const auto opts = [&](torch::ScalarType dtype) {
    return torch::TensorOptions().dtype(dtype).device(torch::Device(torch::kCUDA, device));
  };
  auto a_q = torch::empty({m, k}, opts(torch::kFloat8_e4m3fn));
  auto a_s = torch::ones({m, k_groups}, opts(torch::kFloat32));
  auto b = torch::empty({n, k}, opts(torch::kFloat8_e4m3fn));
  auto b_s = torch::ones({n_groups, k_groups}, opts(torch::kFloat32));
  auto out = torch::empty({m, n}, opts(torch::kBFloat16));

  Fp8BlockGemm(a_q.data_ptr(), a_s.data_ptr(), b.data_ptr(), b_s.data_ptr(), out.data_ptr(), m, n, k, stream,
               block_size);
  // The dummies die at scope exit; wait for the launch so their memory is not
  // recycled while the kernel still reads it.
  cudaStreamSynchronize(stream);
#else
  KLLM_KERNEL_THROW("ENABLE_DEEPSEEK_DEEPGEMM=0, skipping DeepSeek DeepGEMM kernel.");
#endif
}

}  // namespace nvidia
}  // namespace ksana_llm
