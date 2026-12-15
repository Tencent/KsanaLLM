/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */
#include "csrc/kernels/nvidia/dspark/dspark.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "csrc/kernels/nvidia/others/vllm/main/deepseek_v4/fused_deepseek_v4_knorm_rope_kv_insert_kernel.h"
#include "csrc/utils/nvidia/assert.h"
#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels {
namespace nvidia {

namespace {

// One thread block per token row; each thread strides over hidden_dim, summing
// the hc_mult middle-axis values and writing the mean into the destination slot.
template <typename T>
__global__ void DSparkCaptureMeanReduceKernel(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, int hc_mult,
                                              int hidden_dim, int64_t dst_pitch_bytes) {
  const int token_idx = blockIdx.x;
  const T* src_row = reinterpret_cast<const T*>(src) + static_cast<int64_t>(token_idx) * hc_mult * hidden_dim;
  T* dst_row = reinterpret_cast<T*>(dst + token_idx * dst_pitch_bytes);

  const float inv_hc = 1.0f / static_cast<float>(hc_mult);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  for (int h = threadIdx.x; h < hidden_dim; h += blockDim.x) {
    float acc = 0.0f;
#pragma unroll 4
    for (int m = 0; m < hc_mult; ++m) {
      acc += static_cast<float>(src_row[m * hidden_dim + h]);
    }
    dst_row[h] = static_cast<T>(acc * inv_hc);
  }
}

}  // namespace

template <typename T>
void InvokeDSparkCaptureMeanReduce(void* dst, const void* src, int num_tokens, int hc_mult, int hidden_dim,
                                   int64_t dst_pitch_bytes, cudaStream_t stream) {
  if (num_tokens <= 0) {
    return;
  }
  constexpr int kThreadsPerBlock = 256;
  constexpr auto kernel = DSparkCaptureMeanReduceKernel<T>;
  LAUNCH_KERNEL_WITH_PDL(kernel, num_tokens, kThreadsPerBlock, 0, stream, reinterpret_cast<uint8_t*>(dst),
                         reinterpret_cast<const uint8_t*>(src), hc_mult, hidden_dim, dst_pitch_bytes);
}

template void InvokeDSparkCaptureMeanReduce<__half>(void*, const void*, int, int, int, int64_t, cudaStream_t);
template void InvokeDSparkCaptureMeanReduce<__nv_bfloat16>(void*, const void*, int, int, int, int64_t, cudaStream_t);

template <llm_kernels::utils::KVCacheType KV_DTYPE>
void InvokeDSparkInjectKV(const __nv_bfloat16* kv_in, const __nv_bfloat16* kv_norm_weight, void* swa_kv_cache,
                          const int64_t* positions, const __nv_bfloat16* cos_sin_cache, const int32_t* raw_out_loc,
                          float norm_eps, int num_tokens, int64_t page_stride, int page_bits, cudaStream_t stream) {
  if (num_tokens <= 0) {
    return;
  }
  InvokeFusedKNormRopeKVInsert<KV_DTYPE>(kv_in, kv_norm_weight, swa_kv_cache, positions, cos_sin_cache, raw_out_loc,
                                         norm_eps, num_tokens, page_stride, page_bits, stream);
}

template void InvokeDSparkInjectKV<llm_kernels::utils::KVCacheType::kFp8DsMla>(const __nv_bfloat16*,
                                                                               const __nv_bfloat16*, void*,
                                                                               const int64_t*, const __nv_bfloat16*,
                                                                               const int32_t*, float, int, int64_t, int,
                                                                               cudaStream_t);
template void InvokeDSparkInjectKV<llm_kernels::utils::KVCacheType::kFp8E4M3>(const __nv_bfloat16*,
                                                                              const __nv_bfloat16*, void*,
                                                                              const int64_t*, const __nv_bfloat16*,
                                                                              const int32_t*, float, int, int64_t, int,
                                                                              cudaStream_t);
#if defined(HAS_SM120) || defined(HAS_SM120A)
template void InvokeDSparkInjectKV<llm_kernels::utils::KVCacheType::kNvfp4DsMla>(const __nv_bfloat16*,
                                                                                 const __nv_bfloat16*, void*,
                                                                                 const int64_t*, const __nv_bfloat16*,
                                                                                 const int32_t*, float, int, int64_t,
                                                                                 int, cudaStream_t);
#endif

namespace {

template <int BYTES>
struct ByteVec;
template <>
struct ByteVec<16> {
  using type = int4;
};
template <>
struct ByteVec<8> {
  using type = int2;
};
template <>
struct ByteVec<4> {
  using type = int;
};
template <>
struct ByteVec<2> {
  using type = short;
};

// One block per request, threads strided over hidden_dim. VEC_SIZE = elements per vector load
// (max int4 = 16B = 8 fp16/bf16 elements).
template <typename T, int VEC_SIZE>
__global__ void DSparkMarkovEmbedLookupKernel(T* __restrict__ output, const uint32_t* __restrict__ token_ids,
                                              const T* __restrict__ emb_table, int hidden_dim) {
  using VecT = typename ByteVec<VEC_SIZE * sizeof(T)>::type;

  const int bid = blockIdx.x;
  const uint32_t token = token_ids[bid];
  const int vec_count = hidden_dim / VEC_SIZE;
  const VecT* src_vec = reinterpret_cast<const VecT*>(emb_table + static_cast<int64_t>(token) * hidden_dim);
  VecT* out_vec = reinterpret_cast<VecT*>(output + static_cast<int64_t>(bid) * hidden_dim);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  for (int v = threadIdx.x; v < vec_count; v += blockDim.x) {
    out_vec[v] = src_vec[v];
  }
}

template <typename T>
void LaunchDSparkMarkovEmbedLookup(T* output, const uint32_t* token_ids, const T* emb_table, int batch_size,
                                   int hidden_dim, cudaStream_t stream) {
  constexpr int kThreadsPerBlock = 256;
  auto aligned = [](const void* p, size_t bytes) { return reinterpret_cast<uintptr_t>(p) % bytes == 0; };

  if (constexpr int kVec = 16 / sizeof(T); hidden_dim % kVec == 0 && aligned(output, 16) && aligned(emb_table, 16)) {
    constexpr auto kernel = DSparkMarkovEmbedLookupKernel<T, kVec>;
    LAUNCH_KERNEL_WITH_PDL(kernel, batch_size, kThreadsPerBlock, 0, stream, output, token_ids, emb_table, hidden_dim);
  } else if (constexpr int kVec = 8 / sizeof(T);
             hidden_dim % kVec == 0 && aligned(output, 8) && aligned(emb_table, 8)) {
    constexpr auto kernel = DSparkMarkovEmbedLookupKernel<T, kVec>;
    LAUNCH_KERNEL_WITH_PDL(kernel, batch_size, kThreadsPerBlock, 0, stream, output, token_ids, emb_table, hidden_dim);
  } else if (constexpr int kVec = 4 / sizeof(T);
             hidden_dim % kVec == 0 && aligned(output, 4) && aligned(emb_table, 4)) {
    constexpr auto kernel = DSparkMarkovEmbedLookupKernel<T, kVec>;
    LAUNCH_KERNEL_WITH_PDL(kernel, batch_size, kThreadsPerBlock, 0, stream, output, token_ids, emb_table, hidden_dim);
  } else {
    constexpr auto kernel = DSparkMarkovEmbedLookupKernel<T, 1>;
    LAUNCH_KERNEL_WITH_PDL(kernel, batch_size, kThreadsPerBlock, 0, stream, output, token_ids, emb_table, hidden_dim);
  }
}

}  // namespace

template <typename T>
void InvokeDSparkMarkovEmbedLookup(void* output, const uint32_t* token_ids, const void* emb_table, int batch_size,
                                   int hidden_dim, cudaStream_t stream) {
  if (batch_size <= 0) {
    return;
  }
  LaunchDSparkMarkovEmbedLookup<T>(reinterpret_cast<T*>(output), token_ids, reinterpret_cast<const T*>(emb_table),
                                   batch_size, hidden_dim, stream);
}

template void InvokeDSparkMarkovEmbedLookup<__half>(void*, const uint32_t*, const void*, int, int, cudaStream_t);
template void InvokeDSparkMarkovEmbedLookup<__nv_bfloat16>(void*, const uint32_t*, const void*, int, int, cudaStream_t);

namespace {

// 2D grid: blockIdx.y = row, blockIdx.x = vocab chunk. Each block covers
// blockDim.x * VEC_SIZE elements per iteration and grid-strides the row.
template <typename BiasT, int VEC_SIZE>
__global__ void DSparkLogitsAddKernel(const __nv_bfloat16* __restrict__ logits, const BiasT* __restrict__ bias,
                                      float* __restrict__ out, int vocab_size) {
  using LogitsVecT = typename ByteVec<VEC_SIZE * sizeof(__nv_bfloat16)>::type;
  using BiasVecT = typename ByteVec<VEC_SIZE * sizeof(BiasT)>::type;
  using OutVecT = typename ByteVec<VEC_SIZE * sizeof(float)>::type;

  const int row = blockIdx.y;
  const int vec_count = vocab_size / VEC_SIZE;
  const int64_t row_offset = static_cast<int64_t>(row) * vocab_size;
  const LogitsVecT* logits_vec_row = reinterpret_cast<const LogitsVecT*>(logits + row_offset);
  const BiasVecT* bias_vec_row = reinterpret_cast<const BiasVecT*>(bias + row_offset);
  OutVecT* out_vec_row = reinterpret_cast<OutVecT*>(out + row_offset);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int v = tid; v < vec_count; v += stride) {
    LogitsVecT lv = logits_vec_row[v];
    BiasVecT bv = bias_vec_row[v];
    const __nv_bfloat16* lf = reinterpret_cast<const __nv_bfloat16*>(&lv);
    const BiasT* bf = reinterpret_cast<const BiasT*>(&bv);
    OutVecT ov;
    float* of = reinterpret_cast<float*>(&ov);
#pragma unroll
    for (int e = 0; e < VEC_SIZE; ++e) {
      of[e] = __bfloat162float(lf[e]) + static_cast<float>(bf[e]);
    }
    out_vec_row[v] = ov;
  }
}

template <typename BiasT>
void LaunchDSparkLogitsAdd(const __nv_bfloat16* logits, const BiasT* bias, float* out, int batch_size, int vocab_size,
                           cudaStream_t stream) {
  constexpr int kThreadsPerBlock = 256;
  auto aligned = [](const void* p, size_t bytes) { return reinterpret_cast<uintptr_t>(p) % bytes == 0; };

  // Caps the column parallelism to avoid over-scheduling.
  constexpr int kMaxColBlocks = 512;
  auto col_blocks = [&](int elems_per_block) {
    const int blocks = (vocab_size + elems_per_block - 1) / elems_per_block;
    return blocks > kMaxColBlocks ? kMaxColBlocks : blocks;
  };

  // VEC_SIZE picked so the logits/bias/out vector loads/stores remain aligned.
  const int64_t logits_row_bytes = static_cast<int64_t>(vocab_size) * sizeof(__nv_bfloat16);
  const int64_t bias_row_bytes = static_cast<int64_t>(vocab_size) * sizeof(BiasT);
  const int64_t out_row_bytes = static_cast<int64_t>(vocab_size) * sizeof(float);
  if (aligned(logits, 8) && aligned(bias, 8) && aligned(out, 16) && logits_row_bytes % 8 == 0 &&
      bias_row_bytes % 8 == 0 && out_row_bytes % 16 == 0) {
    constexpr int kVec = 4;  // 4 bf16/fp16 = 8B, 4 floats = 16B
    constexpr auto kernel = DSparkLogitsAddKernel<BiasT, kVec>;
    dim3 grid(col_blocks(kThreadsPerBlock * kVec), batch_size);
    LAUNCH_KERNEL_WITH_PDL(kernel, grid, kThreadsPerBlock, 0, stream, logits, bias, out, vocab_size);
  } else if (aligned(logits, 4) && aligned(bias, 4) && aligned(out, 8) && logits_row_bytes % 4 == 0 &&
             bias_row_bytes % 4 == 0 && out_row_bytes % 8 == 0) {
    constexpr int kVec = 2;
    constexpr auto kernel = DSparkLogitsAddKernel<BiasT, kVec>;
    dim3 grid(col_blocks(kThreadsPerBlock * kVec), batch_size);
    LAUNCH_KERNEL_WITH_PDL(kernel, grid, kThreadsPerBlock, 0, stream, logits, bias, out, vocab_size);
  } else {
    constexpr int kVec = 1;
    constexpr auto kernel = DSparkLogitsAddKernel<BiasT, kVec>;
    dim3 grid(col_blocks(kThreadsPerBlock), batch_size);
    LAUNCH_KERNEL_WITH_PDL(kernel, grid, kThreadsPerBlock, 0, stream, logits, bias, out, vocab_size);
  }
}

}  // namespace

template <typename BiasT>
void InvokeDSparkLogitsAdd(const void* logits, const void* bias, float* out, int batch_size, int vocab_size,
                           cudaStream_t stream) {
  if (batch_size <= 0) {
    return;
  }
  LaunchDSparkLogitsAdd<BiasT>(reinterpret_cast<const __nv_bfloat16*>(logits), reinterpret_cast<const BiasT*>(bias),
                               out, batch_size, vocab_size, stream);
}

template void InvokeDSparkLogitsAdd<__half>(const void*, const void*, float*, int, int, cudaStream_t);
template void InvokeDSparkLogitsAdd<__nv_bfloat16>(const void*, const void*, float*, int, int, cudaStream_t);

namespace {

// Each row accumulates a FP32 dot product and reduces it before sigmoid.
// The table load also supplies the GEMM output, so confidence never reloads
// the freshly written embedding from global memory.
__global__ void DSparkMarkovEmbedConfidenceKernel(__nv_bfloat16* __restrict__ embed_out, float* __restrict__ out,
                                                  const uint32_t* __restrict__ token_ids,
                                                  const __nv_bfloat16* __restrict__ head_hidden,
                                                  const __nv_bfloat16* __restrict__ emb_table,
                                                  const __nv_bfloat16* __restrict__ proj_weight, int hidden_dim,
                                                  int markov_rank, int head_hidden_stride, int out_stride) {
  constexpr int kThreads = 256;
  const int row = blockIdx.x;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  const __nv_bfloat16* hidden_row = head_hidden + static_cast<int64_t>(row) * head_hidden_stride * hidden_dim;
  const __nv_bfloat16* markov_row = emb_table + static_cast<int64_t>(token_ids[row]) * markov_rank;
  __nv_bfloat16* embed_row = embed_out + static_cast<int64_t>(row) * markov_rank;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < hidden_dim; i += kThreads) {
    acc += __bfloat162float(hidden_row[i]) * __bfloat162float(proj_weight[i]);
  }
  for (int i = threadIdx.x; i < markov_rank; i += kThreads) {
    const __nv_bfloat16 value = markov_row[i];
    embed_row[i] = value;
    acc += __bfloat162float(value) * __bfloat162float(proj_weight[hidden_dim + i]);
  }

  __shared__ float sdata[kThreads];
  sdata[threadIdx.x] = acc;
  __syncthreads();
  for (int s = kThreads / 2; s > 32; s >>= 1) {
    if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x < 32) {
    float v = sdata[threadIdx.x] + sdata[threadIdx.x + 32];
    for (int s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffff, v, s);
    if (threadIdx.x == 0) out[static_cast<int64_t>(row) * out_stride] = 1.0f / (1.0f + expf(-v));
  }
}

}  // namespace

void InvokeDSparkMarkovEmbedConfidence(void* embed_out, float* out, const uint32_t* token_ids, const void* head_hidden,
                                       const void* emb_table, const void* proj_weight, int batch_size, int hidden_dim,
                                       int markov_rank, int head_hidden_stride, int out_stride, cudaStream_t stream) {
  if (batch_size <= 0) return;
  constexpr auto kernel = DSparkMarkovEmbedConfidenceKernel;
  LAUNCH_KERNEL_WITH_PDL(kernel, batch_size, 256, 0, stream, static_cast<__nv_bfloat16*>(embed_out), out, token_ids,
                         static_cast<const __nv_bfloat16*>(head_hidden), static_cast<const __nv_bfloat16*>(emb_table),
                         static_cast<const __nv_bfloat16*>(proj_weight), hidden_dim, markov_rank, head_hidden_stride,
                         out_stride);
}

}  // namespace nvidia
}  // namespace llm_kernels
