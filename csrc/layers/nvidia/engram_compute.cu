/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/engram_compute.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "layers/nvidia/engram_gate_geometry.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

constexpr int kDequantThreads = 256;

// One warp per (token, hc copy): the reduction is over the hidden dim only, so a warp-wide
// shuffle is enough and no block-level synchronization is needed.
constexpr int kGateThreads = kEngramGateThreads;

// Host code cannot name `warpSize` (a device built-in variable), so the launch arithmetic uses
// the literal width while the kernels themselves keep using warpSize.
constexpr int kWarpSize = kEngramGateWarpSize;

void CheckGateArguments(EngramKvLayout layout, const void* residual, const void* kv, const void* q_weight,
                        const void* k_weight, void* out, int token_num, int hc_mult, int hidden_dim) {
  KLLM_CHECK_WITH_INFO(IsCudaEngramGateGeometryValid(layout, token_num, hc_mult, hidden_dim),
                       "Unsupported CUDA Engram gate layout or geometry");
  KLLM_CHECK_WITH_INFO(token_num == 0 || (residual != nullptr && kv != nullptr && q_weight != nullptr &&
                                          k_weight != nullptr && out != nullptr),
                       "CUDA Engram gate requires non-null device buffers");
}

__global__ void EngramDequantKernel(const __nv_fp8_e4m3* __restrict__ data, const uint8_t* __restrict__ scale,
                                    __nv_bfloat16* __restrict__ out, int64_t element_num, int block_size) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= element_num) {
    return;
  }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  const float factor = exp2f(static_cast<float>(scale[index / block_size]) - 127.0f);
  out[index] = __float2bfloat16(static_cast<float>(data[index]) * factor);
}

__global__ void EngramGateKernel(const __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ kv,
                                 const __nv_bfloat16* __restrict__ q_weight, const __nv_bfloat16* __restrict__ k_weight,
                                 __nv_bfloat16* __restrict__ out, int total_pairs, int hc_mult, int hidden_dim,
                                 float eps, const int32_t* __restrict__ input_ids, int32_t image_token_id) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  const int lane = threadIdx.x & (warpSize - 1);
  if (warp_id >= total_pairs) {
    return;
  }

  const int token = warp_id / hc_mult;
  const int copy = warp_id % hc_mult;
  const size_t kv_row = static_cast<size_t>(hc_mult + 1) * hidden_dim;
  const __nv_bfloat16* key = kv + static_cast<size_t>(token) * kv_row + copy * hidden_dim;
  const __nv_bfloat16* value = kv + static_cast<size_t>(token) * kv_row + hc_mult * hidden_dim;
  const __nv_bfloat16* h_in = hidden + (static_cast<size_t>(token) * hc_mult + copy) * hidden_dim;
  __nv_bfloat16* h_out = out + (static_cast<size_t>(token) * hc_mult + copy) * hidden_dim;
  const __nv_bfloat16* w_q = q_weight + copy * hidden_dim;
  const __nv_bfloat16* w_k = k_weight + copy * hidden_dim;

  // input_ids below is the first global read, so the PDL wait sits between the register-only
  // pointer setup above and all memory traffic below (including the image-token passthrough).
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  if (input_ids != nullptr && input_ids[token] == image_token_id) {
    for (int i = lane; i < hidden_dim; i += warpSize) {
      h_out[i] = h_in[i];
    }
    return;
  }

  float sum_h2 = 0.0f;
  float sum_key2 = 0.0f;
  float dot = 0.0f;
  for (int i = lane; i < hidden_dim; i += warpSize) {
    const float h = __bfloat162float(h_in[i]);
    const float key_value = __bfloat162float(key[i]);
    const float weight = __bfloat162float(w_q[i]) * __bfloat162float(w_k[i]);
    sum_h2 += h * h;
    sum_key2 += key_value * key_value;
    dot += h * weight * key_value;
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    sum_h2 += __shfl_down_sync(0xffffffffu, sum_h2, offset);
    sum_key2 += __shfl_down_sync(0xffffffffu, sum_key2, offset);
    dot += __shfl_down_sync(0xffffffffu, dot, offset);
  }

  float gate = 0.0f;
  if (lane == 0) {
    const float rstd = rsqrtf(sum_h2 / hidden_dim + eps) * rsqrtf(sum_key2 / hidden_dim + eps);
    const float score = dot * rstd * rsqrtf(static_cast<float>(hidden_dim));
    // Signed sqrt before the sigmoid, matching the training-time kernel.
    const float magnitude = copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score);
    gate = 1.0f / (1.0f + __expf(-magnitude));
  }
  gate = __shfl_sync(0xffffffffu, gate, 0);

  for (int i = lane; i < hidden_dim; i += warpSize) {
    h_out[i] = __float2bfloat16(__bfloat162float(h_in[i]) + gate * __bfloat162float(value[i]));
  }
}

// TP4/hc4 keys span at most two slices; their boundaries are warp aligned for supported geometries.
template <bool kStage>
__global__ void EngramRankMajorGateKernel(const __nv_bfloat16* __restrict__ hidden,
                                          const __nv_bfloat16* __restrict__ kv,
                                          const __nv_bfloat16* __restrict__ q_weight,
                                          const __nv_bfloat16* __restrict__ k_weight, __nv_bfloat16* __restrict__ out,
                                          int token_num, int hidden_dim, float eps,
                                          const int32_t* __restrict__ input_ids, int32_t image_token_id) {
  constexpr int hc_mult = 4;
  const int warp_id = kStage ? blockIdx.x : (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  const int lane = threadIdx.x & (warpSize - 1);
  if (warp_id >= token_num * hc_mult) return;

  const int token = warp_id / hc_mult;
  const int copy = warp_id % hc_mult;
  const size_t slice = static_cast<size_t>(hc_mult + 1) * hidden_dim / 4;
  const size_t key_col = static_cast<size_t>(copy) * hidden_dim;
  const size_t key_rank = key_col / slice;
  const size_t key_local = key_col % slice;
  const int split = static_cast<int>(slice - key_local);
  const size_t first = (key_rank * token_num + token) * slice + key_local;
  const size_t second = split < hidden_dim ? ((key_rank + 1) * token_num + token) * slice : first;
  const size_t value_col = static_cast<size_t>(hc_mult) * hidden_dim;
  const __nv_bfloat16* value = kv + ((value_col / slice) * token_num + token) * slice + value_col % slice;
  const __nv_bfloat16* h_in = hidden + (static_cast<size_t>(token) * hc_mult + copy) * hidden_dim;
  __nv_bfloat16* h_out = out + (static_cast<size_t>(token) * hc_mult + copy) * hidden_dim;
  const __nv_bfloat16* w_q = q_weight + copy * hidden_dim;
  const __nv_bfloat16* w_k = k_weight + copy * hidden_dim;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  if (input_ids != nullptr && input_ids[token] == image_token_id) {
    for (int i = kStage ? threadIdx.x : lane; i < hidden_dim; i += kStage ? blockDim.x : warpSize) {
      h_out[i] = h_in[i];
    }
    return;
  }

  // One block stages a pair for small batches; warp 0 retains the original reduction order.
  extern __shared__ float staged[];
  auto* staged_hk = reinterpret_cast<__nv_bfloat162*>(staged);
  __shared__ float block_gate;
  if constexpr (kStage) {
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
      staged_hk[i] = __halves2bfloat162(h_in[i], kv[i < split ? first + i : second + (i - split)]);
      staged[hidden_dim + i] = __bfloat162float(w_q[i]) * __bfloat162float(w_k[i]);
    }
    __syncthreads();
  }

  float gate = 0.0f;
  if (!kStage || threadIdx.x < warpSize) {
    float sum_h2 = 0.0f;
    float sum_key2 = 0.0f;
    float dot = 0.0f;
    for (int i = lane; i < hidden_dim; i += warpSize) {
      const float h = kStage ? __low2float(staged_hk[i]) : __bfloat162float(h_in[i]);
      const float key_value =
          kStage ? __high2float(staged_hk[i]) : __bfloat162float(kv[i < split ? first + i : second + (i - split)]);
      const float weight = kStage ? staged[hidden_dim + i] : __bfloat162float(w_q[i]) * __bfloat162float(w_k[i]);
      sum_h2 += h * h;
      sum_key2 += key_value * key_value;
      dot += h * weight * key_value;
    }
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      sum_h2 += __shfl_down_sync(0xffffffffu, sum_h2, offset);
      sum_key2 += __shfl_down_sync(0xffffffffu, sum_key2, offset);
      dot += __shfl_down_sync(0xffffffffu, dot, offset);
    }

    if (lane == 0) {
      const float rstd = rsqrtf(sum_h2 / hidden_dim + eps) * rsqrtf(sum_key2 / hidden_dim + eps);
      const float score = dot * rstd * rsqrtf(static_cast<float>(hidden_dim));
      const float magnitude = copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score);
      gate = 1.0f / (1.0f + __expf(-magnitude));
    }
  }
  if constexpr (kStage) {
    if (threadIdx.x == 0) block_gate = gate;
    __syncthreads();
    gate = block_gate;
  } else {
    gate = __shfl_sync(0xffffffffu, gate, 0);
  }

  for (int i = kStage ? threadIdx.x : lane; i < hidden_dim; i += kStage ? blockDim.x : warpSize) {
    const float h = kStage ? __low2float(staged_hk[i]) : __bfloat162float(h_in[i]);
    h_out[i] = __float2bfloat16(h + gate * __bfloat162float(value[i]));
  }
}

// fp16 -> bf16, one element per thread. Used for the fp16 Engram table, which has no scale to dequantize with.
__global__ void EngramCastF16ToBf16Kernel(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out,
                                          int64_t element_num) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < element_num) {
    out[i] = __float2bfloat16(__half2float(in[i]));
  }
}

}  // namespace

void LaunchEngramCastF16ToBf16(const void* fp16_in, void* bf16_out, int64_t element_num, void* stream) {
  if (element_num <= 0) {
    return;
  }
  const int blocks = static_cast<int>((element_num + kDequantThreads - 1) / kDequantThreads);
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  EngramCastF16ToBf16Kernel<<<blocks, kDequantThreads, 0, cuda_stream>>>(
      static_cast<const __half*>(fp16_in), static_cast<__nv_bfloat16*>(bf16_out), element_num);
}

void LaunchEngramDequant(const void* fp8_data, const void* e8m0_scale, void* bf16_out, int64_t element_num,
                         int block_size, void* stream) {
  if (element_num <= 0 || block_size <= 0) {
    return;
  }
  const int blocks = static_cast<int>((element_num + kDequantThreads - 1) / kDequantThreads);
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  constexpr auto kernel = EngramDequantKernel;
  LAUNCH_KERNEL_WITH_PDL(kernel, blocks, kDequantThreads, 0, cuda_stream, static_cast<const __nv_fp8_e4m3*>(fp8_data),
                         static_cast<const uint8_t*>(e8m0_scale), static_cast<__nv_bfloat16*>(bf16_out), element_num,
                         block_size);
}

void LaunchEngramGate(const void* residual, const void* kv, const void* q_weight, const void* k_weight, void* out,
                      int token_num, int hc_mult, int hidden_dim, float eps, void* stream, const int32_t* input_ids,
                      int32_t image_token_id) {
  CheckGateArguments({EngramKvLayoutType::kTokenMajor, 1}, residual, kv, q_weight, k_weight, out, token_num, hc_mult,
                     hidden_dim);
  const int total_pairs = token_num * hc_mult;
  if (total_pairs <= 0 || hidden_dim <= 0) {
    return;
  }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  // One warp handles one (token, hc copy) pair, so a block of kGateThreads covers 8 pairs.
  const int blocks = (total_pairs * kWarpSize + kGateThreads - 1) / kGateThreads;
  constexpr auto kernel = EngramGateKernel;
  LAUNCH_KERNEL_WITH_PDL(kernel, blocks, kGateThreads, 0, cuda_stream, static_cast<const __nv_bfloat16*>(residual),
                         static_cast<const __nv_bfloat16*>(kv), static_cast<const __nv_bfloat16*>(q_weight),
                         static_cast<const __nv_bfloat16*>(k_weight), static_cast<__nv_bfloat16*>(out), total_pairs,
                         hc_mult, hidden_dim, eps, input_ids, image_token_id);
}

void LaunchEngramGateWithLayout(const void* residual, const void* kv, const void* q_weight, const void* k_weight,
                                void* out, int token_num, int hc_mult, int hidden_dim, float eps, void* stream,
                                const int32_t* input_ids, int32_t image_token_id, EngramKvLayout layout) {
  CheckGateArguments(layout, residual, kv, q_weight, k_weight, out, token_num, hc_mult, hidden_dim);
  if (layout.type == EngramKvLayoutType::kTokenMajor) {
    LaunchEngramGate(residual, kv, q_weight, k_weight, out, token_num, hc_mult, hidden_dim, eps, stream, input_ids,
                     image_token_id);
    return;
  }
  if (token_num <= 0) return;
  const bool stage = hidden_dim == 5120 && token_num <= 128;
  const int blocks = stage ? token_num * 4 : (token_num * 4 * kWarpSize + kGateThreads - 1) / kGateThreads;
  const size_t smem = stage ? 2 * hidden_dim * sizeof(float) : 0;
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  auto kernel = stage ? EngramRankMajorGateKernel<true> : EngramRankMajorGateKernel<false>;
  LAUNCH_KERNEL_WITH_PDL(kernel, blocks, kGateThreads, smem, cuda_stream, static_cast<const __nv_bfloat16*>(residual),
                         static_cast<const __nv_bfloat16*>(kv), static_cast<const __nv_bfloat16*>(q_weight),
                         static_cast<const __nv_bfloat16*>(k_weight), static_cast<__nv_bfloat16*>(out), token_num,
                         hidden_dim, eps, input_ids, image_token_id);
}

}  // namespace ksana_llm
