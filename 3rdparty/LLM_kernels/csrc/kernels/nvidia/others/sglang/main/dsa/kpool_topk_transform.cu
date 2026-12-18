/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

/*
 * Adapted from
 * https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/jit/csrc/dsa/kpool_topk_transform.cuh
 *
 * Copyright 2023-2024 SGLang Team
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "csrc/kernels/nvidia/others/sglang/main/dsa/kpool_topk_transform.h"

#include <cstddef>

#include <cuda_fp16.h>

#include "csrc/kernels/nvidia/others/sglang/main/include/sgl_kernel/pdl_compat.cuh"
#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels {
namespace nvidia {
namespace kpool {
namespace {

#ifndef C10_LIKELY
#  define C10_LIKELY(expr) (__builtin_expect(static_cast<bool>(expr), 1))
#endif

// index_topk / index_kpool = 2048 / 4
#ifndef SGL_GROUP_TOPK
#  define SGL_GROUP_TOPK 512
#endif

// Compile-time pool-level top-k (number of groups selected per row).
inline constexpr int kGroupTopK = SGL_GROUP_TOPK;
inline constexpr int kThreadsPerBlock = 1024;

// Reduced from 128KB to 32KB to improve occupancy.
// Each radix pass needs at most ~K candidates in the threshold bin,
// so 4K entries per round (2 rounds = 8K entries = 32KB) is sufficient.
inline constexpr std::size_t kSmem = 8 * 1024 * sizeof(uint32_t);  // 32KB (bytes)

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B] or nullptr
  int32_t* __restrict__ indices;           // unused here (kept for layout parity)
  const int32_t* __restrict__ lengths;     // [B]
  int64_t input_stride;
};

__device__ __forceinline__ auto convert_to_uint8(float x) -> uint8_t {
  __half h = __float2half_rn(x);
  uint16_t bits = __half_as_ushort(h);
  uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

__device__ __forceinline__ auto convert_to_uint32(float x) -> uint32_t {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

template <int K>
__device__ void fast_topk_cuda_tl_impl(const float* __restrict__ input, int* __restrict__ index, int row_start,
                                       int length) {
  // An optimized topk kernel copied from tilelang kernel
  // We assume length > K here, or it will crash
  int topk = K;
  constexpr auto BLOCK_SIZE = 1024;
  constexpr auto RADIX = 256;
  constexpr auto SMEM_INPUT_SIZE = kSmem / (2 * sizeof(int));

  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ int s_num_input[2];

  auto& s_histogram = s_histogram_buf[0];
  // allocate for two rounds
  extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;

  // stage 1: 8bit coarse histogram
  if (tx < RADIX + 1) s_histogram[tx] = 0;
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = convert_to_uint8(input[idx + row_start]);
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  const auto run_cumsum = [&] {
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
      static_assert(1 << 8 == RADIX);
      if (C10_LIKELY(tx < RADIX)) {
        const auto j = 1 << i;
        const auto k = i & 1;
        auto value = s_histogram_buf[k][tx];
        if (tx < RADIX - j) {
          value += s_histogram_buf[k][tx + j];
        }
        s_histogram_buf[k ^ 1][tx] = value;
      }
      __syncthreads();
    }
  };

  run_cumsum();
  if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
    s_threshold_bin_id = tx;
    s_num_input[0] = 0;
    s_counter = 0;
  }
  __syncthreads();

  const auto threshold_bin = s_threshold_bin_id;
  topk -= s_histogram[threshold_bin + 1];

  if (topk == 0) {
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto bin = static_cast<int>(convert_to_uint8(input[idx + row_start]));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      }
    }
    __syncthreads();
    return;
  } else {
    __syncthreads();
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    __syncthreads();

    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto raw_input = input[idx + row_start];
      const auto bin = static_cast<int>(convert_to_uint8(raw_input));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      } else if (bin == threshold_bin) {
        const auto pos = ::atomicAdd(&s_num_input[0], 1);
        /// NOTE: (dark) fuse the histogram computation here
        if (C10_LIKELY(pos < SMEM_INPUT_SIZE)) {
          s_input_idx[0][pos] = idx;
          const auto bin = convert_to_uint32(raw_input);
          const auto sub_bin = (bin >> 24) & 0xFF;
          ::atomicAdd(&s_histogram[sub_bin], 1);
        }
      }
    }
    __syncthreads();
  }

  // stage 2: refine with 8bit radix passes
#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    __shared__ int s_last_remain;
    const auto r_idx = round % 2;

    // clip here to prevent overflow
    const auto _raw_num_input = s_num_input[r_idx];
    const auto num_input = (_raw_num_input < int(SMEM_INPUT_SIZE)) ? _raw_num_input : int(SMEM_INPUT_SIZE);

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
      s_threshold_bin_id = tx;
      s_num_input[r_idx ^ 1] = 0;
      s_last_remain = topk - s_histogram[tx + 1];
    }
    __syncthreads();

    const auto threshold_bin = s_threshold_bin_id;
    topk -= s_histogram[threshold_bin + 1];

    if (topk == 0) {
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(input[idx + row_start]) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        }
      }
      __syncthreads();
      break;
    } else {
      __syncthreads();
      if (tx < RADIX + 1) {
        s_histogram[tx] = 0;
      }
      __syncthreads();
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto raw_input = input[idx + row_start];
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(raw_input) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        } else if (bin == threshold_bin) {
          if (round == 3) {
            const auto pos = ::atomicAdd(&s_last_remain, -1);
            if (pos > 0) {
              index[K - pos] = idx;
            }
          } else {
            const auto pos = ::atomicAdd(&s_num_input[r_idx ^ 1], 1);
            if (C10_LIKELY(pos < SMEM_INPUT_SIZE)) {
              /// NOTE: (dark) fuse the histogram computation here
              s_input_idx[r_idx ^ 1][pos] = idx;
              const auto bin = convert_to_uint32(raw_input);
              const auto sub_bin = (bin >> (offset - 8)) & 0xFF;
              ::atomicAdd(&s_histogram[sub_bin], 1);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ int32_t page_to_indices(const int32_t* __restrict__ page_table, uint32_t i,
                                                   uint32_t page_bits) {
  const uint32_t mask = (1u << page_bits) - 1u;
  return (page_table[i >> page_bits] << page_bits) | (i & mask);
}

__device__ __forceinline__ int32_t transform_kpool_token(int32_t raw_token,
                                                         const int32_t* __restrict__ page_table_entry,
                                                         uint32_t page_bits) {
  if (page_table_entry != nullptr) {
    return page_to_indices(page_table_entry, static_cast<uint32_t>(raw_token), page_bits);
  }
  return raw_token;
}

template <int K, bool kUsePDL, bool kIsPrefill>
__global__ __launch_bounds__(kThreadsPerBlock) void kpool_topk_transform_kernel(
    const __grid_constant__ FastTopKParams params, int32_t* __restrict__ dst_token_indices, const int64_t dst_stride,
    const int32_t pool_size, const int32_t token_topk, const int32_t out_cols, const int32_t* __restrict__ page_table,
    const int64_t page_table_stride, const uint32_t page_bits, const int32_t* __restrict__ batch_indices,
    uint32_t extend_len, const int32_t* __restrict__ seq_lens) {
  const auto& [input, row_starts, _, lengths, input_stride] = params;
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto tid = threadIdx.x;
  uint32_t batch_id;
  if constexpr (kIsPrefill) {
    batch_id = static_cast<uint32_t>(batch_indices[bid]);
  } else {
    batch_id = bid / extend_len;
  }
  const auto row_start = row_starts == nullptr ? 0 : row_starts[bid];
  const auto length = lengths[bid];
  const auto score = input + bid * input_stride;
  const auto dst = dst_token_indices + bid * dst_stride;
  const auto page_table_entry = page_table == nullptr ? nullptr : page_table + batch_id * page_table_stride;
  const bool append_tail = seq_lens != nullptr;
  const auto full_pool_token_len = length * pool_size;
  const auto history_len = full_pool_token_len < token_topk ? full_pool_token_len : token_topk;
  const auto tail_count = append_tail ? seq_lens[bid] % pool_size : 0;

  PDLWaitPrimary<kUsePDL>();

  if (length <= K) {
    for (int col = tid; col < out_cols; col += kThreadsPerBlock) {
      if (col < history_len) {
        const auto group_rank = col / pool_size;
        const auto slot = col % pool_size;
        const auto raw_token = group_rank * pool_size + slot;
        dst[col] = transform_kpool_token(raw_token, page_table_entry, page_bits);
      } else if (append_tail && col < history_len + tail_count) {
        const auto raw_token = length * pool_size + (col - history_len);
        dst[col] = transform_kpool_token(raw_token, page_table_entry, page_bits);
      } else {
        dst[col] = -1;
      }
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  __shared__ int s_indices[K];
  fast_topk_cuda_tl_impl<K>(score, s_indices, row_start, length);
  for (int col = tid; col < out_cols; col += kThreadsPerBlock) {
    if (col < history_len) {
      const auto group_rank = col / pool_size;
      const auto group_id = s_indices[group_rank];
      const auto slot = col % pool_size;
      const auto raw_token = group_id * pool_size + slot;
      dst[col] = transform_kpool_token(raw_token, page_table_entry, page_bits);
    } else if (append_tail && col < history_len + tail_count) {
      const auto raw_token = length * pool_size + (col - history_len);
      dst[col] = transform_kpool_token(raw_token, page_table_entry, page_bits);
    } else {
      dst[col] = -1;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <auto* f, std::size_t kMaxDynamicSMEM>
inline void setup_kernel_smem_once() {
  [[maybe_unused]] static const auto result = [] {
    return ::cudaFuncSetAttribute(reinterpret_cast<const void*>(f), ::cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(kMaxDynamicSMEM));
  }();
  (void)result;
}

}  // namespace

// ---------------------------------------------------------------------------
// Host-side launcher
// ---------------------------------------------------------------------------
void launch_kpool_topk_transform(const float* score, int64_t score_stride, const int32_t* lengths,
                                 int32_t* dst_token_indices, int64_t dst_stride, int32_t pool_size, int32_t out_cols,
                                 const int32_t* page_table, int64_t page_table_stride, uint32_t page_bits,
                                 const int32_t* batch_indices, uint32_t extend_len, const int32_t* row_starts,
                                 const int32_t* seq_lens, uint32_t batch_size, cudaStream_t stream) {
  const auto tail_cols = seq_lens != nullptr ? pool_size - 1 : 0;
  const auto token_topk = kGroupTopK * pool_size;
  const auto min_out_cols = token_topk + tail_cols;

  // out_cols may exceed min_out_cols: callers pad the indices width up to a multiple of
  // 64 (the flash_mla sparse kernels assert topk % TOPK_BLOCK_SIZE == 0 with
  // TOPK_BLOCK_SIZE == 64). The kernel fills the padding columns with -1, which the
  // sparse kernels skip.
  KLLM_KERNEL_CHECK_WITH_INFO(out_cols >= min_out_cols,
                              "launch_kpool_topk_transform: out_cols must be >= %d (kGroupTopK %d * pool_size %d + "
                              "tail_cols %d), got %d",
                              min_out_cols, kGroupTopK, pool_size, tail_cols, out_cols);

  const FastTopKParams params{
      /*.input=*/score,
      /*.row_starts=*/row_starts,
      /*.indices=*/nullptr,
      /*.lengths=*/lengths,
      /*.input_stride=*/score_stride,
  };

  if (batch_indices != nullptr) {
    // Prefill path: direct O(1) lookup from precomputed batch_indices.
    constexpr auto kernel = kpool_topk_transform_kernel<kGroupTopK, /*kUsePDL=*/true, /*kIsPrefill=*/true>;
    setup_kernel_smem_once<kernel, kSmem>();
    LAUNCH_KERNEL_WITH_PDL(kernel, batch_size, kThreadsPerBlock, kSmem, stream, params, dst_token_indices, dst_stride,
                           pool_size, token_topk, out_cols, page_table, page_table_stride, page_bits, batch_indices,
                           extend_len, seq_lens);
  } else {
    // Decode path: uniform work count per batch.
    constexpr auto kernel = kpool_topk_transform_kernel<kGroupTopK, /*kUsePDL=*/true, /*kIsPrefill=*/false>;
    setup_kernel_smem_once<kernel, kSmem>();
    LAUNCH_KERNEL_WITH_PDL(kernel, batch_size, kThreadsPerBlock, kSmem, stream, params, dst_token_indices, dst_stride,
                           pool_size, token_topk, out_cols, page_table, page_table_stride, page_bits, batch_indices,
                           extend_len, seq_lens);
  }
}

}  // namespace kpool
}  // namespace nvidia
}  // namespace llm_kernels
