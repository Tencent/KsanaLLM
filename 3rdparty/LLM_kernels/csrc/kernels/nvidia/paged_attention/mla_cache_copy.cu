/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "mla_cache_copy.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include "quant_utils.cuh"

namespace llm_kernels {
namespace nvidia {

#define MAX_THREADS_PER_BLOCK 1024
#define MAX_BLOCKS_PER_GRID_Y 65535

__device__ int k_chunk_size = 16;

// Copy MLA-kv compressed kv cache to kv blocks.
// This kernel will skip shared prefix blocks, and copy only the kv cache of tokesn that need to be calculated.
//
// Args:
//   k_src:
//     The k need to be copied, not contain prefix part.
//   v_src:
//     The v need to be copyied, not contain prefix part.
//   k_list:
//     A pointer array that contain k block's addr, include the prefix blocks.
//   v_list:
//     A pointer array that contain v block's addr, include the prefix blocks.
//   prefix_offsets:
//     The offset of prefix token num.
//     It's shape is [bs + 1], in format [0, seq1_prefix_len, seq1_prefix_len + seq2_prefix_len, ...]
//   without_prefix_offsets:
//     The offset of non-prefix token num.
//     It's shape is [bs + 1], in format [0, seq1_unique_len, seq1_unique_len + seq2_unique_len, ...]
//   block_offsets:
//     The offset of block num of every seq, include prefix part.
//     It's shape is [bs + 1], in format [0, seq1_block_num, seq1_block_num + seq2_block_num]
//   block_size:
//     The token number of every cache block.
//   bs:
//     The batch size.
//   total_len:
//     The toeken number of all tokens, not include prefix part.
//   k_stride_size:
//     The stride of the k cache of one token.
//   v_stride_size:
//     The stride of the v cache of one token.
//   k_scale:
//     The quantization scale of k value.
//   v_scale:
//     The quantization scale of v value.
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
__global__ void KVCacheCopyKernel(SCALAR_T* k_src, SCALAR_T* v_src, void** k_list, void** v_list,
                                  size_t* prefix_offsets, size_t* without_prefix_offsets, int* block_offsets,
                                  int block_size, int bs, int total_len, int k_stride_size, int v_stride_size,
                                  float k_scale, float v_scale) {
  int token_idx = blockIdx.y + blockIdx.z * gridDim.y;
  if (token_idx >= total_len) {
    return;
  }

  int batch_idx = 0;
  for (batch_idx = 0; batch_idx < bs; batch_idx++) {
    if (token_idx < without_prefix_offsets[batch_idx + 1]) {
      break;
    }
  }

  // The token index in current batch, with prefix part.
  int token_idx_in_batch_with_prefix =
      (prefix_offsets[batch_idx + 1] - prefix_offsets[batch_idx]) + (token_idx - without_prefix_offsets[batch_idx]);
  // The block offset in current batch.
  int block_offset_in_batch = token_idx_in_batch_with_prefix / block_size;
  // The token offset in current block.
  int token_offset_in_block = token_idx_in_batch_with_prefix % block_size;

  CACHE_T* k_dst_base = reinterpret_cast<CACHE_T*>(k_list[block_offsets[batch_idx] + block_offset_in_batch]);
  CACHE_T* v_dst_base = reinterpret_cast<CACHE_T*>(v_list[block_offsets[batch_idx] + block_offset_in_batch]);
  SCALAR_T* k_src_ptr = k_src + token_idx * k_stride_size;
  SCALAR_T* v_src_ptr = v_src + token_idx * v_stride_size;

  // For every token, the content is :
  // +------------------+---------+
  // |v1 v2 v3 v4 v5 v6 | k1 k2 k3|
  // +------------------+---------+
  // |    v_stride      | k_stride|
  // +------------------+---------+

  // Process k
  for (int head_size_i = threadIdx.x; head_size_i < k_stride_size; head_size_i += blockDim.x) {
    int k_dst_index = token_offset_in_block * (k_stride_size + v_stride_size) + (v_stride_size + head_size_i);
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kAuto) {
      k_dst_base[k_dst_index] = k_src_ptr[head_size_i];
    } else {
      k_dst_base[k_dst_index] = fp8::scaled_convert<CACHE_T, SCALAR_T, KV_DTYPE>(k_src_ptr[head_size_i], k_scale);
    }
  }

  // Process v
  for (int head_size_i = threadIdx.x; head_size_i < v_stride_size; head_size_i += blockDim.x) {
    int v_dst_index = token_offset_in_block * (k_stride_size + v_stride_size) + head_size_i;
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kAuto) {
      v_dst_base[v_dst_index] = v_src_ptr[head_size_i];
    } else {
      v_dst_base[v_dst_index] = fp8::scaled_convert<CACHE_T, SCALAR_T, KV_DTYPE>(v_src_ptr[head_size_i], v_scale);
    }
  }
}

// Extend memory buffer, used to reset Q & K & V size for flash attn in prefill stage.
// This kernel will extand
//     [num_tokens_without_prefix, num_heads, head_size]
// to
//     [num_tokens_with_prefix, num_heads, head_size]
//
// Args:
//   q_src:
//   k_src:
//   v_src: The q & k & v source buffer.
//   q_out:
//   k_out:
//   v_out: The q & k & v destinct buffer.
//   prefix_offsets:
//     The offset of prefix token num.
//     It's shape is [batch_size + 1], in format [0, seq1_prefix_len, seq1_prefix_len + seq2_prefix_len, ...]
//   without_prefix_offsets:
//     The offset of non-prefix token num.
//     It's shape is [batch_size + 1], in format [0, seq1_unique_len, seq1_unique_len + seq2_unique_len, ...]
//   num_heads:
//     The head number.
//   head_size:
//    The dim of every head.
//   batch_size
//     The batch size.
//   total_len_without_prefix:
//     The toeken number of all tokens, not include prefix part.
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
__global__ void ExtendQKVPrefixWithEmptyKernel(SCALAR_T* q_src, SCALAR_T* k_src, SCALAR_T* v_src, SCALAR_T* q_out,
                                               SCALAR_T* k_out, SCALAR_T* v_out, size_t* prefix_offsets,
                                               size_t* without_prefix_offsets, int num_heads, int head_size,
                                               int batch_size, int total_len_without_prefix) {
  int token_idx = blockIdx.y + blockIdx.z * gridDim.y;
  if (token_idx >= total_len_without_prefix) {
    return;
  }

  int batch_idx = 0;
  for (batch_idx = 0; batch_idx < batch_size; batch_idx++) {
    if (token_idx < without_prefix_offsets[batch_idx + 1]) {
      break;
    }
  }

  int token_stride_size = num_heads * head_size;
  int total_token_idx = prefix_offsets[batch_idx + 1] + token_idx;

  // Process every head
  for (int head_idx = blockIdx.x; head_idx < num_heads; head_idx += gridDim.x) {
    for (int head_dim_idx = threadIdx.x; head_dim_idx < head_size; head_dim_idx += blockDim.x) {
      int src_offset = (token_idx * token_stride_size) + (head_idx * head_size) + head_dim_idx;
      int dst_offset = (total_token_idx * token_stride_size) + (head_idx * head_size) + (head_dim_idx);
      q_out[dst_offset] = q_src[src_offset];
      k_out[dst_offset] = k_src[src_offset];
      v_out[dst_offset] = v_src[src_offset];
    }
  }
}

// Copy prefix k_pe to memory buffer, used to prepare k-input for flash attn.
// This kernel will replicate k_pe to all dst head_nums, the result buffer shape is:
//     [num_tokens_with_prefix, num_heads, qk_nope_head_dim+qk_rope_head_dim]
//
// Args:
//   k_out: The k output buffer.
//   k_list: The k cache block pointer list.
//   src_stride_size: The stride size of k block.
//   src_copy_offset: The offset of data to copy from.
//   src_copy_len: The length of every head to copy.
//   dst_num_heads: The head number of destinct k.
//   dst_head_size: The head size of destinct k.
//   dst_copy_offset: The offset of data to copy to.
//   prefix_offsets:
//     The offset of prefix token num.
//     It's shape is [batch_size + 1], in format [0, seq1_prefix_len, seq1_prefix_len + seq2_prefix_len, ...]
//   without_prefix_offsets:
//     The offset of non-prefix token num.
//     It's shape is [batch_size + 1], in format [0, seq1_unique_len, seq1_unique_len + seq2_unique_len, ...]
//   block_offsets:
//     The offset of block num of every seq, include prefix part.
//     It's shape is [bs + 1], in format [0, seq1_block_num, seq1_block_num + seq2_block_num]
//   block_size:
//     The token number of every cache block.
//   batch_size
//     The batch size.
//   total_prefix_len:
//     The toeken number of all tokens, prefix part only.
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
__global__ void CopyKeyBlockWithReplicationKernel(SCALAR_T* k_out, void** k_list, int src_stride_size,
                                                  int src_copy_offset, int src_copy_len, int dst_num_heads,
                                                  int dst_head_size, int dst_copy_offset, size_t* prefix_offsets,
                                                  size_t* without_prefix_offsets, int* block_offsets, int block_size,
                                                  int batch_size, int total_prefix_len) {
  int prefix_token_idx = blockIdx.y + blockIdx.z * gridDim.y;
  if (prefix_token_idx >= total_prefix_len) {
    return;
  }

  int batch_idx = 0;
  for (batch_idx = 0; batch_idx < batch_size; batch_idx++) {
    if (prefix_token_idx < prefix_offsets[batch_idx + 1]) {
      break;
    }
  }

  int token_offset_in_batch = prefix_token_idx - (prefix_offsets[batch_idx]);
  int block_offset_in_batch = token_offset_in_batch / block_size;
  int token_offset_in_block = token_offset_in_batch % block_size;

  CACHE_T* k_block_base = reinterpret_cast<CACHE_T*>(k_list[block_offsets[batch_idx] + block_offset_in_batch]);

  // The index of total seq len, include prefix and unique part.
  int total_token_idx = prefix_token_idx + without_prefix_offsets[batch_idx];

  // Process every dimension.
  for (int src_dim_idx = threadIdx.x; src_dim_idx < src_stride_size; src_dim_idx += blockDim.x) {
    if (src_dim_idx < src_copy_offset || src_dim_idx >= src_copy_offset + src_copy_len) {
      continue;
    }

    int delta_idx = dst_copy_offset + (src_dim_idx - src_copy_offset);

    // copy k_pe to N copies.
    int src_offset = (token_offset_in_block * src_stride_size) + src_dim_idx;
    for (int dst_head_idx = 0; dst_head_idx < dst_num_heads; ++dst_head_idx) {
      int dst_offset = (total_token_idx * dst_num_heads * dst_head_size) + (dst_head_idx * dst_head_size) + delta_idx;
      k_out[dst_offset] = k_block_base[src_offset];
    }
  }
}

// Copy prefix v block to memory buffer, used to prepare v-input for flash attn.
// This kernel will copy compressed_kv to a memory buffer of shape:
//     [num_prefix_tokens, kv_lora_rank]
//
// Args:
//   v_out: The v output buffer.
//   v_list: The cache block pointer list.
//   src_stride_size: The stride size of k block.
//   src_copy_offset: The offset of data to copy from.
//   src_copy_len: The length of every head to copy.
//   dst_stride_size: The stride size of destinct memory buffer.
//   prefix_offsets:
//     The offset of prefix token num.
//     It's shape is [batch_size + 1], in format [0, seq1_prefix_len, seq1_prefix_len + seq2_prefix_len, ...]
//   without_prefix_offsets:
//     The offset of non-prefix token num.
//     It's shape is [batch_size + 1], in format [0, seq1_unique_len, seq1_unique_len + seq2_unique_len, ...]
//   block_offsets:
//     The offset of block num of every seq, include prefix part.
//     It's shape is [bs + 1], in format [0, seq1_block_num, seq1_block_num + seq2_block_num]
//   block_size:
//     The token number of every cache block.
//   batch_size
//     The batch size.
//   total_prefix_len:
//     The toeken number of all tokens, prefix part only.
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
__global__ void CopyValueBlockToBufferKernel(SCALAR_T* v_out, void** v_list, int src_stride_size, int src_copy_offset,
                                             int src_copy_len, int dst_stride_size, size_t* prefix_offsets,
                                             size_t* without_prefix_offsets, int* block_offsets, int block_size,
                                             int batch_size, int total_prefix_len) {
  int prefix_token_idx = blockIdx.y + blockIdx.z * gridDim.y;
  if (prefix_token_idx >= total_prefix_len) {
    return;
  }

  int batch_idx = 0;
  for (batch_idx = 0; batch_idx < batch_size; batch_idx++) {
    if (prefix_token_idx < prefix_offsets[batch_idx + 1]) {
      break;
    }
  }

  int token_offset_in_batch = prefix_token_idx - (prefix_offsets[batch_idx]);
  int block_offset_in_batch = token_offset_in_batch / block_size;
  int token_offset_in_block = token_offset_in_batch % block_size;

  CACHE_T* v_block_base = reinterpret_cast<CACHE_T*>(v_list[block_offsets[batch_idx] + block_offset_in_batch]);

  // Process every dimension.
  for (int src_dim_idx = threadIdx.x; src_dim_idx < src_stride_size; src_dim_idx += blockDim.x) {
    if (src_dim_idx < src_copy_offset || src_dim_idx >= src_copy_offset + src_copy_len) {
      continue;
    }

    int delta_idx = src_dim_idx - src_copy_offset;

    // copy k_pe to N copies.
    int src_offset = (token_offset_in_block * src_stride_size) + src_dim_idx;
    int dst_offset = (prefix_token_idx * dst_stride_size) + delta_idx;
    v_out[dst_offset] = v_block_base[src_offset];
  }
}

// Fill prefix kv to memory buffer, used to prepare kv-input for flash attn.
// This kernel will fill
//     [num_prefix_tokens, num_heads, qk_nope_head_dim]
// to
//     [num_total_tokens, num_heads, qk_nope_head_dim+qk_rope_head_dim]
//
// Args:
//   k_out:
//   v_out: The kv destinct buffer.
//   k_src:
//   v_src: The kv source buffer.
//   prefix_offsets:
//     The offset of prefix token num.
//     It's shape is [batch_size + 1], in format [0, seq1_prefix_len, seq1_prefix_len + seq2_prefix_len, ...]
//   without_prefix_offsets:
//     The offset of non-prefix token num.
//     It's shape is [batch_size + 1], in format [0, seq1_unique_len, seq1_unique_len + seq2_unique_len, ...]
//   num_heads:        The head number.
//   src_head_size:    The dim of src.
//   dst_head_size:    The dim of dst.
//   batch_size:       The batch size.
//   total_prefix_len: The toeken number of all tokens, prefix part only.
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
__global__ void FillKVPrefixKernel(SCALAR_T* k_out, SCALAR_T* v_out, SCALAR_T* k_src, SCALAR_T* v_src,
                                   size_t* prefix_offsets, size_t* without_prefix_offsets, int num_heads,
                                   int src_head_size, int dst_head_size, int batch_size, int total_prefix_len) {
  int prefix_token_idx = blockIdx.y + blockIdx.z * gridDim.y;
  if (prefix_token_idx >= total_prefix_len) {
    return;
  }

  int batch_idx = 0;
  for (batch_idx = 0; batch_idx < batch_size; batch_idx++) {
    if (prefix_token_idx < prefix_offsets[batch_idx + 1]) {
      break;
    }
  }

  int total_token_idx = prefix_token_idx + without_prefix_offsets[batch_idx];

  int src_stride_size = num_heads * src_head_size;
  int dst_stride_size = num_heads * dst_head_size;

  for (int head_idx = blockIdx.x; head_idx < num_heads; head_idx += gridDim.x) {
    for (int head_dim_idx = threadIdx.x; head_dim_idx < src_head_size; head_dim_idx += blockDim.x) {
      int src_offset = (prefix_token_idx * src_stride_size) + (head_idx * src_head_size) + head_dim_idx;
      int dst_offset = (total_token_idx * dst_stride_size) + (head_idx * dst_head_size) + head_dim_idx;
      k_out[dst_offset] = k_src[src_offset];
      v_out[dst_offset] = v_src[src_offset];
    }
  }
}

// Drain prefix part of attention output, used to restore hidden unit dimension.
// This kernel will drain
//     [num_total_tokens, num_heads, qk_nope_head_dim+qk_rope_head_dim]
// to
//     [num_total_tokens_without_prefix, num_heads, qk_nope_head_dim+qk_rope_head_dim]
//
// Args:
//   out: The drained output.
//   src: The attention output.
//   prefix_offsets:
//     The offset of prefix token num.
//     It's shape is [batch_size + 1], in format [0, seq1_prefix_len, seq1_prefix_len + seq2_prefix_len, ...]
//   without_prefix_offsets:
//     The offset of non-prefix token num.
//     It's shape is [batch_size + 1], in format [0, seq1_unique_len, seq1_unique_len + seq2_unique_len, ...]
//   num_heads:        The head number.
//   head_size:        The dim of every head.
//   batch_size:       The batch size.
//   total_len_without_prefix: The toeken number of all tokens, prefix part only.
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
__global__ void MlaDrainAttnOutPrefixKernel(SCALAR_T* out, SCALAR_T* input, size_t* prefix_offsets,
                                            size_t* without_prefix_offsets, int num_heads, int head_size,
                                            int batch_size, int total_len_without_prefix) {
  int token_idx_without_prefix = blockIdx.y + blockIdx.z * gridDim.y;
  if (token_idx_without_prefix >= total_len_without_prefix) {
    return;
  }

  int batch_idx = 0;
  for (batch_idx = 0; batch_idx < batch_size; batch_idx++) {
    if (token_idx_without_prefix < without_prefix_offsets[batch_idx + 1]) {
      break;
    }
  }

  int token_stride_size = num_heads * head_size;
  int total_token_idx = prefix_offsets[batch_idx + 1] + token_idx_without_prefix;

  // Process every head
  for (int head_idx = blockIdx.x; head_idx < num_heads; head_idx += gridDim.x) {
    for (int head_dim_idx = threadIdx.x; head_dim_idx < head_size; head_dim_idx += blockDim.x) {
      int src_offset = (total_token_idx * token_stride_size) + (head_idx * head_size) + (head_dim_idx);
      int dst_offset = (token_idx_without_prefix * token_stride_size) + (head_idx * head_size) + head_dim_idx;
      out[dst_offset] = input[src_offset];
    }
  }
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void MlaKVCacheCopy(SCALAR_T* k_src, SCALAR_T* v_src, void** k_list, void** v_list, size_t* prefix_offsets,
                    size_t* without_prefix_offsets, int* block_offsets, int block_size, int bs, int total_len,
                    int k_stride_size, int v_stride_size, float k_scale, float v_scale, cudaStream_t stream) {
  // There is only one head for MLA-kvcache.
  int grid_y = std::min(total_len, MAX_BLOCKS_PER_GRID_Y);
  int grid_z = (total_len + MAX_BLOCKS_PER_GRID_Y - 1) / MAX_BLOCKS_PER_GRID_Y;
  dim3 grid_shape(1, grid_y, grid_z);

  dim3 block_shape(std::min(std::max(k_stride_size, v_stride_size), MAX_THREADS_PER_BLOCK));
  KVCacheCopyKernel<SCALAR_T, CACHE_T, KV_DTYPE><<<grid_shape, block_shape, 0, stream>>>(
      k_src, v_src, k_list, v_list, prefix_offsets, without_prefix_offsets, block_offsets, block_size, bs, total_len,
      k_stride_size, v_stride_size, k_scale, v_scale);
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void MlaExtendQKVPrefixWithEmpty(SCALAR_T* q_src, SCALAR_T* k_src, SCALAR_T* v_src, SCALAR_T* q_out, SCALAR_T* k_out,
                                 SCALAR_T* v_out, size_t* prefix_offsets, size_t* without_prefix_offsets, int num_heads,
                                 int head_size, int batch_size, int total_len_without_prefix, cudaStream_t stream) {
  int grid_y = std::min(total_len_without_prefix, MAX_BLOCKS_PER_GRID_Y);
  int grid_z = (total_len_without_prefix + MAX_BLOCKS_PER_GRID_Y - 1) / MAX_BLOCKS_PER_GRID_Y;
  dim3 grid_shape(num_heads, grid_y, grid_z);

  dim3 block_shape(std::min(batch_size, MAX_THREADS_PER_BLOCK));
  ExtendQKVPrefixWithEmptyKernel<SCALAR_T, CACHE_T, KV_DTYPE><<<grid_shape, block_shape, 0, stream>>>(
      q_src, k_src, v_src, q_out, k_out, v_out, prefix_offsets, without_prefix_offsets, num_heads, head_size,
      batch_size, total_len_without_prefix);
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void MlaCopyKeyBlockWithReplication(SCALAR_T* k_out, void** k_list, int src_stride_size, int src_copy_offset,
                                    int src_copy_len, int dst_num_heads, int dst_head_size, int dst_copy_offset,
                                    size_t* prefix_offsets, size_t* without_prefix_offsets, int* block_offsets,
                                    int block_size, int batch_size, int total_prefix_len, cudaStream_t stream) {
  int grid_y = std::min(total_prefix_len, MAX_BLOCKS_PER_GRID_Y);
  int grid_z = (total_prefix_len + MAX_BLOCKS_PER_GRID_Y - 1) / MAX_BLOCKS_PER_GRID_Y;
  dim3 grid_shape(1, grid_y, grid_z);

  dim3 block_shape(std::min(batch_size, MAX_THREADS_PER_BLOCK));
  CopyKeyBlockWithReplicationKernel<SCALAR_T, CACHE_T, KV_DTYPE><<<grid_shape, block_shape, 0, stream>>>(
      k_out, k_list, src_stride_size, src_copy_offset, src_copy_len, dst_num_heads, dst_head_size, dst_copy_offset,
      prefix_offsets, without_prefix_offsets, block_offsets, block_size, batch_size, total_prefix_len);
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void MlaCopyValueBlockToBuffer(SCALAR_T* v_out, void** v_list, int src_stride_size, int src_copy_offset,
                               int src_copy_len, int dst_stride_size, size_t* prefix_offsets,
                               size_t* without_prefix_offsets, int* block_offsets, int block_size, int batch_size,
                               int total_prefix_len, cudaStream_t stream) {
  int grid_y = std::min(total_prefix_len, MAX_BLOCKS_PER_GRID_Y);
  int grid_z = (total_prefix_len + MAX_BLOCKS_PER_GRID_Y - 1) / MAX_BLOCKS_PER_GRID_Y;
  dim3 grid_shape(1, grid_y, grid_z);

  dim3 block_shape(std::min(batch_size, MAX_THREADS_PER_BLOCK));
  CopyValueBlockToBufferKernel<SCALAR_T, CACHE_T, KV_DTYPE><<<grid_shape, block_shape, 0, stream>>>(
      v_out, v_list, src_stride_size, src_copy_offset, src_copy_len, dst_stride_size, prefix_offsets,
      without_prefix_offsets, block_offsets, block_size, batch_size, total_prefix_len);
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void MlaFillKVPrefix(SCALAR_T* k_out, SCALAR_T* v_out, SCALAR_T* k_src, SCALAR_T* v_src, size_t* prefix_offsets,
                     size_t* without_prefix_offsets, int num_heads, int src_head_size, int dst_head_size,
                     int batch_size, int total_prefix_len, cudaStream_t stream) {
  int grid_y = std::min(total_prefix_len, MAX_BLOCKS_PER_GRID_Y);
  int grid_z = (total_prefix_len + MAX_BLOCKS_PER_GRID_Y - 1) / MAX_BLOCKS_PER_GRID_Y;
  dim3 grid_shape(1, grid_y, grid_z);

  dim3 block_shape(std::min(batch_size, MAX_THREADS_PER_BLOCK));
  FillKVPrefixKernel<SCALAR_T, CACHE_T, KV_DTYPE>
      <<<grid_shape, block_shape, 0, stream>>>(k_out, v_out, k_src, v_src, prefix_offsets, without_prefix_offsets,
                                               num_heads, src_head_size, dst_head_size, batch_size, total_prefix_len);
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
void MlaDrainAttnOutPrefix(SCALAR_T* out, SCALAR_T* input, size_t* prefix_offsets, size_t* without_prefix_offsets,
                           int num_heads, int head_size, int batch_size, int total_len_without_prefix,
                           cudaStream_t stream) {
  int grid_y = std::min(total_len_without_prefix, MAX_BLOCKS_PER_GRID_Y);
  int grid_z = (total_len_without_prefix + MAX_BLOCKS_PER_GRID_Y - 1) / MAX_BLOCKS_PER_GRID_Y;
  dim3 grid_shape(1, grid_y, grid_z);

  dim3 block_shape(std::min(batch_size, MAX_THREADS_PER_BLOCK));
  MlaDrainAttnOutPrefixKernel<SCALAR_T, CACHE_T, KV_DTYPE><<<grid_shape, block_shape, 0, stream>>>(
      out, input, prefix_offsets, without_prefix_offsets, num_heads, head_size, batch_size, total_len_without_prefix);
}

#define MLA_CACHE_COPY_FUNCTION_DECLARATION(SCALAR_T, CACHE_T, KV_DTYPE)                                               \
  template void MlaKVCacheCopy<SCALAR_T, CACHE_T, KV_DTYPE>(                                                           \
      SCALAR_T * k_src, SCALAR_T * v_src, void** k_list, void** v_list, size_t* prefix_offsets,                        \
      size_t* without_prefix_offsets, int* block_offsets, int block_size, int bs, int total_len, int k_stride_size,    \
      int v_stride_size, float k_scale, float v_scale, cudaStream_t stream);                                           \
  template void MlaExtendQKVPrefixWithEmpty<SCALAR_T, CACHE_T, KV_DTYPE>(                                              \
      SCALAR_T * q_src, SCALAR_T * k_src, SCALAR_T * v_src, SCALAR_T * q_out, SCALAR_T * k_out, SCALAR_T * v_out,      \
      size_t * prefix_offsets, size_t * without_prefix_offsets, int num_heads, int head_size, int batch_size,          \
      int total_len_without_prefix, cudaStream_t stream);                                                              \
  template void MlaCopyKeyBlockWithReplication<SCALAR_T, CACHE_T, KV_DTYPE>(                                           \
      SCALAR_T * k_out, void** k_list, int src_stride_size, int src_copy_offset, int src_copy_len, int dst_num_heads,  \
      int dst_head_size, int dst_copy_offset, size_t* prefix_offsets, size_t* without_prefix_offsets,                  \
      int* block_offsets, int block_size, int batch_size, int total_prefix_len, cudaStream_t stream);                  \
  template void MlaCopyValueBlockToBuffer<SCALAR_T, CACHE_T, KV_DTYPE>(                                                \
      SCALAR_T * v_out, void** v_list, int src_stride_size, int src_copy_offset, int src_copy_len,                     \
      int dst_stride_size, size_t* prefix_offsets, size_t* without_prefix_offsets, int* block_offsets, int block_size, \
      int batch_size, int total_prefix_len, cudaStream_t stream);                                                      \
  template void MlaFillKVPrefix<SCALAR_T, CACHE_T, KV_DTYPE>(                                                          \
      SCALAR_T * k_out, SCALAR_T * v_out, SCALAR_T * k_src, SCALAR_T * v_src, size_t * prefix_offsets,                 \
      size_t * without_prefix_offsets, int num_heads, int src_head_size, int dst_head_size, int batch_size,            \
      int total_prefix_len, cudaStream_t stream);                                                                      \
  template void MlaDrainAttnOutPrefix<SCALAR_T, CACHE_T, KV_DTYPE>(                                                    \
      SCALAR_T * out, SCALAR_T * input, size_t * prefix_offsets, size_t * without_prefix_offsets, int num_heads,       \
      int head_size, int batch_size, int total_len_without_prefix, cudaStream_t stream);

MLA_CACHE_COPY_FUNCTION_DECLARATION(float, float, llm_kernels::utils::KVCacheType::kAuto);
MLA_CACHE_COPY_FUNCTION_DECLARATION(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
MLA_CACHE_COPY_FUNCTION_DECLARATION(float, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
MLA_CACHE_COPY_FUNCTION_DECLARATION(half, half, llm_kernels::utils::KVCacheType::kAuto);
MLA_CACHE_COPY_FUNCTION_DECLARATION(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
MLA_CACHE_COPY_FUNCTION_DECLARATION(half, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
MLA_CACHE_COPY_FUNCTION_DECLARATION(__nv_bfloat16, __nv_bfloat16, llm_kernels::utils::KVCacheType::kAuto);
MLA_CACHE_COPY_FUNCTION_DECLARATION(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3);
MLA_CACHE_COPY_FUNCTION_DECLARATION(__nv_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2);
#undef MLA_CACHE_COPY_FUNCTION_DECLARATION

}  // namespace nvidia
}  // namespace llm_kernels
