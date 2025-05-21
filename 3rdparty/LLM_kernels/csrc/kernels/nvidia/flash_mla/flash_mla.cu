/*
 * Copyright 2025 Tencent Inc.  All rights reserved.
 * Copyright (c) 2025 DeepSeek
 *
 * MIT License
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * Adapted from
 * [FlashMLA Project] https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/flash_api.cpp
 */

#ifdef ENABLE_FLASH_MLA
#  include <cassert>
#  include <cstdint>
#  include <cstring>
#  include "csrc/kernels/nvidia/flash_mla/flash_fwd_mla_kernel.h"
#  include "csrc/kernels/nvidia/flash_mla/flash_mla.h"

#  include <cutlass/fast_math.h>

#  include <cuda_fp16.h>
#  include <cuda_runtime.h>
#  include <cuda_runtime_api.h>
#  include <device_launch_parameters.h>
namespace llm_kernels {
namespace nvidia {

inline std::vector<size_t> GetStride(std::vector<int> shape) {
  std::vector<size_t> strides(shape.size(), 1);
  for (int i = shape.size() - 2; i >= 0; i--) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
  return strides;
}

inline std::vector<size_t> GetStrideSizeT(std::vector<size_t> shape) {
  std::vector<size_t> strides(shape.size(), 1);
  for (int i = shape.size() - 2; i >= 0; i--) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
  return strides;
}
static int sm_count = 0;
void GetNumSmParts(FlashMlaWorkspaceMap& workspace_param, const int num_heads_per_head_k, const int num_heads_k,
                   int rank, cudaStream_t stream) {
  static constexpr int block_size_m = 64;
  if (sm_count == 0) {
    cudaDeviceProp dprops;
    cudaGetDeviceProperties(&dprops, rank);
    sm_count = dprops.multiProcessorCount;
  }
  workspace_param.num_sm_parts = sm_count / num_heads_k / cutlass::ceil_div(num_heads_per_head_k, block_size_m);
}

size_t ApplyWorkspaceBuffer(void* workspace_ptr, FlashMlaWorkspaceMap& workspace_param, int tokens_num, int num_heads,
                            int seqlen_q, int head_size_v, cudaStream_t stream = nullptr) {
  size_t tile_scheduler_metadata_size = sizeof(int) * workspace_param.num_sm_parts * TileSchedulerMetaDataSize;
  size_t num_splits_size = sizeof(int) * (tokens_num + 1);
  size_t softmax_lse_size = sizeof(float) * tokens_num * num_heads * seqlen_q;
  size_t softmax_lse_accum_size = sizeof(float) * (tokens_num + workspace_param.num_sm_parts) * num_heads * seqlen_q;
  size_t out_accum_size =
      sizeof(float) * (tokens_num + workspace_param.num_sm_parts) * num_heads * seqlen_q * head_size_v;
  void* workspace_align_ptr = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(workspace_ptr) + 1023) & ~1023);
  tile_scheduler_metadata_size = (tile_scheduler_metadata_size + 1023) & ~1023;
  num_splits_size = (num_splits_size + 1023) & ~1023;
  softmax_lse_size = (softmax_lse_size + 1023) & ~1023;
  softmax_lse_accum_size = (softmax_lse_accum_size + 1023) & ~1023;
  out_accum_size = (out_accum_size + 1023) & ~1023;
  char* workspace = reinterpret_cast<char*>(workspace_align_ptr);
  workspace_param.tile_scheduler_metadata_ptr = reinterpret_cast<int*>(workspace);
  workspace += tile_scheduler_metadata_size;

  workspace_param.num_splits_ptr = reinterpret_cast<int*>(workspace);
  workspace += num_splits_size;

  workspace_param.softmax_lse_ptr = reinterpret_cast<float*>(workspace);
  workspace += softmax_lse_size;

  workspace_param.softmax_lse_accum_ptr = reinterpret_cast<float*>(workspace);
  workspace += softmax_lse_accum_size;

  workspace_param.out_accum_ptr = reinterpret_cast<float*>(workspace);
  workspace += out_accum_size;

  size_t total_size = workspace - reinterpret_cast<char*>(workspace_align_ptr);
  // cudaMemsetAsync(workspace_align_ptr, 0, total_size, stream);
  return total_size;
}

void InvokeGetMlaMetadata(int* b_seqlen, FlashMlaWorkspaceMap& workspace_param, int batch_size, cudaStream_t stream) {
  static constexpr int block_size_n = 64;
  static constexpr int fixed_overhead_num_blocks = 5;

  // tile_scheduler_metadata [num_sm_parts, TileSchedulerMetaDataSize]
  // num_splits [tokens_num +  1]
  Mla_metadata_params params = {};
  params.seqlens_k_ptr = b_seqlen;
  params.tile_scheduler_metadata_ptr = workspace_param.tile_scheduler_metadata_ptr;
  params.num_splits_ptr = workspace_param.num_splits_ptr;
  params.batch_size = batch_size;
  params.block_size_n = block_size_n;
  params.fixed_overhead_num_blocks = fixed_overhead_num_blocks;
  params.num_sm_parts = workspace_param.num_sm_parts;
  llm_kernels::nvidia::get_mla_metadata_func(params, stream);
}

template <typename T>
void InvokeFlashMla(T* q, T* k_buffer, void* v_buffer, int q_len, float sm_scale, void* block_table_ptr, void* b_seqlen,
                    void* tile_scheduler_metadata_ptr, void* num_splits_ptr, void* workspace, void* att_out,
                    int batch_size, int num_heads, int kv_lora_rank, int qk_rope_head_dim, int page_size,
                    int max_blocks_per_seq, int rank, size_t block_num, cudaStream_t stream) {
  FlashMlaWorkspaceMap workspace_param = {};

  // q [batch_size, seqlen_q_ori, num_heads_ori, head_size]
  const int seqlen_q_ori = q_len;
  const int num_heads_ori = num_heads;
  const int head_size = kv_lora_rank + qk_rope_head_dim;
  const bool is_casal = seqlen_q_ori != 1;

  // k [num_blocks, page_block_size, num_heads_k, head_size]   = [block_num, page_size, 1, kv_lora_rank +
  // qk_rope_head_dim] v [num_blocks, page_block_size, num_heads_k, head_size_v] = [block_num, page_size, 1,
  // kv_lora_rank]
  const int num_heads_k = 1;
  const int head_size_k = head_size;
  const int head_size_v = kv_lora_rank;

  std::vector<size_t> kcache_stride = GetStrideSizeT(
      {block_num, static_cast<size_t>(page_size), static_cast<size_t>(num_heads_k), static_cast<size_t>(head_size_k)});
  std::vector<size_t> vcache_stride = kcache_stride;

  const int ngroups = num_heads_ori / num_heads_k;
  const int seqlen_q = seqlen_q_ori * ngroups;
  num_heads = num_heads_k;

  // block_table [batch_size, max_blocks_per_seq]
  std::vector<size_t> block_table_stride = GetStride({batch_size, max_blocks_per_seq});

  // o [batch_size, seqlen_q, num_heads, head_size_v] T
  // softmax_lse [batch_size, num_heads, seqlen_q] Float
  std::vector<size_t> o_stride = GetStride({batch_size, seqlen_q, num_heads, head_size_v});
  std::vector<size_t> q_stride = GetStride({batch_size, seqlen_q, num_heads, head_size});

  // tile_scheduler_metadata [num_sm_parts, TileSchedulerMetaDataSize]
  // num_splits [batch_size + 1]
  // const float softmax_scale = 1 / std::sqrt(head_size);
  float softmax_scale = sm_scale;

  // softmax_lse_accum [batch_size, num_sm_parts, num_heads, seqlen_q] Float
  // out_accum [batch_size + num_sm_parts, num_heads, seqlen_q, head_size_v] Float
  GetNumSmParts(workspace_param, seqlen_q_ori * num_heads_ori / num_heads_k, num_heads_k, rank, stream);
  ApplyWorkspaceBuffer(workspace, workspace_param, batch_size, num_heads, seqlen_q, head_size_v);
  if (tile_scheduler_metadata_ptr == nullptr || num_splits_ptr == nullptr) {
    InvokeGetMlaMetadata(reinterpret_cast<int*>(b_seqlen), workspace_param, batch_size, stream);
  } else {
    workspace_param.tile_scheduler_metadata_ptr = reinterpret_cast<int*>(tile_scheduler_metadata_ptr);
    workspace_param.num_splits_ptr = reinterpret_cast<int*>(num_splits_ptr);
  }

  Flash_fwd_mla_params params = {};
  params.b = batch_size;
  params.seqlen_q = seqlen_q;
  params.cu_seqlens_k = reinterpret_cast<int*>(b_seqlen);
  params.h = num_heads;
  params.h_h_k_ratio = num_heads / num_heads_k;
  params.ngroups = ngroups;
  params.is_causal = is_casal;
  params.d = head_size;
  params.d_v = head_size_v;
  params.scale_softmax = softmax_scale;
  params.scale_softmax_log2 = float(softmax_scale * M_LOG2E);
  // Set the pointers and strides.
  params.q_ptr = q;
  params.k_ptr = k_buffer;
  params.v_ptr = v_buffer;
  params.o_ptr = att_out;
  params.softmax_lse_ptr = workspace_param.softmax_lse_ptr;
  // All stride are in elements, not bytes.
  params.q_batch_stride = q_stride[0];
  params.k_batch_stride = kcache_stride[0];
  params.v_batch_stride = vcache_stride[0];
  params.o_batch_stride = o_stride[0];
  params.q_row_stride = head_size;
  params.k_row_stride = kcache_stride[kcache_stride.size() - 3];
  params.v_row_stride = vcache_stride[vcache_stride.size() - 3];
  params.o_row_stride = o_stride[o_stride.size() - 3];
  params.q_head_stride = q_stride[q_stride.size() - 2];
  params.k_head_stride = kcache_stride[kcache_stride.size() - 2];
  params.v_head_stride = vcache_stride[vcache_stride.size() - 2];
  params.o_head_stride = o_stride[o_stride.size() - 2];

  params.block_table = reinterpret_cast<int*>(block_table_ptr);
  params.block_table_batch_stride = block_table_stride[0];
  params.page_block_size = page_size;

  params.tile_scheduler_metadata_ptr = workspace_param.tile_scheduler_metadata_ptr;
  params.num_sm_parts = workspace_param.num_sm_parts;
  params.num_splits_ptr = workspace_param.num_splits_ptr;

  params.softmax_lseaccum_ptr = workspace_param.softmax_lse_accum_ptr;
  params.oaccum_ptr = workspace_param.out_accum_ptr;

  assert(head_size == 576);
  if constexpr (std::is_same<T, half>::value) {
    run_mha_fwd_splitkv_mla<cutlass::half_t, 576>(params, stream);
  } else if constexpr (std::is_same<T, __nv_bfloat16>::value) {
    run_mha_fwd_splitkv_mla<cutlass::bfloat16_t, 576>(params, stream);
  }
}

#  define INVOKE_FLASH_MLA(T)                                                                                         \
    template void InvokeFlashMla(T* q, T* k_buffer, void* v_buffer, int q_len, float sm_scale, void* block_table_ptr, \
                                 void* b_seqlen, void* tile_scheduler_metadata_ptr, void* num_splits_ptr,             \
                                 void* workspace, void* att_out, int tokens_num, int num_heads, int kv_lora_rank,     \
                                 int qk_rope_head_dim, int page_size, int max_blocks_per_seq, int rank,               \
                                 size_t block_num, cudaStream_t stream)
INVOKE_FLASH_MLA(half);
INVOKE_FLASH_MLA(float);
INVOKE_FLASH_MLA(__nv_bfloat16);
#  undef INVOKE_FLASH_MLA

}  // namespace nvidia
}  // namespace llm_kernels
#else
#  include <cutlass/fast_math.h>
#  include <cassert>
#  include <cstdint>
#  include <cstring>
#  include "csrc/kernels/nvidia/flash_mla/flash_mla.h"

#  include <cuda_fp16.h>
#  include <cuda_runtime.h>
#  include <cuda_runtime_api.h>
#  include <device_launch_parameters.h>
namespace llm_kernels {
namespace nvidia {

void InvokeGetMlaMetadata(int* b_seqlen, FlashMlaWorkspaceMap& workspace_param, int tokens_num, cudaStream_t stream) {}
void GetNumSmParts(FlashMlaWorkspaceMap& workspace_param, const int num_heads_per_head_k, const int num_heads_k,
                   int rank, cudaStream_t stream) {}

template <typename T>
void InvokeFlashMla(T* q, T* k_buffer, void* v_buffer, int q_len, float sm_scale, void* block_table_ptr, void* b_seqlen,
                    void* tile_scheduler_metadata_ptr, void* num_splits_ptr, void* workspace, void* att_out,
                    int tokens_num, int num_heads, int kv_lora_rank, int qk_rope_head_dim, int page_size,
                    int max_blocks_per_seq, int rank, size_t block_num, cudaStream_t stream) {}

#  define INVOKE_FLASH_MLA(T)                                                                                         \
    template void InvokeFlashMla(T* q, T* k_buffer, void* v_buffer, int q_len, float sm_scale, void* block_table_ptr, \
                                 void* b_seqlen, void* tile_scheduler_metadata_ptr, void* num_splits_ptr,             \
                                 void* workspace, void* att_out, int tokens_num, int num_heads, int kv_lora_rank,     \
                                 int qk_rope_head_dim, int page_size, int max_blocks_per_seq, int rank,               \
                                 size_t block_num, cudaStream_t stream)
INVOKE_FLASH_MLA(half);
INVOKE_FLASH_MLA(float);
INVOKE_FLASH_MLA(__nv_bfloat16);
#  undef INVOKE_FLASH_MLA
}  // namespace nvidia
}  // namespace llm_kernels
#endif
