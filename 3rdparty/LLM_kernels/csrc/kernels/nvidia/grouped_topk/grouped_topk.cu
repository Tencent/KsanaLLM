/* Copyright 2025 Tencent Inc.  All rights reserved.
 * Adapted from: https://gist.github.com/whitelok/441146ab3d022bcfa74d07a3a58f2012

==============================================================================*/

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef ENABLE_BFLOAT16
#  include <cuda_bf16.h>
#endif

#include <algorithm>
#include <cmath>
#include <vector>

#include <cub/cub.cuh>

#include "csrc/kernels/nvidia/grouped_topk/grouped_topk.h"

namespace llm_kernels {
namespace nvidia {

static constexpr int32_t kMaxCandidateExpertNum = 256;

template <int MAX_K>
__device__ void GetTopKIndices(const float* data, int* indices, int n, int k) {
  // Local arrays used as heap storage
  float heap_values[MAX_K];
  int heap_indices[MAX_K];

  // Initialize the heap
  for (int i = 0; i < k; i++) {
    heap_values[i] = data[i];
    heap_indices[i] = i;
  }

  // Build min heap
  for (int i = k / 2 - 1; i >= 0; i--) {
    int parent = i;
    while (true) {
      int leftChild = 2 * parent + 1;
      int rightChild = 2 * parent + 2;
      int smallest = parent;

      if (leftChild < k && heap_values[leftChild] < heap_values[smallest]) {
        smallest = leftChild;
      }
      if (rightChild < k && heap_values[rightChild] < heap_values[smallest]) {
        smallest = rightChild;
      }

      if (smallest == parent) break;

      // Swap elements
      float temp_val = heap_values[parent];
      heap_values[parent] = heap_values[smallest];
      heap_values[smallest] = temp_val;

      int temp_idx = heap_indices[parent];
      heap_indices[parent] = heap_indices[smallest];
      heap_indices[smallest] = temp_idx;

      parent = smallest;
    }
  }

  // Process remaining elements
  for (int i = k; i < n; i++) {
    if (data[i] > heap_values[0]) {
      heap_values[0] = data[i];
      heap_indices[0] = i;

      // Sift down
      int parent = 0;
      while (true) {
        int leftChild = 2 * parent + 1;
        int rightChild = 2 * parent + 2;
        int smallest = parent;

        if (leftChild < k && heap_values[leftChild] < heap_values[smallest]) {
          smallest = leftChild;
        }
        if (rightChild < k && heap_values[rightChild] < heap_values[smallest]) {
          smallest = rightChild;
        }

        if (smallest == parent) break;

        float temp_val = heap_values[parent];
        heap_values[parent] = heap_values[smallest];
        heap_values[smallest] = temp_val;

        int temp_idx = heap_indices[parent];
        heap_indices[parent] = heap_indices[smallest];
        heap_indices[smallest] = temp_idx;

        parent = smallest;
      }
    }
  }

  // Extract results
  for (int i = k - 1; i > 0; i--) {
    indices[k - 1 - i] = heap_indices[0];

    heap_values[0] = heap_values[i];
    heap_indices[0] = heap_indices[i];

    int parent = 0;
    int heapSize = i;

    while (true) {
      int leftChild = 2 * parent + 1;
      int rightChild = 2 * parent + 2;
      int smallest = parent;

      if (leftChild < heapSize && heap_values[leftChild] < heap_values[smallest]) {
        smallest = leftChild;
      }
      if (rightChild < heapSize && heap_values[rightChild] < heap_values[smallest]) {
        smallest = rightChild;
      }

      if (smallest == parent) break;

      float temp_val = heap_values[parent];
      heap_values[parent] = heap_values[smallest];
      heap_values[smallest] = temp_val;

      int temp_idx = heap_indices[parent];
      heap_indices[parent] = heap_indices[smallest];
      heap_indices[smallest] = temp_idx;

      parent = smallest;
    }
  }

  indices[k - 1] = heap_indices[0];
}

template <typename T>
__global__ void FusedDSV3GroupedTopkKernel(const T* gating_output, const float* e_bias, float routed_scaling_factor,
                                           float* topk_weights, int32_t* topk_ids, int num_expert_group,
                                           int experts_per_group, int topk_group, int topk) {
  // NOTE(karlluo): refer
  // https://github.com/Chen-XiaoBing/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py#L923 memory refer
  // range:
  //     num_experts * sizeof(float) for original_scores
  //     num_experts * sizeof(float) for scores
  //     num_expert_group * sizeof(float) for group_scores
  //     topk_group * sizeof(int32_t) for group_idx
  //     num_experts * sizeof(float) for groups_mask
  extern __shared__ float buf[];

  uint32_t num_experts = blockDim.x;
  uint32_t global_idx = blockIdx.x * num_experts + threadIdx.x;
  uint32_t group_idx = threadIdx.x / experts_per_group;

  uint32_t buf_offset = 0ul;

  // for sigmoid
  float val = static_cast<float>(gating_output[global_idx]);
  // for add bias
  buf[threadIdx.x] = 1.0f / (1.0f + expf(-val));  // for original_scores
  buf_offset += num_experts;
  __syncthreads();

  buf[threadIdx.x + num_experts] = buf[threadIdx.x] + e_bias[threadIdx.x];  // for scores
  buf_offset += num_experts;
  // load from global memory need sync
  __syncthreads();

  // NOTE(karlluo): for original py code: group_scores = scores.view(num_token, num_expert_group, -1).max(dim=-1).values
  // NOTE(rockcao): But here refer to https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/modeling_deepseek.py#L441,
  // we using scores.view(num_token, num_expert_group, -1).topk(2, -1).sum(-1)
  // [num_token, num_expert_group] get each expert group's max val
  // TODO(karlluo): optimized with shuffle/ballot instruction
  if (threadIdx.x % experts_per_group == 0) {
    float group_max_val_1 = -INFINITY;
    float group_max_val_2 = -INFINITY;
    for (uint32_t expert_idx_in_group = 0; expert_idx_in_group < experts_per_group; ++expert_idx_in_group) {
      if (buf[threadIdx.x + expert_idx_in_group + num_experts] > group_max_val_1) {
        group_max_val_2 = group_max_val_1;
        group_max_val_1 = buf[threadIdx.x + expert_idx_in_group + num_experts];
      } else if (buf[threadIdx.x + expert_idx_in_group + num_experts] > group_max_val_2) {
        group_max_val_2 = buf[threadIdx.x + expert_idx_in_group + num_experts];
      }
    }
    buf[buf_offset + group_idx] = group_max_val_1 + group_max_val_2;
  }
  __syncthreads();

  // NOTE(karlluo): for original py code: group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]  #
  // [num_token, top_k_group]
  int32_t* group_indices = reinterpret_cast<int32_t*>(buf + 2 * num_experts + num_expert_group);
  if (threadIdx.x == 0) {
    GetTopKIndices<kMaxCandidateExpertNum>(static_cast<float*>(buf + 2 * num_experts), group_indices, num_expert_group,
                                           topk_group);
  }
  __syncthreads();

  // NOTE(karlluo): for original py code: tmp_scores = scores.masked_fill(~score_mask.bool(), 0.0)  # [n, e]
  bool is_score_masked = false;
  for (int topk_g_idx = 0; topk_g_idx < topk_group; ++topk_g_idx) {
    if (group_idx == group_indices[topk_g_idx]) {
      is_score_masked = true;
      buf[buf_offset + num_expert_group + topk_group + threadIdx.x] = buf[threadIdx.x + num_experts];
    }
  }
  __syncthreads();
  if (!is_score_masked) {
    buf[buf_offset + num_expert_group + topk_group + threadIdx.x] = 0.0f;
  }
  __syncthreads();

  // NOTE(karlluo): for original py code: topk_ids = torch.topk(tmp_scores, k=topk, dim=-1, sorted=False)[1]
  if (threadIdx.x == 0) {
    GetTopKIndices<kMaxCandidateExpertNum>(static_cast<float*>(buf + buf_offset + num_expert_group + topk_group),
                                           topk_ids + blockIdx.x * topk, num_experts, topk);
  }
  __syncthreads();

  for (int topk_idx = 0; topk_idx < topk; ++topk_idx) {
    if (threadIdx.x == topk_ids[blockIdx.x * topk + topk_idx]) {
      topk_weights[blockIdx.x * topk + topk_idx] = buf[threadIdx.x];
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float expert_sum_val = 0.0f;
    for (int topk_idx = 0; topk_idx < topk; ++topk_idx) {
      expert_sum_val += topk_weights[blockIdx.x * topk + topk_idx];
    }
    for (int topk_idx = 0; topk_idx < topk; ++topk_idx) {
      topk_weights[blockIdx.x * topk + topk_idx] =
          topk_weights[blockIdx.x * topk + topk_idx] / expert_sum_val * routed_scaling_factor;
    }
  }
}

// Main function: Implementation of grouped_topk
template <typename T>
void DeepSeekV3GroupedTopkCudaKernel(const T* gating_output, const float* e_bias, float routed_scaling_factor,
                                     float* topk_weights, int32_t* topk_ids, int tokens_num, int num_experts, int topk,
                                     int num_expert_group, int topk_group, cudaStream_t stream) {
  // NOTE(karlluo): Calculate the number of experts per group
  int experts_per_group = (num_experts + num_expert_group - 1) / num_expert_group;

  dim3 grid_size(tokens_num);
  dim3 block_size(num_experts);

  // NOTE(karlluo): shared memory struct
  //     num_experts * sizeof(float) for original_scores
  //     num_experts * sizeof(float) for scores
  //     num_expert_group * sizeof(float) for group_scores
  //     topk_group * sizeof(int32_t) for group_idx
  //     num_experts * sizeof(float) for groups_mask
  size_t each_token_shm_buf_size = (3 * num_experts + num_expert_group) * sizeof(float) + topk_group * sizeof(int32_t);

  FusedDSV3GroupedTopkKernel<T><<<grid_size, block_size, each_token_shm_buf_size, stream>>>(
      gating_output, e_bias, routed_scaling_factor, topk_weights, topk_ids, num_expert_group, experts_per_group, topk_group, topk);
}

// Wrapper function for external calls
template <typename T>
void InvokeDeepSeekV3GroupedTopk(void* gating_output, void* e_bias, float routed_scaling_factor, void* topk_weights_ptr, void* topk_ids_ptr,
                                 int tokens_num, int num_experts, int topk, int num_expert_group, int topk_group,
                                 cudaStream_t stream) {
  DeepSeekV3GroupedTopkCudaKernel<T>(static_cast<const T*>(gating_output), static_cast<const float*>(e_bias),
                                     routed_scaling_factor, static_cast<float*>(topk_weights_ptr),
                                     static_cast<int32_t*>(topk_ids_ptr), tokens_num, num_experts, topk,
                                     num_expert_group, topk_group, stream);
}

#define INVOKE_DEEPSEEK_V3_GROUPED_TOPK(T)                                                                        \
  template void InvokeDeepSeekV3GroupedTopk<T>(                                                                   \
      void* gating_output, void* e_bias, float routed_scaling_factor, void* topk_weights_ptr, void* topk_ids_ptr, \
      int tokens_num, int num_experts, int topk, int num_expert_group, int topk_group, cudaStream_t stream)

INVOKE_DEEPSEEK_V3_GROUPED_TOPK(float);
INVOKE_DEEPSEEK_V3_GROUPED_TOPK(half);

#ifdef ENABLE_BFLOAT16
INVOKE_DEEPSEEK_V3_GROUPED_TOPK(__nv_bfloat16);
#endif
#undef INVOKE_DEEPSEEK_V3_GROUPED_TOPK

}  // namespace nvidia
}  // namespace llm_kernels