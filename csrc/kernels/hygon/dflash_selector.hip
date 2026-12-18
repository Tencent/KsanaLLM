/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "kernels/hygon/dflash_selector.h"

#include <hip/hip_bfloat16.h>
#include <cmath>

namespace ksana_llm {
namespace {

constexpr int kMaxTopK = 64;
constexpr int kTopKThreads = 512;
constexpr int kFastTopK = 16;
constexpr int kFastTopKThreads = 256;
constexpr int kLocalTopKTileTokens = 8192;
constexpr int kLocalTopKValuesPerThread = kLocalTopKTileTokens / kFastTopKThreads;

// Total order used by top-k: larger value first, smaller token id on ties.
// NaN never ranks ahead of anything, so it is never selected.
__device__ __forceinline__ bool TopKBetter(float a_value, uint32_t a_id, float b_value, uint32_t b_id) {
  return a_value > b_value || (a_value == b_value && a_id < b_id);
}

// A unique 48-bit key with the same ordering as TopKBetter. The high 16 bits
// contain the monotonically ordered BF16 value; the low 32 bits reverse token
// ids so a smaller id wins a value tie. NaNs map below every numeric value.
__device__ __forceinline__ uint64_t DFlashTopKKey(uint16_t bits, uint32_t id) {
  const bool is_nan = (bits & 0x7f80u) == 0x7f80u && (bits & 0x007fu) != 0;
  if (is_nan) return 0;
  const uint16_t ordered = (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
  return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(UINT32_MAX - id);
}

// One block per row. Round r selects the best element that ranks strictly
// below the round r-1 pick, so the k rounds yield the sorted top-k without
// per-thread candidate arrays. Unfilled ranks keep the (-inf, UINT32_MAX)
// sentinel, matching the former single-thread insertion sort.
// Single vocabulary pass for the trained DFlash selector (top_k=16). Each
// thread keeps its sorted local top-k; thread 0 then performs a deterministic
// k-way merge of the per-thread lists. A token below rank k in its own list
// cannot be in the block-wide top-k, so this is exactly equivalent to the
// multi-pass implementation below while avoiding k-1 global-memory rescans.
__global__ __launch_bounds__(kFastTopKThreads) void DFlashLogitsTopKFastKernel(const float* logits, float* values,
                                                                               uint32_t* token_ids, int vocab_size,
                                                                               int logits_stride, int top_k) {
  __shared__ float shared_values[kFastTopKThreads][kFastTopK];
  __shared__ uint32_t shared_ids[kFastTopKThreads][kFastTopK];
  __shared__ uint32_t shared_positions[kFastTopKThreads];

  float local_values[kFastTopK];
  uint32_t local_ids[kFastTopK];
  for (int rank = 0; rank < top_k; ++rank) {
    local_values[rank] = -INFINITY;
    local_ids[rank] = UINT32_MAX;
  }

  const int row = blockIdx.x;
  const float* row_logits = logits + static_cast<int64_t>(row) * logits_stride;
  for (int token = threadIdx.x; token < vocab_size; token += blockDim.x) {
    const float value = row_logits[token];
    const uint32_t id = static_cast<uint32_t>(token);
    if (!TopKBetter(value, id, local_values[top_k - 1], local_ids[top_k - 1])) continue;
    int position = top_k - 1;
    while (position > 0 && TopKBetter(value, id, local_values[position - 1], local_ids[position - 1])) {
      local_values[position] = local_values[position - 1];
      local_ids[position] = local_ids[position - 1];
      --position;
    }
    local_values[position] = value;
    local_ids[position] = id;
  }

  for (int rank = 0; rank < top_k; ++rank) {
    shared_values[threadIdx.x][rank] = local_values[rank];
    shared_ids[threadIdx.x][rank] = local_ids[rank];
  }
  shared_positions[threadIdx.x] = 0;
  __syncthreads();

  if (threadIdx.x == 0) {
    for (int rank = 0; rank < top_k; ++rank) {
      float best_value = -INFINITY;
      uint32_t best_id = UINT32_MAX;
      int best_thread = -1;
      for (int thread = 0; thread < kFastTopKThreads; ++thread) {
        const uint32_t position = shared_positions[thread];
        if (position >= static_cast<uint32_t>(top_k)) continue;
        const float candidate_value = shared_values[thread][position];
        const uint32_t candidate_id = shared_ids[thread][position];
        if (TopKBetter(candidate_value, candidate_id, best_value, best_id)) {
          best_value = candidate_value;
          best_id = candidate_id;
          best_thread = thread;
        }
      }
      values[row * top_k + rank] = best_value;
      token_ids[row * top_k + rank] = best_id;
      if (best_thread >= 0) ++shared_positions[best_thread];
    }
  }
}

// Split a large TP-local vocabulary into independent tiles. This exposes enough
// workgroups to use all CUs: the former one-block-per-row kernel only launched
// seven blocks for the production [7, 124160] shape.
__global__ __launch_bounds__(kFastTopKThreads) void DFlashLocalLogitsTopKTilesBf16Kernel(
    const hip_bfloat16* logits, uint16_t* tile_packed, int logits_stride, int packed_stride, int tile_count, int top_k,
    uint32_t vocab_offset, int valid_vocab_size) {
  __shared__ int histogram[4];
  __shared__ int candidate_count;
  __shared__ uint64_t candidates[kFastTopK];

  const int tile = blockIdx.x;
  const int row = blockIdx.y;
  const int tile_begin = tile * kLocalTopKTileTokens;
  const int tile_end = min(tile_begin + kLocalTopKTileTokens, valid_vocab_size);
  const hip_bfloat16* row_logits = logits + static_cast<int64_t>(row) * logits_stride;
  const uint16_t* row_bits = reinterpret_cast<const uint16_t*>(row_logits);
  uint64_t keys[kLocalTopKValuesPerThread];
  int numeric_count = 0;
  for (int index = 0; index < kLocalTopKValuesPerThread; ++index) {
    const int token = tile_begin + threadIdx.x + index * kFastTopKThreads;
    keys[index] = token < tile_end ? DFlashTopKKey(row_bits[token], vocab_offset + static_cast<uint32_t>(token)) : 0;
    numeric_count += keys[index] != 0;
  }
  for (int offset = 32; offset > 0; offset >>= 1) {
    numeric_count += __shfl_down(numeric_count, offset, 64);
  }
  if (threadIdx.x == 0) candidate_count = 0;
  __syncthreads();
  if ((threadIdx.x & 63) == 0) atomicAdd(&candidate_count, numeric_count);
  __syncthreads();
  const int tile_top_k = min(top_k, candidate_count);

  uint64_t desired = 0;
  uint64_t mask = 0;
  int remaining = tile_top_k;
  // Select the kth-largest unique (value, inverse-id) key, two bits at a time.
  for (int bit = 46; bit >= 0; bit -= 2) {
    int local_counts[4] = {0, 0, 0, 0};
    if (threadIdx.x < 4) histogram[threadIdx.x] = 0;
    __syncthreads();
    for (int index = 0; index < kLocalTopKValuesPerThread; ++index) {
      const uint64_t key = keys[index];
      if (key != 0 && (key & mask) == desired) {
        ++local_counts[(key >> bit) & 3u];
      }
    }
    const int lane = threadIdx.x & 63;
    for (int bucket = 0; bucket < 4; ++bucket) {
      int count = local_counts[bucket];
      for (int offset = 32; offset > 0; offset >>= 1) {
        count += __shfl_down(count, offset, 64);
      }
      if (lane == 0) atomicAdd(&histogram[bucket], count);
    }
    __syncthreads();
    for (int bucket = 3; bucket >= 0; --bucket) {
      if (histogram[bucket] >= remaining) {
        desired |= static_cast<uint64_t>(bucket) << bit;
        mask |= static_cast<uint64_t>(3) << bit;
        break;
      }
      remaining -= histogram[bucket];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) candidate_count = 0;
  __syncthreads();
  for (int index = 0; index < kLocalTopKValuesPerThread; ++index) {
    if (keys[index] >= desired && keys[index] != 0) {
      const int output = atomicAdd(&candidate_count, 1);
      if (output < kFastTopK) candidates[output] = keys[index];
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    // Only 16 unique keys remain. A tiny insertion sort is cheaper than
    // another device launch and makes output deterministic.
    const int selected_count = min(candidate_count, tile_top_k);
    for (int index = 1; index < selected_count; ++index) {
      const uint64_t key = candidates[index];
      int position = index;
      while (position > 0 && key > candidates[position - 1]) {
        candidates[position] = candidates[position - 1];
        --position;
      }
      candidates[position] = key;
    }
    hip_bfloat16* packed_bf16 = reinterpret_cast<hip_bfloat16*>(tile_packed);
    const int packed_base = (row * tile_count + tile) * packed_stride;
    for (int rank = 0; rank < top_k; ++rank) {
      const int output = packed_base + rank * 3;
      if (rank < selected_count) {
        const uint32_t id = UINT32_MAX - static_cast<uint32_t>(candidates[rank]);
        packed_bf16[output] = row_logits[id - vocab_offset];
        tile_packed[output + 1] = static_cast<uint16_t>(id);
        tile_packed[output + 2] = static_cast<uint16_t>(id >> 16);
      } else {
        packed_bf16[output] = hip_bfloat16(-INFINITY);
        tile_packed[output + 1] = UINT16_MAX;
        tile_packed[output + 2] = UINT16_MAX;
      }
    }
  }
}

// Each tile is already sorted. Merge tile heads instead of sorting all
// tile_count * top_k candidates again. For the production shape this performs
// only 16 * 16 comparisons per row.
__global__ void DFlashMergeLocalTopKTilesBf16Kernel(const uint16_t* tile_packed, uint16_t* packed, int packed_stride,
                                                    int tile_count, int top_k) {
  if (threadIdx.x != 0) return;
  extern __shared__ int positions[];
  const int row = blockIdx.x;
  const hip_bfloat16* tile_bf16 = reinterpret_cast<const hip_bfloat16*>(tile_packed);
  hip_bfloat16* packed_bf16 = reinterpret_cast<hip_bfloat16*>(packed);
  for (int tile = 0; tile < tile_count; ++tile) positions[tile] = 0;

  const int output_base = row * packed_stride;
  for (int rank = 0; rank < top_k; ++rank) {
    float best_value = -INFINITY;
    uint32_t best_id = UINT32_MAX;
    int best_tile = -1;
    for (int tile = 0; tile < tile_count; ++tile) {
      const int position = positions[tile];
      if (position >= top_k) continue;
      const int input = ((row * tile_count + tile) * packed_stride) + position * 3;
      const float value = static_cast<float>(tile_bf16[input]);
      const uint32_t id =
          static_cast<uint32_t>(tile_packed[input + 1]) | (static_cast<uint32_t>(tile_packed[input + 2]) << 16);
      if (TopKBetter(value, id, best_value, best_id)) {
        best_value = value;
        best_id = id;
        best_tile = tile;
      }
    }
    const int output = output_base + rank * 3;
    packed_bf16[output] = hip_bfloat16(best_value);
    packed[output + 1] = static_cast<uint16_t>(best_id);
    packed[output + 2] = static_cast<uint16_t>(best_id >> 16);
    if (best_tile >= 0) ++positions[best_tile];
  }
}

__global__ void DFlashMergePackedTopKKernel(const uint16_t* gathered, float* values, uint32_t* token_ids,
                                            int candidate_count, int packed_stride, int top_k) {
  if (threadIdx.x != 0) return;
  const int row = blockIdx.x;
  const int packed_base = row * packed_stride;
  const hip_bfloat16* gathered_bf16 = reinterpret_cast<const hip_bfloat16*>(gathered);
  float best_values[kMaxTopK];
  uint32_t best_ids[kMaxTopK];
  for (int rank = 0; rank < top_k; ++rank) {
    best_values[rank] = -INFINITY;
    best_ids[rank] = UINT32_MAX;
  }
  for (int candidate = 0; candidate < candidate_count; ++candidate) {
    const int input = packed_base + candidate * 3;
    const float value = static_cast<float>(gathered_bf16[input]);
    const uint32_t id = static_cast<uint32_t>(gathered[input + 1]) | (static_cast<uint32_t>(gathered[input + 2]) << 16);
    if (!TopKBetter(value, id, best_values[top_k - 1], best_ids[top_k - 1])) continue;
    int position = top_k - 1;
    while (position > 0 && TopKBetter(value, id, best_values[position - 1], best_ids[position - 1])) {
      best_values[position] = best_values[position - 1];
      best_ids[position] = best_ids[position - 1];
      --position;
    }
    best_values[position] = value;
    best_ids[position] = id;
  }
  for (int rank = 0; rank < top_k; ++rank) {
    values[row * top_k + rank] = best_values[rank];
    token_ids[row * top_k + rank] = best_ids[rank];
  }
}

__global__ __launch_bounds__(kTopKThreads) void DFlashLogitsTopKMultiPassKernel(const float* logits, float* values,
                                                                                uint32_t* token_ids, int vocab_size,
                                                                                int logits_stride, int top_k) {
  __shared__ float shared_values[kTopKThreads];
  __shared__ uint32_t shared_ids[kTopKThreads];
  const int row = blockIdx.x;
  const float* row_logits = logits + static_cast<int64_t>(row) * logits_stride;
  float previous_value = INFINITY;
  uint32_t previous_id = 0;
  for (int rank = 0; rank < top_k; ++rank) {
    float best_value = -INFINITY;
    uint32_t best_id = UINT32_MAX;
    for (int token = threadIdx.x; token < vocab_size; token += blockDim.x) {
      const float value = row_logits[token];
      const uint32_t id = static_cast<uint32_t>(token);
      const bool eligible = rank == 0 || TopKBetter(previous_value, previous_id, value, id);
      if (eligible && TopKBetter(value, id, best_value, best_id)) {
        best_value = value;
        best_id = id;
      }
    }
    shared_values[threadIdx.x] = best_value;
    shared_ids[threadIdx.x] = best_id;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
      if (threadIdx.x < stride && TopKBetter(shared_values[threadIdx.x + stride], shared_ids[threadIdx.x + stride],
                                             shared_values[threadIdx.x], shared_ids[threadIdx.x])) {
        shared_values[threadIdx.x] = shared_values[threadIdx.x + stride];
        shared_ids[threadIdx.x] = shared_ids[threadIdx.x + stride];
      }
      __syncthreads();
    }
    previous_value = shared_values[0];
    previous_id = shared_ids[0];
    if (threadIdx.x == 0) {
      values[row * top_k + rank] = previous_value;
      token_ids[row * top_k + rank] = previous_id;
    }
    __syncthreads();
  }
}

__global__ void DFlashSelectorLatticeBf16Kernel(const hip_bfloat16* predecessor, const hip_bfloat16* successor,
                                                const hip_bfloat16* projected_hidden, const uint32_t* candidate_ids,
                                                const float* unary_logits, const uint32_t* anchor_token_ids,
                                                float* scores, int total_edges, int slots, int top_k, int state_rank,
                                                int vocab_size) {
  const int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= total_edges) return;

  int index = edge;
  const int candidate = index % top_k;
  index /= top_k;
  const int predecessor_slot = index % top_k;
  index /= top_k;
  const int slot = index % slots;
  const int batch = index / slots;
  const int candidate_base = (batch * slots + slot) * top_k;
  const uint32_t candidate_id = candidate_ids[candidate_base + candidate];
  const uint32_t predecessor_id =
      slot == 0 ? anchor_token_ids[batch] : candidate_ids[((batch * slots + slot - 1) * top_k) + predecessor_slot];
  if (candidate_id >= static_cast<uint32_t>(vocab_size) || predecessor_id >= static_cast<uint32_t>(vocab_size)) {
    scores[edge] = -INFINITY;
    return;
  }

  float value = unary_logits[candidate_base + candidate];
  const int64_t pred_offset = static_cast<int64_t>(predecessor_id) * state_rank;
  const int64_t succ_offset = static_cast<int64_t>(candidate_id) * state_rank;
  const int64_t hidden_offset = static_cast<int64_t>(batch * slots + slot) * state_rank;
  for (int rank = 0; rank < state_rank; ++rank) {
    value = fmaf(static_cast<float>(predecessor[pred_offset + rank]) *
                     static_cast<float>(projected_hidden[hidden_offset + rank]),
                 static_cast<float>(successor[succ_offset + rank]), value);
  }
  scores[edge] = value;
}

__global__ void DFlashSelectorWalkKernel(const float* scores, const uint32_t* candidate_ids, const float* uniforms,
                                         const float* temperatures, const bool* greedy, uint32_t* tokens, float* q_rows,
                                         int slots, int top_k) {
  const int batch = blockIdx.x;
  if (threadIdx.x != 0) return;
  const bool use_greedy = greedy[batch];
  const float temperature = fmaxf(temperatures[batch], 1.0e-5f);
  int previous = 0;

  for (int slot = 0; slot < slots; ++slot) {
    const int candidate_base = (batch * slots + slot) * top_k;
    const int score_base = (candidate_base + previous) * top_k;
    int selected = 0;
    if (use_greedy) {
      float best = scores[score_base];
      for (int candidate = 1; candidate < top_k; ++candidate) {
        const float value = scores[score_base + candidate];
        if (value > best) {
          best = value;
          selected = candidate;
        }
      }
      for (int candidate = 0; candidate < top_k; ++candidate) {
        q_rows[candidate_base + candidate] = candidate == selected ? 1.0f : 0.0f;
      }
    } else {
      float maximum = scores[score_base] / temperature;
      for (int candidate = 1; candidate < top_k; ++candidate) {
        maximum = fmaxf(maximum, scores[score_base + candidate] / temperature);
      }
      float denominator = 0.0f;
      for (int candidate = 0; candidate < top_k; ++candidate) {
        denominator += expf(scores[score_base + candidate] / temperature - maximum);
      }
      const float uniform = uniforms[batch * slots + slot];
      float cumulative = 0.0f;
      selected = top_k - 1;
      for (int candidate = 0; candidate < top_k; ++candidate) {
        const float probability = expf(scores[score_base + candidate] / temperature - maximum) / denominator;
        q_rows[candidate_base + candidate] = probability;
        cumulative += probability;
        if (selected == top_k - 1 && uniform < cumulative) selected = candidate;
      }
    }
    tokens[batch * slots + slot] = candidate_ids[candidate_base + selected];
    previous = selected;
  }
}

}  // namespace

hipError_t InvokeDFlashLogitsTopK(const float* logits, float* values, uint32_t* token_ids, int rows, int vocab_size,
                                  int logits_stride, int top_k, hipStream_t stream) {
  if (logits == nullptr || values == nullptr || token_ids == nullptr || rows <= 0 || vocab_size <= 0 ||
      logits_stride < vocab_size || top_k <= 0 || top_k > kMaxTopK || top_k > vocab_size) {
    return hipErrorInvalidValue;
  }
  if (top_k <= kFastTopK) {
    hipLaunchKernelGGL(DFlashLogitsTopKFastKernel, dim3(rows), dim3(kFastTopKThreads), 0, stream, logits, values,
                       token_ids, vocab_size, logits_stride, top_k);
  } else {
    hipLaunchKernelGGL(DFlashLogitsTopKMultiPassKernel, dim3(rows), dim3(kTopKThreads), 0, stream, logits, values,
                       token_ids, vocab_size, logits_stride, top_k);
  }
  return hipGetLastError();
}

hipError_t InvokeDFlashLocalLogitsTopKPackedBf16(const void* logits, void* packed, void* workspace, int rows,
                                                 int local_vocab_size, int logits_stride, int packed_stride, int top_k,
                                                 uint32_t vocab_offset, int valid_vocab_size, hipStream_t stream) {
  if (logits == nullptr || packed == nullptr || workspace == nullptr || rows <= 0 || local_vocab_size <= 0 ||
      logits_stride < local_vocab_size || packed_stride < top_k * 3 || top_k <= 0 || top_k > kFastTopK ||
      valid_vocab_size < top_k || valid_vocab_size > local_vocab_size) {
    return hipErrorInvalidValue;
  }
  const int tile_count = (valid_vocab_size + kLocalTopKTileTokens - 1) / kLocalTopKTileTokens;
  hipLaunchKernelGGL(DFlashLocalLogitsTopKTilesBf16Kernel, dim3(tile_count, rows), dim3(kFastTopKThreads), 0, stream,
                     static_cast<const hip_bfloat16*>(logits), static_cast<uint16_t*>(workspace), logits_stride,
                     packed_stride, tile_count, top_k, vocab_offset, valid_vocab_size);
  hipError_t error = hipGetLastError();
  if (error != hipSuccess) return error;
  hipLaunchKernelGGL(DFlashMergeLocalTopKTilesBf16Kernel, dim3(rows), dim3(1),
                     static_cast<size_t>(tile_count) * sizeof(int), stream, static_cast<const uint16_t*>(workspace),
                     static_cast<uint16_t*>(packed), packed_stride, tile_count, top_k);
  return hipGetLastError();
}

size_t GetDFlashLocalTopKWorkspaceWords(int rows, int local_vocab_size, int top_k) {
  if (rows <= 0 || local_vocab_size <= 0 || top_k <= 0 || top_k > kFastTopK) return 0;
  const size_t tile_count = (static_cast<size_t>(local_vocab_size) + kLocalTopKTileTokens - 1) / kLocalTopKTileTokens;
  return static_cast<size_t>(rows) * tile_count * static_cast<size_t>(top_k) * 3;
}

hipError_t InvokeDFlashMergePackedTopK(const void* gathered, float* values, uint32_t* token_ids, int rows,
                                       int candidate_count, int packed_stride, int top_k, hipStream_t stream) {
  if (gathered == nullptr || values == nullptr || token_ids == nullptr || rows <= 0 || candidate_count < top_k ||
      candidate_count > kMaxTopK || packed_stride < candidate_count * 3 || top_k <= 0 || top_k > kMaxTopK) {
    return hipErrorInvalidValue;
  }
  hipLaunchKernelGGL(DFlashMergePackedTopKKernel, dim3(rows), dim3(1), 0, stream,
                     static_cast<const uint16_t*>(gathered), values, token_ids, candidate_count, packed_stride, top_k);
  return hipGetLastError();
}

hipError_t InvokeDFlashSelectorLatticeBf16(const void* predecessor, const void* successor, const void* projected_hidden,
                                           const uint32_t* candidate_ids, const float* unary_logits,
                                           const uint32_t* anchor_token_ids, float* scores, int batch_size, int slots,
                                           int top_k, int state_rank, int vocab_size, hipStream_t stream) {
  if (predecessor == nullptr || successor == nullptr || projected_hidden == nullptr || candidate_ids == nullptr ||
      unary_logits == nullptr || anchor_token_ids == nullptr || scores == nullptr || batch_size <= 0 || slots <= 0 ||
      top_k <= 0 || state_rank <= 0 || vocab_size <= 0) {
    return hipErrorInvalidValue;
  }
  constexpr int kThreads = 256;
  const int total_edges = batch_size * slots * top_k * top_k;
  hipLaunchKernelGGL(DFlashSelectorLatticeBf16Kernel, dim3((total_edges + kThreads - 1) / kThreads), dim3(kThreads), 0,
                     stream, static_cast<const hip_bfloat16*>(predecessor), static_cast<const hip_bfloat16*>(successor),
                     static_cast<const hip_bfloat16*>(projected_hidden), candidate_ids, unary_logits, anchor_token_ids,
                     scores, total_edges, slots, top_k, state_rank, vocab_size);
  return hipGetLastError();
}

hipError_t InvokeDFlashSelectorWalk(const float* scores, const uint32_t* candidate_ids, const float* uniforms,
                                    const float* temperatures, const bool* greedy, uint32_t* tokens, float* q_rows,
                                    int batch_size, int slots, int top_k, hipStream_t stream) {
  if (scores == nullptr || candidate_ids == nullptr || uniforms == nullptr || temperatures == nullptr ||
      greedy == nullptr || tokens == nullptr || q_rows == nullptr || batch_size <= 0 || slots <= 0 || top_k <= 0) {
    return hipErrorInvalidValue;
  }
  hipLaunchKernelGGL(DFlashSelectorWalkKernel, dim3(batch_size), dim3(1), 0, stream, scores, candidate_ids, uniforms,
                     temperatures, greedy, tokens, q_rows, slots, top_k);
  return hipGetLastError();
}

}  // namespace ksana_llm
