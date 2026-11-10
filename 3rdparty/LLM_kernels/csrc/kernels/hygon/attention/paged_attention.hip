/* Copyright 2026 Tencent Inc.  All rights reserved.

DCU attention with DAS dispatch and naive HIP fallbacks.

Prefill supports dense QKV and cached prefixes through DAS. The naive prefill
kernel reads Q/K/V from the current QKV buffer and requires no cached prefix.
Decode appends K/V to the paged cache and uses DAS or naive paged attention.
Both paths support optional QK normalization and optional default RoPE.

KV_DTYPE must be kAuto. Cached paths require blocked KV forwarding:
  - KV cache: [kv_cache_block_num, block_size, num_kv_heads, head_size]
  - block table: [batch, max_blocks_per_seq], int32 flat block indices
==============================================================================*/
#include "paged_attention.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

// Shared POD-only bridge; no torch headers are needed by this HIP translation unit.
#include "dcu_attention_bridge.h"

namespace llm_kernels {
namespace hygon {

namespace {

// Env-var-gated diagnostic toggle. Set KSANA_DCU_ATTN_DEBUG=1 to print kernel
// entry parameters and run host-side bounds validation on block_table /
// context_lens. When a bad index is detected we fprintf a clear error and
// abort so the VMFault doesn't bury the root cause.
inline bool DcuAttnDebug() {
  static const bool on = []() {
    const char* e = std::getenv("KSANA_DCU_ATTN_DEBUG");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

inline void CheckHipStatus(hipError_t status, const char* operation) {
  if (status == hipSuccess) {
    return;
  }
  std::fprintf(stderr, "DCU attention %s failed: %s\n", operation, hipGetErrorString(status));
  throw std::runtime_error(std::string("DCU attention ") + operation + ": " + hipGetErrorString(status));
}

inline bool DcuAttnValidateOnly() {
  // Opt-in host-side bounds checks on block_table/context_lens/seqlen.
  // Enable with KSANA_DCU_ATTN_VALIDATE=1; checks copy metadata to the host
  // and synchronize the stream before attention.
  static const bool on = []() {
    const char* e = std::getenv("KSANA_DCU_ATTN_VALIDATE");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

// Eager attention scratch is private to an execution thread and device.
// Geometric growth bounds retained allocations; worker teardown completes queued
// eager work before releasing them. PIECEWISE captures no attention kernels.
struct DcuAttnScratchPool {
  explicit DcuAttnScratchPool(int device) : device_(device) {}
  ~DcuAttnScratchPool() {
    if (allocations_.empty()) return;
    int previous = -1;
    const bool restore = hipGetDevice(&previous) == hipSuccess;
    if (hipSetDevice(device_) != hipSuccess) return;
    // Eager launches may still be queued when a worker exits.
    if (hipDeviceSynchronize() == hipSuccess) {
      for (void* allocation : allocations_) hipFree(allocation);
    }
    if (restore && previous != device_) hipSetDevice(previous);
  }
  int device_;
  std::vector<void*> allocations_;
  void* token_batch_idx = nullptr;  // int32, capacity in elements
  size_t token_batch_idx_cap = 0;
  void* token_pos = nullptr;  // size_t, capacity in elements
  size_t token_pos_cap = 0;
  void* cu_seqlens_q = nullptr;  // int32, capacity in elements
  size_t cu_seqlens_q_cap = 0;
  void* cu_seqlens_k = nullptr;  // int32, capacity in elements
  size_t cu_seqlens_k_cap = 0;
  void* seqused_k = nullptr;  // int32, capacity in elements
  size_t seqused_k_cap = 0;
  void* seq_id = nullptr;  // int32, capacity in elements
  size_t seq_id_cap = 0;

  void EnsureBuffer(void** ptr, size_t* cap, size_t need_elems, size_t elem_size) {
    if (need_elems <= *cap) return;
    if (elem_size == 0 || need_elems > std::numeric_limits<size_t>::max() / elem_size) {
      throw std::overflow_error("DCU attention scratch allocation size overflow");
    }
    const size_t max_elems = std::numeric_limits<size_t>::max() / elem_size;
    const size_t doubled = *cap > max_elems / 2 ? max_elems : *cap * 2;
    const size_t next_cap = std::max(need_elems, doubled);
    void* expanded = nullptr;
    CheckHipStatus(hipMalloc(&expanded, next_cap * elem_size), "scratch allocation");
    try {
      allocations_.push_back(expanded);
    } catch (...) {
      hipFree(expanded);
      throw;
    }
    *ptr = expanded;
    *cap = next_cap;
  }

  int32_t* GetTokenBatchIdx(size_t total_tokens) {
    EnsureBuffer(&token_batch_idx, &token_batch_idx_cap, total_tokens, sizeof(int32_t));
    return reinterpret_cast<int32_t*>(token_batch_idx);
  }
  size_t* GetTokenPos(size_t total_tokens) {
    EnsureBuffer(&token_pos, &token_pos_cap, total_tokens, sizeof(size_t));
    return reinterpret_cast<size_t*>(token_pos);
  }
  int32_t* GetCuSeqlensQ(size_t batch_plus_1) {
    EnsureBuffer(&cu_seqlens_q, &cu_seqlens_q_cap, batch_plus_1, sizeof(int32_t));
    return reinterpret_cast<int32_t*>(cu_seqlens_q);
  }
  int32_t* GetCuSeqlensK(size_t batch_plus_1) {
    EnsureBuffer(&cu_seqlens_k, &cu_seqlens_k_cap, batch_plus_1, sizeof(int32_t));
    return reinterpret_cast<int32_t*>(cu_seqlens_k);
  }
  int32_t* GetSequsedK(size_t batch_size) {
    EnsureBuffer(&seqused_k, &seqused_k_cap, batch_size, sizeof(int32_t));
    return reinterpret_cast<int32_t*>(seqused_k);
  }
  int32_t* GetSeqId(size_t total_tokens) {
    EnsureBuffer(&seq_id, &seq_id_cap, total_tokens, sizeof(int32_t));
    return reinterpret_cast<int32_t*>(seq_id);
  }
};

inline DcuAttnScratchPool& GetScratchPool() {
  int device = -1;
  CheckHipStatus(hipGetDevice(&device), "scratch device");
  static thread_local std::unordered_map<int, std::unique_ptr<DcuAttnScratchPool>> pools;
  auto& pool = pools[device];
  if (!pool) pool = std::make_unique<DcuAttnScratchPool>(device);
  return *pool;
}

__device__ inline float ToFloat(float x) { return x; }
__device__ inline float ToFloat(__half x) { return __half2float(x); }
__device__ inline float ToFloat(hip_bfloat16 x) { return static_cast<float>(x); }

template <typename T>
__device__ inline T FromFloat(float v);
template <>
__device__ inline float FromFloat<float>(float v) {
  return v;
}
template <>
__device__ inline __half FromFloat<__half>(float v) {
  return __float2half(v);
}
template <>
__device__ inline hip_bfloat16 FromFloat<hip_bfloat16>(float v) {
  return hip_bfloat16(v);
}

// -----------------------------------------------------------------------------
// QKRmsNorm — applies RMSNorm independently to each Q and K head of every token.
// Layout of qkv is [total_tokens, (num_heads + 2*num_kv_heads) * head_size]
// (Q concat K concat V along the last axis).
// -----------------------------------------------------------------------------
template <typename T>
__global__ void QKRmsNormKernel(T* __restrict__ qkv_ptr, const T* __restrict__ gamma, int head_size, int stride_size,
                                int offset_in_token, int num_heads_in_group, float eps, const int64_t* mask) {
  const int token_idx = blockIdx.x;
  const int head_idx = blockIdx.y;
  if (head_idx >= num_heads_in_group) return;
  if (mask != nullptr && mask[token_idx] == 0) return;

  T* vec = qkv_ptr + static_cast<int64_t>(token_idx) * stride_size + offset_in_token + head_idx * head_size;

  __shared__ float s_sum;
  float local = 0.f;
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    float v = ToFloat(vec[i]);
    local += v * v;
  }
  // Block-level reduction via atomicAdd into shared memory.
  if (threadIdx.x == 0) s_sum = 0.f;
  __syncthreads();
  atomicAdd(&s_sum, local);
  __syncthreads();

  const float mean_sq = s_sum / static_cast<float>(head_size);
  const float rrms = rsqrtf(mean_sq + eps);
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    const float w = ToFloat(gamma[i]);
    vec[i] = FromFloat<T>(ToFloat(vec[i]) * rrms * w);
  }
}

// -----------------------------------------------------------------------------
// Cache write kernel — per (token, kv_head) copies head_size elems from packed
// QKV into block KV cache at target block/slot. Used by both prefill and decode.
// k_src/v_src point at the start of K/V region within packed QKV for this set
// of tokens; strides match packed QKV token stride.
// -----------------------------------------------------------------------------
template <typename T>
__global__ void WriteKVCacheKernel(const T* __restrict__ k_src, const T* __restrict__ v_src, T* __restrict__ k_cache,
                                   T* __restrict__ v_cache, const int32_t* __restrict__ block_table,
                                   const size_t* __restrict__ token_pos, const int32_t* __restrict__ seq_id_per_token,
                                   int stride_size, int num_kv_heads, int head_size, int block_size,
                                   int max_blocks_per_seq) {
  const int token_idx = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int seq_id = seq_id_per_token[token_idx];
  const size_t pos_in_seq = token_pos[token_idx];
  const int block_slot = static_cast<int>(pos_in_seq) / block_size;
  const int slot_in_block = static_cast<int>(pos_in_seq) % block_size;
  const int block_idx = block_table[seq_id * max_blocks_per_seq + block_slot];

  const int64_t block_stride = static_cast<int64_t>(block_size) * num_kv_heads * head_size;
  T* k_dst = k_cache + block_idx * block_stride + slot_in_block * num_kv_heads * head_size + kv_head * head_size;
  T* v_dst = v_cache + block_idx * block_stride + slot_in_block * num_kv_heads * head_size + kv_head * head_size;

  const T* k_src_head = k_src + static_cast<int64_t>(token_idx) * stride_size + kv_head * head_size;
  const T* v_src_head = v_src + static_cast<int64_t>(token_idx) * stride_size + kv_head * head_size;
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    k_dst[i] = k_src_head[i];
    v_dst[i] = v_src_head[i];
  }
}

// -----------------------------------------------------------------------------
// Naive prefill attention. One block per (token_in_batch, q_head). Reads Q and
// K/V from packed QKV directly; this fallback requires prefix_len == 0.
//
//   qkv:              [total_tokens, stride_size]
//   out:              [total_tokens, num_heads * head_size]
//   token_batch_idx:  [total_tokens]        — which seq this token belongs to
//   token_pos_in_seq: [total_tokens]        — position within its seq (0-based)
//   seq_starts:       [batch + 1]           — cumulative token count (== token_offset)
// -----------------------------------------------------------------------------
template <typename T>
__global__ void NaivePrefillKernel(const T* __restrict__ qkv, T* __restrict__ out,
                                   const int32_t* __restrict__ token_batch_idx,
                                   const size_t* __restrict__ token_pos_in_seq, const size_t* __restrict__ seq_starts,
                                   int stride_size, int num_heads, int num_kv_heads, int head_size, int q_offset,
                                   int k_offset, int v_offset, float scale) {
  extern __shared__ float s_scores[];

  const int token_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int batch = token_batch_idx[token_idx];
  const int my_pos = static_cast<int>(token_pos_in_seq[token_idx]);
  const int kv_head = h / (num_heads / num_kv_heads);

  const int seq_first = static_cast<int>(seq_starts[batch]);
  const int seq_last = static_cast<int>(seq_starts[batch + 1]);

  const T* q_ptr = qkv + static_cast<int64_t>(token_idx) * stride_size + q_offset + h * head_size;

  // Phase 1: compute raw scores and running max.
  float local_max = -INFINITY;
  for (int k_tok = seq_first + threadIdx.x; k_tok <= seq_first + my_pos; k_tok += blockDim.x) {
    const T* k_ptr = qkv + static_cast<int64_t>(k_tok) * stride_size + k_offset + kv_head * head_size;
    float dot = 0.f;
    for (int d = 0; d < head_size; ++d) {
      dot += ToFloat(q_ptr[d]) * ToFloat(k_ptr[d]);
    }
    dot *= scale;
    s_scores[k_tok - seq_first] = dot;
    if (dot > local_max) local_max = dot;
  }
  // Fill the causal-masked positions with -inf so every thread agrees on the
  // shared score array length (we iterate seq_last later).
  for (int k_tok = seq_first + my_pos + 1 + threadIdx.x; k_tok < seq_last; k_tok += blockDim.x) {
    s_scores[k_tok - seq_first] = -INFINITY;
  }
  __syncthreads();

  // Reduce max across all threads using atomicMax-via-int trick in shared mem.
  __shared__ float s_max;
  __shared__ float s_denom;
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    const int seq_len = seq_last - seq_first;
    for (int i = 0; i <= my_pos; ++i) {
      if (s_scores[i] > m) m = s_scores[i];
    }
    s_max = m;
    float denom = 0.f;
    for (int i = 0; i <= my_pos; ++i) {
      s_scores[i] = expf(s_scores[i] - m);
      denom += s_scores[i];
    }
    for (int i = my_pos + 1; i < seq_len; ++i) {
      s_scores[i] = 0.f;
    }
    s_denom = denom;
  }
  __syncthreads();

  // Phase 2: weighted sum over V. Each thread handles a subset of head_size dims.
  const float denom_inv = 1.f / s_denom;
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) {
    float accum = 0.f;
    for (int k_tok = 0; k_tok <= my_pos; ++k_tok) {
      const T* v_ptr = qkv + static_cast<int64_t>(seq_first + k_tok) * stride_size + v_offset + kv_head * head_size;
      accum += s_scores[k_tok] * ToFloat(v_ptr[d]);
    }
    accum *= denom_inv;
    out[static_cast<int64_t>(token_idx) * num_heads * head_size + h * head_size + d] = FromFloat<T>(accum);
  }
}

// -----------------------------------------------------------------------------
// Naive decode attention. One block per (seq, q_head). Reads Q from query,
// K/V from block KV cache.
//
//   query:    [num_seqs, stride_size] — packed QKV for the new token of each seq
//   out:      [num_seqs, num_heads * head_size]
//   context_lens: [num_seqs] — total context length including the new token
// -----------------------------------------------------------------------------
template <typename T>
__global__ void NaiveDecodeKernel(const T* __restrict__ query, T* __restrict__ out, const T* __restrict__ k_cache,
                                  const T* __restrict__ v_cache, const int32_t* __restrict__ block_table,
                                  const int32_t* __restrict__ context_lens, int stride_size, int num_heads,
                                  int num_kv_heads, int head_size, int q_offset, int block_size, int max_blocks_per_seq,
                                  float scale, int max_context_len) {
  extern __shared__ float s_scores[];

  const int seq_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int context_len = context_lens[seq_idx];
  const int kv_head = h / (num_heads / num_kv_heads);
  const int64_t block_stride = static_cast<int64_t>(block_size) * num_kv_heads * head_size;

  const T* q_ptr = query + static_cast<int64_t>(seq_idx) * stride_size + q_offset + h * head_size;

  // Phase 1: dot(Q, K_k) for k in [0, context_len)
  for (int k = threadIdx.x; k < context_len; k += blockDim.x) {
    const int block_slot = k / block_size;
    const int slot = k % block_size;
    const int block_idx = block_table[seq_idx * max_blocks_per_seq + block_slot];
    const T* k_ptr = k_cache + block_idx * block_stride + slot * num_kv_heads * head_size + kv_head * head_size;
    float dot = 0.f;
    for (int d = 0; d < head_size; ++d) {
      dot += ToFloat(q_ptr[d]) * ToFloat(k_ptr[d]);
    }
    s_scores[k] = dot * scale;
  }
  __syncthreads();

  __shared__ float s_denom;
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    for (int i = 0; i < context_len; ++i)
      if (s_scores[i] > m) m = s_scores[i];
    float denom = 0.f;
    for (int i = 0; i < context_len; ++i) {
      s_scores[i] = expf(s_scores[i] - m);
      denom += s_scores[i];
    }
    s_denom = denom;
  }
  __syncthreads();

  const float denom_inv = 1.f / s_denom;
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) {
    float accum = 0.f;
    for (int k = 0; k < context_len; ++k) {
      const int block_slot = k / block_size;
      const int slot = k % block_size;
      const int block_idx = block_table[seq_idx * max_blocks_per_seq + block_slot];
      const T* v_ptr = v_cache + block_idx * block_stride + slot * num_kv_heads * head_size + kv_head * head_size;
      accum += s_scores[k] * ToFloat(v_ptr[d]);
    }
    accum *= denom_inv;
    out[static_cast<int64_t>(seq_idx) * num_heads * head_size + h * head_size + d] = FromFloat<T>(accum);
  }
}

// Prefill variant: iterates over Q tokens (fresh tokens only) and maps each to
// (seq_id, pos_in_full_seq). Required when prefix_len > 0 — i.e. split-fuse
// chunked prefill or cross-request prefix cache hits — where K-cumsum exceeds
// Q-cumsum. Writing `end - begin` entries with `end = k_cum[b+1]` into buffers
// sized by Q-total would OOB and corrupt adjacent device memory.
//   q_cum   = input_without_prefix_offset (Q cumsum, sum = total_tokens)
//   k_cum   = token_offset                 (K cumsum, includes prefix)
//   prefix_len_of_seq_b = (k_cum[b+1]-k_cum[b]) - (q_cum[b+1]-q_cum[b])
__global__ void BuildQTokenMetaKernel(const size_t* __restrict__ q_cum, const size_t* __restrict__ k_cum,
                                      int batch_size, int32_t* __restrict__ token_batch_idx,
                                      size_t* __restrict__ token_pos_in_seq) {
  for (int b = 0; b < batch_size; ++b) {
    size_t q_begin = q_cum[b];
    size_t q_end = q_cum[b + 1];
    size_t seq_len = k_cum[b + 1] - k_cum[b];
    size_t q_len = q_end - q_begin;
    size_t prefix_len = seq_len - q_len;
    for (size_t t = q_begin; t < q_end; ++t) {
      token_batch_idx[t] = b;
      token_pos_in_seq[t] = prefix_len + (t - q_begin);
    }
  }
}

// Decode-path metadata: seq_id[i]=i, pos[i]=context_len[i]-1 (position of new token in its seq).
__global__ void BuildDecodeMetaKernel(int32_t* __restrict__ seq_id, size_t* __restrict__ pos,
                                      const int32_t* __restrict__ ctx_lens, int n) {
  for (int i = 0; i < n; ++i) {
    seq_id[i] = i;
    pos[i] = static_cast<size_t>(ctx_lens[i] - 1);
  }
}

// Converts size_t cumulative seqlen → int32 for DAS FlashAttention's
// cu_seqlens_q / cu_seqlens_k. batch is small, one thread is enough.
__global__ void SizeTCumsumToInt32Kernel(const size_t* __restrict__ src, int32_t* __restrict__ dst, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    dst[i] = static_cast<int32_t>(src[i]);
  }
}

__global__ void PrefixPrefillMetadataKernel(const size_t* __restrict__ q_offsets, const size_t* __restrict__ k_offsets,
                                            int32_t* __restrict__ cu_seqlens_q, int32_t* __restrict__ seqused_k,
                                            size_t batch_size) {
  for (size_t i = 0; i <= batch_size; ++i) {
    cu_seqlens_q[i] = static_cast<int32_t>(q_offsets[i]);
    if (i < batch_size) {
      seqused_k[i] = static_cast<int32_t>(k_offsets[i + 1] - k_offsets[i]);
    }
  }
}

// Maps SCALAR_T (hip dtype alias used inside this translation unit) to the
// HygonAttnDtype enum the wrapper expects. fp32 maps to kFp16 here only as a
// placeholder — callers must check std::is_same_v<SCALAR_T, float> separately
// and skip the DAS path entirely for fp32.
template <typename T>
constexpr ksana_llm::HygonAttnDtype HygonAttnDtypeOf() {
  if constexpr (std::is_same_v<T, __half>)
    return ksana_llm::HygonAttnDtype::kFp16;
  else if constexpr (std::is_same_v<T, hip_bfloat16>)
    return ksana_llm::HygonAttnDtype::kBf16;
  else
    return ksana_llm::HygonAttnDtype::kFp16;  // unreachable for fp32 path
}

}  // namespace

void InvokeDensePrefillCuSeqlens(const size_t* offsets, int32_t* cu_seqlens, size_t offset_count, hipStream_t stream) {
  if (offsets == nullptr || cu_seqlens == nullptr || offset_count == 0) return;
  SizeTCumsumToInt32Kernel<<<1, 1, 0, stream>>>(offsets, cu_seqlens, offset_count);
  CheckHipStatus(hipGetLastError(), "SizeTCumsumToInt32Kernel launch");
}

// =============================================================================
// InvokeQKRmsNorm
// =============================================================================
template <typename T>
void InvokeQKRmsNorm(void* qkv_ptr, const void* q_gamma, const void* k_gamma, const float eps,
                     const int32_t total_tokens, const int32_t num_heads, const int32_t num_kv_heads,
                     const int32_t head_size, const int64_t* mask, hipStream_t stream) {
  if (total_tokens <= 0) return;
  const int stride_size = (num_heads + 2 * num_kv_heads) * head_size;
  const int threads = head_size < 256 ? head_size : 256;
  // Normalize Q heads.
  if (q_gamma != nullptr) {
    dim3 grid(total_tokens, num_heads);
    QKRmsNormKernel<T><<<grid, threads, 0, stream>>>(reinterpret_cast<T*>(qkv_ptr), reinterpret_cast<const T*>(q_gamma),
                                                     head_size, stride_size, /*q_offset=*/0, num_heads, eps, mask);
    CheckHipStatus(hipGetLastError(), "QKRmsNormKernel launch");
  }
  // Normalize K heads.
  if (k_gamma != nullptr) {
    dim3 grid(total_tokens, num_kv_heads);
    QKRmsNormKernel<T><<<grid, threads, 0, stream>>>(reinterpret_cast<T*>(qkv_ptr), reinterpret_cast<const T*>(k_gamma),
                                                     head_size, stride_size,
                                                     /*k_offset=*/num_heads * head_size, num_kv_heads, eps, mask);
    CheckHipStatus(hipGetLastError(), "QKRmsNormKernel launch");
  }
}

// =============================================================================
// AttenVarlen (prefill)
// =============================================================================
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
bool AttenVarlen(void* qkv_ptr, void* rotary_embedding_pos, void* rotary_embedding_mask, void* out, void* seqlen,
                 std::optional<RotaryEmbeddingHip>& rotary_embedding, int total_tokens, int max_tokens, int batch,
                 int num_heads, int num_kv_heads, int head_size, int stride_size, float k_scale, float v_scale,
                 size_t tensor_para_size, bool is_causal, int rank, int block_size, void** k_list, void** v_list,
                 void* prefix_offsets, void* block_offsets, int layer_index, float layernorm_eps, bool use_qk_norm,
                 void* q_norm_weight, void* k_norm_weight, bool use_cache, hipStream_t stream, void* k_cache_ptr,
                 void* v_cache_ptr, int32_t* block_table_ptr, int64_t kv_cache_block_num, int max_blocks_per_seq,
                 size_t* without_prefix_offsets, int32_t* precomputed_dense_cu_seqlens, int max_forwarding_tokens,
                 bool no_rope, bool enable_blocked_multi_token_forwarding_kv, bool has_cached_prefix) {
  if (total_tokens <= 0) return true;
  if (use_cache && !enable_blocked_multi_token_forwarding_kv) {
    std::fprintf(stderr, "DCU AttenVarlen: only enable_blocked_multi_token_forwarding_kv=true is supported.\n");
    std::abort();
  }
  if (!is_causal) {
    std::fprintf(stderr, "DCU AttenVarlen: only is_causal=true is supported.\n");
    std::abort();
  }
  using K = SCALAR_T;

  if (DcuAttnDebug()) {
    std::fprintf(stderr,
                 "[DCU AttenVarlen] layer=%d rank=%d total_tokens=%d batch=%d max_tokens=%d num_heads=%d "
                 "num_kv_heads=%d head_size=%d stride_size=%d block_size=%d max_blocks_per_seq=%d "
                 "kv_cache_block_num=%" PRId64 " k_cache=%p v_cache=%p block_table=%p seqlen=%p\n",
                 layer_index, rank, total_tokens, batch, max_tokens, num_heads, num_kv_heads, head_size, stride_size,
                 block_size, max_blocks_per_seq, kv_cache_block_num, k_cache_ptr, v_cache_ptr, block_table_ptr, seqlen);
  }

  // Host-side bounds validation: catch OOB block_table entries before launching
  // WriteKVCacheKernel so we get a descriptive error instead of a VMFault.
  if (DcuAttnValidateOnly() && block_table_ptr != nullptr && batch > 0 && max_blocks_per_seq > 0) {
    std::vector<int32_t> h_bt(static_cast<size_t>(batch) * max_blocks_per_seq);
    CheckHipStatus(
        hipMemcpyAsync(h_bt.data(), block_table_ptr, h_bt.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream),
        "block-table copy");
    std::vector<uint64_t> h_seqlen(static_cast<size_t>(batch) + 1);
    CheckHipStatus(
        hipMemcpyAsync(h_seqlen.data(), seqlen, h_seqlen.size() * sizeof(uint64_t), hipMemcpyDeviceToHost, stream),
        "sequence-length copy");
    CheckHipStatus(hipStreamSynchronize(stream), "validation stream synchronization");
    for (int b = 0; b < batch; ++b) {
      const int64_t b_len = static_cast<int64_t>(h_seqlen[b + 1]) - static_cast<int64_t>(h_seqlen[b]);
      const int needed_blocks = static_cast<int>((b_len + block_size - 1) / block_size);
      for (int j = 0; j < needed_blocks; ++j) {
        const int32_t blk = h_bt[static_cast<size_t>(b) * max_blocks_per_seq + j];
        if (blk < 0 || (kv_cache_block_num > 0 && blk >= kv_cache_block_num)) {
          std::fprintf(stderr,
                       "[DCU AttenVarlen] BAD block_table[%d, %d]=%d (batch_len=%" PRId64 ", needed=%d, max=%" PRId64
                       ")\n",
                       b, j, blk, b_len, needed_blocks, kv_cache_block_num);
          std::abort();
        }
      }
    }
    if (DcuAttnDebug()) {
      std::fprintf(stderr, "[DCU AttenVarlen] seqlen(cumsum)=[");
      for (int b = 0; b <= batch; ++b) std::fprintf(stderr, "%" PRIu64 ",", h_seqlen[b]);
      std::fprintf(stderr, "] block_table[0, 0..3]={%d,%d,%d,%d}\n", max_blocks_per_seq > 0 ? h_bt[0] : -1,
                   max_blocks_per_seq > 1 ? h_bt[1] : -1, max_blocks_per_seq > 2 ? h_bt[2] : -1,
                   max_blocks_per_seq > 3 ? h_bt[3] : -1);
    }
  }

  const int q_offset = 0;
  const int k_offset = num_heads * head_size;
  const int v_offset = (num_heads + num_kv_heads) * head_size;

  K* qkv = reinterpret_cast<K*>(qkv_ptr);
  K* q_ptr = qkv + q_offset;
  K* k_ptr = qkv + k_offset;
  K* v_ptr = qkv + v_offset;

  // Optional QK RMSNorm (Qwen2 does not set this; kept for completeness).
  if (use_qk_norm && q_norm_weight != nullptr && k_norm_weight != nullptr) {
    InvokeQKRmsNorm<K>(qkv_ptr, q_norm_weight, k_norm_weight, layernorm_eps, total_tokens, num_heads, num_kv_heads,
                       head_size, reinterpret_cast<const int64_t*>(rotary_embedding_mask), stream);
  }

  // RoPE on Q and K in-place.
  if (rotary_embedding.has_value()) {
    rotary_embedding->SetInput(reinterpret_cast<const int64_t*>(rotary_embedding_pos),
                               reinterpret_cast<const int64_t*>(rotary_embedding_mask), q_ptr, k_ptr, total_tokens,
                               stream, /*query_stride=*/stride_size, /*key_stride=*/stride_size,
                               /*query_head_size=*/head_size, /*key_head_size=*/head_size, /*is_reverse=*/false);
    rotary_embedding->Forward<K>();
  }

  // A cache-free prefill request can consume K/V directly from the packed QKV
  // projection. This is the graphable dense mha_varlen_fwd path: no block table,
  // paged-cache write, or request-dependent KV pointer is involved.
  if (!use_cache) {
    int32_t* d_cu_seqlens = precomputed_dense_cu_seqlens;
    if (d_cu_seqlens == nullptr) {
      // PIECEWISE supplies stable per-forward offsets. Ordinary callers
      // retain this per-layer scratch conversion.
      d_cu_seqlens = GetScratchPool().GetCuSeqlensQ(static_cast<size_t>(batch) + 1);
      SizeTCumsumToInt32Kernel<<<1, 1, 0, stream>>>(without_prefix_offsets, d_cu_seqlens,
                                                    static_cast<size_t>(batch) + 1);
      CheckHipStatus(hipGetLastError(), "SizeTCumsumToInt32Kernel launch");
    }
    const float scale = 1.f / sqrtf(static_cast<float>(head_size));
    bool used_dense_das = false;
    if constexpr (!std::is_same_v<K, float>) {
      used_dense_das = ksana_llm::InvokeDasDenseMhaVarlenFwd(
          reinterpret_cast<void*>(q_ptr), reinterpret_cast<void*>(k_ptr), reinterpret_cast<void*>(v_ptr), stride_size,
          out, d_cu_seqlens, batch, total_tokens, num_heads, num_kv_heads, head_size, max_tokens, scale, is_causal,
          HygonAttnDtypeOf<K>(), rank, stream);
    }
    if (!used_dense_das) {
      int32_t* d_token_batch_idx = GetScratchPool().GetTokenBatchIdx(total_tokens);
      size_t* d_token_pos = GetScratchPool().GetTokenPos(total_tokens);
      BuildQTokenMetaKernel<<<1, 1, 0, stream>>>(without_prefix_offsets, reinterpret_cast<const size_t*>(seqlen), batch,
                                                 d_token_batch_idx, d_token_pos);
      CheckHipStatus(hipGetLastError(), "BuildQTokenMetaKernel launch");
      const size_t smem = sizeof(float) * max_tokens;
      if (smem > 48 * 1024) {
        throw std::runtime_error("DCU dense prefill fallback: max_tokens=" + std::to_string(max_tokens) +
                                 " exceeds naive kernel shared-mem budget (48KB).");
      }
      NaivePrefillKernel<K><<<dim3(total_tokens, num_heads), 128, smem, stream>>>(
          qkv, reinterpret_cast<K*>(out), d_token_batch_idx, d_token_pos, reinterpret_cast<const size_t*>(seqlen),
          stride_size, num_heads, num_kv_heads, head_size, q_offset, k_offset, v_offset, scale);
      CheckHipStatus(hipGetLastError(), "NaivePrefillKernel launch");
    }
    return true;
  }

  // Build per-token (batch_idx, pos_in_seq) metadata from seqlen on device.
  // Use the per-thread scratch pool (grows on demand) instead of per-call
  // hipMalloc/hipFree — see DcuAttnScratchPool comment near top of file.
  int32_t* d_token_batch_idx = GetScratchPool().GetTokenBatchIdx(total_tokens);
  size_t* d_token_pos = GetScratchPool().GetTokenPos(total_tokens);
  // total_tokens is Q-total (fresh tokens). seqlen is K-cumsum (includes prefix).
  // Build meta keyed by Q token index using without_prefix_offsets as the Q cumsum.
  // pos_in_seq for each Q token = prefix_len_of_seq + offset_within_seq, which is
  // what WriteKVCacheKernel uses to compute block_slot/slot_in_block.
  BuildQTokenMetaKernel<<<1, 1, 0, stream>>>(without_prefix_offsets, reinterpret_cast<const size_t*>(seqlen), batch,
                                             d_token_batch_idx, d_token_pos);
  CheckHipStatus(hipGetLastError(), "BuildQTokenMetaKernel launch");

  // Write K/V to block cache. The block_table expects per-seq index, not per-token —
  // reuse seq_id_per_token = d_token_batch_idx.
  {
    dim3 grid(total_tokens, num_kv_heads);
    const int threads = head_size < 128 ? head_size : 128;
    WriteKVCacheKernel<K><<<grid, threads, 0, stream>>>(
        k_ptr, v_ptr, reinterpret_cast<K*>(k_cache_ptr), reinterpret_cast<K*>(v_cache_ptr), block_table_ptr,
        d_token_pos, d_token_batch_idx, stride_size, num_kv_heads, head_size, block_size, max_blocks_per_seq);
    CheckHipStatus(hipGetLastError(), "WriteKVCacheKernel launch");
  }

  // Naive attention. Only reached when DAS FlashAttention is unavailable.
  auto run_naive_prefill = [&]() {
    dim3 grid(total_tokens, num_heads);
    const int threads = 128;
    const float scale = 1.f / sqrtf(static_cast<float>(head_size));
    const size_t smem = sizeof(float) * max_tokens;
    if (smem > 48 * 1024) {
      throw std::runtime_error("DCU AttenVarlen: max_tokens=" + std::to_string(max_tokens) +
                               " exceeds naive kernel shared-mem budget (48KB).");
    }
    NaivePrefillKernel<K><<<grid, threads, smem, stream>>>(
        qkv, reinterpret_cast<K*>(out), d_token_batch_idx, d_token_pos, reinterpret_cast<const size_t*>(seqlen),
        stride_size, num_heads, num_kv_heads, head_size, q_offset, k_offset, v_offset, scale);
    CheckHipStatus(hipGetLastError(), "NaivePrefillKernel launch");
  };

  // DAS FlashAttention dispatch. DAS only ships fp16/bf16; fp32 always uses
  // the naive path. `stride_size` is measured in ELEMENTS per token — same
  // unit the wrapper expects for q_stride_per_token.
  bool used_das = false;
  if constexpr (!std::is_same_v<K, float>) {
    int32_t* d_cu_seqlens_q = GetScratchPool().GetCuSeqlensQ(static_cast<size_t>(batch) + 1);
    int32_t* d_seqused_k = GetScratchPool().GetSequsedK(static_cast<size_t>(batch));
    PrefixPrefillMetadataKernel<<<1, 1, 0, stream>>>(without_prefix_offsets, reinterpret_cast<const size_t*>(seqlen),
                                                     d_cu_seqlens_q, d_seqused_k, static_cast<size_t>(batch));
    CheckHipStatus(hipGetLastError(), "PrefixPrefillMetadataKernel launch");

    const float scale = 1.f / sqrtf(static_cast<float>(head_size));
    used_das = ksana_llm::InvokeDasHgPrefixPrefillVarlenFwd(
        /*q_ptr=*/reinterpret_cast<void*>(q_ptr),
        /*q_stride_per_token=*/stride_size,
        /*k_cache_ptr=*/k_cache_ptr,
        /*v_cache_ptr=*/v_cache_ptr,
        /*out_ptr=*/out,
        /*cu_seqlens_q=*/d_cu_seqlens_q,
        /*seqused_k=*/d_seqused_k,
        /*block_table=*/block_table_ptr,
        /*batch_size=*/batch,
        /*total_tokens=*/total_tokens,
        /*num_heads=*/num_heads,
        /*num_kv_heads=*/num_kv_heads,
        /*head_size=*/head_size,
        /*max_seqlen_q=*/max_forwarding_tokens,
        /*max_seqlen_k=*/max_tokens,
        /*num_kv_blocks=*/static_cast<int32_t>(kv_cache_block_num),
        /*block_size=*/block_size,
        /*max_blocks_per_seq=*/max_blocks_per_seq,
        /*softmax_scale=*/scale,
        /*is_causal=*/is_causal,
        /*dtype=*/HygonAttnDtypeOf<K>(),
        /*device_rank=*/rank,
        /*stream=*/stream);
    if (!used_das) {
      // Compatibility fallback for DAS packages without the HG prefix entry.
      int32_t* d_cu_seqlens_k = GetScratchPool().GetCuSeqlensK(static_cast<size_t>(batch) + 1);
      SizeTCumsumToInt32Kernel<<<1, 1, 0, stream>>>(reinterpret_cast<const size_t*>(seqlen), d_cu_seqlens_k, batch + 1);
      CheckHipStatus(hipGetLastError(), "SizeTCumsumToInt32Kernel launch");
      used_das = ksana_llm::InvokeDasMhaVarlenFwd(
          reinterpret_cast<void*>(q_ptr), stride_size, k_cache_ptr, v_cache_ptr, out, d_cu_seqlens_q, d_cu_seqlens_k,
          block_table_ptr, batch, total_tokens, num_heads, num_kv_heads, head_size, max_forwarding_tokens, max_tokens,
          static_cast<int32_t>(kv_cache_block_num), block_size, max_blocks_per_seq, scale, is_causal,
          HygonAttnDtypeOf<K>(), rank, stream);
    }
  }

  if (!used_das) {
    if (has_cached_prefix) {
      std::fprintf(
          stderr,
          "DCU cached prefill with a prefix requires a working DAS entry; naive QKV-only fallback is invalid.\n");
      return false;
    }
    run_naive_prefill();
  }

  // d_token_batch_idx / d_token_pos live in the scratch pool; no explicit free.
  return true;
}

// =============================================================================
// InvokePagedAttention (decode)
// =============================================================================
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
bool InvokePagedAttention(void* out, void* query, void** /*key_cache_ptrs*/, void** /*value_cache_ptrs*/,
                          void* context_lens_ptr, int max_context_len, hipStream_t stream, void* /*cache_offsets_ptr*/,
                          int num_seqs, int num_heads, int head_size, int num_kv_heads, int stride_size, int block_size,
                          float k_scale, float v_scale, int batch, void* rotary_embedding_pos,
                          void* rotary_embedding_mask, int total_tokens,
                          std::optional<RotaryEmbeddingHip>& rotary_embedding, void* /*workspace*/, float layernorm_eps,
                          bool use_qk_norm, void* q_norm_weight, void* k_norm_weight, size_t /*work_size*/, int rank,
                          void* /*qkv_workspace*/, void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr,
                          int64_t kv_cache_block_num, int max_blocks_per_seq, bool no_rope,
                          bool enable_blocked_multi_token_forwarding_kv) {
  if (num_seqs <= 0 || total_tokens <= 0) return true;
  if (!enable_blocked_multi_token_forwarding_kv) {
    std::fprintf(stderr,
                 "DCU InvokePagedAttention: only enable_blocked_multi_token_forwarding_kv=true is supported.\n");
    std::abort();
  }
  using K = SCALAR_T;

  if (DcuAttnDebug()) {
    std::fprintf(stderr,
                 "[DCU PagedAttention] rank=%d num_seqs=%d total_tokens=%d num_heads=%d num_kv_heads=%d head_size=%d "
                 "stride_size=%d block_size=%d max_blocks_per_seq=%d max_context_len=%d "
                 "kv_cache_block_num=%" PRId64 " k_cache=%p v_cache=%p block_table=%p context_lens=%p\n",
                 rank, num_seqs, total_tokens, num_heads, num_kv_heads, head_size, stride_size, block_size,
                 max_blocks_per_seq, max_context_len, kv_cache_block_num, k_cache_ptr, v_cache_ptr, block_table_ptr,
                 context_lens_ptr);
  }

  // Host-side bounds validation: copy context_lens and block_table to host and
  // verify (a) each ctx_len is in (0, max_context_len] and (b) the blocks
  // referenced are in [0, kv_cache_block_num). Aborts with a descriptive error
  // if not, rather than letting the NaiveDecodeKernel take a VMFault.
  if (DcuAttnValidateOnly() && block_table_ptr != nullptr && num_seqs > 0 && max_blocks_per_seq > 0) {
    std::vector<int32_t> h_bt(static_cast<size_t>(num_seqs) * max_blocks_per_seq);
    std::vector<int32_t> h_ctx(num_seqs);
    CheckHipStatus(
        hipMemcpyAsync(h_bt.data(), block_table_ptr, h_bt.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream),
        "block-table copy");
    CheckHipStatus(
        hipMemcpyAsync(h_ctx.data(), context_lens_ptr, h_ctx.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream),
        "context-length copy");
    CheckHipStatus(hipStreamSynchronize(stream), "validation stream synchronization");
    for (int s = 0; s < num_seqs; ++s) {
      const int ctx = h_ctx[s];
      if (ctx <= 0 || ctx > max_context_len) {
        std::fprintf(stderr, "[DCU PagedAttention] BAD context_lens[%d]=%d (max_context_len=%d)\n", s, ctx,
                     max_context_len);
        std::abort();
      }
      const int needed_blocks = (ctx + block_size - 1) / block_size;
      for (int j = 0; j < needed_blocks; ++j) {
        const int32_t blk = h_bt[static_cast<size_t>(s) * max_blocks_per_seq + j];
        if (blk < 0 || (kv_cache_block_num > 0 && blk >= kv_cache_block_num)) {
          std::fprintf(stderr, "[DCU PagedAttention] BAD block_table[%d, %d]=%d (ctx=%d, needed=%d, max=%" PRId64 ")\n",
                       s, j, blk, ctx, needed_blocks, kv_cache_block_num);
          std::abort();
        }
      }
    }
    if (DcuAttnDebug()) {
      std::fprintf(stderr, "[DCU PagedAttention] context_lens=[");
      for (int s = 0; s < num_seqs; ++s) std::fprintf(stderr, "%d,", h_ctx[s]);
      std::fprintf(stderr, "] block_table[0, 0..3]={%d,%d,%d,%d}\n", max_blocks_per_seq > 0 ? h_bt[0] : -1,
                   max_blocks_per_seq > 1 ? h_bt[1] : -1, max_blocks_per_seq > 2 ? h_bt[2] : -1,
                   max_blocks_per_seq > 3 ? h_bt[3] : -1);
    }
  }

  const int q_offset = 0;
  const int k_offset = num_heads * head_size;
  const int v_offset = (num_heads + num_kv_heads) * head_size;

  K* qkv = reinterpret_cast<K*>(query);
  K* q_ptr = qkv + q_offset;
  K* k_ptr = qkv + k_offset;
  K* v_ptr = qkv + v_offset;

  if (use_qk_norm && q_norm_weight != nullptr && k_norm_weight != nullptr) {
    InvokeQKRmsNorm<K>(query, q_norm_weight, k_norm_weight, layernorm_eps, total_tokens, num_heads, num_kv_heads,
                       head_size, reinterpret_cast<const int64_t*>(rotary_embedding_mask), stream);
  }

  // RoPE on Q and K for the new token(s).
  if (rotary_embedding.has_value()) {
    rotary_embedding->SetInput(reinterpret_cast<const int64_t*>(rotary_embedding_pos),
                               reinterpret_cast<const int64_t*>(rotary_embedding_mask), q_ptr, k_ptr, total_tokens,
                               stream, /*query_stride=*/stride_size, /*key_stride=*/stride_size,
                               /*query_head_size=*/head_size, /*key_head_size=*/head_size, /*is_reverse=*/false);
    rotary_embedding->Forward<K>();
  }

  // Write the new K/V into block cache at position (context_len - 1) for each seq.
  // Scratch buffers come from the per-thread pool; see DcuAttnScratchPool comment.
  int32_t* d_seq_id = GetScratchPool().GetSeqId(total_tokens);
  size_t* d_token_pos = GetScratchPool().GetTokenPos(total_tokens);
  BuildDecodeMetaKernel<<<1, 1, 0, stream>>>(d_seq_id, d_token_pos, reinterpret_cast<const int32_t*>(context_lens_ptr),
                                             total_tokens);
  CheckHipStatus(hipGetLastError(), "BuildDecodeMetaKernel launch");

  {
    dim3 grid(total_tokens, num_kv_heads);
    const int threads = head_size < 128 ? head_size : 128;
    WriteKVCacheKernel<K><<<grid, threads, 0, stream>>>(
        k_ptr, v_ptr, reinterpret_cast<K*>(k_cache_ptr), reinterpret_cast<K*>(v_cache_ptr), block_table_ptr,
        d_token_pos, d_seq_id, stride_size, num_kv_heads, head_size, block_size, max_blocks_per_seq);
    CheckHipStatus(hipGetLastError(), "WriteKVCacheKernel launch");
  }

  // Naive decode attention. Only reached when DAS FlashAttention is unavailable.
  auto run_naive_decode = [&]() {
    dim3 grid(total_tokens, num_heads);
    const int threads = 128;
    const float scale = 1.f / sqrtf(static_cast<float>(head_size));
    const size_t smem = sizeof(float) * max_context_len;
    if (smem > 48 * 1024) {
      throw std::runtime_error("DCU InvokePagedAttention: max_context_len=" + std::to_string(max_context_len) +
                               " exceeds naive kernel shared-mem budget (48KB).");
    }
    NaiveDecodeKernel<K><<<grid, threads, smem, stream>>>(
        qkv, reinterpret_cast<K*>(out), reinterpret_cast<K*>(k_cache_ptr), reinterpret_cast<K*>(v_cache_ptr),
        block_table_ptr, reinterpret_cast<const int32_t*>(context_lens_ptr), stride_size, num_heads, num_kv_heads,
        head_size, q_offset, block_size, max_blocks_per_seq, scale, max_context_len);
    CheckHipStatus(hipGetLastError(), "NaiveDecodeKernel launch");
  };

  // DAS FlashAttention dispatch. DAS only ships fp16/bf16; fp32 always uses
  // the naive path. For decode we pass cache_seqlens directly (context_lens
  // is already int32) — no conversion needed.
  bool used_das = false;
  if constexpr (!std::is_same_v<K, float>) {
    const float scale = 1.f / sqrtf(static_cast<float>(head_size));
    used_das = ksana_llm::InvokeDasMhaFwdKvcache(
        /*q_ptr=*/reinterpret_cast<void*>(q_ptr),
        /*q_stride_per_token=*/stride_size,
        /*k_cache_ptr=*/k_cache_ptr,
        /*v_cache_ptr=*/v_cache_ptr,
        /*out_ptr=*/out,
        /*cache_seqlens=*/context_lens_ptr,
        /*block_table=*/block_table_ptr,
        /*batch_size=*/num_seqs,
        /*max_context_len=*/max_context_len,
        /*num_heads=*/num_heads,
        /*num_kv_heads=*/num_kv_heads,
        /*head_size=*/head_size,
        /*num_kv_blocks=*/static_cast<int32_t>(kv_cache_block_num),
        /*block_size=*/block_size,
        /*max_blocks_per_seq=*/max_blocks_per_seq,
        /*softmax_scale=*/scale,
        /*is_causal=*/true,
        /*dtype=*/HygonAttnDtypeOf<K>(),
        /*device_rank=*/rank,
        /*stream=*/stream);
  }

  if (!used_das) {
    run_naive_decode();
  }

  // Scratch buffers live in the pool; no explicit free or sync needed.
  return true;
}

// =============================================================================
// Template instantiations
// =============================================================================
#define INSTANTIATE_QK_RMS_NORM(T)                                                                             \
  template void InvokeQKRmsNorm<T>(void*, const void*, const void*, const float, const int32_t, const int32_t, \
                                   const int32_t, const int32_t, const int64_t*, hipStream_t);
INSTANTIATE_QK_RMS_NORM(float)
INSTANTIATE_QK_RMS_NORM(__half)
INSTANTIATE_QK_RMS_NORM(hip_bfloat16)
#undef INSTANTIATE_QK_RMS_NORM

#define INSTANTIATE_ATTEN_VARLEN(T)                                                                                    \
  template bool AttenVarlen<T, T, llm_kernels::utils::KVCacheType::kAuto>(                                             \
      void*, void*, void*, void*, void*, std::optional<RotaryEmbeddingHip>&, int, int, int, int, int, int, int, float, \
      float, size_t, bool, int, int, void**, void**, void*, void*, int, float, bool, void*, void*, bool, hipStream_t,  \
      void*, void*, int32_t*, int64_t, int, size_t*, int32_t*, int, bool, bool, bool);

INSTANTIATE_ATTEN_VARLEN(float)
INSTANTIATE_ATTEN_VARLEN(__half)
INSTANTIATE_ATTEN_VARLEN(hip_bfloat16)
#undef INSTANTIATE_ATTEN_VARLEN

#define INSTANTIATE_PAGED_ATTENTION(T)                                                                               \
  template bool InvokePagedAttention<T, T, llm_kernels::utils::KVCacheType::kAuto>(                                  \
      void*, void*, void**, void**, void*, int, hipStream_t, void*, int, int, int, int, int, int, float, float, int, \
      void*, void*, int, std::optional<RotaryEmbeddingHip>&, void*, float, bool, void*, void*, size_t, int, void*,   \
      void*, void*, int32_t*, int64_t, int, bool, bool);

INSTANTIATE_PAGED_ATTENTION(float)
INSTANTIATE_PAGED_ATTENTION(__half)
INSTANTIATE_PAGED_ATTENTION(hip_bfloat16)
#undef INSTANTIATE_PAGED_ATTENTION

}  // namespace hygon
}  // namespace llm_kernels
