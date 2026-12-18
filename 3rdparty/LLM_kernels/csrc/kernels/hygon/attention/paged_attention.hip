/* Copyright 2026 Tencent Inc.  All rights reserved.

Phase-2 naive paged attention for DCU — correctness-first, not tuned.

Scope (explicit):
  - Only `enable_blocked_multi_token_forwarding_kv == true`
  - KV_DTYPE == kAuto, plus BF16 -> FP8 E5M2 for the Qwen DAS path
  - `prefix_offsets` must be all-zero (no prefix caching)
  - no flexible-cache, alibi, flashinfer, qk_norm, no_rope, attn-temp-tuning
  - Block KV cache layout: [kv_cache_block_num, block_size, num_kv_heads, head_size]
  - block_table layout: [batch, max_blocks_per_seq], int32, flat block indices

Implementation strategy:
  Prefill (AttenVarlen):
    1. Apply RoPE to Q/K in packed QKV via RotaryEmbeddingHip.
    2. Write K/V (post-RoPE) from qkv into block KV cache.
    3. One kernel launch per (token, q_head): naive causal softmax reading Q
       from qkv and K/V also from qkv (works because prefix_len == 0 for
       Phase-2; future decode steps will read from block cache).
  Decode (InvokePagedAttention):
    1. Apply RoPE to Q/K in packed QKV for the 1 new token per seq.
    2. Append K/V to block cache at position (context_len-1) of each seq.
    3. One kernel launch per (seq, q_head): naive softmax reading Q from the
       query tensor and K/V from block cache for positions [0, context_len).
==============================================================================*/
#include "paged_attention.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>
#include <hipcub/block/block_reduce.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

// Forward-declare the DAS FlashAttention wrapper entry points. The real
// definitions live in csrc/kernels/hygon/flash_attn_hygon_wrapper.cpp — we
// can't include that header here because the 3rdparty LLM_kernels subproject
// declares its own project() and thus does not inherit the KsanaLLM root on
// its include path. Keeping the surface extern-declared here avoids leaking
// torch headers (which we cannot include under hipcc) into this .hip file.
namespace ksana_llm {
enum class HygonAttnDtype { kFp16, kBf16 };
enum class HygonKvCacheDtype { kActivation, kFp8E5M2 };

bool InvokeDasDenseMhaVarlenFwd(void* q_ptr, void* k_ptr, void* v_ptr, int32_t qkv_stride_per_token, void* out_ptr,
                                void* cu_seqlens, int32_t batch_size, int32_t total_tokens, int32_t num_heads,
                                int32_t num_kv_heads, int32_t head_size, int32_t max_seqlen, float softmax_scale,
                                bool is_causal, HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream,
                                int32_t window_size_left);

bool InvokeDasHgPrefixPrefillVarlenFwd(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                                       void* out_ptr, void* cu_seqlens_q, void* seqused_k, void* block_table,
                                       int32_t batch_size, int32_t total_tokens, int32_t num_heads,
                                       int32_t num_kv_heads, int32_t head_size, int32_t max_seqlen_q,
                                       int32_t max_seqlen_k, int32_t num_kv_blocks, int32_t block_size,
                                       int32_t max_blocks_per_seq, float softmax_scale, bool is_causal,
                                       HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream,
                                       int32_t window_size_left);

bool InvokeDasPagedKvContiguousVarlenFwd(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                                         void* out_ptr, void* cu_seqlens_q, void* seqused_k, void* block_table,
                                         int32_t batch_size, int32_t total_tokens, size_t total_k_tokens,
                                         int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                                         int32_t max_seqlen_q, int32_t max_seqlen_k, int32_t num_kv_blocks,
                                         int32_t block_size, int32_t max_blocks_per_seq, float softmax_scale,
                                         bool is_causal, bool graph_capture, HygonAttnDtype dtype,
                                         HygonKvCacheDtype cache_dtype, int32_t device_rank, hipStream_t stream,
                                         int32_t window_size_left);

bool InvokeDasPagedBlockAttention(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                                  void* out_ptr, void* seqused_k, void* block_table, int32_t batch_size,
                                  int32_t total_tokens, int32_t q_len, int32_t max_context_len, int32_t num_heads,
                                  int32_t num_kv_heads, int32_t head_size, int32_t num_kv_blocks, int32_t block_size,
                                  int32_t max_blocks_per_seq, float softmax_scale, bool is_causal, HygonAttnDtype dtype,
                                  HygonKvCacheDtype cache_dtype, int32_t device_rank, hipStream_t stream,
                                  int32_t window_size_left);

bool InvokeDasPagedAttention(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                             void* out_ptr, void* cache_seqlens, void* block_table, int32_t batch_size,
                             int32_t max_context_len, int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                             int32_t num_kv_blocks, int32_t block_size, int32_t max_blocks_per_seq, float softmax_scale,
                             bool is_causal, HygonAttnDtype dtype, HygonKvCacheDtype cache_dtype, int32_t device_rank,
                             hipStream_t stream, int32_t window_size_left);

bool InvokeDasMhaVarlenFwd(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr, void* out_ptr,
                           void* cu_seqlens_q, void* cu_seqlens_k, void* block_table, int32_t batch_size,
                           int32_t total_tokens, int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                           int32_t max_seqlen_q, int32_t max_seqlen_k, int32_t num_kv_blocks, int32_t block_size,
                           int32_t max_blocks_per_seq, float softmax_scale, bool is_causal, HygonAttnDtype dtype,
                           int32_t device_rank, hipStream_t stream, int32_t window_size_left);

bool InvokeDasMhaFwdKvcache(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                            void* out_ptr, void* cache_seqlens, void* block_table, int32_t batch_size,
                            int32_t max_context_len, int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                            int32_t num_kv_blocks, int32_t block_size, int32_t max_blocks_per_seq, float softmax_scale,
                            bool is_causal, HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream,
                            int32_t window_size_left);
}  // namespace ksana_llm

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

inline bool DcuAttnValidateOnly() {
  // Host-side bounds check on block_table/context_lens/seqlen before every
  // attention call. Costs 2 hipMemcpyAsync D2H + 1 stream sync per call, which
  // in a 4,396-step benchmark accounted for ~56% of runtime hipMemcpyAsync.
  // Opt-in via KSANA_DCU_ATTN_VALIDATE=1; also honor the legacy
  // KSANA_DCU_ATTN_NO_VALIDATE=1 (its old default) to keep existing env
  // scripts that explicitly disabled validation working unchanged.
  // Phase-2 has been stable for weeks and NVIDIA's equivalent path
  // (csrc/kernels/nvidia/attention_kernel_wrapper.cpp) does no such
  // validation; turning it off in prod is the same posture as nvidia.
  static const bool on = []() {
    const char* e = std::getenv("KSANA_DCU_ATTN_VALIDATE");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

inline bool DcuAttnStreamIsCapturing(hipStream_t stream) {
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  return hipStreamIsCapturing(stream, &status) != hipSuccess || status != hipStreamCaptureStatusNone;
}

// Per-call scratch device buffers used by AttenVarlen / InvokePagedAttention
// to build (token -> batch, token -> seq_pos) metadata and the int32 cu_seqlens
// arrays consumed by DAS. Phase-2 used hipMalloc/hipFree per call which racked
// up ~22k alloc/free pairs and ~1.86s of HIP API time on a 10/64 benchmark.
// One pool per thread per process; grows on demand and never shrinks. Old
// allocations are intentionally retained when the pool grows: captured HIP
// graphs embed scratch addresses, so freeing the previous high-water mark would
// leave already-cached graph instances with dangling pointers. The number of
// graph buckets is bounded and the OS reclaims these allocations at exit.
struct DcuAttnScratchPool {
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

  static void EnsureBuffer(void** ptr, size_t* cap, size_t need_elems, size_t elem_size) {
    if (need_elems > *cap) {
      void* expanded = nullptr;
      hipMalloc(&expanded, need_elems * elem_size);
      // Do not hipFree(*ptr): an existing HIPGraph may still reference it.
      *ptr = expanded;
      *cap = need_elems;
    }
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
  static thread_local DcuAttnScratchPool pool;
  return pool;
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

// One fixed-shape graph node replaces three request-dependent memset nodes.
// The dynamic token count lives in device memory and is refreshed immediately
// before this kernel by a captured H2D copy. Launch geometry and all pointers
// therefore remain stable for every replay of a bucketed program.
__global__ void DensePrefillGraphPaddingKernel(uint8_t* __restrict__ residual, size_t residual_row_bytes,
                                               int64_t* __restrict__ rotary_embedding_pos,
                                               int64_t* __restrict__ rotary_embedding_mask,
                                               const size_t* __restrict__ actual_tokens, size_t bucket_tokens) {
  const size_t actual = actual_tokens[0];
  if (actual >= bucket_tokens) return;
  const size_t padding_tokens = bucket_tokens - actual;
  if (static_cast<size_t>(blockIdx.x) >= padding_tokens) return;
  const size_t token_idx = actual + static_cast<size_t>(blockIdx.x);

  uint8_t* residual_row = residual + token_idx * residual_row_bytes;
  for (size_t byte_idx = threadIdx.x; byte_idx < residual_row_bytes; byte_idx += blockDim.x) {
    residual_row[byte_idx] = 0;
  }
  if (threadIdx.x == 0) {
    rotary_embedding_pos[token_idx] = 0;
    rotary_embedding_mask[token_idx] = 0;
  }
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

  using BlockReduce = hipcub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage reduction;
  __shared__ float s_sum;
  float local = 0.f;
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    float v = ToFloat(vec[i]);
    local += v * v;
  }
  // Fixed reduction order keeps repeated BF16 normalization deterministic.
  const float sum = BlockReduce(reduction).Sum(local);
  if (threadIdx.x == 0) s_sum = sum;
  __syncthreads();

  const float mean_sq = s_sum / static_cast<float>(head_size);
  const float rrms = rsqrtf(mean_sq + eps);
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    const float w = ToFloat(gamma[i]);
    vec[i] = FromFloat<T>(ToFloat(vec[i]) * rrms * w);
  }
}

// Compact the Q slice of packed [Q,K,V] projection output into the stable
// paged-attention workspace. DAS paged_attention requires contiguous BSHD Q;
// doing this explicitly avoids at::Tensor::contiguous() allocating from the
// caching allocator while a FULL HIP graph is being captured.
template <typename T>
__global__ void CompactDecodeQKernel(const T* __restrict__ packed_qkv, T* __restrict__ compact_q, int total_tokens,
                                     int q_elements, int packed_stride) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t element_count = static_cast<int64_t>(total_tokens) * q_elements;
  if (index >= element_count) return;
  const int token = static_cast<int>(index / q_elements);
  const int element = static_cast<int>(index - static_cast<int64_t>(token) * q_elements);
  compact_q[index] = packed_qkv[static_cast<int64_t>(token) * packed_stride + element];
}

// Treat each real verify query as ordinary decode with its own causal KV length.
__global__ void ExpandVerifyDecodeMetadataKernel(const int32_t* context_lens, const int32_t* block_table,
                                                 int32_t* query_lens, int32_t* query_table, int query_len,
                                                 int max_blocks_per_seq) {
  const int token = blockIdx.x;
  const int sequence = token / query_len;
  if (threadIdx.x == 0) {
    query_lens[token] = context_lens[sequence] - query_len + token % query_len + 1;
  }
  for (int block = threadIdx.x; block < max_blocks_per_seq; block += blockDim.x) {
    query_table[static_cast<int64_t>(token) * max_blocks_per_seq + block] =
        block_table[static_cast<int64_t>(sequence) * max_blocks_per_seq + block];
  }
}

// -----------------------------------------------------------------------------
// Cache write kernel — per (token, kv_head) copies head_size elems from packed
// QKV into block KV cache at target block/slot. Used by both prefill and decode.
// k_src/v_src point at the start of K/V region within packed QKV for this set
// of tokens; strides match packed QKV token stride.
// -----------------------------------------------------------------------------
template <typename T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
__global__ void WriteKVCacheKernel(const T* __restrict__ k_src, const T* __restrict__ v_src,
                                   CACHE_T* __restrict__ k_cache, CACHE_T* __restrict__ v_cache,
                                   const int32_t* __restrict__ block_table, const size_t* __restrict__ token_pos,
                                   const int32_t* __restrict__ seq_id_per_token, int stride_size, int num_kv_heads,
                                   int head_size, int block_size, int max_blocks_per_seq) {
  const int token_idx = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int seq_id = seq_id_per_token[token_idx];
  const size_t pos_in_seq = token_pos[token_idx];
  const int block_slot = static_cast<int>(pos_in_seq) / block_size;
  const int slot_in_block = static_cast<int>(pos_in_seq) % block_size;
  const int block_idx = block_table[seq_id * max_blocks_per_seq + block_slot];

  const int64_t block_stride = static_cast<int64_t>(block_size) * num_kv_heads * head_size;
  CACHE_T* k_dst = k_cache + block_idx * block_stride + slot_in_block * num_kv_heads * head_size + kv_head * head_size;
  CACHE_T* v_dst = v_cache + block_idx * block_stride + slot_in_block * num_kv_heads * head_size + kv_head * head_size;

  const T* k_src_head = k_src + static_cast<int64_t>(token_idx) * stride_size + kv_head * head_size;
  const T* v_src_head = v_src + static_cast<int64_t>(token_idx) * stride_size + kv_head * head_size;
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
      k_dst[i] = __hip_fp8_e5m2(k_src_head[i]).__x;
      v_dst[i] = __hip_fp8_e5m2(v_src_head[i]).__x;
    } else {
      k_dst[i] = static_cast<CACHE_T>(k_src_head[i]);
      v_dst[i] = static_cast<CACHE_T>(v_src_head[i]);
    }
  }
}

// Decode has exactly one new token per sequence, hence token_idx is also the
// block-table row.  Read the position directly from the persistent context
// length buffer instead of materializing seq_id/token_pos in raw HIP scratch.
// Besides removing one launch, this avoids capturing request metadata scratch
// whose allocation and contents are unrelated to the graph input slot.
template <typename T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
__global__ void WriteDecodeKVCacheKernel(const T* __restrict__ k_src, const T* __restrict__ v_src,
                                         CACHE_T* __restrict__ k_cache, CACHE_T* __restrict__ v_cache,
                                         const int32_t* __restrict__ block_table,
                                         const int32_t* __restrict__ context_lens, int total_tokens, int stride_size,
                                         int num_kv_heads, int head_size, int block_size, int max_blocks_per_seq) {
  const int token_idx = blockIdx.x;
  const int kv_head = blockIdx.y;
  if (token_idx >= total_tokens) return;

  const int context_len = context_lens[token_idx];
  if (context_len <= 0) return;
  const int pos_in_seq = context_len - 1;
  const int block_slot = pos_in_seq / block_size;
  if (block_slot < 0 || block_slot >= max_blocks_per_seq) return;
  const int slot_in_block = pos_in_seq % block_size;
  const int block_idx = block_table[token_idx * max_blocks_per_seq + block_slot];
  // Keep malformed metadata from becoming an out-of-bounds address. The
  // persistent host staging and pre-graph validation should make this
  // unreachable; the guard remains as defense in depth.
  if (block_idx < 0) return;

  const int64_t block_stride = static_cast<int64_t>(block_size) * num_kv_heads * head_size;
  CACHE_T* k_dst = k_cache + static_cast<int64_t>(block_idx) * block_stride + slot_in_block * num_kv_heads * head_size +
                   kv_head * head_size;
  CACHE_T* v_dst = v_cache + static_cast<int64_t>(block_idx) * block_stride + slot_in_block * num_kv_heads * head_size +
                   kv_head * head_size;
  const T* k_src_head = k_src + static_cast<int64_t>(token_idx) * stride_size + kv_head * head_size;
  const T* v_src_head = v_src + static_cast<int64_t>(token_idx) * stride_size + kv_head * head_size;
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
      k_dst[i] = __hip_fp8_e5m2(k_src_head[i]).__x;
      v_dst[i] = __hip_fp8_e5m2(v_src_head[i]).__x;
    } else {
      k_dst[i] = static_cast<CACHE_T>(k_src_head[i]);
      v_dst[i] = static_cast<CACHE_T>(v_src_head[i]);
    }
  }
}

template <typename T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
__global__ void WriteVerifyDecodeKVCacheKernel(const T* __restrict__ k_src, const T* __restrict__ v_src,
                                               CACHE_T* __restrict__ k_cache, CACHE_T* __restrict__ v_cache,
                                               const int32_t* __restrict__ block_table,
                                               const int32_t* __restrict__ context_lens, int total_tokens,
                                               int query_len, int stride_size, int num_kv_heads, int head_size,
                                               int block_size, int max_blocks_per_seq) {
  const int token_idx = blockIdx.x;
  const int kv_head = blockIdx.y;
  if (token_idx >= total_tokens) return;
  const int seq = token_idx / query_len;
  const int context_len = context_lens[seq];
  const int pos = context_len - query_len + token_idx % query_len;
  if (pos < 0 || pos >= max_blocks_per_seq * block_size) return;
  const int block_slot = pos / block_size;
  const int block_idx = block_table[seq * max_blocks_per_seq + block_slot];
  if (block_idx < 0) return;
  const int slot = pos % block_size;
  const int64_t block_stride = static_cast<int64_t>(block_size) * num_kv_heads * head_size;
  CACHE_T* k_dst =
      k_cache + static_cast<int64_t>(block_idx) * block_stride + slot * num_kv_heads * head_size + kv_head * head_size;
  CACHE_T* v_dst =
      v_cache + static_cast<int64_t>(block_idx) * block_stride + slot * num_kv_heads * head_size + kv_head * head_size;
  const T* k_head = k_src + static_cast<int64_t>(token_idx) * stride_size + kv_head * head_size;
  const T* v_head = v_src + static_cast<int64_t>(token_idx) * stride_size + kv_head * head_size;
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
      k_dst[i] = __hip_fp8_e5m2(k_head[i]).__x;
      v_dst[i] = __hip_fp8_e5m2(v_head[i]).__x;
    } else {
      k_dst[i] = static_cast<CACHE_T>(k_head[i]);
      v_dst[i] = static_cast<CACHE_T>(v_head[i]);
    }
  }
}

// -----------------------------------------------------------------------------
// Naive prefill attention. One block per (token_in_batch, q_head). Reads Q and
// K/V from packed QKV directly (works only when prefix_len == 0 — which is the
// Phase-2 constraint).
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
                                   int k_offset, int v_offset, float scale, int window_size_left, bool is_causal) {
  extern __shared__ float s_scores[];

  const int token_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int batch = token_batch_idx[token_idx];
  const int my_pos = static_cast<int>(token_pos_in_seq[token_idx]);
  const int kv_head = h / (num_heads / num_kv_heads);

  const int seq_first = static_cast<int>(seq_starts[batch]);
  const int seq_last = static_cast<int>(seq_starts[batch + 1]);
  const int last_visible_pos = is_causal ? my_pos : seq_last - seq_first - 1;
  const int first_visible_pos = window_size_left >= 0 && my_pos > window_size_left ? my_pos - window_size_left : 0;
  const int first_visible_token = seq_first + first_visible_pos;

  const T* q_ptr = qkv + static_cast<int64_t>(token_idx) * stride_size + q_offset + h * head_size;

  // Phase 1: compute raw scores and running max.
  float local_max = -INFINITY;
  for (int k_tok = first_visible_token + threadIdx.x; k_tok <= seq_first + last_visible_pos; k_tok += blockDim.x) {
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
  for (int k_tok = seq_first + threadIdx.x; k_tok < first_visible_token; k_tok += blockDim.x) {
    s_scores[k_tok - seq_first] = -INFINITY;
  }
  for (int k_tok = seq_first + last_visible_pos + 1 + threadIdx.x; k_tok < seq_last; k_tok += blockDim.x) {
    s_scores[k_tok - seq_first] = -INFINITY;
  }
  __syncthreads();

  // Reduce max across all threads using atomicMax-via-int trick in shared mem.
  __shared__ float s_max;
  __shared__ float s_denom;
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    const int seq_len = seq_last - seq_first;
    for (int i = first_visible_pos; i <= last_visible_pos; ++i) {
      if (s_scores[i] > m) m = s_scores[i];
    }
    s_max = m;
    float denom = 0.f;
    for (int i = first_visible_pos; i <= last_visible_pos; ++i) {
      s_scores[i] = expf(s_scores[i] - m);
      denom += s_scores[i];
    }
    for (int i = last_visible_pos + 1; i < seq_len; ++i) {
      s_scores[i] = 0.f;
    }
    s_denom = denom;
  }
  __syncthreads();

  // Phase 2: weighted sum over V. Each thread handles a subset of head_size dims.
  const float denom_inv = 1.f / s_denom;
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) {
    float accum = 0.f;
    for (int k_tok = first_visible_pos; k_tok <= last_visible_pos; ++k_tok) {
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
                                  float scale, int max_context_len, int window_size_left) {
  extern __shared__ float s_scores[];

  const int seq_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int context_len = context_lens[seq_idx];
  const int first_visible =
      window_size_left >= 0 && context_len - 1 > window_size_left ? context_len - 1 - window_size_left : 0;
  const int kv_head = h / (num_heads / num_kv_heads);
  const int64_t block_stride = static_cast<int64_t>(block_size) * num_kv_heads * head_size;

  const T* q_ptr = query + static_cast<int64_t>(seq_idx) * stride_size + q_offset + h * head_size;

  // Phase 1: dot(Q, K_k) for k in [0, context_len)
  for (int k = first_visible + threadIdx.x; k < context_len; k += blockDim.x) {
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
    for (int i = first_visible; i < context_len; ++i)
      if (s_scores[i] > m) m = s_scores[i];
    float denom = 0.f;
    for (int i = first_visible; i < context_len; ++i) {
      s_scores[i] = expf(s_scores[i] - m);
      denom += s_scores[i];
    }
    s_denom = denom;
  }
  __syncthreads();

  const float denom_inv = 1.f / s_denom;
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) {
    float accum = 0.f;
    for (int k = first_visible; k < context_len; ++k) {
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

// -----------------------------------------------------------------------------
// Host helper: build token_batch_idx[] and token_pos_in_seq[] on device from
// seq_starts[] (a.k.a. token_offset). Single-thread kernel — cheap since batch
// sizes are small.
// -----------------------------------------------------------------------------
__global__ void BuildTokenMetaKernel(const size_t* __restrict__ seq_starts, int batch_size,
                                     int32_t* __restrict__ token_batch_idx, size_t* __restrict__ token_pos_in_seq) {
  for (int b = 0; b < batch_size; ++b) {
    size_t begin = seq_starts[b];
    size_t end = seq_starts[b + 1];
    for (size_t t = begin; t < end; ++t) {
      token_batch_idx[t] = b;
      token_pos_in_seq[t] = t - begin;
    }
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

void InvokeDensePrefillGraphPadding(void* residual, size_t residual_row_bytes, int64_t* rotary_embedding_pos,
                                    int64_t* rotary_embedding_mask, const size_t* actual_tokens, size_t bucket_tokens,
                                    size_t padding_block_count, hipStream_t stream) {
  if (bucket_tokens == 0 || padding_block_count == 0) return;
  DensePrefillGraphPaddingKernel<<<padding_block_count, 256, 0, stream>>>(
      reinterpret_cast<uint8_t*>(residual), residual_row_bytes, rotary_embedding_pos, rotary_embedding_mask,
      actual_tokens, bucket_tokens);
}

void InvokeDensePrefillCuSeqlens(const size_t* offsets, int32_t* cu_seqlens, size_t offset_count, hipStream_t stream) {
  if (offsets == nullptr || cu_seqlens == nullptr || offset_count == 0) return;
  SizeTCumsumToInt32Kernel<<<1, 1, 0, stream>>>(offsets, cu_seqlens, offset_count);
}

void InvokePrefixPrefillMetadata(const size_t* q_offsets, const size_t* k_offsets, int32_t* cu_seqlens_q,
                                 int32_t* seqused_k, size_t batch_size, hipStream_t stream) {
  if (q_offsets == nullptr || k_offsets == nullptr || cu_seqlens_q == nullptr || seqused_k == nullptr ||
      batch_size == 0) {
    return;
  }
  PrefixPrefillMetadataKernel<<<1, 1, 0, stream>>>(q_offsets, k_offsets, cu_seqlens_q, seqused_k, batch_size);
}

void ReservePrefixPrefillScratch(size_t total_tokens, size_t batch_size) {
  if (total_tokens == 0 || batch_size == 0) return;
  GetScratchPool().GetTokenBatchIdx(total_tokens);
  GetScratchPool().GetTokenPos(total_tokens);
}

void ReservePagedDecodeScratch(size_t total_tokens) {
  // Decode writes K/V directly from context_lens and no longer needs raw HIP
  // metadata scratch. Keep this ABI as a no-op for existing callers.
  (void)total_tokens;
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
  constexpr int threads = 256;
  // Normalize Q heads.
  if (q_gamma != nullptr) {
    dim3 grid(total_tokens, num_heads);
    QKRmsNormKernel<T><<<grid, threads, 0, stream>>>(reinterpret_cast<T*>(qkv_ptr), reinterpret_cast<const T*>(q_gamma),
                                                     head_size, stride_size, /*q_offset=*/0, num_heads, eps, mask);
  }
  // Normalize K heads.
  if (k_gamma != nullptr) {
    dim3 grid(total_tokens, num_kv_heads);
    QKRmsNormKernel<T><<<grid, threads, 0, stream>>>(reinterpret_cast<T*>(qkv_ptr), reinterpret_cast<const T*>(k_gamma),
                                                     head_size, stride_size,
                                                     /*k_offset=*/num_heads * head_size, num_kv_heads, eps, mask);
  }
}

// =============================================================================
// AttenVarlen (prefill)
// =============================================================================
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
bool AttenVarlen(void* qkv_ptr, void* rotary_embedding_pos, void* rotary_embedding_mask, void* out, void* seqlen,
                 std::optional<RotaryEmbeddingHip>& rotary_embedding, int total_tokens, int max_tokens,
                 size_t total_k_tokens, int batch, int num_heads, int num_kv_heads, int head_size, int stride_size,
                 float k_scale, float v_scale, size_t tensor_para_size, bool is_causal, int rank, int block_size,
                 void** k_list, void** v_list, void* prefix_offsets, void* block_offsets, int layer_index,
                 float layernorm_eps, bool use_qk_norm, void* q_norm_weight, void* k_norm_weight, bool use_cache,
                 hipStream_t stream, void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr,
                 int64_t kv_cache_block_num, int max_blocks_per_seq, size_t* without_prefix_offsets,
                 int32_t* precomputed_dense_cu_seqlens, int32_t* precomputed_prefix_seqused_k,
                 int max_forwarding_tokens, bool no_rope, bool enable_blocked_multi_token_forwarding_kv,
                 bool require_graph_safe_attention, bool use_qwen_paged_fa, int sliding_window) {
  if (total_tokens <= 0) return true;
  if (use_cache && !enable_blocked_multi_token_forwarding_kv) {
    std::fprintf(stderr, "DCU AttenVarlen: only enable_blocked_multi_token_forwarding_kv=true is supported.\n");
    std::abort();
  }
  using K = SCALAR_T;
  using C = CACHE_T;
  if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
    if (k_scale != 1.0f || v_scale != 1.0f) {
      std::fprintf(stderr, "DCU FP8 E5M2 KV cache requires k_scale=v_scale=1.0.\n");
      return false;
    }
  }

  if (DcuAttnDebug()) {
    std::fprintf(stderr,
                 "[DCU AttenVarlen] layer=%d rank=%d total_tokens=%d batch=%d max_tokens=%d num_heads=%d "
                 "num_kv_heads=%d head_size=%d stride_size=%d block_size=%d max_blocks_per_seq=%d "
                 "kv_cache_block_num=%lld k_cache=%p v_cache=%p block_table=%p seqlen=%p\n",
                 layer_index, rank, total_tokens, batch, max_tokens, num_heads, num_kv_heads, head_size, stride_size,
                 block_size, max_blocks_per_seq, static_cast<long long>(kv_cache_block_num), k_cache_ptr, v_cache_ptr,
                 block_table_ptr, seqlen);
  }

  // Host-side bounds validation: catch OOB block_table entries before launching
  // WriteKVCacheKernel so we get a descriptive error instead of a VMFault.
  if (DcuAttnValidateOnly() && !DcuAttnStreamIsCapturing(stream) && block_table_ptr != nullptr && batch > 0 &&
      max_blocks_per_seq > 0) {
    std::vector<int32_t> h_bt(static_cast<size_t>(batch) * max_blocks_per_seq);
    hipMemcpyAsync(h_bt.data(), block_table_ptr, h_bt.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream);
    std::vector<uint64_t> h_seqlen(static_cast<size_t>(batch) + 1);
    hipMemcpyAsync(h_seqlen.data(), seqlen, h_seqlen.size() * sizeof(uint64_t), hipMemcpyDeviceToHost, stream);
    hipStreamSynchronize(stream);
    for (int b = 0; b < batch; ++b) {
      const int64_t b_len = static_cast<int64_t>(h_seqlen[b + 1]) - static_cast<int64_t>(h_seqlen[b]);
      const int needed_blocks = static_cast<int>((b_len + block_size - 1) / block_size);
      for (int j = 0; j < needed_blocks; ++j) {
        const int32_t blk = h_bt[static_cast<size_t>(b) * max_blocks_per_seq + j];
        if (blk < 0 || (kv_cache_block_num > 0 && blk >= kv_cache_block_num)) {
          std::fprintf(stderr, "[DCU AttenVarlen] BAD block_table[%d, %d]=%d (batch_len=%lld, needed=%d, max=%lld)\n",
                       b, j, blk, static_cast<long long>(b_len), needed_blocks,
                       static_cast<long long>(kv_cache_block_num));
          std::abort();
        }
      }
    }
    if (DcuAttnDebug()) {
      std::fprintf(stderr, "[DCU AttenVarlen] seqlen(cumsum)=[");
      for (int b = 0; b <= batch; ++b) std::fprintf(stderr, "%llu,", static_cast<unsigned long long>(h_seqlen[b]));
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
      // Eager and non-full-graph callers retain the original behavior. Full
      // dense graph execution supplies a per-forward buffer prepared once
      // before LayerForward and shared by every transformer layer.
      d_cu_seqlens = GetScratchPool().GetCuSeqlensQ(static_cast<size_t>(batch) + 1);
      SizeTCumsumToInt32Kernel<<<1, 1, 0, stream>>>(without_prefix_offsets, d_cu_seqlens,
                                                    static_cast<size_t>(batch) + 1);
    }
    const float scale = 1.f / sqrtf(static_cast<float>(head_size));
    bool used_dense_das = false;
    if constexpr (!std::is_same_v<K, float>) {
      used_dense_das = ksana_llm::InvokeDasDenseMhaVarlenFwd(
          reinterpret_cast<void*>(q_ptr), reinterpret_cast<void*>(k_ptr), reinterpret_cast<void*>(v_ptr), stride_size,
          out, d_cu_seqlens, batch, total_tokens, num_heads, num_kv_heads, head_size, max_tokens, scale, is_causal,
          HygonAttnDtypeOf<K>(), rank, stream, sliding_window);
    }
    if (!used_dense_das) {
      int32_t* d_token_batch_idx = GetScratchPool().GetTokenBatchIdx(total_tokens);
      size_t* d_token_pos = GetScratchPool().GetTokenPos(total_tokens);
      BuildQTokenMetaKernel<<<1, 1, 0, stream>>>(without_prefix_offsets, reinterpret_cast<const size_t*>(seqlen), batch,
                                                 d_token_batch_idx, d_token_pos);
      const size_t smem = sizeof(float) * max_tokens;
      if (smem > 48 * 1024) {
        std::fprintf(stderr,
                     "DCU dense prefill fallback: max_tokens=%d exceeds naive kernel shared-mem budget (48KB).\n",
                     max_tokens);
        std::abort();
      }
      NaivePrefillKernel<K><<<dim3(total_tokens, num_heads), 128, smem, stream>>>(
          qkv, reinterpret_cast<K*>(out), d_token_batch_idx, d_token_pos, reinterpret_cast<const size_t*>(seqlen),
          stride_size, num_heads, num_kv_heads, head_size, q_offset, k_offset, v_offset, scale, sliding_window,
          is_causal);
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

  // Write K/V to block cache. The block_table expects per-seq index, not per-token —
  // reuse seq_id_per_token = d_token_batch_idx.
  {
    dim3 grid(total_tokens, num_kv_heads);
    const int threads = head_size < 128 ? head_size : 128;
    WriteKVCacheKernel<K, C, KV_DTYPE><<<grid, threads, 0, stream>>>(
        k_ptr, v_ptr, reinterpret_cast<C*>(k_cache_ptr), reinterpret_cast<C*>(v_cache_ptr), block_table_ptr,
        d_token_pos, d_token_batch_idx, stride_size, num_kv_heads, head_size, block_size, max_blocks_per_seq);
  }

  // Naive attention. Only reached when DAS FlashAttention is unavailable.
  auto run_naive_prefill = [&]() {
    dim3 grid(total_tokens, num_heads);
    const int threads = 128;
    const float scale = 1.f / sqrtf(static_cast<float>(head_size));
    const size_t smem = sizeof(float) * max_tokens;
    if (smem > 48 * 1024) {
      std::fprintf(stderr, "DCU AttenVarlen: max_tokens=%d exceeds naive kernel shared-mem budget (48KB).\n",
                   max_tokens);
      std::abort();
    }
    NaivePrefillKernel<K><<<grid, threads, smem, stream>>>(qkv, reinterpret_cast<K*>(out), d_token_batch_idx,
                                                           d_token_pos, reinterpret_cast<const size_t*>(seqlen),
                                                           stride_size, num_heads, num_kv_heads, head_size, q_offset,
                                                           k_offset, v_offset, scale, sliding_window, is_causal);
  };

  // DAS FlashAttention dispatch. DAS only ships fp16/bf16; fp32 always uses
  // the naive path. `stride_size` is measured in ELEMENTS per token — same
  // unit the wrapper expects for q_stride_per_token.
  bool used_das = false;
  if constexpr (!std::is_same_v<K, float>) {
    // hg_prefix_prefill_varlen_fwd consumes Q cumulative offsets and one total
    // cached-K length per sequence. CommonModel supplies stable per-forward
    // buffers for graph execution; eager callers retain scratch-pool fallback.
    int32_t* d_cu_seqlens_q = precomputed_dense_cu_seqlens;
    int32_t* d_seqused_k = precomputed_prefix_seqused_k;
    if (d_cu_seqlens_q == nullptr || d_seqused_k == nullptr) {
      d_cu_seqlens_q = GetScratchPool().GetCuSeqlensQ(static_cast<size_t>(batch) + 1);
      d_seqused_k = GetScratchPool().GetSequsedK(static_cast<size_t>(batch));
      PrefixPrefillMetadataKernel<<<1, 1, 0, stream>>>(without_prefix_offsets, reinterpret_cast<const size_t*>(seqlen),
                                                       d_cu_seqlens_q, d_seqused_k, static_cast<size_t>(batch));
    }

    const float scale = 1.f / sqrtf(static_cast<float>(head_size));
    const bool target_qwen_bf16 =
        head_size == 256 && ((num_heads == 8 && num_kv_heads == 1) || (num_heads == 16 && num_kv_heads == 2));
    // DFlash2's TP2 draft shape is H=16/HKV=4/D=128.  Keep this extension
    // graph-only until its eager performance is characterized; the default
    // draft path therefore remains byte-for-byte unchanged.
    const bool dflash_graph_bf16 =
        require_graph_safe_attention && head_size == 128 && num_heads == 16 && num_kv_heads == 4;
    const bool qwen_bf16 = std::is_same_v<K, hip_bfloat16> && block_size == 64 &&
                           ((use_qwen_paged_fa && target_qwen_bf16) || dflash_graph_bf16);
    if (dflash_graph_bf16) {
      used_das = ksana_llm::InvokeDasPagedBlockAttention(
          q_ptr, stride_size, k_cache_ptr, v_cache_ptr, out, d_seqused_k, block_table_ptr, batch, total_tokens,
          max_forwarding_tokens, max_tokens, num_heads, num_kv_heads, head_size,
          static_cast<int32_t>(kv_cache_block_num), block_size, max_blocks_per_seq, scale, is_causal,
          HygonAttnDtypeOf<K>(),
          KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2 ? ksana_llm::HygonKvCacheDtype::kFp8E5M2
                                                                : ksana_llm::HygonKvCacheDtype::kActivation,
          rank, stream, sliding_window > 0 ? sliding_window - 1 : -1);
    }
    if (!used_das && qwen_bf16) {
      used_das = ksana_llm::InvokeDasPagedKvContiguousVarlenFwd(
          q_ptr, stride_size, k_cache_ptr, v_cache_ptr, out, d_cu_seqlens_q, d_seqused_k, block_table_ptr, batch,
          total_tokens, total_k_tokens, num_heads, num_kv_heads, head_size, max_forwarding_tokens, max_tokens,
          static_cast<int32_t>(kv_cache_block_num), block_size, max_blocks_per_seq, scale, is_causal,
          require_graph_safe_attention, HygonAttnDtypeOf<K>(),
          KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2 ? ksana_llm::HygonKvCacheDtype::kFp8E5M2
                                                                : ksana_llm::HygonKvCacheDtype::kActivation,
          rank, stream, sliding_window);
    }
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kAuto) {
      if (!used_das)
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
            /*stream=*/stream,
            /*window_size_left=*/sliding_window);
    }
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kAuto) {
      if (!used_das && !require_graph_safe_attention) {
        // Compatibility fallback for older DAS packages that do not expose the
        // graph-safe HG prefix symbol. This path remains useful for eager and
        // piecewise execution, but full graph deployments should upgrade DAS.
        int32_t* d_cu_seqlens_k = GetScratchPool().GetCuSeqlensK(static_cast<size_t>(batch) + 1);
        SizeTCumsumToInt32Kernel<<<1, 1, 0, stream>>>(reinterpret_cast<const size_t*>(seqlen), d_cu_seqlens_k,
                                                      batch + 1);
        used_das = ksana_llm::InvokeDasMhaVarlenFwd(
            reinterpret_cast<void*>(q_ptr), stride_size, k_cache_ptr, v_cache_ptr, out, d_cu_seqlens_q, d_cu_seqlens_k,
            block_table_ptr, batch, total_tokens, num_heads, num_kv_heads, head_size, max_forwarding_tokens, max_tokens,
            static_cast<int32_t>(kv_cache_block_num), block_size, max_blocks_per_seq, scale, is_causal,
            HygonAttnDtypeOf<K>(), rank, stream, sliding_window);
      }
    }
  }

  if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
    if (!used_das) return false;
  }
  if (!used_das && require_graph_safe_attention) {
    // A legacy/naive fallback may allocate request-dependent scratch or use
    // an API without a stable graph contract. Let the caller abort capture
    // and fail closed instead of caching a different implementation.
    return false;
  }
  if (!used_das) {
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
                          std::optional<RotaryEmbeddingHip>& rotary_embedding, void* workspace, float layernorm_eps,
                          bool use_qk_norm, void* q_norm_weight, void* k_norm_weight, size_t work_size, int rank,
                          void* /*qkv_workspace*/, void* k_cache_ptr, void* v_cache_ptr, int32_t* block_table_ptr,
                          int64_t kv_cache_block_num, int max_blocks_per_seq, bool no_rope,
                          bool enable_blocked_multi_token_forwarding_kv, bool require_graph_safe_attention,
                          bool use_qwen_paged_fa, bool use_dflash_paged_fa, int sliding_window, bool is_causal) {
  if (num_seqs <= 0 || total_tokens <= 0) return true;
  if (!enable_blocked_multi_token_forwarding_kv) {
    std::fprintf(stderr,
                 "DCU InvokePagedAttention: only enable_blocked_multi_token_forwarding_kv=true is supported.\n");
    std::abort();
  }
  using K = SCALAR_T;
  using C = CACHE_T;
  if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
    if (k_scale != 1.0f || v_scale != 1.0f) {
      std::fprintf(stderr, "DCU FP8 E5M2 KV cache requires k_scale=v_scale=1.0.\n");
      return false;
    }
  }

  if (DcuAttnDebug()) {
    std::fprintf(stderr,
                 "[DCU PagedAttention] rank=%d num_seqs=%d total_tokens=%d num_heads=%d num_kv_heads=%d head_size=%d "
                 "stride_size=%d block_size=%d max_blocks_per_seq=%d max_context_len=%d "
                 "kv_cache_block_num=%lld k_cache=%p v_cache=%p block_table=%p context_lens=%p\n",
                 rank, num_seqs, total_tokens, num_heads, num_kv_heads, head_size, stride_size, block_size,
                 max_blocks_per_seq, max_context_len, static_cast<long long>(kv_cache_block_num), k_cache_ptr,
                 v_cache_ptr, block_table_ptr, context_lens_ptr);
  }

  // Host-side bounds validation: copy context_lens and block_table to host and
  // verify (a) each ctx_len is in (0, max_context_len] and (b) the blocks
  // referenced are in [0, kv_cache_block_num). Aborts with a descriptive error
  // if not, rather than letting the NaiveDecodeKernel take a VMFault.
  if (DcuAttnValidateOnly() && !DcuAttnStreamIsCapturing(stream) && block_table_ptr != nullptr && num_seqs > 0 &&
      max_blocks_per_seq > 0) {
    std::vector<int32_t> h_bt(static_cast<size_t>(num_seqs) * max_blocks_per_seq);
    std::vector<int32_t> h_ctx(num_seqs);
    hipMemcpyAsync(h_bt.data(), block_table_ptr, h_bt.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream);
    hipMemcpyAsync(h_ctx.data(), context_lens_ptr, h_ctx.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream);
    hipStreamSynchronize(stream);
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
          std::fprintf(stderr, "[DCU PagedAttention] BAD block_table[%d, %d]=%d (ctx=%d, needed=%d, max=%lld)\n", s, j,
                       blk, ctx, needed_blocks, static_cast<long long>(kv_cache_block_num));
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

  // DFlash's fixed draft block uses BF16 NeoX RoPE with per-head Q/K RMSNorm.
  // Keep the generic kernels as a fail-safe for every other model/geometry.
  bool fused_qk_norm_rope = false;
  if (rotary_embedding.has_value()) {
    rotary_embedding->SetInput(reinterpret_cast<const int64_t*>(rotary_embedding_pos),
                               reinterpret_cast<const int64_t*>(rotary_embedding_mask), q_ptr, k_ptr, total_tokens,
                               stream, /*query_stride=*/stride_size, /*key_stride=*/stride_size,
                               /*query_head_size=*/head_size, /*key_head_size=*/head_size, /*is_reverse=*/false);
    if (use_dflash_paged_fa && use_qk_norm && q_norm_weight != nullptr && k_norm_weight != nullptr &&
        std::is_same_v<K, hip_bfloat16> && head_size == 128) {
      fused_qk_norm_rope = rotary_embedding->ForwardQKRmsNorm<K>(q_norm_weight, k_norm_weight, layernorm_eps);
    }
  }

  if (!fused_qk_norm_rope && use_qk_norm && q_norm_weight != nullptr && k_norm_weight != nullptr) {
    InvokeQKRmsNorm<K>(query, q_norm_weight, k_norm_weight, layernorm_eps, total_tokens, num_heads, num_kv_heads,
                       head_size, reinterpret_cast<const int64_t*>(rotary_embedding_mask), stream);
  }

  // RoPE on Q and K for the new token(s).
  if (rotary_embedding.has_value() && !fused_qk_norm_rope) {
    rotary_embedding->Forward<K>();
  }

  if (total_tokens != num_seqs) {
    if (total_tokens % num_seqs != 0) return false;
    const int query_len = total_tokens / num_seqs;
    if (query_len < 2 || query_len > 16) return false;
    const int threads = head_size < 128 ? head_size : 128;
    WriteVerifyDecodeKVCacheKernel<K, C, KV_DTYPE><<<dim3(total_tokens, num_kv_heads), threads, 0, stream>>>(
        k_ptr, v_ptr, reinterpret_cast<C*>(k_cache_ptr), reinterpret_cast<C*>(v_cache_ptr), block_table_ptr,
        reinterpret_cast<const int32_t*>(context_lens_ptr), total_tokens, query_len, stride_size, num_kv_heads,
        head_size, block_size, max_blocks_per_seq);

    // DFlash uses one fixed query block (anchor + masks). DAS can consume this
    // block directly against paged KV, preserving causal/full-attention policy
    // without materializing one block-table row per query token.
    if (use_dflash_paged_fa) {
      const bool supported_shape = std::is_same_v<K, hip_bfloat16> &&
                                   KV_DTYPE == llm_kernels::utils::KVCacheType::kAuto && block_size == 64 &&
                                   head_size == 128;
      if (!supported_shape) return false;
      return ksana_llm::InvokeDasPagedBlockAttention(
          q_ptr, stride_size, k_cache_ptr, v_cache_ptr, out, context_lens_ptr, block_table_ptr, num_seqs, total_tokens,
          query_len, max_context_len, num_heads, num_kv_heads, head_size, static_cast<int32_t>(kv_cache_block_num),
          block_size, max_blocks_per_seq, 1.f / sqrtf(static_cast<float>(head_size)), is_causal, HygonAttnDtypeOf<K>(),
          ksana_llm::HygonKvCacheDtype::kActivation, rank, stream, sliding_window);
    }

    if (!use_qwen_paged_fa) return false;
    const bool supported_shape = std::is_same_v<K, hip_bfloat16> && block_size == 64 && head_size == 256 &&
                                 ((num_heads == 8 && num_kv_heads == 1) || (num_heads == 16 && num_kv_heads == 2));
    // Each query token becomes its own causal decode row below, so the kernel
    // has no inherent query_len limit. 16 covers MTP (<= 4) and DFlash blocks (8/16).
    if (!supported_shape || query_len < 2 || query_len > 16) return false;
    const int q_elements = num_heads * head_size;
    const int64_t q_element_count = static_cast<int64_t>(total_tokens) * q_elements;
    if (max_context_len < query_len || max_blocks_per_seq <= 0) return false;
    const int64_t blocks_per_query = (static_cast<int64_t>(max_context_len) + block_size - 1) / block_size;
    const int rows_per_call = static_cast<int>(std::min<int64_t>(total_tokens, kv_cache_block_num / blocks_per_query));
    if (rows_per_call == 0) return false;
    const size_t q_bytes = static_cast<size_t>(q_element_count) * sizeof(K);
    const size_t lengths_bytes = static_cast<size_t>(total_tokens) * sizeof(int32_t);
    const size_t table_bytes = lengths_bytes * max_blocks_per_seq;
    if (workspace == nullptr || work_size < q_bytes + lengths_bytes + table_bytes) return false;
    auto* query_lens = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(workspace) + q_bytes);
    auto* query_table = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(workspace) + q_bytes + lengths_bytes);
    constexpr int kCompactThreads = 256;
    CompactDecodeQKernel<K>
        <<<static_cast<unsigned int>((q_element_count + kCompactThreads - 1) / kCompactThreads), kCompactThreads, 0,
           stream>>>(q_ptr, reinterpret_cast<K*>(workspace), total_tokens, q_elements, stride_size);
    ExpandVerifyDecodeMetadataKernel<<<total_tokens, kCompactThreads, 0, stream>>>(
        reinterpret_cast<const int32_t*>(context_lens_ptr), block_table_ptr, query_lens, query_table, query_len,
        max_blocks_per_seq);
    // DAS shared-page reads can change with insufficient physical cache capacity
    // per batch row. Bound each call without copying KV or adding padding rows.
    for (int begin = 0; begin < total_tokens; begin += rows_per_call) {
      const int rows = std::min(rows_per_call, total_tokens - begin);
      if (!ksana_llm::InvokeDasPagedAttention(
              reinterpret_cast<K*>(workspace) + static_cast<int64_t>(begin) * q_elements, q_elements, k_cache_ptr,
              v_cache_ptr, reinterpret_cast<K*>(out) + static_cast<int64_t>(begin) * q_elements, query_lens + begin,
              query_table + static_cast<int64_t>(begin) * max_blocks_per_seq, rows, max_context_len, num_heads,
              num_kv_heads, head_size, static_cast<int32_t>(kv_cache_block_num), block_size, max_blocks_per_seq,
              1.f / sqrtf(static_cast<float>(head_size)), is_causal, HygonAttnDtypeOf<K>(),
              KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2 ? ksana_llm::HygonKvCacheDtype::kFp8E5M2
                                                                    : ksana_llm::HygonKvCacheDtype::kActivation,
              rank, stream, sliding_window)) {
        return false;
      }
    }
    return true;
  }

  // Write the new K/V directly from stable graph inputs. Decode has one token
  // per sequence, so no token-to-sequence scratch metadata is required.
  {
    dim3 grid(total_tokens, num_kv_heads);
    const int threads = head_size < 128 ? head_size : 128;
    WriteDecodeKVCacheKernel<K, C, KV_DTYPE><<<grid, threads, 0, stream>>>(
        k_ptr, v_ptr, reinterpret_cast<C*>(k_cache_ptr), reinterpret_cast<C*>(v_cache_ptr), block_table_ptr,
        reinterpret_cast<const int32_t*>(context_lens_ptr), total_tokens, stride_size, num_kv_heads, head_size,
        block_size, max_blocks_per_seq);
  }

  // Naive decode attention. Only reached when DAS FlashAttention is unavailable.
  auto run_naive_decode = [&]() {
    dim3 grid(total_tokens, num_heads);
    const int threads = 128;
    const float scale = 1.f / sqrtf(static_cast<float>(head_size));
    const size_t smem = sizeof(float) * max_context_len;
    if (smem > 48 * 1024) {
      std::fprintf(stderr,
                   "DCU InvokePagedAttention: max_context_len=%d exceeds naive kernel shared-mem budget (48KB).\n",
                   max_context_len);
      std::abort();
    }
    NaiveDecodeKernel<K><<<grid, threads, smem, stream>>>(
        qkv, reinterpret_cast<K*>(out), reinterpret_cast<K*>(k_cache_ptr), reinterpret_cast<K*>(v_cache_ptr),
        block_table_ptr, reinterpret_cast<const int32_t*>(context_lens_ptr), stride_size, num_heads, num_kv_heads,
        head_size, q_offset, block_size, max_blocks_per_seq, scale, max_context_len, sliding_window);
  };

  // DAS FlashAttention dispatch. DAS only ships fp16/bf16; fp32 always uses
  // the naive path. For decode we pass cache_seqlens directly (context_lens
  // is already int32) — no conversion needed.
  bool used_das = false;
  if constexpr (!std::is_same_v<K, float>) {
    const float scale = 1.f / sqrtf(static_cast<float>(head_size));
    const bool qwen_bf16 = use_qwen_paged_fa && std::is_same_v<K, hip_bfloat16> && block_size == 64 &&
                           head_size == 256 && total_tokens == num_seqs &&
                           ((num_heads == 8 && num_kv_heads == 1) || (num_heads == 16 && num_kv_heads == 2));
    if (qwen_bf16) {
      const int q_elements = num_heads * head_size;
      const int64_t q_element_count = static_cast<int64_t>(total_tokens) * q_elements;
      if (workspace == nullptr || work_size < static_cast<size_t>(q_element_count) * sizeof(K)) return false;
      constexpr int kCompactThreads = 256;
      CompactDecodeQKernel<K>
          <<<static_cast<unsigned int>((q_element_count + kCompactThreads - 1) / kCompactThreads), kCompactThreads, 0,
             stream>>>(q_ptr, reinterpret_cast<K*>(workspace), total_tokens, q_elements, stride_size);
      used_das = ksana_llm::InvokeDasPagedAttention(
          workspace, q_elements, k_cache_ptr, v_cache_ptr, out, context_lens_ptr, block_table_ptr, num_seqs,
          max_context_len, num_heads, num_kv_heads, head_size, static_cast<int32_t>(kv_cache_block_num), block_size,
          max_blocks_per_seq, scale, is_causal, HygonAttnDtypeOf<K>(),
          KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2 ? ksana_llm::HygonKvCacheDtype::kFp8E5M2
                                                                : ksana_llm::HygonKvCacheDtype::kActivation,
          rank, stream, sliding_window);
    }
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kAuto) {
      if (!used_das)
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
            /*is_causal=*/is_causal,
            /*dtype=*/HygonAttnDtypeOf<K>(),
            /*device_rank=*/rank,
            /*stream=*/stream,
            /*window_size_left=*/sliding_window);
    }
  }

  if (!used_das) {
    if constexpr (KV_DTYPE == llm_kernels::utils::KVCacheType::kFp8E5M2) {
      return false;
    }
    if (require_graph_safe_attention) {
      return false;
    }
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

#define INSTANTIATE_ATTEN_VARLEN(T)                                                                                  \
  template bool AttenVarlen<T, T, llm_kernels::utils::KVCacheType::kAuto>(                                           \
      void*, void*, void*, void*, void*, std::optional<RotaryEmbeddingHip>&, int, int, size_t, int, int, int, int,   \
      int, float, float, size_t, bool, int, int, void**, void**, void*, void*, int, float, bool, void*, void*, bool, \
      hipStream_t, void*, void*, int32_t*, int64_t, int, size_t*, int32_t*, int32_t*, int, bool, bool, bool, bool,   \
      int);

INSTANTIATE_ATTEN_VARLEN(float)
INSTANTIATE_ATTEN_VARLEN(__half)
INSTANTIATE_ATTEN_VARLEN(hip_bfloat16)
template bool AttenVarlen<hip_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2>(
    void*, void*, void*, void*, void*, std::optional<RotaryEmbeddingHip>&, int, int, size_t, int, int, int, int, int,
    float, float, size_t, bool, int, int, void**, void**, void*, void*, int, float, bool, void*, void*, bool,
    hipStream_t, void*, void*, int32_t*, int64_t, int, size_t*, int32_t*, int32_t*, int, bool, bool, bool, bool, int);
#undef INSTANTIATE_ATTEN_VARLEN

#define INSTANTIATE_PAGED_ATTENTION(T)                                                                               \
  template bool InvokePagedAttention<T, T, llm_kernels::utils::KVCacheType::kAuto>(                                  \
      void*, void*, void**, void**, void*, int, hipStream_t, void*, int, int, int, int, int, int, float, float, int, \
      void*, void*, int, std::optional<RotaryEmbeddingHip>&, void*, float, bool, void*, void*, size_t, int, void*,   \
      void*, void*, int32_t*, int64_t, int, bool, bool, bool, bool, bool, int, bool);

INSTANTIATE_PAGED_ATTENTION(float)
INSTANTIATE_PAGED_ATTENTION(__half)
INSTANTIATE_PAGED_ATTENTION(hip_bfloat16)
template bool InvokePagedAttention<hip_bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2>(
    void*, void*, void**, void**, void*, int, hipStream_t, void*, int, int, int, int, int, int, float, float, int,
    void*, void*, int, std::optional<RotaryEmbeddingHip>&, void*, float, bool, void*, void*, size_t, int, void*, void*,
    void*, int32_t*, int64_t, int, bool, bool, bool, bool, bool, int, bool);
#undef INSTANTIATE_PAGED_ATTENTION

}  // namespace hygon
}  // namespace llm_kernels
