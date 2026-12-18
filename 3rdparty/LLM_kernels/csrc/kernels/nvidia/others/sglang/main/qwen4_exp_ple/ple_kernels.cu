/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#include "ple_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace llm_kernels {
namespace nvidia {
namespace qwen4_exp {

namespace {

constexpr int kBlock = 256;

// ---------------------------------------------------------------------------
// 1. ngram context materialization + history commit
// ---------------------------------------------------------------------------

__global__ void ple_build_contexts_kernel(const int64_t* __restrict__ tokens, const int32_t* __restrict__ req_starts,
                                          int64_t* __restrict__ history, int64_t* __restrict__ out_contexts, int reqs,
                                          int64_t max_req_len) {
  const int req = blockIdx.x;
  const int64_t base = req_starts[req];
  const int64_t len = req_starts[req + 1] - req_starts[req];
  const int tid = threadIdx.x;

  const int64_t h0 = history[req * 2 + 0];
  const int64_t h1 = history[req * 2 + 1];

  // Windows [prev2, prev1, cur] per token of the request chunk.
  for (int64_t p = static_cast<int64_t>(blockIdx.y) * blockDim.x + tid; p < len;
       p += static_cast<int64_t>(gridDim.y) * blockDim.x) {
    int64_t prev2 = (p >= 2) ? tokens[base + p - 2] : (p == 1 ? h1 : h0);
    int64_t prev1 = (p >= 1) ? tokens[base + p - 1] : h1;
    const int64_t cur = tokens[base + p];
    const int64_t row = (base + p) * 3;
    out_contexts[row + 0] = prev2;
    out_contexts[row + 1] = prev1;
    out_contexts[row + 2] = cur;
  }

  // Commit: hist := [hist | chunk] row cols [len, len+1) (sglang gather at
  // batch.lengths over the [h0, h1 | tokens] row): len==0 keeps the history,
  // len==1 shifts [h0, h1] -> [h1, tokens[base]] (the decode fast path commit
  // `context[:, row_width:]`), len>=2 stores the chunk tail-2.
  // Only y-block 0 writes so multi-block requests do not race (all blocks
  // would write the same values, but keep a single writer anyway).
  __syncthreads();
  if (blockIdx.y == 0 && tid < 2) {
    const int64_t v0 = (len == 0) ? h0 : ((len == 1) ? h1 : tokens[base + len - 2]);
    const int64_t v1 = (len == 0) ? h1 : tokens[base + len - 1];
    history[req * 2 + 0] = v0;
    history[req * 2 + 1] = v1;
  }
}

// ---------------------------------------------------------------------------
// fp8 helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bf16_to_float(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ __nv_bfloat16 float_to_bf16(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ __nv_bfloat16 bf16_rne(float v) { return __float2bfloat16(v); }

// ---------------------------------------------------------------------------
// 2. fp8 ngram-table row gather x per-tensor scale -> T
// ---------------------------------------------------------------------------

template <typename T>
__global__ void ple_gather_rows_fp8_kernel(const uint8_t* __restrict__ table, const int64_t* __restrict__ ids,
                                           int64_t row_base, const void* __restrict__ scale, bool scale_is_fp32,
                                           T* __restrict__ output, int num_ids, int64_t num_rows, int embed_cols) {
  // embed_cols (160) < blockDim (256): one row per block.
  const int row = blockIdx.x;
  const int col = threadIdx.x;
  if (row >= num_ids || col >= embed_cols) {
    return;
  }
  // scale is a device-resident scalar (checkpoint per-tensor weight_scale).
  // The loader materializes small scales as FP32 while the checkpoint stores
  // BF16 — read according to the bound tensor's dtype, not a hard-coded one.
  float scale_f = 1.0f;
  if (scale != nullptr) {
    scale_f = scale_is_fp32 ? *static_cast<const float*>(scale)
                            : __bfloat162float(*static_cast<const __nv_bfloat16*>(scale));
  }
  // Global ngram row ids are mapped onto this rank's table slice by
  // row_base (the TP row partition start); ids outside the slice yield zeros
  // so a later TP all-reduce over the per-rank partials reconstructs the row.
  const int64_t id = ids[row] - row_base;
  const bool in_range = (id >= 0 && id < num_rows);
  float val = 0.0f;
  if (in_range) {
    const __nv_fp8_e4m3 elem =
        *reinterpret_cast<const __nv_fp8_e4m3*>(table + id * static_cast<int64_t>(embed_cols) + col);
    val = static_cast<float>(elem) * scale_f;
  }
  output[row * embed_cols + col] = static_cast<T>(val);
}

// ---------------------------------------------------------------------------
// 3. grouped Gemma-style RMSNorm with (1 + w) scale
// ---------------------------------------------------------------------------

template <typename T>
__global__ void ple_grouped_rmsnorm_kernel(const T* __restrict__ x, const T* __restrict__ weight,
                                           T* __restrict__ output, int rows, int cols, int group, float eps,
                                           bool broadcast_weight) {
  // One block per (row, group).  blockDim == kBlock == 256.
  const int row_group = blockIdx.x;         // row * (cols / group) + group_idx
  const int row = row_group / (cols / group);
  const int g = row_group - row * (cols / group);
  const int tid = threadIdx.x;
  const int base = row * cols + g * group;

  float local_sum = 0.0f;
  for (int j = tid; j < group; j += blockDim.x) {
    const float xv = static_cast<float>(x[base + j]);
    local_sum += xv * xv;
  }
  __shared__ float s_sum[kBlock];
  s_sum[tid] = local_sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      s_sum[tid] += s_sum[tid + s];
    }
    __syncthreads();
  }
  const float inv = rsqrtf(s_sum[0] / static_cast<float>(group) + eps);
  for (int j = tid; j < group; j += blockDim.x) {
    const float xv = static_cast<float>(x[base + j]);
    // QSA q/k norms share one [group]-wide weight across all heads; the PLE
    // norms carry a per-group [cols] weight. Only index by group when the
    // tensor actually holds groups_per_row * group elements.
    const float wv = static_cast<float>(weight[(broadcast_weight ? 0 : g * group) + j]);
    output[base + j] = static_cast<T>(xv * inv * (1.0f + wv));
  }
}

// ---------------------------------------------------------------------------
// 4. PLE gate chain + broadcast multiply
// ---------------------------------------------------------------------------

template <typename T>
__global__ void ple_gate_dot_kernel(const T* __restrict__ key_normed, const T* __restrict__ query_normed,
                                    T* __restrict__ gate_out, int hc, int group) {
  // One block per (token, hc head): sums key_normed * query_normed over the
  // head's `group` contiguous cols.  sglang eager:
  //   gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)   [bf16 mul,
  //                                                                  fp32 sum]
  //   gate = gate / sqrt(hidden_size)                                [bf16 div]
  const int head_row = blockIdx.x;  // token * hc + head
  const int token = head_row / hc;
  const int head = head_row - token * hc;
  const int tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(token) * hc * group + head * group;

  float local = 0.0f;
  for (int j = tid; j < group; j += blockDim.x) {
    // Per-op bf16 product (torch bf16 mul stores bf16), fp32 accumulation.
    const float kv = static_cast<float>(key_normed[base + j]);
    const float qv = static_cast<float>(query_normed[base + j]);
    local += static_cast<float>(static_cast<T>(kv * qv));
  }
  __shared__ float s_sum[kBlock];
  s_sum[tid] = local;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      s_sum[tid] += s_sum[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    // bf16 sum store, then bf16 division by sqrt(group) — eager `gate / math.sqrt(hidden_size)`.
    const float sum_bf16 = static_cast<float>(static_cast<T>(s_sum[0]));
    gate_out[head_row] = static_cast<T>(sum_bf16 / sqrtf(static_cast<float>(group)));
  }
}

template <typename T>
__device__ __forceinline__ float gate_act(float g) {
  // Replicate the eager sglang bf16 op boundaries:
  //   a = g.abs(); b = a.clamp_min(1e-6); r = b.sqrt()          (bf16 stores)
  //   act = (r * g.sign())  ->  sigmoid(act)                    (bf16 stores)
  float absg = fabsf(g);
  // clamp_min(1e-6): the scalar is rounded to the storage dtype first.
  const float clamp_min = static_cast<float>(static_cast<T>(1e-6f));
  absg = fmaxf(absg, clamp_min);
  float root = static_cast<float>(static_cast<T>(sqrtf(absg)));
  const float sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
  float transformed = static_cast<float>(static_cast<T>(root * sign));
  float activated = static_cast<float>(static_cast<T>(1.0f / (1.0f + expf(-transformed))));
  return activated;
}

template <typename T>
__global__ void ple_gate_value_kernel(const T* __restrict__ gate, const T* __restrict__ value,
                                      T* __restrict__ output, int tokens, int hc, int hidden) {
  // One block per token. gate rows are [tokens, hc] contiguous (from [T, hc, 1]).
  // The 16 gates below share the conv work (tokens >> hc), so hc <= 8 stays
  // within the shared-act array (model hc == 4).
  const int token = blockIdx.x;
  const int tid = threadIdx.x;

  __shared__ float s_act[8];
  if (tid < hc) {
    const float g = static_cast<float>(gate[token * hc + tid]);
    s_act[tid] = gate_act<T>(g);
  }
  __syncthreads();

  const int cols = hc * hidden;
  const T* vrow = value + token * hidden;
  T* orow = output + token * cols;
  for (int idx = tid; idx < cols; idx += blockDim.x) {
    const int h = idx / hidden;
    const int c = idx - h * hidden;
    const float vv = static_cast<float>(vrow[c]);
    orow[idx] = static_cast<T>(s_act[h] * vv);
  }
}

// ---------------------------------------------------------------------------
// 5. dilated depthwise causal short conv + state advance
// ---------------------------------------------------------------------------

template <typename T>
__global__ void ple_short_conv_kernel(const T* __restrict__ x, const T* __restrict__ gated,
                                      const int32_t* __restrict__ req_starts, const int32_t* __restrict__ state_slot,
                                      T* __restrict__ state, const T* __restrict__ w, T* __restrict__ output,
                                      int reqs, int channels, int state_len, int kernel, int dilation,
                                      int max_req_len) {
  const int req = blockIdx.x;
  const int ch = blockIdx.y * blockDim.x + threadIdx.x;
  if (ch >= channels) {
    return;
  }
  const int64_t base = req_starts[req];
  const int64_t len = req_starts[req + 1] - req_starts[req];
  if (len <= 0) {
    return;
  }
  const int slot = state_slot[req];

  // w is [channels, kernel] row-major (conv1d weight of a depthwise conv).
  float wv[kPleConvKernel];
#pragma unroll
  for (int k = 0; k < kPleConvKernel; ++k) {
    wv[k] = (k < kernel) ? static_cast<float>(w[ch * kernel + k]) : 0.0f;
  }

  const int span = (kernel - 1) * dilation;  // 9
  T* state_row = state + static_cast<int64_t>(slot) * span * channels;
  for (int64_t p = 0; p < len; ++p) {
    float acc = 0.0f;
    for (int k = 0; k < kernel; ++k) {
      // tap token offset: p - (span - k * dilation)
      const int64_t tau = p - span + k * dilation;
      float v = 0.0f;
      if (tau >= 0) {
        v = static_cast<float>(x[(base + tau) * channels + ch]);
      } else {
        v = static_cast<float>(state_row[(tau + span) * channels + ch]);
      }
      acc += wv[k] * v;
    }
    const float conv_val = static_cast<float>(static_cast<T>(acc));  // F.conv1d store boundary
    const float s = conv_val / (1.0f + expf(-conv_val));             // F.silu
    const float gv = static_cast<float>(gated[(base + p) * channels + ch]);
    output[(base + p) * channels + ch] = static_cast<T>(gv + s);  // gated_value + silu(conv)
  }

  // State advance: new col j == input col (len + j) == token (len + j - span),
  // falling back to the old state col (len + j) when that token index is < 0.
  for (int j = 0; j < span; ++j) {
    const int64_t tau = len + j - span;
    if (tau >= 0) {
      state_row[j * channels + ch] = x[(base + tau) * channels + ch];
    } else {
      state_row[j * channels + ch] = state_row[(len + j) * channels + ch];
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------

void ple_build_contexts(const int64_t* tokens, const int32_t* req_starts, int64_t* history,
                        int64_t* out_contexts, int reqs, int64_t total_tokens, cudaStream_t stream) {
  if (reqs <= 0 || total_tokens <= 0) {
    return;
  }
  // req_starts lives on device — the host must not dereference it to compute
  // the per-request max length. Use total_tokens as the y-grid upper bound
  // instead; the kernel's per-req `p < len` loop skips the empty y-blocks.
  const int y_blocks = static_cast<int>((total_tokens + kBlock - 1) / kBlock);
  ple_build_contexts_kernel<<<dim3(reqs, y_blocks), kBlock, 0, stream>>>(tokens, req_starts, history, out_contexts,
                                                                          reqs, total_tokens);
}

// ---------------------------------------------------------------------------
// 1b. token id cast (i32 -> i64) + per-request history gather/scatter
// ---------------------------------------------------------------------------

__global__ void ple_cast_token_i64_kernel(const int32_t* __restrict__ in, int64_t* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = static_cast<int64_t>(in[i]);
  }
}

__global__ void ple_history_gather_kernel(const int64_t* __restrict__ pool, const int32_t* __restrict__ slots,
                                          int64_t* __restrict__ out, int reqs) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < reqs) {
    const int64_t base = static_cast<int64_t>(slots[r]) * 2;
    out[r * 2 + 0] = pool[base + 0];
    out[r * 2 + 1] = pool[base + 1];
  }
}

__global__ void ple_history_scatter_kernel(const int64_t* __restrict__ in, const int32_t* __restrict__ slots,
                                           int64_t* __restrict__ pool, int reqs) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < reqs) {
    const int64_t base = static_cast<int64_t>(slots[r]) * 2;
    pool[base + 0] = in[r * 2 + 0];
    pool[base + 1] = in[r * 2 + 1];
  }
}

void ple_cast_token_i64(const int32_t* in, int64_t* out, int n, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  const int blocks = (n + kBlock - 1) / kBlock;
  ple_cast_token_i64_kernel<<<blocks, kBlock, 0, stream>>>(in, out, n);
}

void ple_history_gather(const int64_t* pool, const int32_t* slots, int64_t* out, int reqs, cudaStream_t stream) {
  if (reqs <= 0) {
    return;
  }
  const int blocks = (reqs + kBlock - 1) / kBlock;
  ple_history_gather_kernel<<<blocks, kBlock, 0, stream>>>(pool, slots, out, reqs);
}

void ple_history_scatter(const int64_t* in, const int32_t* slots, int64_t* pool, int reqs, cudaStream_t stream) {
  if (reqs <= 0) {
    return;
  }
  const int blocks = (reqs + kBlock - 1) / kBlock;
  ple_history_scatter_kernel<<<blocks, kBlock, 0, stream>>>(in, slots, pool, reqs);
}

template <typename T>
void ple_gather_rows_fp8(const void* table, const int64_t* ids, int64_t row_base, const void* scale, bool scale_is_fp32,
                         T* output, int num_ids, int64_t num_rows, cudaStream_t stream) {
  if (num_ids <= 0) {
    return;
  }
  // scale is a device tensor pointer (FP32 or BF16 scalar) — read inside the kernel.
  ple_gather_rows_fp8_kernel<T><<<num_ids, kBlock, 0, stream>>>(
      static_cast<const uint8_t*>(table), ids, row_base, scale, scale_is_fp32, output, num_ids,
      num_rows, kPleEmbedCols);
}

template <typename T>
void ple_grouped_rmsnorm_one_plus_w(const T* x, const T* weight, T* output, int rows, int cols, int group,
                                    float eps, cudaStream_t stream, bool broadcast_weight) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  const int groups_per_row = cols / group;
  ple_grouped_rmsnorm_kernel<T><<<rows * groups_per_row, kBlock, 0, stream>>>(x, weight, output, rows, cols, group,
                                                                               eps, broadcast_weight);
}

template <typename T>
void ple_gate_value(const T* gate, const T* value, T* output, int tokens, int hc, int hidden,
                    cudaStream_t stream) {
  if (tokens <= 0) {
    return;
  }
  ple_gate_value_kernel<T><<<tokens, kBlock, 0, stream>>>(gate, value, output, tokens, hc, hidden);
}

template <typename T>
void ple_gate_dot(const T* key_normed, const T* query_normed, T* gate_out, int tokens, int hc, int group,
                  cudaStream_t stream) {
  if (tokens <= 0) {
    return;
  }
  ple_gate_dot_kernel<T><<<tokens * hc, kBlock, 0, stream>>>(key_normed, query_normed, gate_out, hc, group);
}

template <typename T>
void ple_short_conv(const T* x, const T* gated, const int32_t* req_starts, const int32_t* state_slot, T* state,
                    const T* w, T* output, int reqs, int64_t total_tokens, cudaStream_t stream) {
  if (reqs <= 0 || total_tokens <= 0) {
    return;
  }
  // req_starts is device memory (see ple_build_contexts): pass total_tokens as
  // the max_req_len upper bound instead of dereferencing the pointer on host.
  const int ch_blocks = (kPleConvChannels + kBlock - 1) / kBlock;
  ple_short_conv_kernel<T><<<dim3(reqs, ch_blocks), kBlock, 0, stream>>>(
      x, gated, req_starts, state_slot, state, w, output, reqs, kPleConvChannels, kPleConvStateLen, kPleConvKernel,
      kPleConvDilation, static_cast<int>(total_tokens));
}

template void ple_gather_rows_fp8<__nv_bfloat16>(const void* table, const int64_t* ids, int64_t row_base,
                                                 const void* scale, bool scale_is_fp32, __nv_bfloat16* output,
                                                 int num_ids, int64_t num_rows, cudaStream_t stream);
template void ple_gather_rows_fp8<__half>(const void* table, const int64_t* ids, int64_t row_base, const void* scale,
                                          bool scale_is_fp32, __half* output, int num_ids, int64_t num_rows,
                                          cudaStream_t stream);
template void ple_grouped_rmsnorm_one_plus_w<__nv_bfloat16>(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                                            __nv_bfloat16* output, int rows, int cols, int group,
                                                            float eps, cudaStream_t stream, bool broadcast_weight);
template void ple_grouped_rmsnorm_one_plus_w<__half>(const __half* x, const __half* weight, __half* output, int rows,
                                                     int cols, int group, float eps, cudaStream_t stream,
                                                     bool broadcast_weight);
template void ple_gate_value<__nv_bfloat16>(const __nv_bfloat16* gate, const __nv_bfloat16* value,
                                            __nv_bfloat16* output, int tokens, int hc, int hidden,
                                            cudaStream_t stream);
template void ple_gate_value<__half>(const __half* gate, const __half* value, __half* output, int tokens, int hc,
                                     int hidden, cudaStream_t stream);
template void ple_gate_dot<__nv_bfloat16>(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                                          __nv_bfloat16* gate_out, int tokens, int hc, int group,
                                          cudaStream_t stream);
template void ple_gate_dot<__half>(const __half* key_normed, const __half* query_normed, __half* gate_out, int tokens,
                                   int hc, int group, cudaStream_t stream);
template void ple_short_conv<__nv_bfloat16>(const __nv_bfloat16* x, const __nv_bfloat16* gated,
                                            const int32_t* req_starts, const int32_t* state_slot,
                                            __nv_bfloat16* state, const __nv_bfloat16* w, __nv_bfloat16* output,
                                            int reqs, int64_t total_tokens, cudaStream_t stream);
template void ple_short_conv<__half>(const __half* x, const __half* gated, const int32_t* req_starts,
                                     const int32_t* state_slot, __half* state, const __half* w, __half* output,
                                     int reqs, int64_t total_tokens, cudaStream_t stream);

}  // namespace qwen4_exp
}  // namespace nvidia
}  // namespace llm_kernels
