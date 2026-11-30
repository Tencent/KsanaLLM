/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace baidu {
namespace xpu {
namespace api {
class Context;
}  // namespace api
}  // namespace xpu
}  // namespace baidu

namespace ksana_llm {

// Dense causal indexer scores from the installed XFA kernel.
// q is bf16 [total_q, num_heads, head_dim], k is bf16 [total_k, head_dim]
// (kv heads = 1), weights is fp32 [total_q, num_heads].
// logits[t, j] = sum_h weights[t, h] * relu(q[t, h] · k[j]), with causal
// positions set to -inf when `causal` is true.
// qlod/klod are int32 prefix sums of length batch + 1, each with a host and a
// device pointer. num_heads must be a multiple of 16. Returns 0 on success.
template <typename T>
int XpuDsaMqaLogits(baidu::xpu::api::Context* ctx, const T* q, const float* weights, const T* k, float* logits,
                    int64_t batch_num, int64_t max_seq_q, int64_t max_seq_k, int64_t num_heads, int64_t head_dim,
                    const int* qlod_host, const int* qlod_device, const int* klod_host, const int* klod_device,
                    bool causal);

// xbfloat16 packed-MAC variant: q and k are already xbfloat16 (passed as void*), logits is fp32.
int XpuDsaMqaLogitsXbf16(baidu::xpu::api::Context* ctx, const void* q, const float* weights, const void* k,
                         float* logits, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_k, int64_t num_heads,
                         int64_t head_dim, const int* qlod_host, const int* qlod_device, const int* klod_host,
                         const int* klod_device, bool causal);

// Sparse MLA attention from the installed XFA kernel (bf16 q and kv, float gemm).
// q is [total_q, num_heads, kv_lora_rank + rope_head_dim], kv is
// [total_kv, kv_lora_rank + rope_head_dim], indices is int32 [total_q, topk]
// (equivalent to [total_q, 1, topk]). out is [total_q, num_heads, kv_lora_rank].
// max_logits and lse are float [total_q, num_heads]. qlod/kvlod are int32 prefix
// sums of length batch + 1, each with a host and a device pointer. topk is the
// last dimension of indices, including -1 pads. rope_head_dim 0 is legal.
// A non-null side_stream is the prefill gather stream: the call installs the
// 90MB L3 arena for that launch and restores the previous arena before return.
// Returns 0 on success.
// xbfloat16 Q, int8 mixed KV (rope dim 0), xbfloat16 output. total_kv_tokens is the
// row count of the int8 view starting at this layer's attention base.
int XpuDsaPrefillMixedCache(baidu::xpu::api::Context* ctx, const void* q, const void* kv, const int* indices, void* out,
                            float* max_logits, float* lse, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv,
                            int64_t num_heads, int64_t kv_lora_rank, const int* qlod_host, const int* qlod_device,
                            const int* klod_host, const int* klod_device, float softmax_scale, bool is_causal,
                            int64_t topk, int64_t total_kv_tokens, void* side_stream);

// Decode instance. xSGLang keeps Q and output in bfloat16 when is_causal is false;
// only causal prefill repacks them as xbfloat16.
int XpuDsaPrefillMixedCacheBf16(baidu::xpu::api::Context* ctx, const void* q, const void* kv, const int* indices,
                                void* out, float* max_logits, float* lse, int64_t batch_num, int64_t max_seq_q,
                                int64_t max_seq_kv, int64_t num_heads, int64_t kv_lora_rank, const int* qlod_host,
                                const int* qlod_device, const int* klod_host, const int* klod_device,
                                float softmax_scale, bool is_causal, int64_t topk, int64_t total_kv_tokens,
                                void* side_stream);

template <typename T>
int XpuDsaPrefill(baidu::xpu::api::Context* ctx, const T* q, const T* kv, const int* indices, T* out, float* max_logits,
                  float* lse, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv, int64_t num_heads,
                  int64_t kv_lora_rank, int64_t rope_head_dim, const int* qlod_host, const int* qlod_device,
                  const int* klod_host, const int* klod_device, float softmax_scale, bool is_causal, int64_t topk,
                  void* side_stream = nullptr);

// Paged MQA logits for the decode indexer: one call for the whole batch.
// q is [total_q, head_num, head_dim], weight is fp32 [total_q, head_num],
// k_cache holds rows of head_dim at `block_size` rows per physical block, and
// consecutive physical blocks are `k_block_stride` elements apart (so a layer
// slice inside a bigger pool works without being copied out). context_lens is
// the per-request row count (host + device) and block_table is int32
// [batch, max_block_num_per_seq] of physical block ids. logits is fp32
// [batch, max_context_len]; columns at or beyond a request's context length are
// left at whatever clean_logits decides (-inf when true). qlod may be empty when
// every request has exactly one query.
template <typename T>
int XpuDsaPagedMqaLogits(baidu::xpu::api::Context* ctx, const T* q, const float* weight, const T* k_cache,
                         float* logits, int64_t batch_num, int64_t max_context_len, int64_t head_num,
                         int64_t head_dim, int64_t block_size, int64_t max_block_num_per_seq,
                         int64_t k_block_stride, bool clean_logits, const int* ctx_lens_host,
                         int* ctx_lens_device, const int* block_table, const int* qlod_host,
                         int* qlod_device, int64_t total_q);

// xsglang F1, pure-decode update. Dynamic decisions and positions are read
// from device inputs; block table rows are indexed by request-state slot.
template <typename T>
int XpuKpoolDecodeUpdateWrite(baidu::xpu::api::Context* ctx, T* cache,
                               T* tail_k, T* tail_score, const T* key,
                               const T* score, const float* ape, const int32_t* table,
                               const int64_t* req, const int64_t* pos, const int32_t* seq_lens,
                               const int64_t* active, int64_t batch, int64_t max_req, int64_t tail_size,
                               int64_t table_cols, int64_t rows_per_block, int64_t pools_per_block,
                               int64_t cache_rows);

// xsglang F2. One tail write for every draft token of a verify step, then the
// pools those tokens close. key and score are [batch * num_draft, head_dim],
// request-major. The float layout ignores the quantized page arguments.
template <typename T>
int XpuKpoolWriteTailCompress(baidu::xpu::api::Context* ctx, T* cache, T* tail_k, T* tail_score, const T* key,
                              const T* score, const float* ape, const int64_t* req, const int32_t* write_start,
                              const int32_t* tail_logical_start, const int64_t* write_loc, const int64_t* out_cache_loc,
                              int64_t batch, int64_t max_req, int64_t tail_size, int64_t num_draft, int64_t max_closed,
                              int64_t cache_rows);

// xsglang F3. buf/chunk/tail are bf16. req and chunk_src and loc are int64;
// n_from_tail and tail_logical_base are int32. write_mask is null. The float
// layouts ignore the quantized page arguments, so those are passed as 0.
// Uses the linked infer_ops library. Returns the vendor execution status.
template <typename T>
int XpuKpoolAssembleCompressWrite(baidu::xpu::api::Context* ctx, T* buf, const T* chunk_k, const T* chunk_score,
                                  const T* tail_k, const T* tail_score, const float* ape, const int64_t* req,
                                  const int* n_from_tail, const int64_t* chunk_src, const int* tail_logical_base,
                                  const int64_t* loc, int64_t n_pools, int64_t max_req, int64_t tail_size,
                                  int64_t chunk_rows, int64_t buf_rows);

// xsglang F6. Same dtypes as the assemble kernel. n_write and dst are int32.
template <typename T>
int XpuKpoolScatterTailUpdates(baidu::xpu::api::Context* ctx, const T* chunk_k, const T* chunk_score, T* tail_k,
                               T* tail_score, const int64_t* req, const int* dst, const int64_t* chunk_src,
                               const int* n_write, int64_t n_rows, int64_t max_req, int64_t tail_size, int64_t kv_len);

// Immutable page table is owned by the layer, initialized before inference.
constexpr size_t kKpoolVisiblePageCount = (2048 + 4 - 1 + 63) / 64;
int XpuInitKpoolVisiblePageTable(int32_t* pages);

// Pack CPU lengths as [lengths, {0,rows}, pool_lengths, tail_lengths] for a
// single upload. The caller keeps host staging alive until its async copy ends.
inline size_t KpoolVisibleRowDataElements(size_t rows) { return rows * 3 + 2; }
void PackKpoolVisibleRowData(std::vector<int32_t>* row_data);

// Caller-owned, reusable GM workspace, shared across serialized layer calls.
size_t XpuKpoolVisibleIndicesWorkspaceSize(size_t rows, int stride = 2112);

// Reuse xsglang's fused kpool expand path for all-visible rows.
// row_data is the packed device int32 buffer described above; lengths are [0,2051].
// An identity page table keeps request-local token positions, not physical slots.
// All rows use this same synthetic mapping; real request metadata is unchanged.
// dst is int32 [rows, stride], stride >= 2051; every unused lane is -1.
// Context must be bound to the caller's compute stream. All device buffers
// remain alive until queued work finishes; no L3 arena or extra wait is installed.
int XpuKpoolVisibleIndices(baidu::xpu::api::Context* ctx, int32_t* dst, const int32_t* row_data,
                           const int32_t* identity_pages, int rows, int stride, void* workspace,
                           size_t workspace_bytes);

// xsglang block top-k. score is fp32 [rows, input_stride]. An identity page
// table (page p stores p, page_size 64) leaves the indices as logical token
// positions. cu is int32 [prefill_bs + 1] on both host and device. Rows whose
// length is at most block_topk do not read score. Returns 0 on success.
int XpuFastTopkTransformExpand(baidu::xpu::api::Context* ctx, const float* score, const int* lengths,
                               const int* tail_lengths, const int* page_table, int* dst, int64_t rows,
                               int64_t prefill_bs, int64_t input_stride, int64_t page_stride, int64_t out_stride,
                               const int* cu_host, const int* cu_device, int64_t block_topk, int64_t compress_ratio,
                               int64_t page_size);

// xsglang token top-k. score is T [rows, input_stride]; each row is ranked over
// its first lengths[row] columns and the winners are written through page_table,
// so an identity table keeps logical token positions and the produced ids carry
// no order guarantee. cu is int32 [prefill_bs + 1] on both host and device. The
// caller owns the workspace this launcher carves into (see the size helper).
// Returns 0 on success.
template <typename T, typename TID = int>
int XpuFastTopkTransformFused(baidu::xpu::api::Context* ctx, const T* score, const TID* lengths,
                              const TID* page_table, TID* dst, int64_t topk, int64_t rows, int64_t input_stride,
                              int64_t page_stride, const TID* cu_host, const TID* cu_device, int64_t prefill_bs,
                              int64_t block_size, const TID* row_starts, void* workspace, size_t workspace_bytes);

size_t XpuFastTopkTransformFusedWorkspaceSize(int64_t rows, int64_t topk, int64_t gmem = 4096);

}  // namespace ksana_llm
