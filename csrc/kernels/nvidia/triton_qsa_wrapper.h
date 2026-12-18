/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda_runtime.h>

#include "kernels/nvidia/triton_wrapper.h"

namespace ksana_llm {

class TritonQsaWrapper {
 public:
  TritonQsaWrapper();

  // ---- Qwen4-Exp QSA (query sparse attention) AOT kernels ----
  // Triton kernels live in others/sglang/main/qwen4_exp_qsa_triton/
  // (qsa_sparse_attn_triton.py / qsa_expand_triton.py); the TileLang indexer
  // MQA kernels live in qsa_mqa_tilelang.py. Fixed Qwen4-Exp selection
  // geometry baked into the cubins: block_topk=512, compress_ratio=4,
  // token_topk=2048, final_topk=2051, head_dim=256.
  // AOT dtype contract: bf16 K/V, int32 indices / cu_seqlens / seq_lens /
  // counts / positions.

  // Expand compressed-block top-k indices to logical token indices.
  //   block_indices    : [rows, 512] int32, valid blocks first then -1 pad
  //   query_positions  : [rows] int32 (int32 is the AOT dtype contract)
  //   sequence_lengths : [rows] int32
  //   output           : [rows, 2051] int32 (caller-allocated)
  void InvokeQsaExpandBlockIndices(void* block_indices, void* query_positions, void* sequence_lengths, void* output,
                                   int rows, cudaStream_t stream);

  // Sparse GQA over the current forward's packed K/V (prefill, no prefix).
  //   q/k/v/out : [tokens, heads, 256] bf16 contiguous; k/v hold only the
  //               current forward's rows
  //   indices   : [tokens, 2051] int32; cu_seqlens : [batch+1] int32
  //   max_query_len : largest per-request query count (grid.x)
  // Mirrors the H20 rows of _get_best_config to pick the BLOCK_N variant.
  void InvokeQsaSparseGqaPrefill(void* q, void* k, void* v, void* out, void* indices, void* cu_seqlens, float scale,
                                 int total_q, int max_query_len, int batch, int num_q_heads, int num_kv_heads,
                                 cudaStream_t stream);

  // Sparse GQA for chunked prefill with a cached prefix; K/V are the
  // full-context packed rows gathered via req_to_token.
  //   cu_q : [batch+1] int32 query offsets; cu_k : [batch+1] int32 packed
  //   K/V offsets; kv_lens : [batch] int32 full sequence lengths
  void InvokeQsaSparseGqaChunkPrefill(void* q, void* k, void* v, void* out, void* indices, void* cu_q, void* cu_k,
                                      void* kv_lens, float scale, int total_q, int max_query_len, int batch,
                                      int num_q_heads, int num_kv_heads, cudaStream_t stream);

  // Decode FA2 packing: per-request count of valid (>=0, < seq_len) indices.
  //   seq_lens : [batch] int32; indices : [batch, 2051] int32;
  //   counts   : [batch] int32 (output)
  void InvokeQsaFa2ValidCounts(void* seq_lens, void* indices, void* counts, int batch, cudaStream_t stream);

  // Decode FA2 packing: exclusive prefix sum of counts into cu_k[batch+1].
  // batch is clamped up to 2 for the BLOCK_B variant selection (no
  // BLOCK_B_1 cubin was generated; batch==1 would also specialize badly).
  void InvokeQsaFa2PrefixSum(void* counts, void* cu_k, int batch, cudaStream_t stream);

  // Decode FA2 packing: gather the selected K/V rows via req_to_token into
  // the packed buffers. req_stride is the req_to_token row stride (runtime
  // max-context length; kept out of the cubin).
  //   indices : [batch, 2051] int32; cu_k : [batch+1] int32 (from PrefixSum)
  //   out_k/out_v : [cu_k[batch], kv_heads, 256] bf16 (caller-allocated)
  void InvokeQsaCompactKv(void* k, void* v, void* req_to_token, void* req_indices, void* indices, void* seq_lens,
                          void* cu_k, void* out_k, void* out_v, int batch, int num_kv_heads, int req_stride,
                          cudaStream_t stream);

  // TileLang indexer MQA (prefill variant): ReLU'd head-summed scores over
  // the packed compressed keys. See qsa_mqa_tilelang.py for the buffer
  // contract: rows padded to a block_q multiple, 64-outward-rounded windows,
  // logits buffer of max(roundup(keys, 64), 4096) columns.
  //   q      : [rows*heads, head_dim] bf16 (flattened)
  //   k      : [keys, head_dim] bf16; logits : [rows, keys] fp32
  //   starts/ends : [rows] int32 (rounded windows)
  void InvokeQsaMqaPrefill(void* q, void* k, void* logits, void* starts, void* ends, int rows, int keys, int heads,
                           int head_dim, cudaStream_t stream);

  // TileLang indexer MQA mask: -inf outside each row's true [start, end)
  // window. `keys` is the logits buffer's padded column count.
  void InvokeQsaMqaMask(void* logits, void* starts, void* ends, int rows, int keys, cudaStream_t stream);

  // TileLang indexer MQA (paged decode variant): logits[b, pos] carry the
  // scaled ReLU head sum for pos < context_len.
  //   q         : [batch, 1, heads, head_dim] bf16 (heads multiple of 8)
  //   k_cache   : [pages, page_size, 1, head_dim] bf16
  //   page_table: [batch, max_pages] int32; context_lens : [batch] int32
  //   logits    : [batch, max_model_len] fp32 (pre-filled with -inf)
  // The 1/sqrt(head_dim) divisor is baked into the cubin: the AOT nvrtc path
  // rejects scalar prim_func parameters, so head_dim (a factory argument)
  // carries it. See _tilelang_qsa_mqa_decode_kernel.
  void InvokeQsaMqaDecode(void* q, void* k_cache, void* page_table, void* context_lens, void* logits, int batch,
                          int pages, int max_pages, int max_model_len, int heads, int head_dim, int page_size,
                          cudaStream_t stream);

 private:
  TritonWrapper triton_wrapper_;
};

}  // namespace ksana_llm
