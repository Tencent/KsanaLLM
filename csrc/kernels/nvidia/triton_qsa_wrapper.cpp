/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/nvidia/triton_qsa_wrapper.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

#include "kernels/nvidia/triton_args.h"

namespace ksana_llm {

TritonQsaWrapper::TritonQsaWrapper()
    : triton_wrapper_({
          // Qwen4-Exp QSA triton kernels (qwen4_exp_qsa_triton). Variant keys follow
          // generate_qsa_triton.py's name templates exactly; the constexpr strides of
          // the sparse GQA kernels are fully determined by (NUM_KV_HEADS, GROUP_SIZE)
          // for contiguous [tokens, heads, 256] layouts.
          {"_expand_qsa_block_indices_kernel", {}},
          {"_sparse_gqa_prefill", {"NUM_KV_HEADS", "GROUP_SIZE", "BLOCK_M", "BLOCK_N", "HEAD_DIM", "NUM_WARPS"}},
          {"_sparse_gqa_chunk_prefill", {"NUM_KV_HEADS", "GROUP_SIZE", "BLOCK_M", "BLOCK_N", "HEAD_DIM", "NUM_WARPS"}},
          {"_fa2_valid_counts", {}},
          {"_fa2_prefix_sum", {"BLOCK_B"}},
          {"_compact_kv", {"NUM_KV_HEADS"}},

          // Qwen4-Exp QSA TileLang indexer MQA (qwen4_exp_qsa_mqa). Variant keys
          // follow qsa_mqa_compile.py's name templates exactly; the cubin symbol is
          // the prim_func name + "_kernel".
          {"qsa_mqa_prefill_kernel", {"heads", "head_dim", "block_q"}},
          {"qsa_mqa_mask_kernel", {}},
          {"qsa_mqa_decode_kernel", {"heads", "head_dim", "page_size"}},
      }) {}

// ---- Qwen4-Exp QSA kernels ----
// Fixed selection geometry baked into every QSA cubin (Qwen4-Exp family):
// block_topk=512, compress_ratio=4, token_topk=2048, final_topk=2051,
// head_dim=256. See others/sglang/main/qwen4_exp_qsa_triton/.

// H20 rows of the sparse-GQA launch-config table (sparse_attn.py
// _get_best_config): (total_q <= limit) -> (BLOCK_N, num_warps); num_stages
// is 2 for every row, so (BLOCK_N, NUM_WARPS) identifies the variant.
static void QsaSparseGqaH20Config(int total_q, int* block_n, int* warps) {
  if (total_q <= 32) {
    *block_n = 32;
    *warps = 8;
  } else if (total_q <= 64) {
    *block_n = 64;
    *warps = 8;
  } else if (total_q <= 1024) {
    *block_n = 32;
    *warps = 4;
  } else {
    *block_n = 16;
    *warps = 1;
  }
}

static int QsaNextPow2(int v) {
  int r = 1;
  while (r < v) {
    r <<= 1;
  }
  return r;
}

void TritonQsaWrapper::InvokeQsaExpandBlockIndices(void* block_indices, void* query_positions, void* sequence_lengths,
                                                   void* output, int rows, cudaStream_t stream) {
  // Runtime args in python-signature order; every shape param is constexpr.
  auto args = TritonArgs(&block_indices, &query_positions, &sequence_lengths, &output);

  // Fixed geometry, single AOT variant.
  std::unordered_map<std::string, std::string> map = {};
  triton_wrapper_.InvokeTritonKernel("_expand_qsa_block_indices_kernel", args.data(), map, rows, 1, 1, stream,
                                     /*allow_pdl=*/false);
}

void TritonQsaWrapper::InvokeQsaSparseGqaPrefill(void* q, void* k, void* v, void* out, void* indices, void* cu_seqlens,
                                                 float scale, int total_q, int max_query_len, int batch,
                                                 int num_q_heads, int num_kv_heads, cudaStream_t stream) {
  int group_size = num_q_heads / num_kv_heads;
  int block_m = group_size <= 16 ? 16 : QsaNextPow2(group_size);
  int block_n = 0, warps = 0;
  QsaSparseGqaH20Config(total_q, &block_n, &warps);
  // Runtime args (python-signature order): pointers, scale, topk=final_topk.
  int topk = 2051;
  auto args = TritonArgs(&q, &k, &v, &out, &indices, &cu_seqlens, &scale, &topk);

  std::unordered_map<std::string, std::string> map = {{"NUM_KV_HEADS", ConvertToString(num_kv_heads)},
                                                      {"GROUP_SIZE", ConvertToString(group_size)},
                                                      {"BLOCK_M", ConvertToString(block_m)},
                                                      {"BLOCK_N", ConvertToString(block_n)},
                                                      {"HEAD_DIM", ConvertToString(256)},
                                                      {"NUM_WARPS", ConvertToString(warps)}};

  triton_wrapper_.InvokeTritonKernel("_sparse_gqa_prefill", args.data(), map, max_query_len,
                                     static_cast<size_t>(batch) * num_kv_heads, 1, stream, /*allow_pdl=*/false);
}

void TritonQsaWrapper::InvokeQsaSparseGqaChunkPrefill(void* q, void* k, void* v, void* out, void* indices, void* cu_q,
                                                      void* cu_k, void* kv_lens, float scale, int total_q,
                                                      int max_query_len, int batch, int num_q_heads, int num_kv_heads,
                                                      cudaStream_t stream) {
  int group_size = num_q_heads / num_kv_heads;
  int block_m = group_size <= 16 ? 16 : QsaNextPow2(group_size);
  int block_n = 0, warps = 0;
  QsaSparseGqaH20Config(total_q, &block_n, &warps);
  int topk = 2051;
  auto args = TritonArgs(&q, &k, &v, &out, &indices, &cu_q, &cu_k, &kv_lens, &scale, &topk);

  std::unordered_map<std::string, std::string> map = {{"NUM_KV_HEADS", ConvertToString(num_kv_heads)},
                                                      {"GROUP_SIZE", ConvertToString(group_size)},
                                                      {"BLOCK_M", ConvertToString(block_m)},
                                                      {"BLOCK_N", ConvertToString(block_n)},
                                                      {"HEAD_DIM", ConvertToString(256)},
                                                      {"NUM_WARPS", ConvertToString(warps)}};

  triton_wrapper_.InvokeTritonKernel("_sparse_gqa_chunk_prefill", args.data(), map, max_query_len,
                                     static_cast<size_t>(batch) * num_kv_heads, 1, stream, /*allow_pdl=*/false);
}

void TritonQsaWrapper::InvokeQsaFa2ValidCounts(void* seq_lens, void* indices, void* counts, int batch,
                                               cudaStream_t stream) {
  // topk / stride_i / BLOCK_TOPK are constexpr (2051 / 2051 / 4096).
  auto args = TritonArgs(&seq_lens, &indices, &counts);

  std::unordered_map<std::string, std::string> map = {};
  triton_wrapper_.InvokeTritonKernel("_fa2_valid_counts", args.data(), map, batch, 1, 1, stream, /*allow_pdl=*/false);
}

void TritonQsaWrapper::InvokeQsaFa2PrefixSum(void* counts, void* cu_k, int batch, cudaStream_t stream) {
  // No BLOCK_B_1 variant was generated (a batch==1 example would also
  // triton-specialize into a different cubin), so clamp up to 2.
  int block_b = batch > 1 ? QsaNextPow2(batch) : 2;
  auto args = TritonArgs(&counts, &cu_k, &batch);

  std::unordered_map<std::string, std::string> map = {{"BLOCK_B", ConvertToString(block_b)}};
  triton_wrapper_.InvokeTritonKernel("_fa2_prefix_sum", args.data(), map, 1, 1, 1, stream, /*allow_pdl=*/false);
}

void TritonQsaWrapper::InvokeQsaCompactKv(void* k, void* v, void* req_to_token, void* req_indices, void* indices,
                                          void* seq_lens, void* cu_k, void* out_k, void* out_v, int batch,
                                          int num_kv_heads, int req_stride, cudaStream_t stream) {
  // Runtime args (python-signature order): 9 pointers + req_stride (the only
  // non-constexpr shape param; topk/heads/dim/idx_stride are constexpr).
  int32_t req_stride_i = req_stride;
  auto args =
      TritonArgs(&k, &v, &req_to_token, &req_indices, &indices, &seq_lens, &cu_k, &out_k, &out_v, &req_stride_i);

  std::unordered_map<std::string, std::string> map = {{"NUM_KV_HEADS", ConvertToString(num_kv_heads)}};

  // grid = (batch, kv_heads, ceildiv(final_topk, BLOCK_TOPK=16)).
  triton_wrapper_.InvokeTritonKernel("_compact_kv", args.data(), map, batch, num_kv_heads, CeilDiv(2051, 16), stream,
                                     /*allow_pdl=*/false);
}

void TritonQsaWrapper::InvokeQsaMqaPrefill(void* q, void* k, void* logits, void* starts, void* ends, int rows, int keys,
                                           int heads, int head_dim, cudaStream_t stream) {
  // TileLang kernels take pointers in alphabetical order with the dynamic
  // extents last (alphabetical), mirroring the generated launcher py:
  //   pointers: Ends, K, Logits, Q, Starts; extents: keys, rows (int32).
  int32_t keys_i = keys;
  int32_t rows_i = rows;
  auto args = TritonArgs(&ends, &k, &logits, &q, &starts, &keys_i, &rows_i);

  // Upstream wrapper rule: block_q = max(1, 128 // heads).
  int block_q = heads < 128 ? 128 / heads : 1;
  std::unordered_map<std::string, std::string> map = {{"heads", ConvertToString(heads)},
                                                      {"head_dim", ConvertToString(head_dim)},
                                                      {"block_q", ConvertToString(block_q)}};

  // threads=512 (upstream default); tilelang kernels are generated with the
  // PDL launch attribute, so allow_pdl like the mhc invokes.
  triton_wrapper_.InvokeTritonKernel("qsa_mqa_prefill_kernel", args.data(), map, CeilDiv(rows, block_q), 1, 1, stream,
                                     /*allow_pdl=*/true, 512, 1, 1);
}

void TritonQsaWrapper::InvokeQsaMqaMask(void* logits, void* starts, void* ends, int rows, int keys,
                                        cudaStream_t stream) {
  // pointers: Ends, Logits, Starts; extents: keys, rows (int32).
  int32_t keys_i = keys;
  int32_t rows_i = rows;
  auto args = TritonArgs(&ends, &logits, &starts, &keys_i, &rows_i);

  std::unordered_map<std::string, std::string> map = {};
  triton_wrapper_.InvokeTritonKernel("qsa_mqa_mask_kernel", args.data(), map, rows, 1, 1, stream, /*allow_pdl=*/true,
                                     512, 1, 1);
}

void TritonQsaWrapper::InvokeQsaMqaDecode(void* q, void* k_cache, void* page_table, void* context_lens, void* logits,
                                          int batch, int pages, int max_pages, int max_model_len, int heads,
                                          int head_dim, int page_size, cudaStream_t stream) {
  // Pointers/scalars alphabetical, then dynamic extents (alphabetical):
  //   ContextLens, KCache, Logits, PageTable, Q,
  //   batch, max_model_len, max_pages, pages (int32).
  // No scale argument: the 1/sqrt(head_dim) divisor is a compile-time constant
  // of the cubin, because the AOT nvrtc path rejects scalar prim_func
  // parameters. Verified against the generated qsa_mqa_decode_*.py launcher.
  int32_t batch_i = batch;
  int32_t max_model_len_i = max_model_len;
  int32_t max_pages_i = max_pages;
  int32_t pages_i = pages;
  auto args =
      TritonArgs(&context_lens, &k_cache, &logits, &page_table, &q, &batch_i, &max_model_len_i, &max_pages_i, &pages_i);

  std::unordered_map<std::string, std::string> map = {{"heads", ConvertToString(heads)},
                                                      {"head_dim", ConvertToString(head_dim)},
                                                      {"page_size", ConvertToString(page_size)}};

  // grid = (batch, ceildiv(ceildiv(max_pages, sub_pages), groups_per_cta=1));
  // sub_pages = 64 / page_size (the 64-row GEMM tile packs that many pages).
  int sub_pages = 64 / page_size;
  triton_wrapper_.InvokeTritonKernel("qsa_mqa_decode_kernel", args.data(), map, batch, CeilDiv(max_pages, sub_pages), 1,
                                     stream,
                                     /*allow_pdl=*/true, 128, 1, 1);
}

}  // namespace ksana_llm
