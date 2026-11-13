/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/nvidia/qsa_kernel_wrapper.h"

#include <mutex>  // NOLINT
#include <vector>

#include "kernels/nvidia/flash_attn_cpp_wrapper.h"
#include "kernels/nvidia/qsa_aux_kernels.h"
#include "kernels/nvidia/triton_qsa_wrapper.h"
#include "csrc/kernels/nvidia/others/sglang/main/topk/topk_wrapper.h"
#include "device/nvidia/cuda_utils.h"
#include "fmt/core.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {

namespace {

// QSA's block top-k is a fixed 512-wide selection; must match kQsaBlockTopk in
// qsa_attention.cpp (it is the block_indices row width, and topk_v2's output
// rows are exactly `topk` apart). topk_v2 supports up to 2048.
constexpr uint32_t kQsaBlockTopk = 512;

// Growable device arange backing QsaDecodeVarlenAttention's cu_seqlens_q.
// The cache itself is written with a synchronous memcpy, which is illegal
// inside CUDA-graph capture; growing under capture throws instead (any
// warmup forward with the graph batch allocates the cache first — the
// initial capacity already covers every realistic batch size).
constexpr size_t kQsaArangeInitCapacity = 4096;

const int32_t* QsaArangeCache(size_t n, cudaStream_t stream) {
  static std::mutex mu;
  static int32_t* cache = nullptr;
  static size_t capacity = 0;
  if (n == 0) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(mu);
  if (n > capacity) {
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capturing));
    KLLM_CHECK_WITH_INFO(capturing != cudaStreamCaptureStatusActive,
                         "QsaDecodeVarlenAttention: cu_seqlens_q arange cache must be warmed up (batch+1 > "
                         "capacity) before CUDA graph capture");
    size_t new_capacity = capacity == 0 ? kQsaArangeInitCapacity : capacity * 2;
    while (new_capacity < n) {
      new_capacity *= 2;
    }
    static std::vector<int32_t> host;  // lives forever; the cache never shrinks
    host.resize(new_capacity);
    for (size_t i = 0; i < new_capacity; ++i) {
      host[i] = static_cast<int32_t>(i);
    }
    int32_t* grown = nullptr;
    CUDA_CHECK(cudaMalloc(&grown, new_capacity * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(grown, host.data(), new_capacity * sizeof(int32_t), cudaMemcpyHostToDevice));
    // The previous allocation is intentionally kept alive: a captured graph
    // may still hold its address. The leak is bounded by 2x max batch.
    cache = grown;
    capacity = new_capacity;
  }
  return cache;
}

}  // namespace

void QsaFastTopk(const void* logits, int64_t logits_stride, const void* row_starts, const void* row_ends,
                 void* block_indices, void* metadata, size_t rows, cudaStream_t stream) {
  if (rows == 0) {
    return;
  }
  // topk_v2 raw-index mode (no page table): out[w, i] = the absolute column of
  // the i-th largest score in [0, row_ends[w]), -1 for the padding slots. The
  // QSA windows start at row_starts[w], which topk_v2 cannot express, so the
  // compact pass below re-bases each row onto its own window (see the header).
  // Logits rows are `logits_stride` apart and the output rows exactly 512, both
  // required by the launch contract (stride % 4 == 0, output rows == topk).
  KLLM_CHECK_WITH_INFO(logits_stride % 4 == 0,
                       fmt::format("QsaFastTopk: logits stride {} must be a multiple of 4", logits_stride));
  using TopK = llm_kernels::nvidia::topk::TopKWrapper<float, int32_t>;
  TopK::TransformV2(
      row_ends, logits, /*page_table=*/nullptr, block_indices, /*raw_indices_out=*/nullptr, metadata, logits_stride,
      /*page_table_stride=*/0, static_cast<uint32_t>(rows), /*page_bits=*/0,
      /*max_seq_len=*/static_cast<uint32_t>(logits_stride),
      /*static_cluster_threshold=*/-1, /*batch_indices=*/nullptr, /*extend_len=*/0, kQsaBlockTopk, stream);
  QsaTopkCompact(block_indices, row_starts, rows, kQsaBlockTopk, stream);
}

void QsaDecodeVarlenAttention(const void* q, const void* k_cache, const void* v_cache, const void* req_to_token,
                              const void* req_indices, const void* topk_indices, const void* seq_lens,
                              void* valid_counts, void* cu_q, void* cu_k, void* packed_k, void* packed_v, void* out,
                              size_t batch, size_t num_q_heads, size_t num_kv_heads, size_t head_dim,
                              size_t final_topk, size_t req_stride, double softmax_scale, int rank,
                              cudaStream_t stream) {
  if (batch == 0) {
    return;
  }
  auto triton = Singleton<TritonQsaWrapper>::GetInstance();
  const int batch_i = static_cast<int>(batch);

  // (1) Per-request count of valid indices (>= 0 and < seq_len).
  triton->InvokeQsaFa2ValidCounts(const_cast<void*>(seq_lens), const_cast<void*>(topk_indices), valid_counts, batch_i,
                                  stream);

  // (2) Exclusive prefix sum of the counts -> packed cu_seqlens_k.
  triton->InvokeQsaFa2PrefixSum(valid_counts, cu_k, batch_i, stream);

  // (3) cu_seqlens_q = arange(batch + 1): every decode row has one query.
  CUDA_CHECK(cudaMemcpyAsync(cu_q, QsaArangeCache(batch + 1, stream), (batch + 1) * sizeof(int32_t),
                             cudaMemcpyDeviceToDevice, stream));

  // (4) Gather the selected K/V rows through req_to_token.
  triton->InvokeQsaCompactKv(const_cast<void*>(k_cache), const_cast<void*>(v_cache), const_cast<void*>(req_to_token),
                             const_cast<void*>(req_indices), const_cast<void*>(topk_indices),
                             const_cast<void*>(seq_lens), cu_k, packed_k, packed_v, batch_i,
                             static_cast<int>(num_kv_heads), static_cast<int>(req_stride), stream);

  // (5) Varlen flash attention over the packed rows
  // (upstream: flash_attn_varlen_func(..., max_seqlen_q=1, max_seqlen_k=topk,
  //  softmax_scale, causal=True)).
  auto bf16_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(torch::kBFloat16);
  auto int32_options = torch::TensorOptions().device(torch::kCUDA, rank).dtype(torch::kInt32);
  const int64_t batch64 = static_cast<int64_t>(batch);
  torch::Tensor q_tensor = torch::from_blob(const_cast<void*>(q),
                                            {batch64, static_cast<int64_t>(num_q_heads),
                                             static_cast<int64_t>(head_dim)},
                                            bf16_options);
  torch::Tensor k_tensor =
      torch::from_blob(packed_k, {batch64 * static_cast<int64_t>(final_topk), static_cast<int64_t>(num_kv_heads),
                                  static_cast<int64_t>(head_dim)},
                       bf16_options);
  torch::Tensor v_tensor =
      torch::from_blob(packed_v, {batch64 * static_cast<int64_t>(final_topk), static_cast<int64_t>(num_kv_heads),
                                  static_cast<int64_t>(head_dim)},
                       bf16_options);
  torch::Tensor cu_q_tensor = torch::from_blob(cu_q, {batch64 + 1}, int32_options);
  torch::Tensor cu_k_tensor = torch::from_blob(cu_k, {batch64 + 1}, int32_options);

  // GQA decode (query len 1, q heads > kv heads, head_dim % 8 == 0): passing
  // a preallocated out to FA's varlen kernel core-dumps (seqlenq/ngroups
  // swap inside flash-attn); leave out empty and copy the internally
  // allocated result back, same as AttenVarlen's handling.
  const bool seqlenq_ngroups_swapped = num_q_heads > num_kv_heads && head_dim % 8 == 0;
  c10::optional<at::Tensor> out_tensor = c10::nullopt;
  if (!seqlenq_ngroups_swapped) {
    out_tensor = torch::from_blob(out, {batch64, static_cast<int64_t>(num_q_heads), static_cast<int64_t>(head_dim)},
                                  bf16_options);
  }

  // FA3's varlen kernel faults with an illegal memory access on this shape
  // (packed K rows batch * final_topk with per-batch cu_seqlens beyond one
  // tile; pack_gqa makes no difference), so the decode varlen call goes
  // through FA2 (vllm flash-attn v2.6) like upstream's flash_attn_varlen_func
  // with a from_blob K/V of total-k rows.
  c10::optional<at::Tensor> no_tensor;
  std::vector<at::Tensor> mha_output = mha_varlen_fwd_vllm_flash_attn_v26(
      q_tensor, k_tensor, v_tensor, out_tensor, cu_q_tensor, cu_k_tensor, no_tensor, no_tensor, no_tensor,
      /*max_seqlen_q=*/1, /*max_seqlen_k=*/static_cast<int>(final_topk), /*p_dropout=*/0.0f,
      static_cast<float>(softmax_scale), /*zero_tensors=*/false, /*is_causal=*/true,
      /*window_size_left=*/-1, /*window_size_right=*/-1, /*softcap=*/0.0f, /*return_softmax=*/false, c10::nullopt);

  if (seqlenq_ngroups_swapped) {
    at::Tensor& out_data = mha_output[0];
    CUDA_CHECK(cudaMemcpyAsync(out, out_data.data_ptr(), out_data.numel() * out_data.element_size(),
                               cudaMemcpyDeviceToDevice, stream));
  }
}

}  // namespace ksana_llm
