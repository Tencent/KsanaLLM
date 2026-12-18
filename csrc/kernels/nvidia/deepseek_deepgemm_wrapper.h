/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda_runtime.h>
#include <torch/torch.h>
#include <memory>

#include "device/nvidia/deepseek_deepgemm_bridge.h"
#include "utils/logger.h"
#include "utils/tensor.h"

namespace ksana_llm {
namespace nvidia {

// fp8_paged_mqa_logits kernel only supports q_seq_len <= 2
constexpr int kDeepGemmMaxQSeqLen = 2;

class DeepSeekDeepGEMMWrapper {
 public:
  static DeepSeekDeepGEMMWrapper* GetInstance();

  DeepSeekDeepGEMMWrapper();
  ~DeepSeekDeepGEMMWrapper() = default;

  // MQA attention functions using DeepSeek's DeepGEMM
  void Fp8MqaLogits(const torch::Tensor& q_fp8, const std::pair<torch::Tensor, torch::Tensor>& kv_fp8,
                    const torch::Tensor& weights, const torch::Tensor& cu_seq_len_k_start,
                    const torch::Tensor& cu_seq_len_k_end, torch::Tensor& logits, int max_seqlen_k,
                    cudaStream_t stream);

  void Fp8PagedMqaLogits(const torch::Tensor& q_fp8, const torch::Tensor& fused_kv_cache, const torch::Tensor& weights,
                         const torch::Tensor& context_lens, const torch::Tensor& block_table,
                         const torch::Tensor& schedule_meta, torch::Tensor& logits, int max_context_len,
                         cudaStream_t stream);

  // Generate schedule metadata for paged MQA
  void PagedMqaLogitsMetadata(const torch::Tensor& context_lens, torch::Tensor& schedule_metadata, int batch_size,
                              int block_kv, cudaStream_t stream);

  // Fused norm and gemm for mHC
  void Tf32HcPreNormGemm(const Tensor& a_tensor, const Tensor& b_tensor, Tensor& d_tensor, Tensor& sqr_sum_tensor,
                         const int num_splits, const int rank, cudaStream_t stream);

  // FP8 block-wise GEMM using DeepGEMM (sm90_fp8_gemm_1d2d). `block_size` is the
  // scale granularity along K/N (128 for the classic path, 32 for the fine-grained
  // w32a32 path supported by the patched DeepGEMM); a_s must be column-major
  // [ceil(k/block_size), m] and b_s row-major [ceil(n/block_size), ceil(k/block_size)].
  // `b_outer_stride` / `b_s_outer_stride` describe a zero-copy column shard of a wider
  // checkpoint tensor: they are the row pitches of b and b_s, 0 meaning tightly packed.
  // `d_outer_stride` > 0 makes D a pitched view of a wider buffer (row pitch in elements, e.g.
  // one group column of the grouped Bmm output) and stores exactly `m` rows. `a_s_pitch` > 0
  // lets the activation scales keep a pitch wider than `m` (DeepGEMM's scale TMA derives the
  // pitch as align(m, 4)); 0 keeps the tight layout and requires m % 4 == 0.
  void Fp8BlockGemm(void* a_q, void* a_s, void* b, void* b_s, void* out, int m, int n, int k, cudaStream_t stream,
                    int block_size = 128, const torch::Tensor* packed_b_s = nullptr, int b_outer_stride = 0,
                    int b_s_outer_stride = 0, int d_outer_stride = 0, int a_s_pitch = 0);

  // Masked M-grouped blockwise FP8 GEMM (sm90_m_grouped_fp8_gemm_masked_1d2d) for weights the
  // loader keeps grouped as [G, N, K] FP8 with [G, N/block, K/block] scales, e.g. the PCP
  // decode-TP wo_a. All G groups come out of one launch:
  //   a_q : [G, m_pad, K] FP8       a_s : [G, K/block, m_pad] FP32 (MN-major)
  //   b   : [G, N, K]    FP8        b_s : [G, N/block, K/block] FP32
  //   d   : [G, m_pad, N] BF16      masked_m : [G] int32 device tensor (each entry = m)
  // `m` rows per group are live; `m_pad` is the per-group row capacity and must be a multiple of
  // 128 (the tallest masked M tile) so a padded store stays inside its own group. The JIT config
  // is tuned for `m_pad` so every step reuses one compiled kernel.
  void Fp8BlockGroupedGemmMasked(void* a_q, void* a_s, void* b, void* b_s, void* out, void* masked_m, int num_groups,
                                 int m, int m_pad, int n, int k, cudaStream_t stream, int block_size = 32);

  // Pre-build the masked grouped JIT kernel for the (num_groups, m_pad, n, k, block_size) config.
  void BuildFp8BlockGroupedGemmMaskedKernel(int num_groups, int m, int m_pad, int n, int k, int block_size,
                                            cudaStream_t stream);

  // Returns a layer-owned static scale tensor; initialization completes before publication.
  torch::Tensor PrepareSm120Fp8BlockWeightScales(void* scales, int n, int k, int block_size, cudaStream_t stream);

  // Pre-build the JIT kernel for the (m, n, k, block_size) tile config by running
  // Fp8BlockGemm once on dummy buffers.
  void BuildFp8BlockGemmKernel(int m, int n, int k, int block_size, cudaStream_t stream);

 private:
  int num_device_sms_;
};

}  // namespace nvidia
}  // namespace ksana_llm
