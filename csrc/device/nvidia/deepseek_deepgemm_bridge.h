/*
 * Copyright 2025 Tencent Inc.  All rights reserved.
 */
#pragma once

#include <torch/torch.h>

namespace deepseek {

void InitializeDeepGemm(int num_sms);

void FinalizeDeepGemm();

void SmxxFp8MqaLogits(const torch::Tensor& q, const torch::Tensor& kv, const torch::Tensor& kv_scales,
                      const torch::Tensor& weights, const torch::Tensor& cu_seq_len_k_start,
                      const torch::Tensor& cu_seq_len_k_end, const torch::Tensor& logits, int seq_len, int seq_len_kv,
                      int max_seqlen_k, int stride_logits, int num_heads, int head_dim, int block_q, int block_kv);

void SmxxFp8PagedMqaLogits(const torch::Tensor& q, const torch::Tensor& kv_cache, const torch::Tensor& kv_cache_scales,
                           const torch::Tensor& weights, const torch::Tensor& context_lens, const torch::Tensor& logits,
                           const torch::Tensor& block_table, const torch::Tensor& schedule_meta, int batch_size,
                           int next_n, int num_heads, int head_dim, int num_kv_blocks, int block_kv,
                           bool is_context_lens_2d, int logits_stride, int block_table_stride, int num_sms,
                           int split_kv);

void SmxxPagedMqaLogitsMetadata(const torch::Tensor& context_lens, const torch::Tensor& schedule_metadata,
                                int batch_size, int next_n, int block_kv, int num_sms, bool is_context_lens_2d);

void Sm90Tf32HcPreNormGemm(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                           const torch::Tensor& sqr_sum, const int& m, const int& n, const int& k,
                           const int& num_splits);

void Sm90Fp8Gemm1D2D(const torch::Tensor& a, const torch::Tensor& sfa, const torch::Tensor& b, const torch::Tensor& sfb,
                     const torch::Tensor& d, const int& m, const int& n, const int& k, const std::string& compiled_dims,
                     const int sf_granularity = 128);

// Masked M-grouped blockwise FP8 GEMM (sm90_m_grouped_fp8_gemm_masked_1d2d): every group is
// produced by a single launch. `a` is [G, m, k] FP8, `sfa` [G, ceil(k / sf_granularity),
// align(m, 4)] FP32 MN-major, `b` [G, n, k] FP8, `sfb` [G, ceil(n / sf_granularity),
// ceil(k / sf_granularity)] FP32, `d` [G, m, n] BF16 and `masked_m` a [G] int32 device tensor
// holding each group's live row count. `m` is the per-group row capacity and must be a multiple
// of the tallest M tile (128) so that a padded store stays inside its own group.
void Sm90MGroupedFp8GemmMasked1D2D(const torch::Tensor& a, const torch::Tensor& sfa, const torch::Tensor& b,
                                  const torch::Tensor& sfb, const torch::Tensor& d, const torch::Tensor& masked_m,
                                  int num_groups, int m, int n, int k, int expected_m,
                                  const std::string& compiled_dims, int sf_granularity = 32);

// Prepare the exact UE8M0 layout used by the SM120 bridge once for static weights.
torch::Tensor Sm120PrepareFp8BlockWeightScales(const torch::Tensor& scales, int n, int k, int block_size);

}  // namespace deepseek
