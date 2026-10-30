/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Unit tests for the DCP (decode-context-parallelism) cross-rank attention combine kernel:
// InvokeDcpAttentionCombine reconstructs, from every rank's partial decode attention output and
// softmax log-sum-exp (LSE), the same result attending over the full (unsharded) KV sequence would
// produce, via the online-softmax identity global_lse = logsumexp(lse_i), out = sum_i
// exp(lse_i - global_lse) * v_i. Pure CUDA kernel test: no ksana_llm framework objects needed.

#include <cuda_runtime.h>
#include <cmath>
#include <vector>

#include "layers/nvidia/dcp_attention_combine.h"
#include "test.h"

namespace ksana_llm {

namespace {

// Independent (non-kernel) reference implementation of the same online-softmax merge, used to
// check InvokeDcpAttentionCombine's output rather than re-deriving the same formula twice.
std::vector<float> ReferenceCombine(const std::vector<float>& v_parts, const std::vector<float>& lse_parts,
                                    int dcp_size, int num_tokens, int num_heads, int head_dim) {
  std::vector<float> out(static_cast<size_t>(num_tokens) * num_heads * head_dim, 0.0f);
  for (int t = 0; t < num_tokens; ++t) {
    for (int h = 0; h < num_heads; ++h) {
      float max_lse = -INFINITY;
      for (int i = 0; i < dcp_size; ++i) {
        max_lse = std::max(max_lse, lse_parts[(static_cast<size_t>(i) * num_tokens + t) * num_heads + h]);
      }
      float sum_exp = 0.0f;
      for (int i = 0; i < dcp_size; ++i) {
        sum_exp += std::exp(lse_parts[(static_cast<size_t>(i) * num_tokens + t) * num_heads + h] - max_lse);
      }
      const float global_lse = max_lse + std::log(sum_exp);
      for (int d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (int i = 0; i < dcp_size; ++i) {
          const float weight =
              std::exp(lse_parts[(static_cast<size_t>(i) * num_tokens + t) * num_heads + h] - global_lse);
          const size_t v_idx = ((static_cast<size_t>(i) * num_tokens + t) * num_heads + h) * head_dim + d;
          acc += weight * v_parts[v_idx];
        }
        out[(static_cast<size_t>(t) * num_heads + h) * head_dim + d] = acc;
      }
    }
  }
  return out;
}

// Reference for InvokeDcpAttentionRescale: this rank's partial output scaled by
// exp(local_lse - global_lse), written head-major ([head, token, dim]) so the following
// ncclReduceScatter splits it back out per rank. This is exactly one rank's contribution to the
// sum computed by ReferenceCombine above -- i.e. rescale+ReduceScatter together must reproduce
// ReferenceCombine's result.
std::vector<float> ReferenceRescale(const std::vector<float>& local_output, const std::vector<float>& local_lse,
                                    const std::vector<float>& gathered_lse, int dcp_size, int num_tokens,
                                    int num_expanded_heads, int head_dim) {
  std::vector<float> out(static_cast<size_t>(num_expanded_heads) * num_tokens * head_dim, 0.0f);
  for (int t = 0; t < num_tokens; ++t) {
    for (int h = 0; h < num_expanded_heads; ++h) {
      const size_t lse_idx = static_cast<size_t>(t) * num_expanded_heads + h;
      float max_lse = -INFINITY;
      for (int i = 0; i < dcp_size; ++i) {
        max_lse = std::max(max_lse, gathered_lse[static_cast<size_t>(i) * num_tokens * num_expanded_heads + lse_idx]);
      }
      float sum_exp = 0.0f;
      for (int i = 0; i < dcp_size; ++i) {
        sum_exp += std::exp(gathered_lse[static_cast<size_t>(i) * num_tokens * num_expanded_heads + lse_idx] - max_lse);
      }
      const float global_lse = max_lse + std::log(sum_exp);
      const float weight = std::exp(local_lse[lse_idx] - global_lse);
      for (int d = 0; d < head_dim; ++d) {
        const size_t in_idx = lse_idx * head_dim + d;
        const size_t out_idx = (static_cast<size_t>(h) * num_tokens + t) * head_dim + d;
        out[out_idx] = weight * local_output[in_idx];
      }
    }
  }
  return out;
}

// Reference for the attn_sink-aware InvokeDcpAttentionRescale overload: same cross-rank combine as
// ReferenceRescale, but additionally rescales the result by the golden post-hoc sink factor
// 1/(1+exp(attn_sink[h]-global_lse)) derived from flash_sparse_mla_test_ref.h's
// ComputeGoldenReference (lse/output there are computed over real KV content only; attn_sink is
// folded in afterward as a single global rescale, never added into lse itself). attn_sink is
// per-head, applied identically to every token.
std::vector<float> ReferenceRescaleWithSink(const std::vector<float>& local_output, const std::vector<float>& local_lse,
                                            const std::vector<float>& gathered_lse, const std::vector<float>& attn_sink,
                                            int dcp_size, int num_tokens, int num_expanded_heads, int head_dim) {
  std::vector<float> out = ReferenceRescale(local_output, local_lse, gathered_lse, dcp_size, num_tokens,
                                            num_expanded_heads, head_dim);
  for (int t = 0; t < num_tokens; ++t) {
    for (int h = 0; h < num_expanded_heads; ++h) {
      const size_t lse_idx = static_cast<size_t>(t) * num_expanded_heads + h;
      float max_lse = -INFINITY;
      for (int i = 0; i < dcp_size; ++i) {
        max_lse = std::max(max_lse, gathered_lse[static_cast<size_t>(i) * num_tokens * num_expanded_heads + lse_idx]);
      }
      float sum_exp = 0.0f;
      for (int i = 0; i < dcp_size; ++i) {
        sum_exp += std::exp(gathered_lse[static_cast<size_t>(i) * num_tokens * num_expanded_heads + lse_idx] - max_lse);
      }
      const float global_lse = max_lse + std::log(sum_exp);
      const float sink_factor = 1.0f / (1.0f + std::exp(attn_sink[h] - global_lse));
      for (int d = 0; d < head_dim; ++d) {
        const size_t out_idx = (static_cast<size_t>(h) * num_tokens + t) * head_dim + d;
        out[out_idx] *= sink_factor;
      }
    }
  }
  return out;
}

}  // namespace

class DcpAttentionCombineTest : public testing::Test {
 protected:
  void SetUp() override { ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess); }
  void TearDown() override { ASSERT_EQ(cudaStreamDestroy(stream_), cudaSuccess); }

  // Runs InvokeDcpAttentionCombine<float> on host-provided v_parts/lse_parts and returns the merged
  // [num_tokens, num_heads, head_dim] output on host.
  std::vector<float> RunCombine(const std::vector<float>& v_parts, const std::vector<float>& lse_parts, int dcp_size,
                                int num_tokens, int num_heads, int head_dim) {
    const size_t v_count = v_parts.size();
    const size_t lse_count = lse_parts.size();
    const size_t out_count = static_cast<size_t>(num_tokens) * num_heads * head_dim;

    float* dev_v = nullptr;
    float* dev_lse = nullptr;
    float* dev_out = nullptr;
    EXPECT_EQ(cudaMalloc(&dev_v, v_count * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_lse, lse_count * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_out, out_count * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev_v, v_parts.data(), v_count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev_lse, lse_parts.data(), lse_count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

    InvokeDcpAttentionCombine<float>(dev_v, dev_lse, dev_out, dcp_size, num_tokens, num_heads, head_dim, stream_);
    EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

    std::vector<float> out(out_count);
    EXPECT_EQ(cudaMemcpy(out.data(), dev_out, out_count * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(dev_v);
    cudaFree(dev_lse);
    cudaFree(dev_out);
    return out;
  }

  cudaStream_t stream_;
};

// Runs InvokeDcpAttentionRescale<float> on host-provided inputs and returns the head-major
// [num_expanded_heads, num_tokens, head_dim] result on host.
class DcpAttentionRescaleTest : public testing::Test {
 protected:
  void SetUp() override { ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess); }
  void TearDown() override { ASSERT_EQ(cudaStreamDestroy(stream_), cudaSuccess); }

  std::vector<float> RunRescale(const std::vector<float>& local_output, const std::vector<float>& local_lse,
                                const std::vector<float>& gathered_lse, int dcp_size, int num_tokens,
                                int num_expanded_heads, int head_dim) {
    const size_t out_count = static_cast<size_t>(num_expanded_heads) * num_tokens * head_dim;
    float* dev_out_local = nullptr;
    float* dev_lse_local = nullptr;
    float* dev_lse_gathered = nullptr;
    float* dev_out = nullptr;
    EXPECT_EQ(cudaMalloc(&dev_out_local, local_output.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_lse_local, local_lse.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_lse_gathered, gathered_lse.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_out, out_count * sizeof(float)), cudaSuccess);
    EXPECT_EQ(
        cudaMemcpy(dev_out_local, local_output.data(), local_output.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev_lse_local, local_lse.data(), local_lse.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(
        cudaMemcpy(dev_lse_gathered, gathered_lse.data(), gathered_lse.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);

    InvokeDcpAttentionRescale<float>(dev_out_local, dev_lse_local, dev_lse_gathered, dev_out, dcp_size, num_tokens,
                                     num_expanded_heads, head_dim, stream_);
    EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

    std::vector<float> out(out_count);
    EXPECT_EQ(cudaMemcpy(out.data(), dev_out, out_count * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(dev_out_local);
    cudaFree(dev_lse_local);
    cudaFree(dev_lse_gathered);
    cudaFree(dev_out);
    return out;
  }

  // Same as RunRescale, but exercises the attn_sink parameter (the production call path when the
  // model has a learned per-head attention-sink weight, e.g. DeepSeek-V4's sparse MLA).
  std::vector<float> RunRescaleWithSink(const std::vector<float>& local_output, const std::vector<float>& local_lse,
                                        const std::vector<float>& gathered_lse, const std::vector<float>& attn_sink,
                                        int dcp_size, int num_tokens, int num_expanded_heads, int head_dim) {
    const size_t out_count = static_cast<size_t>(num_expanded_heads) * num_tokens * head_dim;
    float* dev_out_local = nullptr;
    float* dev_lse_local = nullptr;
    float* dev_lse_gathered = nullptr;
    float* dev_attn_sink = nullptr;
    float* dev_out = nullptr;
    EXPECT_EQ(cudaMalloc(&dev_out_local, local_output.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_lse_local, local_lse.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_lse_gathered, gathered_lse.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_attn_sink, attn_sink.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_out, out_count * sizeof(float)), cudaSuccess);
    EXPECT_EQ(
        cudaMemcpy(dev_out_local, local_output.data(), local_output.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev_lse_local, local_lse.data(), local_lse.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(
        cudaMemcpy(dev_lse_gathered, gathered_lse.data(), gathered_lse.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev_attn_sink, attn_sink.data(), attn_sink.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);

    InvokeDcpAttentionRescale<float>(dev_out_local, dev_lse_local, dev_lse_gathered, dev_out, dcp_size, num_tokens,
                                     num_expanded_heads, head_dim, stream_, dev_attn_sink);
    EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

    std::vector<float> out(out_count);
    EXPECT_EQ(cudaMemcpy(out.data(), dev_out, out_count * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(dev_out_local);
    cudaFree(dev_lse_local);
    cudaFree(dev_lse_gathered);
    cudaFree(dev_attn_sink);
    cudaFree(dev_out);
    return out;
  }

  cudaStream_t stream_;
};

// Hand-computed case: dcp_size=2, one token, one head, head_dim=4. Rank 0's output is a uniform
// 1.0 vector with lse=0 (unnormalized weight e^0=1); rank 1's is a uniform 3.0 vector with
// lse=ln(3) (weight e^ln3=3). global_lse = ln(1+3) = ln4, so the merge weights are 1/4 and 3/4 and
// the expected merged value is 0.25*1 + 0.75*3 = 2.5 in every element.
TEST_F(DcpAttentionCombineTest, HandComputedTwoRankMerge) {
  constexpr int kDcpSize = 2, kNumTokens = 1, kNumHeads = 1, kHeadDim = 4;
  std::vector<float> v_parts = {
      1.0f, 1.0f, 1.0f, 1.0f,  // rank 0
      3.0f, 3.0f, 3.0f, 3.0f,  // rank 1
  };
  std::vector<float> lse_parts = {0.0f, std::log(3.0f)};

  std::vector<float> out = RunCombine(v_parts, lse_parts, kDcpSize, kNumTokens, kNumHeads, kHeadDim);
  for (float v : out) {
    EXPECT_NEAR(v, 2.5f, 1e-5f);
  }
}

// Degenerate dcp_size=1 case: with only one rank, the merge must be the identity (weight 1).
TEST_F(DcpAttentionCombineTest, SingleRankIsIdentity) {
  constexpr int kDcpSize = 1, kNumTokens = 2, kNumHeads = 2, kHeadDim = 3;
  std::vector<float> v_parts = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  std::vector<float> lse_parts = {-1.5f, 0.3f, 2.1f, -0.7f};  // arbitrary; irrelevant with dcp_size=1

  std::vector<float> out = RunCombine(v_parts, lse_parts, kDcpSize, kNumTokens, kNumHeads, kHeadDim);
  ASSERT_EQ(out.size(), v_parts.size());
  for (size_t i = 0; i < out.size(); ++i) {
    EXPECT_NEAR(out[i], v_parts[i], 1e-5f) << "i=" << i;
  }
}

// Cross-check against an independent host-side reference implementation of the same formula, over
// a larger, non-trivial (dcp_size=4, multiple tokens/heads/dims) case with varied LSE magnitudes
// (including negative and large values, to exercise the max-subtraction numerical-stability path).
TEST_F(DcpAttentionCombineTest, MatchesHostReferenceAcrossManyShapes) {
  constexpr int kDcpSize = 4, kNumTokens = 3, kNumHeads = 2, kHeadDim = 5;
  std::vector<float> v_parts(static_cast<size_t>(kDcpSize) * kNumTokens * kNumHeads * kHeadDim);
  std::vector<float> lse_parts(static_cast<size_t>(kDcpSize) * kNumTokens * kNumHeads);
  for (size_t i = 0; i < v_parts.size(); ++i) {
    v_parts[i] = static_cast<float>((static_cast<int>(i) % 17) - 8) * 0.5f;
  }
  for (size_t i = 0; i < lse_parts.size(); ++i) {
    lse_parts[i] = static_cast<float>((static_cast<int>(i) % 13) - 6) * 3.7f;  // spans [-22.2, 22.2]
  }

  std::vector<float> actual = RunCombine(v_parts, lse_parts, kDcpSize, kNumTokens, kNumHeads, kHeadDim);
  std::vector<float> expected = ReferenceCombine(v_parts, lse_parts, kDcpSize, kNumTokens, kNumHeads, kHeadDim);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "i=" << i;
  }
}

// Hand-computed rescale case: dcp_size=2, 1 token, 2 heads, head_dim=2. Global LSE per head comes
// from gathered_lse; this rank's lse=0 for both heads. With gathered lse = {0, ln3} for head 0,
// global = ln4 and this rank's weight = 1/4; for head 1 gathered = {ln2, ln2}, global = ln4 and
// weight = 1/2. Also pins the output LAYOUT: head-major, so head 0's token-0 row comes first.
TEST_F(DcpAttentionRescaleTest, HandComputedRescaleAndHeadMajorLayout) {
  constexpr int kDcpSize = 2, kNumTokens = 1, kNumExpandedHeads = 2, kHeadDim = 2;
  // local_output is [token, head, dim].
  std::vector<float> local_output = {
      4.0f, 8.0f,  // token0, head0
      4.0f, 8.0f,  // token0, head1
  };
  std::vector<float> local_lse = {0.0f, 0.0f};  // [token, expanded_head]
  // gathered_lse is [dcp_size, token, expanded_head].
  std::vector<float> gathered_lse = {
      0.0f, std::log(2.0f),            // rank 0: head0 lse=0, head1 lse=ln2
      std::log(3.0f), std::log(2.0f),  // rank 1: head0 lse=ln3, head1 lse=ln2
  };

  std::vector<float> out =
      RunRescale(local_output, local_lse, gathered_lse, kDcpSize, kNumTokens, kNumExpandedHeads, kHeadDim);
  ASSERT_EQ(out.size(), 4u);
  // head0: weight = exp(0 - ln4) = 1/4 -> 1.0, 2.0
  EXPECT_NEAR(out[0], 1.0f, 1e-5f);
  EXPECT_NEAR(out[1], 2.0f, 1e-5f);
  // head1: weight = exp(0 - ln4) = 1/4 -> 1.0, 2.0f
  EXPECT_NEAR(out[2], 1.0f, 1e-5f);
  EXPECT_NEAR(out[3], 2.0f, 1e-5f);
}

// Cross-check against an independent host reference over a non-trivial shape set, including
// negative/large LSE values to exercise the max-subtraction path.
TEST_F(DcpAttentionRescaleTest, MatchesHostReferenceAcrossManyShapes) {
  constexpr int kDcpSize = 3, kNumTokens = 4, kNumExpandedHeads = 6, kHeadDim = 5;
  std::vector<float> local_output(static_cast<size_t>(kNumTokens) * kNumExpandedHeads * kHeadDim);
  std::vector<float> local_lse(static_cast<size_t>(kNumTokens) * kNumExpandedHeads);
  std::vector<float> gathered_lse(static_cast<size_t>(kDcpSize) * kNumTokens * kNumExpandedHeads);
  for (size_t i = 0; i < local_output.size(); ++i) {
    local_output[i] = static_cast<float>((static_cast<int>(i) % 19) - 9) * 0.25f;
  }
  for (size_t i = 0; i < local_lse.size(); ++i) {
    local_lse[i] = static_cast<float>((static_cast<int>(i) % 11) - 5) * 1.3f;
  }
  for (size_t i = 0; i < gathered_lse.size(); ++i) {
    // Vary per (rank, position) so every rank contributes a different weight.
    gathered_lse[i] = static_cast<float>((static_cast<int>(i) % 13) - 6) * 2.9f;
  }

  std::vector<float> actual =
      RunRescale(local_output, local_lse, gathered_lse, kDcpSize, kNumTokens, kNumExpandedHeads, kHeadDim);
  std::vector<float> expected =
      ReferenceRescale(local_output, local_lse, gathered_lse, kDcpSize, kNumTokens, kNumExpandedHeads, kHeadDim);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    // The LSE spread here makes some weights large, so compare with a relative tolerance.
    const float tol = 1e-4f * std::max(1.0f, std::abs(expected[i]));
    EXPECT_NEAR(actual[i], expected[i], tol) << "i=" << i;
  }
}

// The end-to-end correctness invariant of the A2 architecture: rescaling every rank's partial
// output and SUMMING the per-rank head slices (what ncclReduceScatter does) must reproduce
// InvokeDcpAttentionCombine's full merge -- i.e. rescale + ReduceScatter == attending over the full
// KV sequence. This is the property PagedMlaAttentionLayer now relies on, so it is checked here at
// the kernel level rather than only end-to-end.
TEST_F(DcpAttentionRescaleTest, RescalePlusReduceScatterMatchesFullCombine) {
  constexpr int kDcpSize = 2, kNumTokens = 2, kHeadsPerRank = 2, kExpandedHeads = kDcpSize * kHeadsPerRank,
                kHeadDim = 3;
  constexpr int kNumHeads = kExpandedHeads;  // for ReferenceCombine's own parameterization

  // Per-rank partial attention: rank i holds its own KV shard's contribution for EVERY expanded
  // head (that is what the Query AllGather makes possible).
  std::vector<float> per_rank_output(static_cast<size_t>(kDcpSize) * kNumTokens * kExpandedHeads * kHeadDim);
  std::vector<float> per_rank_lse(static_cast<size_t>(kDcpSize) * kNumTokens * kExpandedHeads);
  for (size_t i = 0; i < per_rank_output.size(); ++i) {
    per_rank_output[i] = static_cast<float>((static_cast<int>(i) % 23) - 11) * 0.2f;
  }
  for (size_t i = 0; i < per_rank_lse.size(); ++i) {
    per_rank_lse[i] = static_cast<float>((static_cast<int>(i) % 7) - 3) * 1.7f;
  }

  // Reference: the full merge (as if one rank had all KV) over [dcp_size, token, head, dim].
  std::vector<float> full = ReferenceCombine(per_rank_output, per_rank_lse, kDcpSize, kNumTokens, kNumHeads, kHeadDim);

  // Actual: model ncclReduceScatter faithfully. Each rank rescales its own partial contribution
  // into head-major [expanded_head, token, dim]; ReduceScatter splits that leading axis into
  // dcp_size contiguous chunks and gives rank r the ELEMENTWISE SUM over all ranks of chunk r.
  // Chunk r covers heads [r*heads_per_rank, (r+1)*heads_per_rank), so concatenating every rank's
  // result along the head axis must reconstruct the full merge -- this checks both the cross-rank
  // sum and that the head-major layout's chunk boundaries line up with the head partition.
  const size_t rank_stride_out = static_cast<size_t>(kNumTokens) * kExpandedHeads * kHeadDim;
  const size_t rank_stride_lse = static_cast<size_t>(kNumTokens) * kExpandedHeads;

  // Head-major rescaled contribution of every rank, [dcp_size][expanded_head, token, dim].
  std::vector<std::vector<float>> head_major_per_rank(kDcpSize);
  for (int rank = 0; rank < kDcpSize; ++rank) {
    std::vector<float> local_output(rank_stride_out);
    std::vector<float> local_lse(rank_stride_lse);
    std::copy(per_rank_output.begin() + rank * rank_stride_out, per_rank_output.begin() + (rank + 1) * rank_stride_out,
              local_output.begin());
    std::copy(per_rank_lse.begin() + rank * rank_stride_lse, per_rank_lse.begin() + (rank + 1) * rank_stride_lse,
              local_lse.begin());

    // gathered_lse from the kernel's perspective is [dcp_size, token, expanded_head].
    std::vector<float> gathered_lse(static_cast<size_t>(kDcpSize) * kNumTokens * kExpandedHeads);
    for (int i = 0; i < kDcpSize; ++i) {
      std::copy(per_rank_lse.begin() + i * rank_stride_lse, per_rank_lse.begin() + (i + 1) * rank_stride_lse,
                gathered_lse.begin() + i * rank_stride_lse);
    }

    head_major_per_rank[rank] =
        RunRescale(local_output, local_lse, gathered_lse, kDcpSize, kNumTokens, kExpandedHeads, kHeadDim);
    ASSERT_EQ(head_major_per_rank[rank].size(), static_cast<size_t>(kExpandedHeads) * kNumTokens * kHeadDim);
  }

  // ReduceScatter result on rank r: sum over every rank of that rank's chunk r.
  std::vector<float> summed(static_cast<size_t>(kNumTokens) * kExpandedHeads * kHeadDim, 0.0f);
  for (int r = 0; r < kDcpSize; ++r) {
    for (int h = r * kHeadsPerRank; h < (r + 1) * kHeadsPerRank; ++h) {
      for (int t = 0; t < kNumTokens; ++t) {
        for (int d = 0; d < kHeadDim; ++d) {
          const size_t dst = (static_cast<size_t>(t) * kExpandedHeads + h) * kHeadDim + d;
          for (int i = 0; i < kDcpSize; ++i) {
            summed[dst] += head_major_per_rank[i][(static_cast<size_t>(h) * kNumTokens + t) * kHeadDim + d];
          }
        }
      }
    }
  }

  ASSERT_EQ(summed.size(), full.size());
  for (size_t i = 0; i < summed.size(); ++i) {
    const float tol = 1e-4f * std::max(1.0f, std::abs(full[i]));
    EXPECT_NEAR(summed[i], full[i], tol) << "i=" << i;
  }
}

// Hand-computed attn_sink case: dcp_size=2, one token, one head, head_dim=2. This rank is rank 1
// (lse=ln3); global_lse = ln(e^0+e^ln3) = ln4, so the pre-sink combine weight is
// exp(ln3-ln4) = 3/4, giving combined-before-sink output [3.0, 6.0] from local_output [4.0, 8.0].
// attn_sink is set to exactly global_lse (ln4), so the golden post-hoc factor is
// 1/(1+exp(ln4-ln4)) = 1/(1+1) = 0.5, halving the pre-sink result to [1.5, 3.0].
TEST_F(DcpAttentionRescaleTest, AttnSinkHandComputedHalvesOutputWhenSinkEqualsGlobalLse) {
  constexpr int kDcpSize = 2, kNumTokens = 1, kNumExpandedHeads = 1, kHeadDim = 2;
  std::vector<float> local_output = {4.0f, 8.0f};  // this rank (rank 1, lse=ln3) contribution
  std::vector<float> local_lse = {std::log(3.0f)};
  std::vector<float> gathered_lse = {0.0f, std::log(3.0f)};  // rank 0 lse=0, rank 1 lse=ln3
  std::vector<float> attn_sink = {std::log(4.0f)};           // == global_lse = ln(e^0+e^ln3) = ln4

  std::vector<float> out = RunRescaleWithSink(local_output, local_lse, gathered_lse, attn_sink, kDcpSize, kNumTokens,
                                              kNumExpandedHeads, kHeadDim);
  ASSERT_EQ(out.size(), 2u);
  EXPECT_NEAR(out[0], 1.5f, 1e-5f);
  EXPECT_NEAR(out[1], 3.0f, 1e-5f);
}

// Cross-check the attn_sink path against ReferenceRescaleWithSink's independent (golden-formula)
// implementation over a non-trivial shape set, including sink values both above and below the
// real-content global_lse.
TEST_F(DcpAttentionRescaleTest, AttnSinkMatchesHostReferenceAcrossManyShapes) {
  constexpr int kDcpSize = 3, kNumTokens = 4, kNumExpandedHeads = 6, kHeadDim = 5;
  std::vector<float> local_output(static_cast<size_t>(kNumTokens) * kNumExpandedHeads * kHeadDim);
  std::vector<float> local_lse(static_cast<size_t>(kNumTokens) * kNumExpandedHeads);
  std::vector<float> gathered_lse(static_cast<size_t>(kDcpSize) * kNumTokens * kNumExpandedHeads);
  std::vector<float> attn_sink(kNumExpandedHeads);
  for (size_t i = 0; i < local_output.size(); ++i) {
    local_output[i] = static_cast<float>((static_cast<int>(i) % 19) - 9) * 0.25f;
  }
  for (size_t i = 0; i < local_lse.size(); ++i) {
    local_lse[i] = static_cast<float>((static_cast<int>(i) % 11) - 5) * 1.3f;
  }
  for (size_t i = 0; i < gathered_lse.size(); ++i) {
    gathered_lse[i] = static_cast<float>((static_cast<int>(i) % 13) - 6) * 2.9f;
  }
  for (int h = 0; h < kNumExpandedHeads; ++h) {
    // Spread sink values both well above and well below the gathered_lse range above, so the test
    // exercises sink dominating (output heavily attenuated) and content dominating (near-identity).
    constexpr int kHalfHeads = kNumExpandedHeads / 2;
    attn_sink[h] = static_cast<float>(h - kHalfHeads) * 4.0f;
  }

  std::vector<float> actual = RunRescaleWithSink(local_output, local_lse, gathered_lse, attn_sink, kDcpSize,
                                                 kNumTokens, kNumExpandedHeads, kHeadDim);
  std::vector<float> expected = ReferenceRescaleWithSink(local_output, local_lse, gathered_lse, attn_sink, kDcpSize,
                                                         kNumTokens, kNumExpandedHeads, kHeadDim);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    const float tol = 1e-4f * std::max(1.0f, std::abs(expected[i]));
    EXPECT_NEAR(actual[i], expected[i], tol) << "i=" << i;
  }
}

// attn_sink == nullptr must be a pure no-op relative to the sink-free RunRescale path (this is what
// the per-DCP-rank LOCAL InvokeFlashSparseMlaWithKVCache call relies on -- see
// PagedDsv4AttentionLayer::ForwardT's DCP branch -- to get the RAW, sink-uncorrected local
// output/lse the cross-rank combine's single global sink correction requires).
TEST_F(DcpAttentionRescaleTest, NullAttnSinkMatchesNoSinkOverload) {
  constexpr int kDcpSize = 2, kNumTokens = 2, kNumExpandedHeads = 3, kHeadDim = 4;
  std::vector<float> local_output(static_cast<size_t>(kNumTokens) * kNumExpandedHeads * kHeadDim);
  std::vector<float> local_lse(static_cast<size_t>(kNumTokens) * kNumExpandedHeads);
  std::vector<float> gathered_lse(static_cast<size_t>(kDcpSize) * kNumTokens * kNumExpandedHeads);
  for (size_t i = 0; i < local_output.size(); ++i) {
    local_output[i] = static_cast<float>((static_cast<int>(i) % 17) - 8) * 0.5f;
  }
  for (size_t i = 0; i < local_lse.size(); ++i) {
    local_lse[i] = static_cast<float>((static_cast<int>(i) % 9) - 4) * 0.7f;
  }
  for (size_t i = 0; i < gathered_lse.size(); ++i) {
    gathered_lse[i] = static_cast<float>((static_cast<int>(i) % 7) - 3) * 1.1f;
  }

  std::vector<float> without_sink =
      RunRescale(local_output, local_lse, gathered_lse, kDcpSize, kNumTokens, kNumExpandedHeads, kHeadDim);

  // Exercise the attn_sink-taking overload with a literal nullptr (not RunRescaleWithSink's
  // allocated-but-unused buffer) to match the real call site's exact argument.
  const size_t out_count = static_cast<size_t>(kNumExpandedHeads) * kNumTokens * kHeadDim;
  float* dev_out_local = nullptr;
  float* dev_lse_local = nullptr;
  float* dev_lse_gathered = nullptr;
  float* dev_out = nullptr;
  ASSERT_EQ(cudaMalloc(&dev_out_local, local_output.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_lse_local, local_lse.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_lse_gathered, gathered_lse.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_out, out_count * sizeof(float)), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(dev_out_local, local_output.data(), local_output.size() * sizeof(float), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dev_lse_local, local_lse.data(), local_lse.size() * sizeof(float), cudaMemcpyHostToDevice),
           cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(dev_lse_gathered, gathered_lse.data(), gathered_lse.size() * sizeof(float), cudaMemcpyHostToDevice),
      cudaSuccess);
  InvokeDcpAttentionRescale<float>(dev_out_local, dev_lse_local, dev_lse_gathered, dev_out, kDcpSize, kNumTokens,
                                   kNumExpandedHeads, kHeadDim, stream_, /*attn_sink=*/nullptr);
  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  std::vector<float> with_null_sink(out_count);
  ASSERT_EQ(cudaMemcpy(with_null_sink.data(), dev_out, out_count * sizeof(float), cudaMemcpyDeviceToHost),
           cudaSuccess);
  cudaFree(dev_out_local);
  cudaFree(dev_lse_local);
  cudaFree(dev_lse_gathered);
  cudaFree(dev_out);

  ASSERT_EQ(without_sink.size(), with_null_sink.size());
  for (size_t i = 0; i < without_sink.size(); ++i) {
    EXPECT_NEAR(with_null_sink[i], without_sink[i], 1e-6f) << "i=" << i;
  }
}

}  // namespace ksana_llm
