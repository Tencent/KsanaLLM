/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * Numerical tests for the four hpc-ops attention bridges, run at BOTH paged block sizes.
 *
 * hpc-ops' own pytest suite parametrizes block_size=[64] only, which reads as "64 is the supported
 * size". The kernels are in fact instantiated for 32 and 64 (see the dispatch_block_size lambdas in
 * sm90/{static,dynamic}/smallm_*.cu and warp_spec_with_kvcache_fp8_dim128.cu:204), and neither
 * dispatch launches anything at all for any other size — a silent no-op rather than an error. The
 * config layer (ResolveUseHpcAttention) allows both sizes on the strength of that, so both are
 * checked here against a CPU reference.
 * ==============================================================================*/

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "csrc/kernels/nvidia/attention/hpc_attention/hpc_attention.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

namespace llm_kernels {
namespace nvidia {
namespace test {

namespace {

// hpc-ops supported geometry: head_size 128, GQA group (num_heads / num_kv_heads) in {4, 8}.
constexpr int kNumHeads = 32;
constexpr int kNumKvHeads = 8;  // GQA group 4
constexpr int kHeadSize = 128;
constexpr int kGqaGroup = kNumHeads / kNumKvHeads;
constexpr float kE4m3Max = 448.0f;

// Mean-absolute-error budget against the fp32 reference. The kernels emit bf16 (~3e-3 resolution
// around 1.0) and accumulate split-k partials in a different order than the reference, so the bar
// is the aggregate drift, not bit equality. An unsupported-geometry no-op lands ~1e-1 (see
// PagedDecodeSilentlySkipsUnsupportedBlockSize), two orders of magnitude clear of this.
constexpr double kTolerance = 5e-3;

// Owns one device allocation for the duration of a test. The tests below each stage a dozen
// buffers, which the fixture's manually paired CreateBuffer/DeleteBuffer would bury.
template <typename T>
class DeviceVector {
 public:
  explicit DeviceVector(size_t n_elmts) : n_elmts_(n_elmts) {
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&ptr_, n_elmts * sizeof(T)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMemset(ptr_, 0, n_elmts * sizeof(T)));
  }
  explicit DeviceVector(const std::vector<T>& host) : DeviceVector(host.size()) {
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(ptr_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~DeviceVector() { cudaFree(ptr_); }

  DeviceVector(const DeviceVector&) = delete;
  DeviceVector& operator=(const DeviceVector&) = delete;

  T* get() const { return reinterpret_cast<T*>(ptr_); }
  std::vector<T> Download() const {
    std::vector<T> host(n_elmts_);
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(host.data(), ptr_, n_elmts_ * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }

 private:
  void* ptr_ = nullptr;
  size_t n_elmts_ = 0;
};

// Deterministic pseudo-random values in [-1, 1); a fixed pattern keeps a failure reproducible.
float PseudoRandom(int seed) {
  const uint32_t x = static_cast<uint32_t>(seed) * 1664525u + 1013904223u;
  return static_cast<float>((x >> 8) & 0xFFFF) / 32768.0f - 1.0f;
}

// Logical (unpaged) K/V for one batch, [pos][kv_head][dim], already dequantized to fp32 so the
// same reference serves the bf16 and fp8 paths.
using LogicalKv = std::vector<std::vector<std::vector<float>>>;

LogicalKv MakeLogicalKv(int num_pos, int seed_base) {
  LogicalKv kv(num_pos, std::vector<std::vector<float>>(kNumKvHeads, std::vector<float>(kHeadSize)));
  for (int p = 0; p < num_pos; ++p) {
    for (int h = 0; h < kNumKvHeads; ++h) {
      for (int d = 0; d < kHeadSize; ++d) {
        kv[p][h][d] = PseudoRandom(seed_base + ((p * kNumKvHeads + h) * kHeadSize + d));
      }
    }
  }
  return kv;
}

// Paged placement of the logical positions. The block table is deliberately NOT the identity
// mapping: a kernel that ignored it and read blocks in order would still pass otherwise.
struct PagedPlan {
  int block_size = 0;
  int max_blocks_per_seq = 0;
  int num_blocks = 0;
  std::vector<int32_t> block_table;  // [batch, max_blocks_per_seq]

  int PhysicalSlot(int batch_idx, int pos) const {
    const int32_t physical_block = block_table[batch_idx * max_blocks_per_seq + pos / block_size];
    return physical_block * block_size + pos % block_size;
  }
};

PagedPlan PlanPaging(const std::vector<int>& context_lens, int block_size) {
  PagedPlan plan;
  plan.block_size = block_size;
  plan.max_blocks_per_seq = 0;
  for (int len : context_lens) {
    plan.max_blocks_per_seq = std::max(plan.max_blocks_per_seq, (len + block_size - 1) / block_size);
  }
  const int batch = static_cast<int>(context_lens.size());
  plan.num_blocks = batch * plan.max_blocks_per_seq;
  plan.block_table.resize(static_cast<size_t>(batch) * plan.max_blocks_per_seq);
  // Hand out physical blocks back to front so the table is a non-trivial permutation.
  for (int i = 0; i < batch * plan.max_blocks_per_seq; ++i) {
    plan.block_table[i] = plan.num_blocks - 1 - i;
  }
  return plan;
}

// Scatters logical K/V into the paged cache layout [num_blocks, block_size, num_kv_heads, head_size].
template <typename CacheT, typename Quantize>
std::vector<CacheT> PageKvCache(const std::vector<LogicalKv>& kv, const std::vector<int>& context_lens,
                                const PagedPlan& plan, Quantize quantize) {
  std::vector<CacheT> cache(static_cast<size_t>(plan.num_blocks) * plan.block_size * kNumKvHeads * kHeadSize,
                            static_cast<CacheT>(0.0f));
  for (size_t b = 0; b < context_lens.size(); ++b) {
    for (int p = 0; p < context_lens[b]; ++p) {
      const int slot = plan.PhysicalSlot(static_cast<int>(b), p);
      for (int h = 0; h < kNumKvHeads; ++h) {
        for (int d = 0; d < kHeadSize; ++d) {
          cache[(static_cast<size_t>(slot) * kNumKvHeads + h) * kHeadSize + d] = quantize(kv[b][p][h][d]);
        }
      }
    }
  }
  return cache;
}

// One query row's attention output over `kv[0 .. last_kv_pos]` (inclusive), i.e. the bottom-right
// aligned causal mask both hpc paths apply (util_kernels.cuh: keep iposk <= iposq).
std::vector<float> ReferenceAttention(const std::vector<float>& q_row, const LogicalKv& k, const LogicalKv& v,
                                      int head_idx, int last_kv_pos) {
  const int kv_head = head_idx / kGqaGroup;
  const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(kHeadSize));

  std::vector<float> scores(last_kv_pos + 1);
  float max_score = -std::numeric_limits<float>::infinity();
  for (int j = 0; j <= last_kv_pos; ++j) {
    float dot = 0.0f;
    for (int d = 0; d < kHeadSize; ++d) {
      dot += q_row[d] * k[j][kv_head][d];
    }
    scores[j] = dot * softmax_scale;
    max_score = std::max(max_score, scores[j]);
  }

  float denom = 0.0f;
  for (int j = 0; j <= last_kv_pos; ++j) {
    scores[j] = std::exp(scores[j] - max_score);
    denom += scores[j];
  }

  std::vector<float> out(kHeadSize, 0.0f);
  for (int j = 0; j <= last_kv_pos; ++j) {
    const float p = scores[j] / denom;
    for (int d = 0; d < kHeadSize; ++d) {
      out[d] += p * v[j][kv_head][d];
    }
  }
  return out;
}

// Mean absolute error between a bf16 kernel output and the fp32 reference. Reported as a mean
// rather than an elementwise max: the reference accumulates in a different order than the kernel's
// split-k + fp32 softmax, so isolated elements drift while the aggregate stays tight.
double MeanAbsError(const std::vector<__nv_bfloat16>& out, const std::vector<float>& ref) {
  EXPECT_EQ(out.size(), ref.size());
  double total = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    total += std::abs(static_cast<float>(out[i]) - ref[i]);
  }
  return total / static_cast<double>(ref.size());
}

}  // namespace

class HpcAttentionTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override {
    NvidiaTestSuitBase::SetUp();
    is_hopper_ = GetSMVersion() >= 90 && GetSMVersion() < 100;
  }
  void TearDown() override { NvidiaTestSuitBase::TearDown(); }

 protected:
  using NvidiaTestSuitBase::stream;
  bool is_hopper_ = false;

  // Context lengths deliberately land off both block boundaries (32 and 64) so the masked tail of
  // the last block is exercised at either size.
  const std::vector<int> context_lens_{40, 96, 131};

  // --- bf16 decode: one call at `block_size`, compared against the CPU reference. ---
  double RunDecodeBf16(int block_size, int q_seq_len) {
    const int batch = static_cast<int>(context_lens_.size());
    const PagedPlan plan = PlanPaging(context_lens_, block_size);

    std::vector<LogicalKv> k_logical, v_logical;
    for (int b = 0; b < batch; ++b) {
      k_logical.push_back(MakeLogicalKv(context_lens_[b], 1000 + b * 7919));
      v_logical.push_back(MakeLogicalKv(context_lens_[b], 5000 + b * 6271));
    }

    const auto to_bf16 = [](float v) { return static_cast<__nv_bfloat16>(v); };
    std::vector<__nv_bfloat16> k_cache = PageKvCache<__nv_bfloat16>(k_logical, context_lens_, plan, to_bf16);
    std::vector<__nv_bfloat16> v_cache = PageKvCache<__nv_bfloat16>(v_logical, context_lens_, plan, to_bf16);

    // q: [batch * q_seq_len, num_heads, head_size], packed (ldq = num_heads * head_size).
    const int total_tokens = batch * q_seq_len;
    std::vector<float> q_fp32(static_cast<size_t>(total_tokens) * kNumHeads * kHeadSize);
    for (size_t i = 0; i < q_fp32.size(); ++i) {
      q_fp32[i] = PseudoRandom(90000 + static_cast<int>(i));
    }
    std::vector<__nv_bfloat16> q_bf16(q_fp32.size());
    for (size_t i = 0; i < q_fp32.size(); ++i) {
      // Round the reference's Q through bf16 too, so only the kernel's own arithmetic is measured.
      q_bf16[i] = static_cast<__nv_bfloat16>(q_fp32[i]);
      q_fp32[i] = static_cast<float>(q_bf16[i]);
    }

    DeviceVector<__nv_bfloat16> d_q(q_bf16);
    DeviceVector<__nv_bfloat16> d_k(k_cache);
    DeviceVector<__nv_bfloat16> d_v(v_cache);
    DeviceVector<int32_t> d_block_table(plan.block_table);
    std::vector<int32_t> context_lens_i32(context_lens_.begin(), context_lens_.end());
    DeviceVector<int32_t> d_context_lens(context_lens_i32);
    DeviceVector<__nv_bfloat16> d_out(static_cast<size_t>(total_tokens) * kNumHeads * kHeadSize);

    HpcPagedDecodeAttention(d_out.get(), d_q.get(), d_k.get(), d_v.get(), d_block_table.get(), d_context_lens.get(),
                            batch, q_seq_len, kNumHeads, kNumKvHeads, kHeadSize, block_size, plan.max_blocks_per_seq,
                            plan.num_blocks, /*ldq=*/kNumHeads * kHeadSize, /*rank=*/0, stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaGetLastError());

    std::vector<float> reference(static_cast<size_t>(total_tokens) * kNumHeads * kHeadSize);
    for (int b = 0; b < batch; ++b) {
      for (int i = 0; i < q_seq_len; ++i) {
        const int token = b * q_seq_len + i;
        // new_kv_included: context_lens counts the q_seq_len new tokens, so query i sits at
        // position (context_len - q_seq_len + i) and attends to everything up to itself.
        const int last_kv_pos = context_lens_[b] - q_seq_len + i;
        for (int h = 0; h < kNumHeads; ++h) {
          const size_t row = (static_cast<size_t>(token) * kNumHeads + h) * kHeadSize;
          std::vector<float> q_row(q_fp32.begin() + row, q_fp32.begin() + row + kHeadSize);
          const std::vector<float> out = ReferenceAttention(q_row, k_logical[b], v_logical[b], h, last_kv_pos);
          std::copy(out.begin(), out.end(), reference.begin() + row);
        }
      }
    }

    return MeanAbsError(d_out.Download(), reference);
  }

  // --- fp8 (E4M3, per-tensor K/V scale) decode. K/V are quantized and the reference runs on the
  // DEQUANTIZED values, so this measures the kernel's arithmetic, not the quantization loss. ---
  // `num_layers` calls share one task_map, as a real decode step does: it is assigned on the first
  // layer and reused by the rest (is_first_layer gates that). Returns the LAST call's error, so a
  // task_map that only works on the layer that built it shows up here.
  double RunDecodeFp8(int block_size, int q_seq_len, int num_layers = 1) {
    const int batch = static_cast<int>(context_lens_.size());
    const PagedPlan plan = PlanPaging(context_lens_, block_size);

    std::vector<LogicalKv> k_logical, v_logical;
    for (int b = 0; b < batch; ++b) {
      k_logical.push_back(MakeLogicalKv(context_lens_[b], 1000 + b * 7919));
      v_logical.push_back(MakeLogicalKv(context_lens_[b], 5000 + b * 6271));
    }

    // Per-tensor scales: the values live in [-1, 1), so scale them out to most of the e4m3 range.
    const float k_scale = 1.0f / kE4m3Max;
    const float v_scale = 1.0f / kE4m3Max;
    const auto quantize_k = [k_scale](float v) { return __nv_fp8_e4m3(v / k_scale); };
    const auto quantize_v = [v_scale](float v) { return __nv_fp8_e4m3(v / v_scale); };
    std::vector<__nv_fp8_e4m3> k_cache = PageKvCache<__nv_fp8_e4m3>(k_logical, context_lens_, plan, quantize_k);
    std::vector<__nv_fp8_e4m3> v_cache = PageKvCache<__nv_fp8_e4m3>(v_logical, context_lens_, plan, quantize_v);
    // Fold the round trip back into the reference inputs.
    for (int b = 0; b < batch; ++b) {
      for (int p = 0; p < context_lens_[b]; ++p) {
        for (int h = 0; h < kNumKvHeads; ++h) {
          for (int d = 0; d < kHeadSize; ++d) {
            k_logical[b][p][h][d] = static_cast<float>(quantize_k(k_logical[b][p][h][d])) * k_scale;
            v_logical[b][p][h][d] = static_cast<float>(quantize_v(v_logical[b][p][h][d])) * v_scale;
          }
        }
      }
    }

    // Q: per-token-per-head dynamic quantization, matching QuantizeQToFp8PerTokenPerHead in
    // attention_kernel_wrapper.cpp. qscale is [batch * q_seq_len, num_heads], stride(0) = num_heads.
    const int total_tokens = batch * q_seq_len;
    std::vector<float> q_fp32(static_cast<size_t>(total_tokens) * kNumHeads * kHeadSize);
    for (size_t i = 0; i < q_fp32.size(); ++i) {
      q_fp32[i] = PseudoRandom(90000 + static_cast<int>(i));
    }
    std::vector<__nv_fp8_e4m3> q_fp8(q_fp32.size());
    std::vector<float> q_scale(static_cast<size_t>(total_tokens) * kNumHeads);
    for (int token = 0; token < total_tokens; ++token) {
      for (int h = 0; h < kNumHeads; ++h) {
        const size_t row = (static_cast<size_t>(token) * kNumHeads + h) * kHeadSize;
        float amax = 0.0f;
        for (int d = 0; d < kHeadSize; ++d) {
          amax = std::max(amax, std::abs(q_fp32[row + d]));
        }
        const float scale = std::max(amax / kE4m3Max, 1e-8f);
        q_scale[static_cast<size_t>(token) * kNumHeads + h] = scale;
        for (int d = 0; d < kHeadSize; ++d) {
          q_fp8[row + d] = __nv_fp8_e4m3(q_fp32[row + d] / scale);
          q_fp32[row + d] = static_cast<float>(q_fp8[row + d]) * scale;
        }
      }
    }

    DeviceVector<__nv_fp8_e4m3> d_q(q_fp8);
    DeviceVector<float> d_q_scale(q_scale);
    DeviceVector<float> d_k_scale(std::vector<float>{k_scale});
    DeviceVector<float> d_v_scale(std::vector<float>{v_scale});
    DeviceVector<__nv_fp8_e4m3> d_k(k_cache);
    DeviceVector<__nv_fp8_e4m3> d_v(v_cache);
    DeviceVector<int32_t> d_block_table(plan.block_table);
    std::vector<int32_t> context_lens_i32(context_lens_.begin(), context_lens_.end());
    DeviceVector<int32_t> d_context_lens(context_lens_i32);
    DeviceVector<__nv_bfloat16> d_out(static_cast<size_t>(total_tokens) * kNumHeads * kHeadSize);

    for (int layer = 0; layer < num_layers; ++layer) {
      HpcPagedDecodeAttentionFp8(d_out.get(), d_q.get(), d_q_scale.get(), d_k_scale.get(), d_v_scale.get(), d_k.get(),
                                 d_v.get(), d_block_table.get(), d_context_lens.get(), batch, q_seq_len, kNumHeads,
                                 kNumKvHeads, kHeadSize, block_size, plan.max_blocks_per_seq, plan.num_blocks,
                                 /*qscale_pad_stride=*/kNumHeads, /*ldq=*/kNumHeads * kHeadSize,
                                 /*is_first_layer=*/layer == 0, /*rank=*/0, stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaGetLastError());

    std::vector<float> reference(static_cast<size_t>(total_tokens) * kNumHeads * kHeadSize);
    for (int b = 0; b < batch; ++b) {
      for (int i = 0; i < q_seq_len; ++i) {
        const int token = b * q_seq_len + i;
        const int last_kv_pos = context_lens_[b] - q_seq_len + i;
        for (int h = 0; h < kNumHeads; ++h) {
          const size_t row = (static_cast<size_t>(token) * kNumHeads + h) * kHeadSize;
          std::vector<float> q_row(q_fp32.begin() + row, q_fp32.begin() + row + kHeadSize);
          const std::vector<float> out = ReferenceAttention(q_row, k_logical[b], v_logical[b], h, last_kv_pos);
          std::copy(out.begin(), out.end(), reference.begin() + row);
        }
      }
    }

    return MeanAbsError(d_out.Download(), reference);
  }

  // --- Paged (chunked) prefill. `prefix_lens` is what is already cached, `chunk_lens` the query
  // rows of this call; both halves live in the cache before the kernel runs, as in production. ---
  double RunPrefill(int block_size, bool use_fp8) {
    const std::vector<int> prefix_lens{0, 37, 64};
    const std::vector<int> chunk_lens{40, 59, 67};
    const int batch = static_cast<int>(prefix_lens.size());
    std::vector<int> context_lens(batch);
    for (int b = 0; b < batch; ++b) {
      context_lens[b] = prefix_lens[b] + chunk_lens[b];
    }
    const PagedPlan plan = PlanPaging(context_lens, block_size);

    std::vector<LogicalKv> k_logical, v_logical;
    for (int b = 0; b < batch; ++b) {
      k_logical.push_back(MakeLogicalKv(context_lens[b], 2000 + b * 7919));
      v_logical.push_back(MakeLogicalKv(context_lens[b], 6000 + b * 6271));
    }

    const int total_seq_q = std::accumulate(chunk_lens.begin(), chunk_lens.end(), 0);
    const int max_seq_q = *std::max_element(chunk_lens.begin(), chunk_lens.end());
    std::vector<int32_t> cu_seqlens_q(batch + 1, 0);
    for (int b = 0; b < batch; ++b) {
      cu_seqlens_q[b + 1] = cu_seqlens_q[b] + chunk_lens[b];
    }

    std::vector<float> q_fp32(static_cast<size_t>(total_seq_q) * kNumHeads * kHeadSize);
    for (size_t i = 0; i < q_fp32.size(); ++i) {
      q_fp32[i] = PseudoRandom(70000 + static_cast<int>(i));
    }

    DeviceVector<int32_t> d_block_table(plan.block_table);
    std::vector<int32_t> context_lens_i32(context_lens.begin(), context_lens.end());
    DeviceVector<int32_t> d_context_lens(context_lens_i32);
    DeviceVector<int32_t> d_cu_seqlens_q(cu_seqlens_q);
    DeviceVector<__nv_bfloat16> d_out(static_cast<size_t>(total_seq_q) * kNumHeads * kHeadSize);

    if (use_fp8) {
      const float k_scale = 1.0f / kE4m3Max;
      const float v_scale = 1.0f / kE4m3Max;
      const auto quantize_k = [k_scale](float v) { return __nv_fp8_e4m3(v / k_scale); };
      const auto quantize_v = [v_scale](float v) { return __nv_fp8_e4m3(v / v_scale); };
      std::vector<__nv_fp8_e4m3> k_cache = PageKvCache<__nv_fp8_e4m3>(k_logical, context_lens, plan, quantize_k);
      std::vector<__nv_fp8_e4m3> v_cache = PageKvCache<__nv_fp8_e4m3>(v_logical, context_lens, plan, quantize_v);
      for (int b = 0; b < batch; ++b) {
        for (int p = 0; p < context_lens[b]; ++p) {
          for (int h = 0; h < kNumKvHeads; ++h) {
            for (int d = 0; d < kHeadSize; ++d) {
              k_logical[b][p][h][d] = static_cast<float>(quantize_k(k_logical[b][p][h][d])) * k_scale;
              v_logical[b][p][h][d] = static_cast<float>(quantize_v(v_logical[b][p][h][d])) * v_scale;
            }
          }
        }
      }

      // The fp8 prefill kernel wants qscale as [batch, num_heads, max_seq_q_pad], not the packed
      // varlen layout, so scatter it per sequence (mirroring AttenVarlen's hpc fp8 branch).
      const int max_seq_q_pad = (max_seq_q + 127) / 128 * 128;
      std::vector<__nv_fp8_e4m3> q_fp8(q_fp32.size());
      std::vector<float> q_scale_3d(static_cast<size_t>(batch) * kNumHeads * max_seq_q_pad, 0.0f);
      for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < chunk_lens[b]; ++i) {
          const int token = cu_seqlens_q[b] + i;
          for (int h = 0; h < kNumHeads; ++h) {
            const size_t row = (static_cast<size_t>(token) * kNumHeads + h) * kHeadSize;
            float amax = 0.0f;
            for (int d = 0; d < kHeadSize; ++d) {
              amax = std::max(amax, std::abs(q_fp32[row + d]));
            }
            const float scale = std::max(amax / kE4m3Max, 1e-8f);
            q_scale_3d[(static_cast<size_t>(b) * kNumHeads + h) * max_seq_q_pad + i] = scale;
            for (int d = 0; d < kHeadSize; ++d) {
              q_fp8[row + d] = __nv_fp8_e4m3(q_fp32[row + d] / scale);
              q_fp32[row + d] = static_cast<float>(q_fp8[row + d]) * scale;
            }
          }
        }
      }

      DeviceVector<__nv_fp8_e4m3> d_q(q_fp8);
      DeviceVector<float> d_q_scale(q_scale_3d);
      DeviceVector<float> d_k_scale(std::vector<float>{k_scale});
      DeviceVector<float> d_v_scale(std::vector<float>{v_scale});
      DeviceVector<__nv_fp8_e4m3> d_k(k_cache);
      DeviceVector<__nv_fp8_e4m3> d_v(v_cache);

      HpcPagedPrefillAttentionFp8(d_out.get(), d_q.get(), d_q_scale.get(), d_k_scale.get(), d_v_scale.get(), d_k.get(),
                                  d_v.get(), d_block_table.get(), d_context_lens.get(), d_cu_seqlens_q.get(), batch,
                                  total_seq_q, max_seq_q, max_seq_q_pad, kNumHeads, kNumKvHeads, kHeadSize, block_size,
                                  plan.num_blocks, plan.max_blocks_per_seq, /*ldq=*/kNumHeads * kHeadSize,
                                  /*rank=*/0, stream);
    } else {
      const auto to_bf16 = [](float v) { return static_cast<__nv_bfloat16>(v); };
      std::vector<__nv_bfloat16> k_cache = PageKvCache<__nv_bfloat16>(k_logical, context_lens, plan, to_bf16);
      std::vector<__nv_bfloat16> v_cache = PageKvCache<__nv_bfloat16>(v_logical, context_lens, plan, to_bf16);
      std::vector<__nv_bfloat16> q_bf16(q_fp32.size());
      for (size_t i = 0; i < q_fp32.size(); ++i) {
        q_bf16[i] = static_cast<__nv_bfloat16>(q_fp32[i]);
        q_fp32[i] = static_cast<float>(q_bf16[i]);
      }

      DeviceVector<__nv_bfloat16> d_q(q_bf16);
      DeviceVector<__nv_bfloat16> d_k(k_cache);
      DeviceVector<__nv_bfloat16> d_v(v_cache);

      HpcPagedPrefillAttention(d_out.get(), d_q.get(), d_k.get(), d_v.get(), d_block_table.get(), d_context_lens.get(),
                               d_cu_seqlens_q.get(), batch, total_seq_q, max_seq_q, kNumHeads, kNumKvHeads, kHeadSize,
                               block_size, plan.num_blocks, plan.max_blocks_per_seq, /*ldq=*/kNumHeads * kHeadSize,
                               /*rank=*/0, stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaGetLastError());

    std::vector<float> reference(static_cast<size_t>(total_seq_q) * kNumHeads * kHeadSize);
    for (int b = 0; b < batch; ++b) {
      for (int i = 0; i < chunk_lens[b]; ++i) {
        const int token = cu_seqlens_q[b] + i;
        // Bottom-right aligned: this chunk's query i sits at absolute position prefix_len + i.
        const int last_kv_pos = prefix_lens[b] + i;
        for (int h = 0; h < kNumHeads; ++h) {
          const size_t row = (static_cast<size_t>(token) * kNumHeads + h) * kHeadSize;
          std::vector<float> q_row(q_fp32.begin() + row, q_fp32.begin() + row + kHeadSize);
          const std::vector<float> out = ReferenceAttention(q_row, k_logical[b], v_logical[b], h, last_kv_pos);
          std::copy(out.begin(), out.end(), reference.begin() + row);
        }
      }
    }

    return MeanAbsError(d_out.Download(), reference);
  }
};

TEST_F(HpcAttentionTestSuit, PagedDecodeBf16MatchesReferenceAtBothBlockSizes) {
  if (!is_hopper_) {
    GTEST_SKIP() << "hpc-ops attention is compiled for sm90a only.";
  }
  for (int block_size : {32, 64}) {
    const double mae = RunDecodeBf16(block_size, /*q_seq_len=*/1);
    EXPECT_LT(mae, kTolerance) << "bf16 decode block_size=" << block_size << " mean abs error " << mae;
  }
}

// q_seq_len > 1 is the MTP verification shape. The bf16 decode kernel dispatches q_seq_len 1..3
// only (smallm_bf16_dim128_static.cu:193-200), which is why the bridge rejects 4 and above.
TEST_F(HpcAttentionTestSuit, PagedDecodeBf16MatchesReferenceForMultiTokenQuery) {
  if (!is_hopper_) {
    GTEST_SKIP() << "hpc-ops attention is compiled for sm90a only.";
  }
  for (int q_seq_len : {2, 3}) {
    EXPECT_LT(RunDecodeBf16(/*block_size=*/64, q_seq_len), kTolerance) << "bf16 decode q_seq_len=" << q_seq_len;
  }
}

// The reason this file exists: the fp8 decode kernel is instantiated for block_size 32 as well as
// 64, so a 32-token block is a valid fp8_e4m3 deployment.
TEST_F(HpcAttentionTestSuit, PagedDecodeFp8MatchesReferenceAtBothBlockSizes) {
  if (!is_hopper_) {
    GTEST_SKIP() << "hpc-ops attention is compiled for sm90a only.";
  }
  for (int block_size : {32, 64}) {
    const double mae = RunDecodeFp8(block_size, /*q_seq_len=*/1);
    EXPECT_LT(mae, kTolerance) << "fp8 decode block_size=" << block_size << " mean abs error " << mae;
  }
}

// The fp8 decode kernel covers q_seq_len up to 4 (one more than bf16).
TEST_F(HpcAttentionTestSuit, PagedDecodeFp8MatchesReferenceForMultiTokenQuery) {
  if (!is_hopper_) {
    GTEST_SKIP() << "hpc-ops attention is compiled for sm90a only.";
  }
  for (int q_seq_len : {2, 3, 4}) {
    EXPECT_LT(RunDecodeFp8(/*block_size=*/64, q_seq_len), kTolerance) << "fp8 decode q_seq_len=" << q_seq_len;
  }
}

// hpc-ops' dispatchers fall through for any block_size outside {32, 64} — no kernel launches, no
// error reported, the output tensor keeps whatever it held. The bridges turn that into a thrown
// error, since a caller cannot otherwise tell the difference between "computed" and "skipped".
// ResolveUseHpcAttention rejects these sizes at startup so this should be unreachable in a
// deployment; block_size 16 is ksana's own default for block_token_num, which is what made it
// reachable before.
TEST_F(HpcAttentionTestSuit, PagedDecodeRejectsUnsupportedBlockSize) {
  if (!is_hopper_) {
    GTEST_SKIP() << "hpc-ops attention is compiled for sm90a only.";
  }
  EXPECT_ANY_THROW(RunDecodeFp8(/*block_size=*/16, /*q_seq_len=*/1));
  EXPECT_ANY_THROW(RunDecodeBf16(/*block_size=*/16, /*q_seq_len=*/1));
}

// The two decode kernels reach different MTP depths: fp8 dispatches q_seq_len 1-4, bf16 only 1-3.
// Past its own bound a kernel returns success having launched nothing, so the bridges bound it.
TEST_F(HpcAttentionTestSuit, PagedDecodeRejectsQuerySeqLenBeyondKernelDepth) {
  if (!is_hopper_) {
    GTEST_SKIP() << "hpc-ops attention is compiled for sm90a only.";
  }
  EXPECT_ANY_THROW(RunDecodeBf16(/*block_size=*/64, /*q_seq_len=*/4));
  EXPECT_ANY_THROW(RunDecodeFp8(/*block_size=*/64, /*q_seq_len=*/5));
}

// A decode step assigns the dynamic scheduler's task_map once, on the first attention layer, and
// every later layer reuses it. That reuse is what makes the per-step assignment worth doing, and it
// is also what the first-layer zeroing of the buffer has to leave intact.
TEST_F(HpcAttentionTestSuit, PagedDecodeFp8ReusesTaskMapAcrossLayers) {
  if (!is_hopper_) {
    GTEST_SKIP() << "hpc-ops attention is compiled for sm90a only.";
  }
  for (int block_size : {32, 64}) {
    const double mae = RunDecodeFp8(block_size, /*q_seq_len=*/1, /*num_layers=*/4);
    EXPECT_LT(mae, kTolerance) << "fp8 decode on a reused task_map, block_size=" << block_size
                               << " mean abs error " << mae;
  }
}

TEST_F(HpcAttentionTestSuit, PagedPrefillBf16MatchesReferenceAtBothBlockSizes) {
  if (!is_hopper_) {
    GTEST_SKIP() << "hpc-ops attention is compiled for sm90a only.";
  }
  for (int block_size : {32, 64}) {
    const double mae = RunPrefill(block_size, /*use_fp8=*/false);
    EXPECT_LT(mae, kTolerance) << "bf16 prefill block_size=" << block_size << " mean abs error " << mae;
  }
}

TEST_F(HpcAttentionTestSuit, PagedPrefillFp8MatchesReferenceAtBothBlockSizes) {
  if (!is_hopper_) {
    GTEST_SKIP() << "hpc-ops attention is compiled for sm90a only.";
  }
  for (int block_size : {32, 64}) {
    const double mae = RunPrefill(block_size, /*use_fp8=*/true);
    EXPECT_LT(mae, kTolerance) << "fp8 prefill block_size=" << block_size << " mean abs error " << mae;
  }
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
