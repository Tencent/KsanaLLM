/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v41/c2.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

namespace llm_kernels {
namespace nvidia {
namespace test {

static constexpr int64_t kHeadDim = 512;
static constexpr int64_t kRowDim = 2 * kHeadDim;

// Sentinel bit pattern (bf16 0xCDCD = byte 0xCD repeated): the reference latent
// and the device latent buffers all start as this, so a kernel write to an even
// (contractually unwritten) row loses the sentinel and fails the assert.
static constexpr uint16_t kSentinelBits = 0xCDCDu;

// ─────────────────────────────────────────────────────────────────────────────
// CPU reference model (double precision, independent implementation)
// ─────────────────────────────────────────────────────────────────────────────
namespace {

struct ChunkBatch {
  std::vector<float> kv_score;     // [T, kRowDim] fp32 semantics (bf16 input rounds it)
  std::vector<int64_t> positions;  // [T]
  std::vector<int32_t> indices;    // [T] state-buffer slot per token
  uint32_t num_tokens = 0;
};

// Runs one chunk on the CPU model. `state` is [num_reqs * ring][kRowDim]
// fp32 storage holding the current ring dtype's values: a bf16 chunk (the
// ring dtype matches the input dtype) parks bf16-valued rows, and RunChunk
// rounds earlier fp32 parks in place when the ring turns bf16.
// The pooling partner rule mirrors the spec (previous row if same request and
// consecutive position, else the state ring); the publish rule is implemented
// span-based (per request: the last min(ring, run_len) rows) rather than the
// kernel's neighbor scan, so the two cross-check.
// The finish() is always fused, like the kernel: the pooled value rounds to
// bf16 before the norm statistic, then RMSNorm (double) rounds the latent to
// bf16.
void ReferenceChunk(bool decode, bool input_bf16, uint32_t ring, const ChunkBatch& batch,
                    const std::vector<__nv_bfloat16>& norm_weight, float eps, std::vector<float>* state,
                    std::vector<__nv_bfloat16>* latent) {
  const uint32_t T = batch.num_tokens;
  // Even rows stay unwritten (decode and prefill alike); the device latent
  // buffers are pre-filled with the same sentinel, and the compare asserts it
  // survives on every even row (an accidental kernel write becomes visible).
  latent->assign(static_cast<size_t>(T) * kHeadDim, __ushort_as_bfloat16(kSentinelBits));

  // Optional input rounding: a bf16 kv_score_input rounds every element
  // before any math; the widened value the kernel sees is that rounding.
  std::vector<float> in;
  if (input_bf16) {
    in.resize(static_cast<size_t>(T) * kRowDim);
    for (size_t k = 0; k < in.size(); ++k) {
      in[k] = __bfloat162float(__float2bfloat16(batch.kv_score[k]));
    }
  } else {
    in = batch.kv_score;
  }

  // Phase 1: pool against the pre-chunk state (reads precede writes).
  for (uint32_t i = 0; i < T; ++i) {
    const int64_t pos = batch.positions[i];
    if ((pos & 1) == 0) {
      continue;
    }
    const bool in_batch = i > 0 && batch.indices[i - 1] == batch.indices[i] && batch.positions[i - 1] == pos - 1;
    const float* partner = in_batch
                               ? &in[static_cast<size_t>(i - 1) * kRowDim]
                               : &(*state)[(static_cast<size_t>(batch.indices[i]) * ring + (pos - 1) % ring) * kRowDim];
    const float* self = &in[static_cast<size_t>(i) * kRowDim];

    const auto pool_elem = [&](int64_t e) {
      const double pkv = partner[e];
      const double ps = partner[kHeadDim + e];
      const double kv = self[e];
      const double s = self[kHeadDim + e];
      const double m = std::max(ps, s);
      const double e0 = std::exp(ps - m);
      const double e1 = std::exp(s - m);
      const double denom = e0 + e1;
      return pkv * (e0 / denom) + kv * (e1 / denom);
    };

    // finish() fused, like the kernel: round the pooled value to bf16
    // BEFORE the norm statistic, RMSNorm in double, round the latent to bf16.
    std::vector<float> staged(kHeadDim);
    double sqrsum = 0.0;
    for (int64_t e = 0; e < kHeadDim; ++e) {
      staged[e] = __bfloat162float(__float2bfloat16(static_cast<float>(pool_elem(e))));
      sqrsum += static_cast<double>(staged[e]) * staged[e];
    }
    const double norm_factor = 1.0 / std::sqrt(sqrsum / static_cast<double>(kHeadDim) + static_cast<double>(eps));
    for (int64_t e = 0; e < kHeadDim; ++e) {
      const double v =
          static_cast<double>(staged[e]) * norm_factor * static_cast<double>(__bfloat162float(norm_weight[e]));
      (*latent)[static_cast<size_t>(i) * kHeadDim + e] = __float2bfloat16(static_cast<float>(v));
    }
  }

  // Phase 2: publish. Decode parks even rows only (one token per request;
  // odd rows are dead once pooled -- ring reads always target even partner
  // slots). Prefill parks the last min(ring, run_len) rows of each request's
  // run.
  auto park = [&](uint32_t i) {
    const int64_t pos = batch.positions[i];
    float* slot = &(*state)[(static_cast<size_t>(batch.indices[i]) * ring + pos % ring) * kRowDim];
    std::memcpy(slot, &in[static_cast<size_t>(i) * kRowDim], kRowDim * sizeof(float));
  };
  if (decode) {
    for (uint32_t i = 0; i < T; ++i) {
      if ((batch.positions[i] & 1) == 0) park(i);
    }
    return;
  }
  uint32_t i = 0;
  while (i < T) {
    uint32_t e = i;
    while (e + 1 < T && batch.indices[e + 1] == batch.indices[i]) ++e;
    for (uint32_t j = i + (e - i + 1 > ring ? (e - i + 1) - ring : 0); j <= e; ++j) park(j);
    i = e + 1;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// GPU fixtures
// ─────────────────────────────────────────────────────────────────────────────

class C2CompressTest : public NvidiaTestSuitBase {
 public:
  using NvidiaTestSuitBase::stream;

  // Runs one chunk through the kernel, compares against the CPU model, and
  // advances the CPU state. input_bf16 selects the InT instantiation, the
  // state ring dtype, and the reference's input rounding. The latent is the
  // post-norm pre-RoPE value; the RoPE + store tail lives in c1_test.cu.
  void RunChunk(bool decode, const ChunkBatch& batch, uint32_t num_reqs, uint32_t ring = 2, bool input_bf16 = false) {
    const uint32_t T = batch.num_tokens;
    ASSERT_GT(T, 0u);
    ASSERT_GE(ring, 2u);

    const size_t state_elems = static_cast<size_t>(num_reqs) * ring * kRowDim;
    // The state ring dtype matches the chunk's input dtype.
    const size_t state_esize = input_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    float* d_input;
    void *d_state, *d_state_ref;
    __nv_bfloat16 *d_latent, *d_latent_ref, *d_norm_weight = nullptr;
    int32_t *d_positions, *d_indices;
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_input, static_cast<size_t>(T) * kRowDim * sizeof(float)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_state, state_elems * state_esize));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_state_ref, state_elems * state_esize));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_latent, static_cast<size_t>(T) * kHeadDim * sizeof(__nv_bfloat16)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_latent_ref, static_cast<size_t>(T) * kHeadDim * sizeof(__nv_bfloat16)));
    // Sentinel-fill both latent buffers: even rows must come back still
    // 0xCDCD (the kernel writes odd rows only), and the determinism memcmp
    // below then compares only kernel-defined bytes, never allocator garbage.
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemsetAsync(d_latent, 0xCD, static_cast<size_t>(T) * kHeadDim * sizeof(__nv_bfloat16), stream));
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemsetAsync(d_latent_ref, 0xCD, static_cast<size_t>(T) * kHeadDim * sizeof(__nv_bfloat16), stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_norm_weight, kHeadDim * sizeof(__nv_bfloat16)));
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(d_norm_weight, norm_weight_.data(), kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_positions, static_cast<size_t>(T) * sizeof(int32_t)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_indices, static_cast<size_t>(T) * sizeof(int32_t)));

    std::vector<int32_t> positions_t(batch.positions.begin(), batch.positions.end());
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_input, batch.kv_score.data(), static_cast<size_t>(T) * kRowDim * sizeof(float),
                                       cudaMemcpyHostToDevice));
    // A bf16 chunk models a bf16 state ring: values parked by earlier fp32
    // chunks survive only as bf16, so round the CPU model in place first.
    if (input_bf16) {
      for (auto& v : cpu_state_) v = __bfloat162float(__float2bfloat16(v));
    }
    if (input_bf16) {
      std::vector<__nv_bfloat16> state_bf16(cpu_state_.size());
      for (size_t k = 0; k < state_bf16.size(); ++k) state_bf16[k] = __float2bfloat16(cpu_state_[k]);
      CHECK_NVIDIA_CUDA_ERROR(
          cudaMemcpy(d_state, state_bf16.data(), state_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_state_ref, state_bf16.data(), state_bf16.size() * sizeof(__nv_bfloat16),
                                         cudaMemcpyHostToDevice));
    } else {
      CHECK_NVIDIA_CUDA_ERROR(
          cudaMemcpy(d_state, cpu_state_.data(), cpu_state_.size() * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_NVIDIA_CUDA_ERROR(
          cudaMemcpy(d_state_ref, cpu_state_.data(), cpu_state_.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(d_positions, positions_t.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(d_indices, batch.indices.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (input_bf16) {
      // Round the device input to bf16 in place: reinterpret the fp32 buffer
      // as bf16 and back so the kernel's bf16 loads see exactly the reference
      // input rounding. Simplest correct approach: round host-side and upload
      // as bf16-typed bytes.
      std::vector<__nv_bfloat16> in_bf16(static_cast<size_t>(T) * kRowDim);
      for (size_t k = 0; k < in_bf16.size(); ++k) {
        in_bf16[k] = __float2bfloat16(batch.kv_score[k]);
      }
      // Reuse d_input: it is large enough (bf16 is half the size).
      CHECK_NVIDIA_CUDA_ERROR(
          cudaMemcpy(d_input, in_bf16.data(), in_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      if (decode) {
        flash_c2_decode<__nv_bfloat16, 512>(d_state, d_input, d_latent, d_positions, d_indices, d_norm_weight, eps_,
                                            ring, T, stream);
      } else {
        flash_c2_prefill<__nv_bfloat16, 512>(d_state, d_input, d_latent, d_positions, d_indices, d_norm_weight, eps_,
                                             ring, T, stream);
        flash_c2_prefill<__nv_bfloat16, 512>(d_state_ref, d_input, d_latent_ref, d_positions, d_indices, d_norm_weight,
                                             eps_, ring, T, stream);
      }
    } else {
      if (decode) {
        flash_c2_decode<float, 512>(d_state, d_input, d_latent, d_positions, d_indices, d_norm_weight, eps_, ring, T,
                                    stream);
      } else {
        flash_c2_prefill<float, 512>(d_state, d_input, d_latent, d_positions, d_indices, d_norm_weight, eps_, ring, T,
                                     stream);
        flash_c2_prefill<float, 512>(d_state_ref, d_input, d_latent_ref, d_positions, d_indices, d_norm_weight, eps_,
                                     ring, T, stream);
      }
    }

    // CPU model: the finish (bf16 round + RMSNorm) is always fused now, for
    // decode and prefill alike.
    std::vector<__nv_bfloat16> ref_latent;
    ReferenceChunk(decode, input_bf16, ring, batch, norm_weight_, eps_, &cpu_state_, &ref_latent);

    std::vector<__nv_bfloat16> h_latent(static_cast<size_t>(T) * kHeadDim);
    std::vector<float> h_state(cpu_state_.size());
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(h_latent.data(), d_latent, h_latent.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    if (input_bf16) {
      // bf16 -> float widening is exact, so the float compare below is still
      // bitwise on the stored bf16 values.
      std::vector<__nv_bfloat16> h_state_bf16(h_state.size());
      CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(h_state_bf16.data(), d_state, h_state_bf16.size() * sizeof(__nv_bfloat16),
                                         cudaMemcpyDeviceToHost));
      for (size_t k = 0; k < h_state.size(); ++k) h_state[k] = __bfloat162float(h_state_bf16[k]);
    } else {
      CHECK_NVIDIA_CUDA_ERROR(
          cudaMemcpy(h_state.data(), d_state, h_state.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }

    // latent: the kernel's closed-form 2-way softmax (sglang c2.cuh's
    // recipe) differs from the double-precision torch-order reference by
    // fp32 ulps, so a bf16 ulp is allowed on rounding-boundary ties; the
    // bulk should still match bitwise.
    size_t exact = 0, total = 0;
    for (uint32_t i = 0; i < T; ++i) {
      if ((batch.positions[i] & 1) == 0) {
        // Even rows: contractually unwritten (c2.h), so every element must
        // still be the pre-fill sentinel.
        for (int64_t e = 0; e < kHeadDim; ++e) {
          const uint16_t s = *reinterpret_cast<const uint16_t*>(&h_latent[static_cast<size_t>(i) * kHeadDim + e]);
          ASSERT_EQ(kSentinelBits, s) << "even latent row " << i << " elem " << e << " was written";
        }
        continue;
      }
      for (int64_t e = 0; e < kHeadDim; ++e) {
        const uint16_t a = *reinterpret_cast<const uint16_t*>(&h_latent[static_cast<size_t>(i) * kHeadDim + e]);
        const uint16_t b = *reinterpret_cast<const uint16_t*>(&ref_latent[static_cast<size_t>(i) * kHeadDim + e]);
        if (a == b) {
          ++exact;
        } else {
          const float fa = __bfloat162float(h_latent[static_cast<size_t>(i) * kHeadDim + e]);
          const float fb = __bfloat162float(ref_latent[static_cast<size_t>(i) * kHeadDim + e]);
          ASSERT_LE(std::fabs(fa - fb), std::fabs(fb) * 0.02f + 1e-37f) << "row " << i << " elem " << e;
        }
        ++total;
      }
    }
    if (total > 0) {
      ASSERT_GE(static_cast<double>(exact) / total, 0.98) << "exact ratio " << exact << "/" << total;
    }

    // state: plain copies in the buffer dtype, must be bitwise identical.
    for (size_t k = 0; k < h_state.size(); ++k) {
      ASSERT_EQ(h_state[k], cpu_state_[k]) << "state elem " << k;
    }

    // Determinism (prefill only): second run bitwise identical on the odd rows
    // the kernel defines; even rows are sentinel in both by construction.
    if (!decode) {
      std::vector<__nv_bfloat16> h_latent_ref(h_latent.size());
      std::vector<float> h_state_ref(h_state.size());
      CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(h_latent_ref.data(), d_latent_ref, h_latent_ref.size() * sizeof(__nv_bfloat16),
                                         cudaMemcpyDeviceToHost));
      if (input_bf16) {
        std::vector<__nv_bfloat16> h_state_bf16_ref(h_state_ref.size());
        CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(h_state_bf16_ref.data(), d_state_ref,
                                           h_state_bf16_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < h_state_ref.size(); ++k) h_state_ref[k] = __bfloat162float(h_state_bf16_ref[k]);
      } else {
        CHECK_NVIDIA_CUDA_ERROR(
            cudaMemcpy(h_state_ref.data(), d_state_ref, h_state_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
      }
      for (uint32_t i = 0; i < T; ++i) {
        if ((batch.positions[i] & 1) == 0) continue;  // even rows: sentinel in both
        ASSERT_EQ(0, memcmp(&h_latent[static_cast<size_t>(i) * kHeadDim],
                            &h_latent_ref[static_cast<size_t>(i) * kHeadDim], kHeadDim * sizeof(__nv_bfloat16)))
            << "latent row " << i << " differs between the two runs";
      }
      ASSERT_EQ(0, memcmp(h_state.data(), h_state_ref.data(), h_state.size() * sizeof(float)));
    }

    cudaFree(d_input);
    cudaFree(d_state);
    cudaFree(d_state_ref);
    cudaFree(d_latent);
    cudaFree(d_latent_ref);
    cudaFree(d_norm_weight);
    cudaFree(d_positions);
    cudaFree(d_indices);
  }

  void InitWorld(uint32_t num_reqs, uint64_t seed, uint32_t ring = 2) {
    rng_.seed(seed);
    cpu_state_.assign(static_cast<size_t>(num_reqs) * ring * kRowDim, 0.0f);
    norm_weight_.resize(kHeadDim);
    std::uniform_real_distribution<float> dist(0.8f, 1.2f);
    for (auto& v : norm_weight_) v = __float2bfloat16(dist(rng_));
  }

  ChunkBatch MakeChunk(const std::vector<int64_t>& positions, const std::vector<int32_t>& indices) {
    ChunkBatch batch;
    batch.num_tokens = static_cast<uint32_t>(positions.size());
    batch.positions = positions;
    batch.indices = indices;
    batch.kv_score.resize(static_cast<size_t>(batch.num_tokens) * kRowDim);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (auto& v : batch.kv_score) v = dist(rng_);
    return batch;
  }

  std::mt19937 rng_;
  std::vector<float> cpu_state_;            // [R * ring][kRowDim]
  std::vector<__nv_bfloat16> norm_weight_;  // [kHeadDim] bf16
  static constexpr float eps_ = 1e-6f;
};

TEST_F(C2CompressTest, SingleChunkEvenLength) {
  InitWorld(1, 1);
  std::vector<int64_t> pos(10);
  std::vector<int32_t> req(10, 0);
  for (int i = 0; i < 10; ++i) pos[i] = i;
  RunChunk(false, MakeChunk(pos, req), 1);
  RunChunk(false, MakeChunk(pos, req), 1, 2, /*input_bf16=*/true);
}

TEST_F(C2CompressTest, ChunkedPrefillCrossBoundaryPartner) {
  InitWorld(1, 2);
  // Chunk 1 ends on an odd position; chunk 2 starts odd and must find its
  // partner (pos 8) in the state ring, not in the batch.
  std::vector<int64_t> pos1(9), pos2(12);
  std::vector<int32_t> req1(9, 0), req2(12, 0);
  for (int i = 0; i < 9; ++i) pos1[i] = i;
  for (int i = 0; i < 12; ++i) pos2[i] = 9 + i;
  RunChunk(false, MakeChunk(pos1, req1), 1);
  RunChunk(false, MakeChunk(pos2, req2), 1);
  RunChunk(false, MakeChunk(pos2, req2), 1, 2, /*input_bf16=*/true);
}

TEST_F(C2CompressTest, MultiRequestChunk) {
  InitWorld(3, 3);
  std::vector<int64_t> pos;
  std::vector<int32_t> req;
  for (int r = 0; r < 3; ++r) {
    const int len = (r == 0) ? 5 : (r == 1 ? 1 : 7);
    for (int j = 0; j < len; ++j) {
      pos.push_back(r * 100 + j);  // distinct position bases per request
      req.push_back(r);
    }
  }
  RunChunk(false, MakeChunk(pos, req), 3);
  std::vector<int64_t> pos2;
  std::vector<int32_t> req2;
  for (int r = 0; r < 3; ++r) {
    const int base = r * 100 + ((r == 0) ? 5 : (r == 1 ? 1 : 7));
    for (int j = 0; j < 6; ++j) {
      pos2.push_back(base + j);
      req2.push_back(r);
    }
  }
  RunChunk(false, MakeChunk(pos2, req2), 3, 2, /*input_bf16=*/true);
}

TEST_F(C2CompressTest, DecodeAfterPrefill) {
  InitWorld(2, 4);
  std::vector<int64_t> pos(9);
  std::vector<int32_t> req(9, 0);
  for (int i = 0; i < 9; ++i) pos[i] = i;
  RunChunk(false, MakeChunk(pos, req), 2);

  // Interleaved decode steps for both requests.
  for (int step = 0; step < 12; ++step) {
    std::vector<int64_t> dpos;
    std::vector<int32_t> dreq;
    dpos.push_back(9 + step);
    dreq.push_back(0);
    dpos.push_back(200 + step);
    dreq.push_back(1);
    RunChunk(true, MakeChunk(dpos, dreq), 2);
  }
  // A bf16 decode step.
  std::vector<int64_t> dpos{21, 212};
  std::vector<int32_t> dreq{0, 1};
  RunChunk(true, MakeChunk(dpos, dreq), 2, 2, /*input_bf16=*/true);
}

TEST_F(C2CompressTest, SingleTokenChunks) {
  InitWorld(1, 5);
  for (int i = 0; i < 7; ++i) {
    std::vector<int64_t> pos{i};
    std::vector<int32_t> req{0};
    RunChunk(false, MakeChunk(pos, req), 1);
  }
}

TEST_F(C2CompressTest, FuzzRandomChunks) {
  InitWorld(4, 6);
  std::uniform_int_distribution<int> len_dist(1, 13);
  std::vector<int64_t> cursor(4, 0);  // per-request next position
  for (int round = 0; round < 8; ++round) {
    std::vector<int64_t> pos;
    std::vector<int32_t> req;
    for (int r = 0; r < 4; ++r) {
      const int len = len_dist(rng_);
      for (int j = 0; j < len; ++j) {
        pos.push_back(cursor[r]++);
        req.push_back(r);
      }
    }
    RunChunk(false, MakeChunk(pos, req), 4, 2, /*input_bf16=*/(round % 2 == 1));
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// MTP / speculative: multi-token verify batches through the prefill entry,
// with a speculative ring (pow2 >= 2 + draft tokens) and rejection-style
// continuations that rewind into the middle of a parked draft window.
// ─────────────────────────────────────────────────────────────────────────────

TEST_F(C2CompressTest, MtpVerifyAndRejectOdd) {
  // 3 draft tokens -> ring = smallest pow2 >= 5 = 8.
  InitWorld(1, 7, /*ring=*/8);
  std::vector<int64_t> pos(20);
  std::vector<int32_t> req(20, 0);
  for (int i = 0; i < 20; ++i) pos[i] = i;
  RunChunk(false, MakeChunk(pos, req), 1, 8);

  std::vector<int64_t> vpos{20, 21, 22};
  std::vector<int32_t> vreq(3, 0);
  RunChunk(false, MakeChunk(vpos, vreq), 1, 8);

  // Rejection at 21: regenerate from 21 (odd). Partner 20 must come from the
  // ring, NOT from rejected draft 22's data.
  std::vector<int64_t> rpos{21, 22, 23};
  std::vector<int32_t> rreq(3, 0);
  RunChunk(false, MakeChunk(rpos, rreq), 1, 8);
}

TEST_F(C2CompressTest, MtpVerifyAndRejectEven) {
  InitWorld(2, 8, /*ring=*/4);  // 2 draft tokens -> ring = 4
  std::vector<int64_t> pos(10);
  std::vector<int32_t> req(10, 0);
  for (int i = 0; i < 10; ++i) pos[i] = i;
  RunChunk(false, MakeChunk(pos, req), 2, 4);

  std::vector<int64_t> vpos{10, 11, 100, 101};
  std::vector<int32_t> vreq{0, 0, 1, 1};
  RunChunk(false, MakeChunk(vpos, vreq), 2, 4);

  std::vector<int64_t> rpos{10, 11, 12, 101, 102};
  std::vector<int32_t> rreq{0, 0, 0, 1, 1};
  RunChunk(false, MakeChunk(rpos, rreq), 2, 4);

  for (int step = 0; step < 6; ++step) {
    std::vector<int64_t> dpos{13 + step, 103 + step};
    std::vector<int32_t> dreq{0, 1};
    RunChunk(true, MakeChunk(dpos, dreq), 2, 4);
  }
}

TEST_F(C2CompressTest, Ring8LongChunkThenContinuation) {
  InitWorld(1, 9, /*ring=*/8);
  std::vector<int64_t> pos(30);
  std::vector<int32_t> req(30, 0);
  for (int i = 0; i < 30; ++i) pos[i] = i;
  RunChunk(false, MakeChunk(pos, req), 1, 8);

  std::vector<int64_t> pos2{30};
  std::vector<int32_t> req2{0};
  RunChunk(false, MakeChunk(pos2, req2), 1, 8);
  std::vector<int64_t> pos3{31, 32, 33};
  std::vector<int32_t> req3(3, 0);
  RunChunk(false, MakeChunk(pos3, req3), 1, 8);
}

TEST_F(C2CompressTest, FuzzMtpVerifyRounds) {
  InitWorld(3, 10, /*ring=*/8);
  constexpr int kDraft = 3;  // ring 8 >= 2 + 3
  std::vector<int64_t> cursor{20, 15, 33};
  {
    std::vector<int64_t> pos;
    std::vector<int32_t> req;
    for (int r = 0; r < 3; ++r) {
      for (int64_t p = 0; p < cursor[r]; ++p) {
        pos.push_back(p);
        req.push_back(r);
      }
    }
    RunChunk(false, MakeChunk(pos, req), 3, 8);
  }
  std::uniform_int_distribution<int> reject_dist(0, kDraft);
  for (int round = 0; round < 6; ++round) {
    std::vector<int64_t> vpos;
    std::vector<int32_t> vreq;
    for (int r = 0; r < 3; ++r) {
      for (int j = 0; j < kDraft; ++j) {
        vpos.push_back(cursor[r] + j);
        vreq.push_back(r);
      }
    }
    RunChunk(false, MakeChunk(vpos, vreq), 3, 8);
    for (int r = 0; r < 3; ++r) {
      cursor[r] += kDraft - reject_dist(rng_);
    }
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Fused decode: pool + park + RMSNorm (the latent is the post-norm pre-RoPE
// value; the RoPE + store tail is c1.cu's flash_c1_rope_store)
// ─────────────────────────────────────────────────────────────────────────────

TEST_F(C2CompressTest, DecodeNormAfterPrefill) {
  InitWorld(1, 11);
  std::vector<int64_t> pos(9);
  std::vector<int32_t> idx(9, 0);
  for (int i = 0; i < 9; ++i) pos[i] = i;
  RunChunk(false, MakeChunk(pos, idx), 1);

  // Consecutive decode steps: even steps park, odd steps pool + norm. The
  // latent is the post-norm pre-RoPE value now (finish fused, like sglang's c2).
  for (int step = 0; step < 6; ++step) {
    std::vector<int64_t> dpos{9 + step};
    std::vector<int32_t> didx{0};
    RunChunk(true, MakeChunk(dpos, didx), 1);
  }
  RunChunk(true, MakeChunk({15}, {0}), 1, 2, /*input_bf16=*/true);
}

}  // namespace
}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
