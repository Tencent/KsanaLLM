/* Copyright 2026 Tencent Inc.  All rights reserved.

C++ gtest covering hygon (DCU) kernel_wrapper entry points. Companion to the
Python `tools/precision_check/` harness — exercises the same set of kernels
without requiring torch / pybind so the suite plugs straight into ctest.

Each TEST allocates fresh device buffers, copies in deterministic random
inputs, runs the kernel, copies back, computes a host fp32 reference, and
asserts max_abs / max_rel within dtype-specific tolerances.

Run as:
  LD_PRELOAD=/path/to/libpython3.10.so.1.0 ./bin/hygon_kernels_test
==============================================================================*/

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#include "csrc/kernels/hygon/layernorm/layernorm.h"
#include "device/hygon/hygon_device.h"
#include "kernels/hygon/aiter_moe_wrapper.h"
#include "kernels/hygon/dflash_context_kv.h"
#include "kernels/hygon/dflash_grouped_conv.h"
#include "kernels/hygon/dflash_selector.h"
#include "kernels/hygon/flash_attn_hygon_wrapper.h"
#include "kernels/hygon/kernel_wrapper.h"
#include "utils/attention_backend/hygon/hygon_flash_attention_backend.h"
#include "layers/hygon/test_dtype_helpers.h"
#include "test.h"

namespace ksana_llm {

namespace {

using ksana_llm::hygon_test::AbsTol;
using ksana_llm::hygon_test::Bf16BitsToFloat;
using ksana_llm::hygon_test::Compare;
using ksana_llm::hygon_test::DiffStats;
using ksana_llm::hygon_test::FillRandom;
using ksana_llm::hygon_test::FloatToBf16Bits;
using ksana_llm::hygon_test::FloatToHalfBits;
using ksana_llm::hygon_test::FromFloat;
using ksana_llm::hygon_test::HalfBitsToFloat;
using ksana_llm::hygon_test::RelTol;
using ksana_llm::hygon_test::ToFloat;

constexpr int kDev = DEVICE_TYPE_HYGON;

#define HIP_OK(stmt) ASSERT_EQ((stmt), hipSuccess)

// Skip a test at runtime if no DCU device is visible.
#define SKIP_IF_NO_DCU()                                       \
  do {                                                         \
    int _c = 0;                                                \
    GetDeviceCountT<kDev>(&_c);                                \
    if (_c <= 0) {                                             \
      GTEST_SKIP() << "no HYGON DCU device visible, skipping"; \
    }                                                          \
    SetDeviceT<kDev>(0);                                       \
  } while (0)

TEST(HygonKernelsTest, AiterLayerNormFailureReturnsStatus) {
  Status status;
  EXPECT_NO_THROW(status = InvokeLayerNorm<uint16_t>(nullptr, nullptr, nullptr, 1e-6f, 1, 1, nullptr, nullptr));
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_RUNTIME_FAILED);
  EXPECT_NE(status.GetMessage().find("AITER LayerNorm failed"), std::string::npos);
}

TEST(HygonKernelsTest, DFlashContextKvRejectsInvalidArguments) {
  EXPECT_EQ(InvokeDFlashPrepareContextK(nullptr, nullptr, nullptr, 1, 1, 2, 1e-6f, 10000.0f, nullptr),
            hipErrorInvalidValue);
  EXPECT_EQ(InvokeDFlashPrepareFusedContextK(nullptr, nullptr, nullptr, 1, 1, 2, 1e-6f, 10000.0f, nullptr),
            hipErrorInvalidValue);
  EXPECT_EQ(InvokeDFlashPrepareStackedContextK(nullptr, nullptr, nullptr, 1, 1, 1, 2, 1e-6f, 10000.0f, nullptr),
            hipErrorInvalidValue);
  EXPECT_EQ(InvokeDFlashScatterContextKv(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 2, 1, 2, nullptr),
            hipErrorInvalidValue);
  EXPECT_EQ(InvokeDFlashScatterFusedContextKv(nullptr, nullptr, nullptr, nullptr, 1, 1, 2, 1, 2, nullptr),
            hipErrorInvalidValue);
  EXPECT_EQ(InvokeDFlashScatterStackedContextKv(nullptr, 0, 1, nullptr, nullptr, nullptr, 1, 1, 2, 1, 2, nullptr),
            hipErrorInvalidValue);
}

// ---------------------------------------------------------------------------
// host references (fp32 accumulation everywhere)
// ---------------------------------------------------------------------------

template <typename T>
void RmsNormHost(const T* x, const T* w, T* out, int M, int N, float eps) {
  for (int i = 0; i < M; ++i) {
    float ss = 0.0f;
    for (int j = 0; j < N; ++j) {
      const float v = ToFloat<T>(x[i * N + j]);
      ss += v * v;
    }
    const float scale = 1.0f / std::sqrt(ss / N + eps);
    for (int j = 0; j < N; ++j) {
      const float v = ToFloat<T>(x[i * N + j]) * scale * ToFloat<T>(w[j]);
      out[i * N + j] = FromFloat<T>(v);
    }
  }
}

inline float SiluHost(float x) { return x / (1.0f + std::exp(-x)); }

template <typename T>
void SiluMulHost(const T* in, T* out, int M, int N) {
  // [M, 2N] -> [M, N]. gate first, then up.
  for (int i = 0; i < M; ++i) {
    const T* gate = in + static_cast<size_t>(i) * 2 * N;
    const T* up = gate + N;
    for (int j = 0; j < N; ++j) {
      const float g = ToFloat<T>(gate[j]);
      const float u = ToFloat<T>(up[j]);
      out[i * N + j] = FromFloat<T>(SiluHost(g) * u);
    }
  }
}

template <typename T>
void AddHost(const T* a, const T* b, T* out, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    out[i] = FromFloat<T>(ToFloat<T>(a[i]) + ToFloat<T>(b[i]));
  }
}

// (1, 0, 2) on shape [tp, h, w]: out[h_idx, t, w_off] = in[t, h_idx, w_off].
template <typename T>
void Permute102Host(const T* in, T* out, int tp, int h, int w) {
  for (int t = 0; t < tp; ++t) {
    for (int hi = 0; hi < h; ++hi) {
      for (int wo = 0; wo < w; ++wo) {
        out[(hi * tp + t) * w + wo] = in[(t * h + hi) * w + wo];
      }
    }
  }
}

std::vector<uint16_t> ShuffleAiterFp16WeightHost(const std::vector<uint16_t>& input, int64_t experts, int64_t n_dim,
                                                 int64_t k_dim, int stage) {
  constexpr int64_t n = 16;
  constexpr int64_t k = 8;
  constexpr int64_t inner_n = 64;
  constexpr int64_t inner_k = 32;
  constexpr int64_t block_n = 64;
  const int64_t block_k = stage == 1 ? 128 : 32;
  const std::vector<int64_t> old_shape = {
      experts, n_dim / block_n, block_n / inner_n, inner_n / n, n, k_dim / block_k, block_k / inner_k, inner_k / k, k};
  std::vector<uint16_t> output;
  output.reserve(input.size());

  // AITER asm_shuffle_weight_b8 uses permute(0,1,5,2,6,3,7,4,8).
  for (int64_t a0 = 0; a0 < old_shape[0]; ++a0) {
    for (int64_t a1 = 0; a1 < old_shape[1]; ++a1) {
      for (int64_t a5 = 0; a5 < old_shape[5]; ++a5) {
        for (int64_t a2 = 0; a2 < old_shape[2]; ++a2) {
          for (int64_t a6 = 0; a6 < old_shape[6]; ++a6) {
            for (int64_t a3 = 0; a3 < old_shape[3]; ++a3) {
              for (int64_t a7 = 0; a7 < old_shape[7]; ++a7) {
                for (int64_t a4 = 0; a4 < old_shape[4]; ++a4) {
                  for (int64_t a8 = 0; a8 < old_shape[8]; ++a8) {
                    const int64_t old_indices[] = {a0, a1, a2, a3, a4, a5, a6, a7, a8};
                    int64_t old_offset = 0;
                    for (int axis = 0; axis < 9; ++axis) {
                      old_offset = old_offset * old_shape[axis] + old_indices[axis];
                    }
                    output.push_back(input[old_offset]);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  return output;
}

}  // namespace

TEST(HygonKernelsTest, DFlashStackedContextKMatchesRmsNormAndNeoxRopeReference) {
  SKIP_IF_NO_DCU();
  constexpr size_t kTokens = 2;
  constexpr size_t kLayers = 2;
  constexpr size_t kHeads = 2;
  constexpr size_t kHeadDim = 8;
  constexpr float kEps = 1e-6f;
  constexpr float kTheta = 10000.0f;
  std::vector<hip_bfloat16> input(kTokens * kHeads * kHeadDim);
  std::vector<hip_bfloat16> weight(kLayers * kHeadDim);
  const std::vector<int64_t> positions{0, 3};
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = FromFloat<hip_bfloat16>((static_cast<int>(i % 13) - 6) / 8.0f);
  }
  for (size_t i = 0; i < weight.size(); ++i) {
    weight[i] = FromFloat<hip_bfloat16>(0.75f + 0.025f * i);
  }
  const size_t kv_width = kHeads * kHeadDim;
  const size_t layer_width = 2 * kv_width;
  std::vector<hip_bfloat16> fused(kTokens * kLayers * layer_width);
  for (size_t token = 0; token < kTokens; ++token) {
    for (size_t layer = 0; layer < kLayers; ++layer) {
      const size_t base = (token * kLayers + layer) * layer_width;
      for (size_t i = 0; i < kv_width; ++i) {
        fused[base + i] = FromFloat<hip_bfloat16>(ToFloat<hip_bfloat16>(input[token * kv_width + i]) +
                                                  static_cast<float>(layer) / 8.0f);
        fused[base + kv_width + i] = FromFloat<hip_bfloat16>(20.0f + token + layer + i / 16.0f);
      }
    }
  }
  std::vector<hip_bfloat16> expected = fused;
  for (size_t token = 0; token < kTokens; ++token) {
    for (size_t layer = 0; layer < kLayers; ++layer) {
      for (size_t head = 0; head < kHeads; ++head) {
        hip_bfloat16* values = expected.data() + (token * kLayers + layer) * layer_width + head * kHeadDim;
        float sum = 0.0f;
        for (size_t i = 0; i < kHeadDim; ++i) {
          const float value = ToFloat<hip_bfloat16>(values[i]);
          sum += value * value;
        }
        const float inverse_rms = 1.0f / std::sqrt(sum / kHeadDim + kEps);
        for (size_t i = 0; i < kHeadDim; ++i) {
          values[i] = FromFloat<hip_bfloat16>(ToFloat<hip_bfloat16>(values[i]) * inverse_rms *
                                              ToFloat<hip_bfloat16>(weight[layer * kHeadDim + i]));
        }
        for (size_t i = 0; i < kHeadDim / 2; ++i) {
          const float angle = positions[token] * std::pow(kTheta, -2.0f * i / kHeadDim);
          const float x = ToFloat<hip_bfloat16>(values[i]);
          const float y = ToFloat<hip_bfloat16>(values[i + kHeadDim / 2]);
          values[i] = FromFloat<hip_bfloat16>(x * std::cos(angle) - y * std::sin(angle));
          values[i + kHeadDim / 2] = FromFloat<hip_bfloat16>(y * std::cos(angle) + x * std::sin(angle));
        }
      }
    }
  }

  hip_bfloat16 *d_kv = nullptr, *d_weight = nullptr;
  int64_t* d_positions = nullptr;
  HIP_OK(hipMalloc(&d_kv, fused.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_weight, weight.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_positions, positions.size() * sizeof(int64_t)));
  HIP_OK(hipMemcpy(d_kv, fused.data(), fused.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_weight, weight.data(), weight.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_positions, positions.data(), positions.size() * sizeof(int64_t), hipMemcpyHostToDevice));
  HIP_OK(InvokeDFlashPrepareStackedContextK(d_kv, d_weight, d_positions, kTokens, kLayers, kHeads, kHeadDim, kEps,
                                            kTheta, nullptr));
  std::vector<hip_bfloat16> output(fused.size());
  HIP_OK(hipMemcpy(output.data(), d_kv, output.size() * sizeof(hip_bfloat16), hipMemcpyDeviceToHost));
  for (size_t i = 0; i < output.size(); ++i) {
    EXPECT_NEAR(ToFloat<hip_bfloat16>(output[i]), ToFloat<hip_bfloat16>(expected[i]), 2e-2f) << "index=" << i;
  }
  HIP_OK(hipFree(d_kv));
  HIP_OK(hipFree(d_weight));
  HIP_OK(hipFree(d_positions));
}

TEST(HygonKernelsTest, DFlashStackedContextKvScatterUsesPhysicalSlots) {
  SKIP_IF_NO_DCU();
  constexpr size_t kTokens = 2;
  constexpr size_t kLayers = 2;
  constexpr size_t kScatterLayer = 1;
  constexpr size_t kHeads = 2;
  constexpr size_t kHeadDim = 4;
  constexpr size_t kBlockSize = 4;
  constexpr size_t kBlocks = 2;
  constexpr size_t kPageElements = kBlockSize * kHeads * kHeadDim;
  constexpr size_t kBlockStrideElements = kPageElements + 13;
  const std::vector<int64_t> slots{5, 1};
  std::vector<hip_bfloat16> k(kTokens * kHeads * kHeadDim);
  std::vector<hip_bfloat16> v(k.size());
  for (size_t i = 0; i < k.size(); ++i) {
    k[i] = FromFloat<hip_bfloat16>(1.0f + i);
    v[i] = FromFloat<hip_bfloat16>(101.0f + i);
  }
  const size_t kv_width = kHeads * kHeadDim;
  const size_t layer_width = 2 * kv_width;
  std::vector<hip_bfloat16> fused(kTokens * kLayers * layer_width, FromFloat<hip_bfloat16>(-7.0f));
  for (size_t token = 0; token < kTokens; ++token) {
    const size_t layer_base = (token * kLayers + kScatterLayer) * layer_width;
    std::copy_n(k.data() + token * kv_width, kv_width, fused.data() + layer_base);
    std::copy_n(v.data() + token * kv_width, kv_width, fused.data() + layer_base + kv_width);
  }
  const size_t cache_elements = kBlocks * kBlockStrideElements;
  std::vector<hip_bfloat16> cache(cache_elements, FromFloat<hip_bfloat16>(-1.0f));
  hip_bfloat16 *d_kv = nullptr, *d_k_cache = nullptr, *d_v_cache = nullptr;
  int64_t* d_slots = nullptr;
  HIP_OK(hipMalloc(&d_kv, fused.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_k_cache, cache_elements * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_v_cache, cache_elements * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_slots, slots.size() * sizeof(int64_t)));
  HIP_OK(hipMemcpy(d_kv, fused.data(), fused.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_k_cache, cache.data(), cache.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_v_cache, cache.data(), cache.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_slots, slots.data(), slots.size() * sizeof(int64_t), hipMemcpyHostToDevice));
  HIP_OK(InvokeDFlashScatterStackedContextKv(d_kv, kScatterLayer, kLayers, d_k_cache, d_v_cache, d_slots, kTokens,
                                             kHeads, kHeadDim, kBlockSize, kBlockStrideElements, nullptr));
  std::vector<hip_bfloat16> k_cache(cache_elements), v_cache(cache_elements);
  HIP_OK(hipMemcpy(k_cache.data(), d_k_cache, cache_elements * sizeof(hip_bfloat16), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(v_cache.data(), d_v_cache, cache_elements * sizeof(hip_bfloat16), hipMemcpyDeviceToHost));
  for (size_t token = 0; token < kTokens; ++token) {
    for (size_t head = 0; head < kHeads; ++head) {
      for (size_t i = 0; i < kHeadDim; ++i) {
        const size_t source = (token * kHeads + head) * kHeadDim + i;
        const size_t block = static_cast<size_t>(slots[token]) / kBlockSize;
        const size_t offset = static_cast<size_t>(slots[token]) % kBlockSize;
        const size_t target = block * kBlockStrideElements + offset * kHeads * kHeadDim + head * kHeadDim + i;
        EXPECT_EQ(ToFloat<hip_bfloat16>(k_cache[target]), ToFloat<hip_bfloat16>(k[source]));
        EXPECT_EQ(ToFloat<hip_bfloat16>(v_cache[target]), ToFloat<hip_bfloat16>(v[source]));
      }
    }
  }
  // The padding between the two logical blocks must remain untouched.
  for (size_t i = kPageElements; i < kBlockStrideElements; ++i) {
    EXPECT_EQ(ToFloat<hip_bfloat16>(k_cache[i]), -1.0f);
    EXPECT_EQ(ToFloat<hip_bfloat16>(v_cache[i]), -1.0f);
  }
  HIP_OK(hipFree(d_kv));
  HIP_OK(hipFree(d_k_cache));
  HIP_OK(hipFree(d_v_cache));
  HIP_OK(hipFree(d_slots));
}

TEST(HygonKernelsTest, DFlashGroupedConvMatchesBlockLocalReference) {
  SKIP_IF_NO_DCU();
  constexpr int kTokens = 6;
  constexpr int kHidden = 32;
  constexpr int kBlock = 3;
  constexpr int kGroup = 8;
  constexpr int kTaps = 2;
  constexpr int kGroups = kHidden / kGroup;

  std::vector<hip_bfloat16> hidden(kTokens * kHidden);
  std::vector<hip_bfloat16> delta(kTokens * 2 * kTaps * kGroups);
  std::vector<hip_bfloat16> base(2 * kTaps * kHidden);
  for (size_t i = 0; i < hidden.size(); ++i) {
    hidden[i] = FromFloat<hip_bfloat16>((static_cast<int>(i % 17) - 8) / 16.0f);
  }
  for (size_t i = 0; i < delta.size(); ++i) {
    delta[i] = FromFloat<hip_bfloat16>((static_cast<int>(i % 7) - 3) / 64.0f);
  }
  for (size_t i = 0; i < base.size(); ++i) {
    base[i] = FromFloat<hip_bfloat16>((static_cast<int>(i % 11) - 5) / 32.0f);
  }

  hip_bfloat16 *d_hidden = nullptr, *d_delta = nullptr, *d_base = nullptr, *d_output = nullptr;
  HIP_OK(hipMalloc(&d_hidden, hidden.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_delta, delta.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_base, base.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_output, hidden.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMemcpy(d_hidden, hidden.data(), hidden.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_delta, delta.data(), delta.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_base, base.data(), base.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));

  for (int side = 0; side < 2; ++side) {
    ASSERT_EQ(InvokeDFlashGroupedConvBf16(d_hidden, d_delta, d_base, d_output, kTokens, kHidden, kBlock, kGroup, kTaps,
                                          side, nullptr),
              hipSuccess);
    std::vector<hip_bfloat16> output(hidden.size());
    HIP_OK(hipMemcpy(output.data(), d_output, output.size() * sizeof(hip_bfloat16), hipMemcpyDeviceToHost));
    for (int token = 0; token < kTokens; ++token) {
      for (int channel = 0; channel < kHidden; ++channel) {
        float expected = 0.0f;
        for (int tap = 0; tap < kTaps && tap <= token % kBlock; ++tap) {
          const int group = channel / kGroup;
          const size_t delta_offset = ((token * 2 + side) * kTaps + tap) * kGroups + group;
          const size_t base_offset = (side * kTaps + tap) * kHidden + channel;
          expected += ToFloat<hip_bfloat16>(hidden[(token - tap) * kHidden + channel]) *
                      (ToFloat<hip_bfloat16>(base[base_offset]) + ToFloat<hip_bfloat16>(delta[delta_offset]));
        }
        EXPECT_NEAR(ToFloat<hip_bfloat16>(output[token * kHidden + channel]), expected, 2e-2f)
            << "side=" << side << " token=" << token << " channel=" << channel;
      }
    }
  }

  HIP_OK(hipFree(d_hidden));
  HIP_OK(hipFree(d_delta));
  HIP_OK(hipFree(d_base));
  HIP_OK(hipFree(d_output));
}

TEST(HygonKernelsTest, DFlashSelectorMatchesLatticeAndPathReference) {
  SKIP_IF_NO_DCU();
  constexpr int kBatch = 2;
  constexpr int kSlots = 3;
  constexpr int kTopK = 3;
  constexpr int kRank = 4;
  constexpr int kVocab = 8;
  constexpr int kCandidates = kBatch * kSlots * kTopK;
  constexpr int kEdges = kBatch * kSlots * kTopK * kTopK;

  std::vector<hip_bfloat16> predecessor(kVocab * kRank);
  std::vector<hip_bfloat16> successor(kVocab * kRank);
  std::vector<hip_bfloat16> hidden(kBatch * kSlots * kRank);
  for (size_t i = 0; i < predecessor.size(); ++i) {
    predecessor[i] = FromFloat<hip_bfloat16>((static_cast<int>(i % 9) - 4) / 16.0f);
    successor[i] = FromFloat<hip_bfloat16>((static_cast<int>((i * 3) % 11) - 5) / 16.0f);
  }
  for (size_t i = 0; i < hidden.size(); ++i) {
    hidden[i] = FromFloat<hip_bfloat16>((static_cast<int>((i * 5) % 13) - 6) / 16.0f);
  }
  const std::vector<uint32_t> candidates = {
      1, 3, 5, 2, 4, 6, 0, 3, 7, 6, 2, 4, 5, 1, 7, 3, 0, 2,
  };
  const std::vector<uint32_t> anchors = {2, 5};
  std::vector<float> unary(kCandidates);
  for (int i = 0; i < kCandidates; ++i) unary[i] = (i % 7 - 3) * 0.125f;

  hip_bfloat16 *d_predecessor = nullptr, *d_successor = nullptr, *d_hidden = nullptr;
  uint32_t *d_candidates = nullptr, *d_anchors = nullptr, *d_tokens = nullptr;
  float *d_unary = nullptr, *d_scores = nullptr, *d_uniforms = nullptr;
  float *d_temperatures = nullptr, *d_q = nullptr;
  bool* d_greedy = nullptr;
  HIP_OK(hipMalloc(&d_predecessor, predecessor.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_successor, successor.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_hidden, hidden.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_candidates, candidates.size() * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&d_anchors, anchors.size() * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&d_unary, unary.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_scores, kEdges * sizeof(float)));
  HIP_OK(hipMalloc(&d_uniforms, kBatch * kSlots * sizeof(float)));
  HIP_OK(hipMalloc(&d_temperatures, kBatch * sizeof(float)));
  HIP_OK(hipMalloc(&d_greedy, kBatch * sizeof(bool)));
  HIP_OK(hipMalloc(&d_tokens, kBatch * kSlots * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&d_q, kCandidates * sizeof(float)));
  HIP_OK(
      hipMemcpy(d_predecessor, predecessor.data(), predecessor.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_successor, successor.data(), successor.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_hidden, hidden.data(), hidden.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_candidates, candidates.data(), candidates.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_anchors, anchors.data(), anchors.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_unary, unary.data(), unary.size() * sizeof(float), hipMemcpyHostToDevice));

  ASSERT_EQ(InvokeDFlashSelectorLatticeBf16(d_predecessor, d_successor, d_hidden, d_candidates, d_unary, d_anchors,
                                            d_scores, kBatch, kSlots, kTopK, kRank, kVocab, nullptr),
            hipSuccess);
  std::vector<float> scores(kEdges);
  HIP_OK(hipMemcpy(scores.data(), d_scores, scores.size() * sizeof(float), hipMemcpyDeviceToHost));
  for (int batch = 0; batch < kBatch; ++batch) {
    for (int slot = 0; slot < kSlots; ++slot) {
      for (int pred = 0; pred < kTopK; ++pred) {
        for (int candidate = 0; candidate < kTopK; ++candidate) {
          const int candidate_base = (batch * kSlots + slot) * kTopK;
          const uint32_t candidate_id = candidates[candidate_base + candidate];
          const uint32_t predecessor_id =
              slot == 0 ? anchors[batch] : candidates[((batch * kSlots + slot - 1) * kTopK) + pred];
          float expected = unary[candidate_base + candidate];
          for (int rank = 0; rank < kRank; ++rank) {
            expected += ToFloat<hip_bfloat16>(predecessor[predecessor_id * kRank + rank]) *
                        ToFloat<hip_bfloat16>(hidden[(batch * kSlots + slot) * kRank + rank]) *
                        ToFloat<hip_bfloat16>(successor[candidate_id * kRank + rank]);
          }
          const int edge = ((batch * kSlots + slot) * kTopK + pred) * kTopK + candidate;
          EXPECT_NEAR(scores[edge], expected, 1e-5f);
        }
      }
    }
  }

  const std::vector<float> uniforms = {0.1f, 0.7f, 0.4f, 0.8f, 0.2f, 0.6f};
  const std::vector<float> temperatures = {1.0f, 0.75f};
  const bool greedy[kBatch] = {true, false};
  HIP_OK(hipMemcpy(d_uniforms, uniforms.data(), uniforms.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_temperatures, temperatures.data(), temperatures.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_greedy, greedy, sizeof(greedy), hipMemcpyHostToDevice));
  ASSERT_EQ(InvokeDFlashSelectorWalk(d_scores, d_candidates, d_uniforms, d_temperatures, d_greedy, d_tokens, d_q,
                                     kBatch, kSlots, kTopK, nullptr),
            hipSuccess);
  std::vector<uint32_t> tokens(kBatch * kSlots);
  std::vector<float> q(kCandidates);
  HIP_OK(hipMemcpy(tokens.data(), d_tokens, tokens.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(q.data(), d_q, q.size() * sizeof(float), hipMemcpyDeviceToHost));
  for (int batch = 0; batch < kBatch; ++batch) {
    int previous = 0;
    for (int slot = 0; slot < kSlots; ++slot) {
      const int base = (batch * kSlots + slot) * kTopK;
      const int score_base = (base + previous) * kTopK;
      int selected = 0;
      if (greedy[batch]) {
        for (int candidate = 1; candidate < kTopK; ++candidate) {
          if (scores[score_base + candidate] > scores[score_base + selected]) selected = candidate;
        }
        for (int candidate = 0; candidate < kTopK; ++candidate) {
          EXPECT_FLOAT_EQ(q[base + candidate], candidate == selected ? 1.0f : 0.0f);
        }
      } else {
        float maximum = scores[score_base] / temperatures[batch];
        for (int candidate = 1; candidate < kTopK; ++candidate) {
          maximum = std::max(maximum, scores[score_base + candidate] / temperatures[batch]);
        }
        float denominator = 0.0f;
        for (int candidate = 0; candidate < kTopK; ++candidate) {
          denominator += std::exp(scores[score_base + candidate] / temperatures[batch] - maximum);
        }
        float cumulative = 0.0f;
        selected = kTopK - 1;
        for (int candidate = 0; candidate < kTopK; ++candidate) {
          const float probability =
              std::exp(scores[score_base + candidate] / temperatures[batch] - maximum) / denominator;
          EXPECT_NEAR(q[base + candidate], probability, 1e-6f);
          cumulative += probability;
          if (selected == kTopK - 1 && uniforms[batch * kSlots + slot] < cumulative) selected = candidate;
        }
      }
      EXPECT_EQ(tokens[batch * kSlots + slot], candidates[base + selected]);
      previous = selected;
    }
  }

  HIP_OK(hipFree(d_predecessor));
  HIP_OK(hipFree(d_successor));
  HIP_OK(hipFree(d_hidden));
  HIP_OK(hipFree(d_candidates));
  HIP_OK(hipFree(d_anchors));
  HIP_OK(hipFree(d_unary));
  HIP_OK(hipFree(d_scores));
  HIP_OK(hipFree(d_uniforms));
  HIP_OK(hipFree(d_temperatures));
  HIP_OK(hipFree(d_greedy));
  HIP_OK(hipFree(d_tokens));
  HIP_OK(hipFree(d_q));
}

TEST(HygonKernelsTest, DFlashLogitsTopKIsDeterministic) {
  SKIP_IF_NO_DCU();
  constexpr int kRows = 2;
  constexpr int kVocab = 7;
  constexpr int kTopK = 3;
  const std::vector<float> logits = {
      0.5f, 2.0f, -1.0f, 2.0f, 0.0f, 3.0f, 1.5f, -2.0f, 0.25f, 0.5f, 4.0f, 3.0f, 4.0f, 1.0f,
  };
  float *d_logits = nullptr, *d_values = nullptr;
  uint32_t* d_ids = nullptr;
  HIP_OK(hipMalloc(&d_logits, logits.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_values, kRows * kTopK * sizeof(float)));
  HIP_OK(hipMalloc(&d_ids, kRows * kTopK * sizeof(uint32_t)));
  HIP_OK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice));
  ASSERT_EQ(InvokeDFlashLogitsTopK(d_logits, d_values, d_ids, kRows, kVocab, kVocab, kTopK, nullptr), hipSuccess);
  std::vector<float> values(kRows * kTopK);
  std::vector<uint32_t> ids(kRows * kTopK);
  HIP_OK(hipMemcpy(values.data(), d_values, values.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(ids.data(), d_ids, ids.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
  EXPECT_EQ(ids, (std::vector<uint32_t>{5, 1, 3, 3, 5, 4}));
  EXPECT_EQ(values, (std::vector<float>{3.0f, 2.0f, 2.0f, 4.0f, 4.0f, 3.0f}));
  HIP_OK(hipFree(d_logits));
  HIP_OK(hipFree(d_values));
  HIP_OK(hipFree(d_ids));
}

TEST(HygonKernelsTest, DFlashLocalPackedTopKHandlesTilesTiesAndOffset) {
  SKIP_IF_NO_DCU();
  constexpr int kRows = 2;
  constexpr int kVocab = 9001;  // Cross the 8192-token tile boundary.
  constexpr int kTopK = 16;
  constexpr int kPackedStride = kTopK * 3;
  constexpr uint32_t kVocabOffset = 124160;
  std::vector<hip_bfloat16> logits(static_cast<size_t>(kRows) * kVocab);
  for (int row = 0; row < kRows; ++row) {
    for (int token = 0; token < kVocab; ++token) {
      logits[static_cast<size_t>(row) * kVocab + token] =
          FromFloat<hip_bfloat16>(static_cast<float>((token * 37 + row * 11) % 997) / 32.0f);
    }
    // Equal maxima in different tiles must prefer the smaller global token id.
    logits[static_cast<size_t>(row) * kVocab + 7] = FromFloat<hip_bfloat16>(100.0f);
    logits[static_cast<size_t>(row) * kVocab + 8200] = FromFloat<hip_bfloat16>(100.0f);
  }

  hip_bfloat16* d_logits = nullptr;
  uint16_t *d_packed = nullptr, *d_workspace = nullptr;
  const size_t workspace_words = GetDFlashLocalTopKWorkspaceWords(kRows, kVocab, kTopK);
  HIP_OK(hipMalloc(&d_logits, logits.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_packed, kRows * kPackedStride * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&d_workspace, workspace_words * sizeof(uint16_t)));
  HIP_OK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  ASSERT_EQ(InvokeDFlashLocalLogitsTopKPackedBf16(d_logits, d_packed, d_workspace, kRows, kVocab, kVocab, kPackedStride,
                                                  kTopK, kVocabOffset, kVocab, nullptr),
            hipSuccess);
  std::vector<uint16_t> packed(kRows * kPackedStride);
  HIP_OK(hipMemcpy(packed.data(), d_packed, packed.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
  const hip_bfloat16* packed_values = reinterpret_cast<const hip_bfloat16*>(packed.data());

  for (int row = 0; row < kRows; ++row) {
    std::vector<std::pair<float, uint32_t>> expected;
    expected.reserve(kVocab);
    for (int token = 0; token < kVocab; ++token) {
      expected.emplace_back(ToFloat<hip_bfloat16>(logits[static_cast<size_t>(row) * kVocab + token]),
                            kVocabOffset + static_cast<uint32_t>(token));
    }
    std::partial_sort(expected.begin(), expected.begin() + kTopK, expected.end(), [](const auto& lhs, const auto& rhs) {
      return lhs.first > rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
    });
    for (int rank = 0; rank < kTopK; ++rank) {
      const int index = row * kPackedStride + rank * 3;
      const uint32_t id = static_cast<uint32_t>(packed[index + 1]) | (static_cast<uint32_t>(packed[index + 2]) << 16);
      EXPECT_EQ(id, expected[rank].second);
      EXPECT_EQ(ToFloat<hip_bfloat16>(packed_values[index]), expected[rank].first);
    }
  }
  HIP_OK(hipFree(d_logits));
  HIP_OK(hipFree(d_packed));
  HIP_OK(hipFree(d_workspace));
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

template <typename T>
static void TestRmsNorm(int M, int N) {
  std::vector<T> h_x(static_cast<size_t>(M) * N);
  std::vector<T> h_w(N);
  std::vector<T> h_ref(static_cast<size_t>(M) * N);
  std::vector<T> h_out(static_cast<size_t>(M) * N);
  FillRandom<T>(h_x.data(), h_x.size(), -1.0f, 1.0f, 0xC0FFEEu + M * 31 + N);
  FillRandom<T>(h_w.data(), h_w.size(), 0.5f, 1.5f, 0xBADF00Du + N);
  RmsNormHost<T>(h_x.data(), h_w.data(), h_ref.data(), M, N, 1e-6f);

  T* d_x = nullptr;
  T* d_w = nullptr;
  T* d_out = nullptr;
  HIP_OK(hipMalloc(&d_x, h_x.size() * sizeof(T)));
  HIP_OK(hipMalloc(&d_w, h_w.size() * sizeof(T)));
  HIP_OK(hipMalloc(&d_out, h_out.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(T), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  ksana_llm::InvokeRMSNorm<T>(d_x, d_w, 1e-6f, M, N, d_out, stream);
  HIP_OK(hipStreamSynchronize(stream));

  HIP_OK(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(T), hipMemcpyDeviceToHost));

  const auto stats = Compare<T>(h_out.data(), h_ref.data(), h_out.size());
  EXPECT_LE(stats.max_abs, AbsTol<T>()) << "M=" << M << " N=" << N;
  EXPECT_LE(stats.max_rel, RelTol<T>()) << "M=" << M << " N=" << N;

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_x));
  HIP_OK(hipFree(d_w));
  HIP_OK(hipFree(d_out));
}

TEST(HygonKernelsTest, RmsNorm_fp32) {
  SKIP_IF_NO_DCU();
  TestRmsNorm<float>(8, 3584);
  TestRmsNorm<float>(2048, 3584);
}
TEST(HygonKernelsTest, RmsNorm_fp16) {
  SKIP_IF_NO_DCU();
  TestRmsNorm<uint16_t>(8, 3584);
  TestRmsNorm<uint16_t>(2048, 3584);
}
TEST(HygonKernelsTest, RmsNorm_bf16) {
  SKIP_IF_NO_DCU();
  TestRmsNorm<hip_bfloat16>(8, 3584);
  TestRmsNorm<hip_bfloat16>(2048, 3584);
}

TEST(HygonKernelsTest, QwenGdnGatedRmsNormBf16) {
  SKIP_IF_NO_DCU();
  constexpr int kTokens = 3;
  constexpr int kHeads = 16;
  constexpr int kHeadDim = 128;
  constexpr int kZStride = 6144;  // Packed QKVZ has a gap after the Z slice.
  constexpr float kEps = 1e-6f;
  const size_t count = static_cast<size_t>(kTokens) * kHeads * kHeadDim;
  std::vector<hip_bfloat16> core(count), z(static_cast<size_t>(kTokens) * kZStride), gamma(kHeadDim), expected(count),
      actual(count);
  FillRandom<hip_bfloat16>(core.data(), core.size(), -2.0f, 2.0f, 0x12ABu);
  FillRandom<hip_bfloat16>(z.data(), z.size(), -2.0f, 2.0f, 0x45CDu);
  FillRandom<hip_bfloat16>(gamma.data(), gamma.size(), 0.5f, 1.5f, 0x78EFu);
  for (int row = 0; row < kTokens * kHeads; ++row) {
    float sumsq = 0.0f;
    for (int col = 0; col < kHeadDim; ++col) {
      const float x = ToFloat<hip_bfloat16>(core[static_cast<size_t>(row) * kHeadDim + col]);
      sumsq += x * x;
    }
    const float rstd = 1.0f / std::sqrt(sumsq / kHeadDim + kEps);
    const size_t z_offset = static_cast<size_t>(row / kHeads) * kZStride + static_cast<size_t>(row % kHeads) * kHeadDim;
    for (int col = 0; col < kHeadDim; ++col) {
      const float x = ToFloat<hip_bfloat16>(core[static_cast<size_t>(row) * kHeadDim + col]);
      const float gate = ToFloat<hip_bfloat16>(z[z_offset + col]);
      const float weight = ToFloat<hip_bfloat16>(gamma[col]);
      expected[static_cast<size_t>(row) * kHeadDim + col] =
          FromFloat<hip_bfloat16>((x * rstd) * weight * SiluHost(gate));
    }
  }

  hip_bfloat16 *d_core = nullptr, *d_z = nullptr, *d_gamma = nullptr, *d_output = nullptr;
  HIP_OK(hipMalloc(&d_core, core.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_z, z.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_gamma, gamma.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_output, actual.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMemcpy(d_core, core.data(), core.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_z, z.data(), z.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_gamma, gamma.data(), gamma.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  llm_kernels::hygon::InvokeQwenGdnGatedRMSNormBf16(d_output, d_core, d_z, d_gamma, kEps, kTokens, kHeads, kZStride,
                                                    stream);
  HIP_OK(hipStreamSynchronize(stream));
  HIP_OK(hipMemcpy(actual.data(), d_output, actual.size() * sizeof(hip_bfloat16), hipMemcpyDeviceToHost));
  const auto stats = Compare<hip_bfloat16>(actual.data(), expected.data(), actual.size());
  EXPECT_LE(stats.max_abs, 0.02f);
  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_core));
  HIP_OK(hipFree(d_z));
  HIP_OK(hipFree(d_gamma));
  HIP_OK(hipFree(d_output));
}

// ---------------------------------------------------------------------------
// SiluMul (fused [gate|up] -> silu(gate)*up)
// ---------------------------------------------------------------------------

template <typename T>
static void TestSiluMul(int M, int N) {
  const size_t in_n = static_cast<size_t>(M) * 2 * N;
  const size_t out_n = static_cast<size_t>(M) * N;
  std::vector<T> h_in(in_n);
  std::vector<T> h_ref(out_n);
  std::vector<T> h_out(out_n);
  FillRandom<T>(h_in.data(), in_n, -2.0f, 2.0f, 0xBADBEEFu + M + N);
  SiluMulHost<T>(h_in.data(), h_ref.data(), M, N);

  T* d_in = nullptr;
  T* d_out = nullptr;
  HIP_OK(hipMalloc(&d_in, in_n * sizeof(T)));
  HIP_OK(hipMalloc(&d_out, out_n * sizeof(T)));
  HIP_OK(hipMemcpy(d_in, h_in.data(), in_n * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  // kernel_wrapper takes input full width 2N and divides internally.
  ksana_llm::InvokeRowBasedGatedActivation<ksana_llm::SiluActivation, T>(d_in, M, 2 * N, d_out, stream);
  HIP_OK(hipStreamSynchronize(stream));

  HIP_OK(hipMemcpy(h_out.data(), d_out, out_n * sizeof(T), hipMemcpyDeviceToHost));

  const auto stats = Compare<T>(h_out.data(), h_ref.data(), out_n);
  EXPECT_LE(stats.max_abs, AbsTol<T>()) << "M=" << M << " N=" << N;
  EXPECT_LE(stats.max_rel, RelTol<T>()) << "M=" << M << " N=" << N;

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_in));
  HIP_OK(hipFree(d_out));
}

TEST(HygonKernelsTest, SiluMul_fp32) {
  SKIP_IF_NO_DCU();
  TestSiluMul<float>(8, 18944);
}
TEST(HygonKernelsTest, SiluMul_fp16) {
  SKIP_IF_NO_DCU();
  TestSiluMul<uint16_t>(1, 18944);
  TestSiluMul<uint16_t>(2048, 11008);
}
TEST(HygonKernelsTest, SiluMul_bf16) {
  SKIP_IF_NO_DCU();
  TestSiluMul<hip_bfloat16>(1, 18944);
  TestSiluMul<hip_bfloat16>(2048, 11008);
}

// ---------------------------------------------------------------------------
// AddResidual: out = a + b
// ---------------------------------------------------------------------------

template <typename T>
static void TestAddResidual(int M, int N) {
  const size_t n = static_cast<size_t>(M) * N;
  std::vector<T> h_a(n), h_b(n), h_ref(n), h_out(n);
  FillRandom<T>(h_a.data(), n, -1.0f, 1.0f, 0xDECAFu + M);
  FillRandom<T>(h_b.data(), n, -1.0f, 1.0f, 0xFADEDu + N);
  AddHost<T>(h_a.data(), h_b.data(), h_ref.data(), n);

  T *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
  HIP_OK(hipMalloc(&d_a, n * sizeof(T)));
  HIP_OK(hipMalloc(&d_b, n * sizeof(T)));
  HIP_OK(hipMalloc(&d_out, n * sizeof(T)));
  HIP_OK(hipMemcpy(d_a, h_a.data(), n * sizeof(T), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_b, h_b.data(), n * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  ksana_llm::InvokeAddBiasResidual<T>(d_a, d_b, /*bias=*/nullptr, M, N, d_out, stream);
  HIP_OK(hipStreamSynchronize(stream));

  HIP_OK(hipMemcpy(h_out.data(), d_out, n * sizeof(T), hipMemcpyDeviceToHost));
  const auto stats = Compare<T>(h_out.data(), h_ref.data(), n);
  EXPECT_LE(stats.max_abs, AbsTol<T>()) << "M=" << M << " N=" << N;
  EXPECT_LE(stats.max_rel, RelTol<T>()) << "M=" << M << " N=" << N;

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_a));
  HIP_OK(hipFree(d_b));
  HIP_OK(hipFree(d_out));
}

TEST(HygonKernelsTest, AddResidual_fp32) {
  SKIP_IF_NO_DCU();
  TestAddResidual<float>(2048, 3584);
}
TEST(HygonKernelsTest, AddResidual_fp16) {
  SKIP_IF_NO_DCU();
  TestAddResidual<uint16_t>(2048, 3584);
}
TEST(HygonKernelsTest, AddResidual_bf16) {
  SKIP_IF_NO_DCU();
  TestAddResidual<hip_bfloat16>(2048, 3584);
}

// ---------------------------------------------------------------------------
// FusedAddRMSNorm: residual = input + residual; input = RMSNorm(residual).
// ---------------------------------------------------------------------------

template <typename T>
static void TestFusedAddRMSNorm(int M, int N) {
  constexpr float kEps = 1e-6f;
  const size_t count = static_cast<size_t>(M) * N;
  std::vector<T> h_input(count), h_residual(count), h_weight(N);
  std::vector<T> h_residual_ref(count), h_output_ref(count), h_residual_out(count), h_output(count);
  FillRandom<T>(h_input.data(), count, -1.0f, 1.0f, 0xADD0u + M);
  FillRandom<T>(h_residual.data(), count, -1.0f, 1.0f, 0xADD1u + N);
  FillRandom<T>(h_weight.data(), N, 0.5f, 1.5f, 0xADD2u + N);
  AddHost<T>(h_input.data(), h_residual.data(), h_residual_ref.data(), count);
  RmsNormHost<T>(h_residual_ref.data(), h_weight.data(), h_output_ref.data(), M, N, kEps);

  T *d_input = nullptr, *d_residual = nullptr, *d_weight = nullptr;
  HIP_OK(hipMalloc(&d_input, count * sizeof(T)));
  HIP_OK(hipMalloc(&d_residual, count * sizeof(T)));
  HIP_OK(hipMalloc(&d_weight, static_cast<size_t>(N) * sizeof(T)));
  HIP_OK(hipMemcpy(d_input, h_input.data(), count * sizeof(T), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_residual, h_residual.data(), count * sizeof(T), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_weight, h_weight.data(), static_cast<size_t>(N) * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  InvokeFusedAddRMSNorm<T>(d_input, d_residual, d_weight, kEps, M, N, d_input, stream);
  HIP_OK(hipStreamSynchronize(stream));

  HIP_OK(hipMemcpy(h_output.data(), d_input, count * sizeof(T), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(h_residual_out.data(), d_residual, count * sizeof(T), hipMemcpyDeviceToHost));
  EXPECT_EQ(0, std::memcmp(h_residual_out.data(), h_residual_ref.data(), count * sizeof(T)))
      << "residual mismatch for M=" << M << " N=" << N;
  const auto stats = Compare<T>(h_output.data(), h_output_ref.data(), count);
  EXPECT_LE(stats.max_abs, AbsTol<T>()) << "M=" << M << " N=" << N;
  EXPECT_LE(stats.max_rel, RelTol<T>()) << "M=" << M << " N=" << N;

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_input));
  HIP_OK(hipFree(d_residual));
  HIP_OK(hipFree(d_weight));
}

TEST(HygonKernelsTest, FusedAddRMSNorm_fp16) {
  SKIP_IF_NO_DCU();
  TestFusedAddRMSNorm<uint16_t>(17, 2048);
  TestFusedAddRMSNorm<uint16_t>(3, 3584);
}

TEST(HygonKernelsTest, FusedAddRMSNorm_bf16) {
  SKIP_IF_NO_DCU();
  TestFusedAddRMSNorm<hip_bfloat16>(17, 2048);
  TestFusedAddRMSNorm<hip_bfloat16>(3, 3584);
}

// ---------------------------------------------------------------------------
// Permute (1,0,2): bit-exact shuffle.
// ---------------------------------------------------------------------------

template <typename T>
static void TestPermute102(int tp, int h, int w, DataType dtype) {
  const size_t n = static_cast<size_t>(tp) * h * w;
  std::vector<T> h_in(n), h_ref(n), h_out(n);
  FillRandom<T>(h_in.data(), n, -1.0f, 1.0f, 0xFEEDFACEu + tp * 100 + h + w);
  Permute102Host<T>(h_in.data(), h_ref.data(), tp, h, w);

  T *d_in = nullptr, *d_out = nullptr;
  HIP_OK(hipMalloc(&d_in, n * sizeof(T)));
  HIP_OK(hipMalloc(&d_out, n * sizeof(T)));
  HIP_OK(hipMemcpy(d_in, h_in.data(), n * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  ksana_llm::InvokePermute102(d_in, d_out, tp, h, w, dtype, stream);
  HIP_OK(hipStreamSynchronize(stream));

  HIP_OK(hipMemcpy(h_out.data(), d_out, n * sizeof(T), hipMemcpyDeviceToHost));
  // Permute is a pure shuffle — must be bit-exact.
  EXPECT_EQ(0, std::memcmp(h_out.data(), h_ref.data(), n * sizeof(T))) << "tp=" << tp << " h=" << h << " w=" << w;

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_in));
  HIP_OK(hipFree(d_out));
}

TEST(HygonKernelsTest, Permute102_fp16) {
  SKIP_IF_NO_DCU();
  TestPermute102<uint16_t>(2, 64, 1792, TYPE_FP16);
  TestPermute102<uint16_t>(2, 2048, 1792, TYPE_FP16);
}
TEST(HygonKernelsTest, Permute102_bf16) {
  SKIP_IF_NO_DCU();
  TestPermute102<hip_bfloat16>(4, 64, 896, TYPE_BF16);
}

// ---------------------------------------------------------------------------
// EmbeddingLookup: bit-exact gather.
// ---------------------------------------------------------------------------

template <typename T>
static void TestEmbedding(int bs, int hidden, int vocab) {
  std::vector<int32_t> h_ids(bs);
  std::mt19937 rng(0xFADEDu + bs + hidden + vocab);
  std::uniform_int_distribution<int32_t> id_dist(0, vocab - 1);
  for (int i = 0; i < bs; ++i) h_ids[i] = id_dist(rng);

  std::vector<T> h_emb(static_cast<size_t>(vocab) * hidden);
  FillRandom<T>(h_emb.data(), h_emb.size(), -1.0f, 1.0f, 0xFADEEu + vocab);

  std::vector<T> h_ref(static_cast<size_t>(bs) * hidden);
  for (int i = 0; i < bs; ++i) {
    std::memcpy(&h_ref[i * hidden], &h_emb[h_ids[i] * hidden], hidden * sizeof(T));
  }

  int32_t* d_ids = nullptr;
  T* d_emb = nullptr;
  T* d_out = nullptr;
  HIP_OK(hipMalloc(&d_ids, bs * sizeof(int32_t)));
  HIP_OK(hipMalloc(&d_emb, h_emb.size() * sizeof(T)));
  HIP_OK(hipMalloc(&d_out, h_ref.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d_ids, h_ids.data(), bs * sizeof(int32_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  ksana_llm::LookupEmbedding<T>(d_ids, /*ids_offsets=*/nullptr, /*prefix_offsets=*/nullptr, d_emb,
                                /*pos=*/nullptr, /*steps=*/nullptr, d_out, /*use_emb_scale=*/false,
                                /*emb_scale=*/1.0f, vocab, hidden, bs, /*vocab_id=*/0, stream);
  HIP_OK(hipStreamSynchronize(stream));

  std::vector<T> h_out(h_ref.size());
  HIP_OK(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(T), hipMemcpyDeviceToHost));
  EXPECT_EQ(0, std::memcmp(h_out.data(), h_ref.data(), h_out.size() * sizeof(T)))
      << "bs=" << bs << " hidden=" << hidden << " vocab=" << vocab;

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_ids));
  HIP_OK(hipFree(d_emb));
  HIP_OK(hipFree(d_out));
}

TEST(HygonKernelsTest, Embedding_fp16) {
  SKIP_IF_NO_DCU();
  TestEmbedding<uint16_t>(8, 3584, 4096);
  TestEmbedding<uint16_t>(64, 3584, 152064);
}
TEST(HygonKernelsTest, Embedding_bf16) {
  SKIP_IF_NO_DCU();
  TestEmbedding<hip_bfloat16>(8, 3584, 4096);
  TestEmbedding<hip_bfloat16>(64, 3584, 152064);
}

// ---------------------------------------------------------------------------
// ArgMax over last dim (fp32 path is what the sampler actually uses).
// ---------------------------------------------------------------------------

TEST(HygonKernelsTest, ArgMax_fp32) {
  SKIP_IF_NO_DCU();
  for (int bs : {1, 8, 64}) {
    const int vocab = 152064;
    std::vector<float> h_x(static_cast<size_t>(bs) * vocab);
    FillRandom<float>(h_x.data(), h_x.size(), -1.0f, 1.0f, 0xCAFEBABEu + bs);

    std::vector<uint32_t> h_ref(bs);
    for (int b = 0; b < bs; ++b) {
      const float* row = h_x.data() + static_cast<size_t>(b) * vocab;
      uint32_t best = 0;
      float best_v = row[0];
      for (int v = 1; v < vocab; ++v) {
        if (row[v] > best_v) {
          best_v = row[v];
          best = static_cast<uint32_t>(v);
        }
      }
      h_ref[b] = best;
    }

    float* d_x = nullptr;
    uint32_t* d_out = nullptr;
    HIP_OK(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_out, bs * sizeof(uint32_t)));
    HIP_OK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));

    hipStream_t stream;
    HIP_OK(hipStreamCreate(&stream));
    ksana_llm::InvokeArgMax<float>(d_x, bs, vocab, d_out, stream);
    HIP_OK(hipStreamSynchronize(stream));

    std::vector<uint32_t> h_out(bs);
    HIP_OK(hipMemcpy(h_out.data(), d_out, bs * sizeof(uint32_t), hipMemcpyDeviceToHost));
    for (int b = 0; b < bs; ++b) {
      EXPECT_EQ(h_out[b], h_ref[b]) << "bs=" << bs << " b=" << b;
    }

    HIP_OK(hipStreamDestroy(stream));
    HIP_OK(hipFree(d_x));
    HIP_OK(hipFree(d_out));
  }
}

TEST(HygonKernelsTest, ArgMax_multiblock_bf16) {
  SKIP_IF_NO_DCU();
  constexpr int bs = 8;
  constexpr int vocab = 248320;
  std::vector<hip_bfloat16> h_x(static_cast<size_t>(bs) * vocab);
  FillRandom<hip_bfloat16>(h_x.data(), h_x.size(), -1.0f, 1.0f, 0xA26B4F16u);

  // Exercise deterministic tie-breaking across different stage-1 blocks.
  for (int b = 0; b < bs; ++b) {
    h_x[static_cast<size_t>(b) * vocab + 17] = FromFloat<hip_bfloat16>(2.0f);
    h_x[static_cast<size_t>(b) * vocab + 200003] = FromFloat<hip_bfloat16>(2.0f);
  }

  hip_bfloat16* d_x = nullptr;
  uint32_t* d_out = nullptr;
  void* workspace = nullptr;
  HIP_OK(hipMalloc(&d_x, h_x.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&d_out, bs * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&workspace, GetArgMaxWorkspaceSize(bs)));
  HIP_OK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  InvokeArgMax<hip_bfloat16>(d_x, bs, vocab, d_out, stream, workspace);
  HIP_OK(hipStreamSynchronize(stream));

  std::vector<uint32_t> h_out(bs);
  HIP_OK(hipMemcpy(h_out.data(), d_out, bs * sizeof(uint32_t), hipMemcpyDeviceToHost));
  for (int b = 0; b < bs; ++b) {
    EXPECT_EQ(h_out[b], 17u) << "b=" << b;
  }

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(workspace));
  HIP_OK(hipFree(d_out));
  HIP_OK(hipFree(d_x));
}

TEST(HygonKernelsTest, AiterAsmMoeFp16WeightShuffle) {
  SKIP_IF_NO_DCU();
  constexpr int64_t experts = 1;
  constexpr int64_t hidden = 128;
  constexpr int64_t inter = 64;
  const size_t element_num = static_cast<size_t>(experts * hidden * inter);
  std::vector<uint16_t> h_w1(element_num);
  std::vector<uint16_t> h_w2(element_num);
  for (size_t index = 0; index < element_num; ++index) {
    h_w1[index] = static_cast<uint16_t>(index);
    h_w2[index] = static_cast<uint16_t>(element_num - index);
  }
  const auto h_w1_ref = ShuffleAiterFp16WeightHost(h_w1, experts, inter, hidden, /*stage=*/1);
  const auto h_w2_ref = ShuffleAiterFp16WeightHost(h_w2, experts, hidden, inter, /*stage=*/2);

  uint16_t* d_w1 = nullptr;
  uint16_t* d_w2 = nullptr;
  HIP_OK(hipMalloc(&d_w1, element_num * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&d_w2, element_num * sizeof(uint16_t)));
  HIP_OK(hipMemcpy(d_w1, h_w1.data(), element_num * sizeof(uint16_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_w2, h_w2.data(), element_num * sizeof(uint16_t), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  std::string error;
  ASSERT_TRUE(ShuffleAiterAsmGptMoeWeightsFp16(d_w1, d_w2, hidden, inter, experts, /*device_rank=*/0, stream, &error))
      << error;

  std::vector<uint16_t> h_w1_out(element_num);
  std::vector<uint16_t> h_w2_out(element_num);
  HIP_OK(hipMemcpy(h_w1_out.data(), d_w1, element_num * sizeof(uint16_t), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(h_w2_out.data(), d_w2, element_num * sizeof(uint16_t), hipMemcpyDeviceToHost));
  EXPECT_EQ(h_w1_out, h_w1_ref);
  EXPECT_EQ(h_w2_out, h_w2_ref);

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_w1));
  HIP_OK(hipFree(d_w2));
}

TEST(HygonKernelsTest, ComputeDasPagedViewBlocksClampsAndRejectsZeroPage) {
  int64_t view_blocks = -1;
  EXPECT_FALSE(ComputeDasPagedViewBlocks(10, 64, 8, 128, "test", nullptr));
  EXPECT_FALSE(ComputeDasPagedViewBlocks(0, 64, 8, 128, "test", &view_blocks));
  EXPECT_FALSE(ComputeDasPagedViewBlocks(-1, 64, 8, 128, "test", &view_blocks));
  EXPECT_FALSE(ComputeDasPagedViewBlocks(10, 0, 8, 128, "test", &view_blocks));
  EXPECT_FALSE(ComputeDasPagedViewBlocks(10, 64, 0, 128, "test", &view_blocks));
  EXPECT_FALSE(ComputeDasPagedViewBlocks(10, 64, 8, 0, "test", &view_blocks));
  // Intermediate block_size * num_kv_heads > INT32_MAX must not overflow or succeed.
  EXPECT_FALSE(ComputeDasPagedViewBlocks(4, 65536, 65536, 128, "test", &view_blocks));
  // per_block_elems > INT32_MAX yields max_view_blocks == 0 and must fail rather than build a 0-page view.
  EXPECT_FALSE(ComputeDasPagedViewBlocks(4, 64, 262144, 256, "test", &view_blocks));

  ASSERT_TRUE(ComputeDasPagedViewBlocks(1000, 64, 8, 128, "test", &view_blocks));
  EXPECT_EQ(view_blocks, 1000);

  ASSERT_TRUE(ComputeDasPagedViewBlocks(40000, 64, 8, 128, "test", &view_blocks));
  EXPECT_EQ(view_blocks, 32767);
  EXPECT_LE(view_blocks * static_cast<int64_t>(64) * 8 * 128, INT32_MAX);
}

TEST(HygonKernelsTest, DasPagedWrappersRejectZeroPageAndExecuteClampedKv) {
  SKIP_IF_NO_DCU();
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  ASSERT_NE(backend, nullptr);
  backend->Initialize();

  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));

  constexpr int32_t kBatch = 1;
  constexpr int32_t kNumHeads = 4;
  constexpr int32_t kHeadSize256 = 256;
  constexpr int32_t kHeadSize128 = 128;
  constexpr int32_t kBlockSize = 64;
  uint16_t* d_buf = nullptr;
  int32_t* d_i32 = nullptr;
  HIP_OK(hipMalloc(&d_buf, static_cast<size_t>(kBatch) * kNumHeads * kHeadSize256 * sizeof(uint16_t)));
  HIP_OK(hipMemsetAsync(d_buf, 0, static_cast<size_t>(kBatch) * kNumHeads * kHeadSize256 * sizeof(uint16_t), stream));
  HIP_OK(hipMalloc(&d_i32, 4 * sizeof(int32_t)));
  HIP_OK(hipMemsetAsync(d_i32, 0, 4 * sizeof(int32_t), stream));
  HIP_OK(hipStreamSynchronize(stream));

  // Verify every paged KV wrapper falls back (returns false) when per_block_elems > INT32_MAX.
  constexpr int32_t kTooManyKvHeads = 262144;  // 64 * 262144 * 128 = 2^31 > INT32_MAX
  if (ReserveDasPagedBlockQScratch(kBatch, kNumHeads, kHeadSize128, 0, stream)) {
    EXPECT_FALSE(InvokeDasPagedBlockAttention(d_buf, kNumHeads * kHeadSize128, d_buf, d_buf, d_buf, d_i32, d_i32,
                                              kBatch, kBatch, 1, kBlockSize, kNumHeads, kTooManyKvHeads, kHeadSize128,
                                              4, kBlockSize, 1, 0.1f, false, HygonAttnDtype::kBf16,
                                              HygonKvCacheDtype::kActivation, 0, stream, -1));
  }
  EXPECT_FALSE(InvokeDasPagedKvContiguousVarlenFwd(
      d_buf, kNumHeads * kHeadSize128, d_buf, d_buf, d_buf, d_i32, d_i32, d_i32, kBatch, kBatch, 1, kNumHeads,
      kTooManyKvHeads, kHeadSize128, 1, kBlockSize, 4, kBlockSize, 1, 0.1f, true, false, HygonAttnDtype::kBf16,
      HygonKvCacheDtype::kActivation, 0, stream, -1));
  if (PrewarmDasPagedAttention(kNumHeads, 4, kHeadSize256, HygonKvCacheDtype::kActivation, 0, stream)) {
    EXPECT_FALSE(InvokeDasPagedAttention(d_buf, kNumHeads * kHeadSize256, d_buf, d_buf, d_buf, d_i32, d_i32, kBatch,
                                         kBlockSize, kNumHeads, kTooManyKvHeads, kHeadSize256, 4, kBlockSize, 1, 0.1f,
                                         false, HygonAttnDtype::kBf16, HygonKvCacheDtype::kActivation, 0, stream, -1));
  }
  EXPECT_FALSE(InvokeDasHgPrefixPrefillVarlenFwd(d_buf, kNumHeads * kHeadSize128, d_buf, d_buf, d_buf, d_i32, d_i32,
                                                 d_i32, kBatch, kBatch, kNumHeads, kTooManyKvHeads, kHeadSize128, 1,
                                                 kBlockSize, 4, kBlockSize, 1, 0.1f, true, HygonAttnDtype::kBf16, 0,
                                                 stream, -1));
  EXPECT_FALSE(InvokeDasMhaVarlenFwd(d_buf, kNumHeads * kHeadSize128, d_buf, d_buf, d_buf, d_i32, d_i32, d_i32, kBatch,
                                     kBatch, kNumHeads, kTooManyKvHeads, kHeadSize128, 1, kBlockSize, 4, kBlockSize, 1,
                                     0.1f, true, HygonAttnDtype::kBf16, 0, stream, -1));
  EXPECT_FALSE(InvokeDasMhaFwdKvcache(d_buf, kNumHeads * kHeadSize128, d_buf, d_buf, d_buf, d_i32, d_i32, kBatch,
                                      kBlockSize, kNumHeads, kTooManyKvHeads, kHeadSize128, 4, kBlockSize, 1, 0.1f,
                                      false, HygonAttnDtype::kBf16, 0, stream, -1));
  EXPECT_FALSE(InvokeDasMhaFwdKvcache(d_buf, kNumHeads * kHeadSize128, nullptr, d_buf, d_buf, d_i32, d_i32, kBatch,
                                      kBlockSize, kNumHeads, 4, kHeadSize128, 4, kBlockSize, 1, 0.1f, false,
                                      HygonAttnDtype::kBf16, 0, stream, -1));

  // If DAS is loaded and sufficient VRAM is free, verify InvokeDasPagedAttention and
  // InvokeDasMhaFwdKvcache succeed with clamped view (> INT32_MAX elements) while reading blocks >= view_kv_blocks.
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  if (backend->UseDas() && hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess && free_bytes >= (12ULL << 30)) {
    constexpr int32_t kKvHeads = 4;
    constexpr int32_t kQHeads = 8;
    constexpr int32_t kHeadSize = 256;
    constexpr int32_t kRealBlocks = 33000;  // 33000 * 64 * 4 * 256 = 2,162,688,000 > INT32_MAX
    constexpr int32_t kTailBlock = 32900;   // Strictly >= view_kv_blocks (32767)
    const size_t blk_elems = static_cast<size_t>(kBlockSize) * kKvHeads * kHeadSize;
    const size_t kv_elems = static_cast<size_t>(kRealBlocks) * blk_elems;
    uint16_t* d_k = nullptr;
    uint16_t* d_v = nullptr;
    uint16_t* d_q = nullptr;
    uint16_t* d_o = nullptr;
    uint16_t* d_o_ref = nullptr;
    int32_t* d_seq = nullptr;
    int32_t* d_bt = nullptr;
    int32_t* d_bt_ref = nullptr;
    HIP_OK(hipMalloc(&d_k, kv_elems * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&d_v, kv_elems * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&d_q, kQHeads * kHeadSize * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&d_o, kQHeads * kHeadSize * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&d_o_ref, kQHeads * kHeadSize * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&d_seq, sizeof(int32_t)));
    HIP_OK(hipMalloc(&d_bt, sizeof(int32_t)));
    HIP_OK(hipMalloc(&d_bt_ref, sizeof(int32_t)));

    std::vector<uint16_t> h_q(kQHeads * kHeadSize, FloatToBf16Bits(1.0f));
    std::vector<uint16_t> h_k_blk(blk_elems, FloatToBf16Bits(1.0f));
    std::vector<uint16_t> h_v_blk(blk_elems, FloatToBf16Bits(2.0f));
    HIP_OK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_k, h_k_blk.data(), blk_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_v, h_v_blk.data(), blk_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_k + static_cast<size_t>(kTailBlock) * blk_elems, h_k_blk.data(), blk_elems * sizeof(uint16_t),
                     hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_v + static_cast<size_t>(kTailBlock) * blk_elems, h_v_blk.data(), blk_elems * sizeof(uint16_t),
                     hipMemcpyHostToDevice));
    const int32_t h_seq = kBlockSize;
    const int32_t h_bt_tail = kTailBlock;
    const int32_t h_bt_zero = 0;
    HIP_OK(hipMemcpy(d_seq, &h_seq, sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_bt, &h_bt_tail, sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_bt_ref, &h_bt_zero, sizeof(int32_t), hipMemcpyHostToDevice));

    if (PrewarmDasPagedAttention(kQHeads, kKvHeads, kHeadSize, HygonKvCacheDtype::kActivation, 0, stream)) {
      EXPECT_TRUE(InvokeDasPagedAttention(d_q, kQHeads * kHeadSize, d_k, d_v, d_o, d_seq, d_bt, kBatch, kBlockSize,
                                          kQHeads, kKvHeads, kHeadSize, kRealBlocks, kBlockSize, 1, 0.1f, false,
                                          HygonAttnDtype::kBf16, HygonKvCacheDtype::kActivation, 0, stream, -1));
      EXPECT_TRUE(InvokeDasPagedAttention(d_q, kQHeads * kHeadSize, d_k, d_v, d_o_ref, d_seq, d_bt_ref, kBatch,
                                          kBlockSize, kQHeads, kKvHeads, kHeadSize, 1, kBlockSize, 1, 0.1f, false,
                                          HygonAttnDtype::kBf16, HygonKvCacheDtype::kActivation, 0, stream, -1));
      HIP_OK(hipStreamSynchronize(stream));
      std::vector<uint16_t> h_o(kQHeads * kHeadSize);
      std::vector<uint16_t> h_o_ref(kQHeads * kHeadSize);
      HIP_OK(hipMemcpy(h_o.data(), d_o, h_o.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(h_o_ref.data(), d_o_ref, h_o_ref.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
      EXPECT_EQ(h_o, h_o_ref);
    }

    EXPECT_TRUE(InvokeDasMhaFwdKvcache(d_q, kQHeads * kHeadSize, d_k, d_v, d_o, d_seq, d_bt, kBatch, kBlockSize,
                                       kQHeads, kKvHeads, kHeadSize, kRealBlocks, kBlockSize, 1, 0.1f, false,
                                       HygonAttnDtype::kBf16, 0, stream, -1));
    EXPECT_TRUE(InvokeDasMhaFwdKvcache(d_q, kQHeads * kHeadSize, d_k, d_v, d_o_ref, d_seq, d_bt_ref, kBatch, kBlockSize,
                                       kQHeads, kKvHeads, kHeadSize, 1, kBlockSize, 1, 0.1f, false,
                                       HygonAttnDtype::kBf16, 0, stream, -1));
    HIP_OK(hipStreamSynchronize(stream));
    std::vector<uint16_t> h_o_mha(kQHeads * kHeadSize);
    std::vector<uint16_t> h_o_mha_ref(kQHeads * kHeadSize);
    HIP_OK(hipMemcpy(h_o_mha.data(), d_o, h_o_mha.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(h_o_mha_ref.data(), d_o_ref, h_o_mha_ref.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    EXPECT_EQ(h_o_mha, h_o_mha_ref);

    HIP_OK(hipFree(d_bt_ref));
    HIP_OK(hipFree(d_bt));
    HIP_OK(hipFree(d_seq));
    HIP_OK(hipFree(d_o_ref));
    HIP_OK(hipFree(d_o));
    HIP_OK(hipFree(d_q));
    HIP_OK(hipFree(d_v));
    HIP_OK(hipFree(d_k));
  }

  HIP_OK(hipFree(d_i32));
  HIP_OK(hipFree(d_buf));
  HIP_OK(hipStreamDestroy(stream));
}

}  // namespace ksana_llm
