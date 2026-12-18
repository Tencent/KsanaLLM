/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Correctness test for the fused QSA indexer-prep kernels
// (3rdparty/LLM_kernels/.../qwen4_exp_qsa/qsa_indexer.cu).
//
// Differential, not golden-file: the reference is recomputed here from the
// eager SGLang chain the kernels replace, step by step --
//
//   q_prep     : split -> GemmaRMSNorm(index q) -> MRoPE(index q)
//                -> raw token-K store -> RoPE-coordinate store
//   k_compress : group mean -> GemmaRMSNorm -> MRoPE(group-start position)
//                -> compressed-cache store
//
// so a kernel that drops a step (a missing 1+w, a missing per-op rounding,
// the wrong RoPE pairing) disagrees with the reference by far more than the
// one-ulp slack the fp32 sum-of-squares layout can account for.
//
// The sum of squares is the only place the reference mirrors the kernel: the
// eager gemma_rmsnorm and the kernel both use flashinfer's partial layout
// (thread t sums [8t, 8t+8), xor butterfly over 32 lanes), and reproducing it
// keeps the comparison at "identical, or one bf16 ulp where FMA contraction
// differs".

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_qsa/qsa_indexer.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

// ---------------------------------------------------------------------------
// Deterministic inputs
// ---------------------------------------------------------------------------
class Rng {
 public:
  explicit Rng(uint32_t seed) : state_(seed) {}
  uint32_t Next() {
    state_ = state_ * 1664525u + 1013904223u;
    return state_;
  }
  // Uniform in [-0.5, 0.5): exactly representable in bf16, so input rounding
  // never muddies the comparison.
  float NextFloat() { return static_cast<float>(Next() >> 8) * (1.0f / 16777216.0f) - 0.5f; }
  int32_t NextInt(int32_t lo, int32_t hi) {
    return lo + static_cast<int32_t>(Next() % static_cast<uint32_t>(hi - lo + 1));
  }

 private:
  uint32_t state_;
};

// ---------------------------------------------------------------------------
// bf16 helpers. The kernels round with CUDA's __float2bfloat16 (round to
// nearest even); the reference must round identically at every eager-op
// boundary, otherwise the comparison measures the rounding mode, not the math.
// ---------------------------------------------------------------------------
uint16_t F32ToBf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;  // round to nearest, ties to even
  return static_cast<uint16_t>(u >> 16);
}

float Bf16ToF32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Round through bf16 and back, as a storage-dtype op boundary does.
float RoundToBf16(float f) { return Bf16ToF32(F32ToBf16(f)); }

// ULP distance between two bf16 encodings (same-sign finite values; bf16 keeps
// the fp32 sign-magnitude ordering).
int Bf16UlpDistance(uint16_t a, uint16_t b) {
  const int sa = (a >> 15) & 1, sb = (b >> 15) & 1;
  if (sa != sb) {
    return (a & 0x7FFFu) == 0 && (b & 0x7FFFu) == 0 ? 0 : 1 << 20;  // +-0 are equal
  }
  return std::abs(static_cast<int>(a & 0x7FFFu) - static_cast<int>(b & 0x7FFFu));
}

// ---------------------------------------------------------------------------
// Reference math
// ---------------------------------------------------------------------------
// flashinfer RMSNormKernel partial layout: lane t accumulates elements
// [8t, 8t+8) sequentially, inactive lanes contribute 0, then an xor butterfly
// over the 32 lanes (offsets 16, 8, 4, 2, 1).
float ReferenceSumOfSquares(const std::vector<float>& x) {
  const int n = static_cast<int>(x.size());
  float lane[32] = {0};
  for (int t = 0; t < n / 8; ++t) {
    float ss = 0.0f;
    for (int j = 0; j < 8; ++j) {
      const float f = x[t * 8 + j];
      ss += f * f;
    }
    lane[t] = ss;
  }
  for (int off = 16; off > 0; off /= 2) {
    float next[32];
    for (int t = 0; t < 32; ++t) {
      next[t] = lane[t] + lane[t ^ off];
    }
    std::copy(next, next + 32, lane);
  }
  return lane[0];
}

// out = round(x * rsqrt(mean(x^2) + eps) * (1 + w)) -- one rounding, like the
// eager sgl_kernel gemma_rmsnorm.
std::vector<float> ReferenceGemmaNorm(const std::vector<float>& x, const std::vector<float>& w, float eps) {
  const int n = static_cast<int>(x.size());
  std::vector<float> out(n);
  const float ss = ReferenceSumOfSquares(x);
  const float nf = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  for (int i = 0; i < n; ++i) {
    out[i] = RoundToBf16(x[i] * nf * (1.0f + w[i]));
  }
  return out;
}

// NeoX pairing: pairs (d, d + half), each elementary mul/add rounded to the
// storage dtype, exactly like PyTorch's per-op rounding on 2-byte tensors.
// `cache` is the [positions, rotary_dim] row for this token; dims at and beyond
// rotary_dim pass through untouched.
std::vector<float> ReferenceRopeNeox(const std::vector<float>& x, const float* cache_row, int rotary_dim) {
  const int n = static_cast<int>(x.size());
  const int half = rotary_dim / 2;
  std::vector<float> out(n);
  for (int d = 0; d < n; ++d) {
    if (d >= rotary_dim) {
      out[d] = x[d];
    } else if (d < half) {
      const int p = d + half;
      const float c = RoundToBf16(cache_row[d]);
      const float s = RoundToBf16(cache_row[half + d]);
      out[d] = RoundToBf16(RoundToBf16(x[d] * c) - RoundToBf16(x[p] * s));
    } else {
      const int p = d - half;
      const float c = RoundToBf16(cache_row[p]);
      const float s = RoundToBf16(cache_row[half + p]);
      out[d] = RoundToBf16(RoundToBf16(x[d] * c) + RoundToBf16(x[p] * s));
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Device plumbing
// ---------------------------------------------------------------------------
class TestStream {
 public:
  TestStream() {
    const cudaError_t rc = cudaStreamCreate(&stream_);
    KLLM_CHECK_WITH_INFO(rc == cudaSuccess, std::string("stream create failed: ") + cudaGetErrorString(rc));
  }
  ~TestStream() { cudaStreamDestroy(stream_); }
  cudaStream_t get() const { return stream_; }

 private:
  cudaStream_t stream_{};
};

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t count) { Reset(count); }
  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void Reset(size_t count) {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
    count_ = count;
    if (count > 0) {
      KLLM_CHECK_WITH_INFO(cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)) == cudaSuccess,
                           "cudaMalloc failed");
      KLLM_CHECK_WITH_INFO(cudaMemset(ptr_, 0, count * sizeof(T)) == cudaSuccess, "cudaMemset failed");
    }
  }
  void Upload(const std::vector<T>& host) {
    KLLM_CHECK_WITH_INFO(cudaMemcpy(ptr_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice) ==
                             cudaSuccess,
                         "upload failed");
  }
  std::vector<T> Download() const {
    std::vector<T> host(count_);
    if (count_ > 0) {
      KLLM_CHECK_WITH_INFO(cudaMemcpy(host.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess,
                           "download failed");
    }
    return host;
  }

  // Typed, so the launchers' (const) T* parameters take it without a cast at
  // every call site.
  T* ptr() const { return ptr_; }
  size_t count() const { return count_; }

 private:
  T* ptr_{nullptr};
  size_t count_{0};
};

// ---------------------------------------------------------------------------
// Comparison: identical, or one bf16 ulp (FMA contraction in the sum of
// squares). Anything further apart fails with the first offender.
// ---------------------------------------------------------------------------
void ExpectBf16Equal(const char* what, const std::vector<uint16_t>& got, const std::vector<uint16_t>& want,
                     const char* shape) {
  ASSERT_EQ(got.size(), want.size()) << what << ": element count";
  size_t one_ulp = 0, exact = 0;
  char first[256] = {0};
  std::vector<size_t> bad;
  for (size_t i = 0; i < got.size(); ++i) {
    const int dist = Bf16UlpDistance(got[i], want[i]);
    if (dist == 0) {
      ++exact;
    } else if (dist == 1) {
      ++one_ulp;
    } else {
      if (bad.size() < 10) {
        bad.push_back(i);
      }
      if (first[0] == '\0') {
        std::snprintf(first, sizeof(first), "first at index %zu: got %g want %g", i, Bf16ToF32(got[i]),
                      Bf16ToF32(want[i]));
      }
    }
  }
  if (first[0] != '\0') {
    std::string idx_list;
    for (const size_t i : bad) {
      idx_list += " " + std::to_string(i) + "(g" + std::to_string(Bf16ToF32(got[i])) + ",w" +
                  std::to_string(Bf16ToF32(want[i])) + ")";
    }
    std::printf("  mismatched idx: %s\n", idx_list.c_str());
    std::string hex;
    for (size_t i = 0; i < 6 && i < got.size(); ++i) {
      char buf[32];
      std::snprintf(buf, sizeof(buf), " [%zu] %04x/%04x", i, got[i], want[i]);
      hex += buf;
    }
    std::printf("  got/want hex:%s\n", hex.c_str());
  }
  EXPECT_EQ(first[0], '\0') << what << " (" << shape << "): " << first << " [" << exact << "/" << got.size()
                            << " exact, " << one_ulp << " within 1 ulp]";
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------
struct Geometry {
  int tokens = 5;
  int num_q_heads = 4;
  int q_heads_padded = 8;  // two padded heads: zero-fill path
  int head_dim = 128;
  int rotary_dim = 64;  // Qwen4-Exp: 0.25 * head_dim
  int slots = 64;
  int positions_capacity = 128;
  int ratio = 4;
  int groups = 3;
  int compressed_slots = 16;
  float eps = 1e-6f;
};

class QsaIndexerTest : public ::testing::Test {
 protected:
  // PROBE: rotary_dim=2 isolates the norm path (dims >= 2 pass through).
 protected:
  void SetUp() override {
    // cos/sin cache in sglang's layout: [positions, rotary_dim] fp32 with
    // cos in the first half and sin in the second.
    const int half = geo_.rotary_dim / 2;
    cos_sin_.assign(static_cast<size_t>(geo_.positions_capacity) * geo_.rotary_dim, 0.0f);
    for (int p = 0; p < geo_.positions_capacity; ++p) {
      for (int i = 0; i < half; ++i) {
        const double inv = std::pow(1e7, -2.0 * i / geo_.rotary_dim);
        cos_sin_[static_cast<size_t>(p) * geo_.rotary_dim + i] = static_cast<float>(std::cos(p * inv));
        cos_sin_[static_cast<size_t>(p) * geo_.rotary_dim + half + i] = static_cast<float>(std::sin(p * inv));
      }
    }
    axis_map_.assign(half, 0);  // text-only: every pair reads axis 0
    weight_bf16_.resize(geo_.head_dim);
    weight_f32_.resize(geo_.head_dim);
  }

  // The norm weight is storage-dtype (bf16) per the kernel contract -- the
  // kernel reads it as T. Keep the bf16 form for upload and the float
  // expansion for the reference.
  void FillWeight(Rng& rng) {
    for (int i = 0; i < geo_.head_dim; ++i) {
      weight_bf16_[i] = F32ToBf16(1.0f + rng.NextFloat());  // 1 + w in [1, 2)
      weight_f32_[i] = Bf16ToF32(weight_bf16_[i]);
    }
  }

  Geometry geo_;
  std::vector<float> cos_sin_;
  std::vector<int32_t> axis_map_;
  std::vector<uint16_t> weight_bf16_;
  std::vector<float> weight_f32_;
};

// ---------------------------------------------------------------------------
// launch_qsa_index_q_prep
// ---------------------------------------------------------------------------
TEST_F(QsaIndexerTest, IndexQPrep) {
  Rng rng(0x51A00021u);
  const int tokens = geo_.tokens;
  const int hd = geo_.head_dim;
  const int qk_cols = (geo_.num_q_heads + 1) * hd;

  // Inputs: qk rows (q heads then the token-K head), norm weight, positions.
  std::vector<uint16_t> qk(static_cast<size_t>(tokens) * qk_cols);
  for (auto& v : qk) {
    v = F32ToBf16(rng.NextFloat());
  }
  FillWeight(rng);
  std::vector<int64_t> positions(tokens);
  std::vector<int64_t> cache_loc(tokens);
  std::vector<int32_t> slots_taken;
  for (int t = 0; t < tokens; ++t) {
    positions[t] = 3 + t;
    cache_loc[t] = rng.NextInt(1, geo_.slots - 1);
    slots_taken.push_back(static_cast<int32_t>(cache_loc[t]));
  }

  // Sentinels make the untouched-slot checks meaningful.
  const std::vector<uint16_t> key_state_sentinel(static_cast<size_t>(geo_.slots) * hd, F32ToBf16(-9.0f));
  const std::vector<int64_t> rope_pos_sentinel(static_cast<size_t>(geo_.slots) * 3, -1);
  const std::vector<uint16_t> q_out_sentinel(static_cast<size_t>(tokens) * geo_.q_heads_padded * hd, F32ToBf16(-9.0f));

  TestStream stream;
  DeviceBuffer<uint16_t> d_qk(qk.size()), d_q_out(q_out_sentinel.size());
  DeviceBuffer<uint16_t> d_weight(hd);
  DeviceBuffer<float> d_cos_sin(cos_sin_.size());
  DeviceBuffer<int32_t> d_axis(axis_map_.size());
  DeviceBuffer<int64_t> d_positions(positions.size()), d_cache_loc(cache_loc.size());
  DeviceBuffer<uint16_t> d_key_state(key_state_sentinel.size());
  DeviceBuffer<int64_t> d_rope_pos(rope_pos_sentinel.size());

  d_qk.Upload(qk);
  d_q_out.Upload(q_out_sentinel);
  d_weight.Upload(weight_bf16_);
  d_cos_sin.Upload(cos_sin_);
  d_axis.Upload(axis_map_);
  d_positions.Upload(positions);
  d_cache_loc.Upload(cache_loc);
  d_key_state.Upload(key_state_sentinel);
  d_rope_pos.Upload(rope_pos_sentinel);

  llm_kernels::nvidia::qsa::launch_qsa_index_q_prep(
      d_qk.ptr(), d_q_out.ptr(), d_weight.ptr(), d_cos_sin.ptr(), d_axis.ptr(), d_positions.ptr(),
      /*positions_stride=*/tokens, /*num_axes=*/1, d_cache_loc.ptr(), d_key_state.ptr(), d_rope_pos.ptr(), tokens,
      geo_.num_q_heads, geo_.q_heads_padded, hd, geo_.rotary_dim, geo_.eps, /*is_neox=*/true, /*dtype_is_bf16=*/true,
      /*use_pdl=*/false, stream.get());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess) << cudaGetErrorString(cudaGetLastError());

  // --- reference -----------------------------------------------------------
  // q_out layout is [token, q_heads_padded, head_dim]: real heads get
  // norm+rope of the corresponding qk slice, padded heads stay zero.
  std::vector<uint16_t> want_q_out(q_out_sentinel.size(), F32ToBf16(0.0f));
  for (int t = 0; t < tokens; ++t) {
    std::vector<float> x(hd);
    for (int h = 0; h < geo_.num_q_heads; ++h) {
      const size_t base = static_cast<size_t>(t) * qk_cols + static_cast<size_t>(h) * hd;
      for (int i = 0; i < hd; ++i) {
        x[i] = Bf16ToF32(qk[base + i]);
      }
      const std::vector<float> normed = ReferenceGemmaNorm(x, weight_f32_, geo_.eps);
      const std::vector<float> rotated =
          ReferenceRopeNeox(normed, cos_sin_.data() + static_cast<size_t>(positions[t]) * geo_.rotary_dim,
                            geo_.rotary_dim);
      const size_t out_base = (static_cast<size_t>(t) * geo_.q_heads_padded + h) * hd;
      for (int i = 0; i < hd; ++i) {
        want_q_out[out_base + i] = F32ToBf16(rotated[i]);
      }
    }
  }
  ExpectBf16Equal("IndexQPrep.q_out", d_q_out.Download(), want_q_out, "[tokens, q_heads_padded, head_dim]");

  // --- raw token-K store: rows [tokens, (n+1)*hd), last head -----------------
  const std::vector<uint16_t> got_key = d_key_state.Download();
  std::vector<uint16_t> want_key = key_state_sentinel;
  for (int t = 0; t < tokens; ++t) {
    const size_t src = static_cast<size_t>(t) * qk_cols + static_cast<size_t>(geo_.num_q_heads) * hd;
    const size_t dst = static_cast<size_t>(cache_loc[t]) * hd;
    for (int i = 0; i < hd; ++i) {
      want_key[dst + i] = qk[src + i];  // verbatim: the raw K is not normed
    }
  }
  ExpectBf16Equal("IndexQPrep.key_state_buffer", got_key, want_key, "[slots, head_dim]");

  // --- RoPE coordinates: [pos, pos, pos] for a single-axis (text) position ---
  const std::vector<int64_t> got_rope = d_rope_pos.Download();
  std::vector<int64_t> want_rope = rope_pos_sentinel;
  for (int t = 0; t < tokens; ++t) {
    for (int a = 0; a < 3; ++a) {
      want_rope[static_cast<size_t>(cache_loc[t]) * 3 + a] = positions[t];
    }
  }
  ASSERT_EQ(got_rope.size(), want_rope.size());
  for (size_t i = 0; i < got_rope.size(); ++i) {
    ASSERT_EQ(got_rope[i], want_rope[i]) << "IndexQPrep.rope_position_buffer at " << i;
  }
}

// ---------------------------------------------------------------------------
// launch_qsa_index_k_compress
// ---------------------------------------------------------------------------
TEST_F(QsaIndexerTest, IndexKCompress) {
  Rng rng(0x51A00022u);
  const int hd = geo_.head_dim;

  FillWeight(rng);

  // Raw-K ring: slots [1, slots) hold bf16 values, slot 0 is the reserved sink
  // and stays untouched.
  std::vector<uint16_t> key_state(static_cast<size_t>(geo_.slots) * hd);
  for (auto& v : key_state) {
    v = F32ToBf16(rng.NextFloat());
  }
  std::vector<int64_t> rope_pos(static_cast<size_t>(geo_.slots) * 3, -1);
  std::vector<int32_t> group_locs(static_cast<size_t>(geo_.groups) * geo_.ratio);
  std::vector<int32_t> write_locs(geo_.groups);
  for (int g = 0; g < geo_.groups; ++g) {
    for (int r = 0; r < geo_.ratio; ++r) {
      group_locs[static_cast<size_t>(g) * geo_.ratio + r] = rng.NextInt(1, geo_.slots - 1);
    }
    write_locs[g] = rng.NextInt(1, geo_.compressed_slots - 1);
    // Group-start RoPE coordinates: text-only, so all three axes agree.
    const int64_t p = 11 + g;
    for (int a = 0; a < 3; ++a) {
      rope_pos[static_cast<size_t>(group_locs[static_cast<size_t>(g) * geo_.ratio]) * 3 + a] = p;
    }
  }

  const std::vector<uint16_t> comp_sentinel(static_cast<size_t>(geo_.compressed_slots) * hd, F32ToBf16(-9.0f));

  TestStream stream;
  DeviceBuffer<uint16_t> d_key_state(key_state.size());
  DeviceBuffer<int32_t> d_group_locs(group_locs.size()), d_write_locs(write_locs.size());
  DeviceBuffer<int64_t> d_rope_pos(rope_pos.size());
  DeviceBuffer<float> d_cos_sin(cos_sin_.size());
  DeviceBuffer<int32_t> d_axis(axis_map_.size());
  DeviceBuffer<uint16_t> d_weight(hd);
  DeviceBuffer<uint16_t> d_comp(comp_sentinel.size());

  d_key_state.Upload(key_state);
  d_group_locs.Upload(group_locs);
  d_write_locs.Upload(write_locs);
  d_rope_pos.Upload(rope_pos);
  d_cos_sin.Upload(cos_sin_);
  d_axis.Upload(axis_map_);
  d_weight.Upload(weight_bf16_);
  d_comp.Upload(comp_sentinel);

  llm_kernels::nvidia::qsa::launch_qsa_index_k_compress(
      d_key_state.ptr(), d_group_locs.ptr(), d_rope_pos.ptr(), d_cos_sin.ptr(), d_axis.ptr(), d_weight.ptr(),
      d_write_locs.ptr(), d_comp.ptr(), geo_.groups, geo_.ratio, hd, geo_.rotary_dim, geo_.eps, /*is_neox=*/true,
      /*dtype_is_bf16=*/true, /*use_pdl=*/false, stream.get());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess) << cudaGetErrorString(cudaGetLastError());

  // --- reference: fp32 sequential mean -> one rounding -> norm -> rope ------
  std::vector<uint16_t> want_comp = comp_sentinel;
  for (int g = 0; g < geo_.groups; ++g) {
    std::vector<float> mean(hd, 0.0f);
    for (int i = 0; i < hd; ++i) {
      float acc = 0.0f;
      for (int r = 0; r < geo_.ratio; ++r) {
        const int32_t loc = group_locs[static_cast<size_t>(g) * geo_.ratio + r];
        const float f = Bf16ToF32(key_state[static_cast<size_t>(loc) * hd + i]);
        acc = (r == 0) ? f : acc + f;
      }
      // average_pool_qsa_keys: float().mean(dim=1).to(dtype)
      mean[i] = RoundToBf16(acc / static_cast<float>(geo_.ratio));
    }
    const std::vector<float> normed = ReferenceGemmaNorm(mean, weight_f32_, geo_.eps);
    const int64_t p = rope_pos[static_cast<size_t>(group_locs[static_cast<size_t>(g) * geo_.ratio]) * 3];
    const std::vector<float> rotated =
        ReferenceRopeNeox(normed, cos_sin_.data() + static_cast<size_t>(p) * geo_.rotary_dim, geo_.rotary_dim);
    const size_t dst = static_cast<size_t>(write_locs[g]) * hd;
    for (int i = 0; i < hd; ++i) {
      want_comp[dst + i] = F32ToBf16(rotated[i]);
    }
  }
  ExpectBf16Equal("IndexKCompress.compressed_k_buffer", d_comp.Download(), want_comp, "[compressed_slots, head_dim]");
}

}  // namespace
}  // namespace ksana_llm
