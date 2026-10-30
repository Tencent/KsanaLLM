/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "test.h"

#include "runtime/xpu_context.h"

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/batched_matmul_wrapper.h"
#include "kernels/kunlun/quant_gemm_wrapper.h"
#include "utils/logger.h"

namespace ksana_llm {

class XpuTimer {
 public:
  XpuTimer(const std::string& name, XPUStream stream) : name_(name), stream_(stream) {
    XPU_CHECK(xpu_wait(stream_));
    start_ = std::chrono::steady_clock::now();
  }
  ~XpuTimer() {
    XPU_CHECK(xpu_wait(stream_));
    auto ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start_).count();
    KLLM_LOG_INFO << fmt::format("{} cost: {:.3f} ms", name_, ms);
  }

 private:
  std::string name_;
  XPUStream stream_;
  std::chrono::steady_clock::time_point start_;
};

class KunlunGemmKernelTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_current_device(&device_));
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
    xpuctx_ = xmlir_rt::getXpuKernelContext(/*useCpu=*/false);
    xpuctx_->set_stream(stream_, false);
    XPU_CHECK(xpu_wait(stream_));
  }

  static void TearDownTestSuite() { XPU_CHECK(xpu_wait(stream_)); }

  void SetUp() override { XPU_CHECK(xpu_wait(stream_)); }
  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

 protected:
  XPUStream& stream = stream_;
  xdnn::Context*& ctx = ctx_;
  xpytorch::xpu::api::Context*& xpuctx = xpuctx_;
  int& device = device_;

  static int device_;
  static XPUStream stream_;
  static xdnn::Context* ctx_;
  static xpytorch::xpu::api::Context* xpuctx_;
};

int KunlunGemmKernelTest::device_ = -1;
XPUStream KunlunGemmKernelTest::stream_ = nullptr;
xdnn::Context* KunlunGemmKernelTest::ctx_ = nullptr;
xpytorch::xpu::api::Context* KunlunGemmKernelTest::xpuctx_ = nullptr;

#ifdef ENABLE_KUNLUN

// ═══════════════════════════════════════════════════════════════════════════════
// XpuBatchedMatMul<bfloat16>
// C[M, B, N] = A[M, B, K] × B[B, N, K]^T
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(KunlunGemmKernelTest, BatchedMatMulBf16) {
  constexpr int64_t m = 4, n = 8, k = 16, batch = 2;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> host_a(m * batch * k), host_b(batch * n * k);
  for (auto& v : host_a) v = dist(rng);
  for (auto& v : host_b) v = dist(rng);

  // CPU reference: C[i, b, j] = sum_kk A[i, b, kk] * B[b, j, kk]
  std::vector<float> ref(m * batch * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int b = 0; b < batch; ++b) {
      for (int j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) {
          acc += host_a[i * batch * k + b * k + kk] * host_b[b * n * k + j * k + kk];
        }
        ref[i * batch * n + b * n + j] = acc;
      }
    }
  }

  // Upload float data to device, then cast to bf16
  float *dev_fa, *dev_fb, *dev_fc;
  bfloat16 *dev_a, *dev_b, *dev_c;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fa), m * batch * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fb), batch * n * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fc), m * batch * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_a), m * batch * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_b), batch * n * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_c), m * batch * n * sizeof(bfloat16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dev_fa, host_a.data(), m * batch * k * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_fb, host_b.data(), batch * n * k * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fa, dev_a, m * batch * k)));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fb, dev_b, batch * n * k)));

  {
    XpuTimer timer("XpuBatchedMatMul<bf16>", stream);
    ASSERT_EQ(0, (XpuBatchedMatMul<bfloat16>(ctx, dev_a, dev_b, dev_c, m, n, k, batch)));
  }

  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_c, dev_fc, m * batch * n)));
  std::vector<float> host_c(m * batch * n);
  XPU_CHECK(xpu_memcpy(host_c.data(), dev_fc, m * batch * n * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int i = 0; i < m * batch * n; ++i) {
    EXPECT_NEAR(host_c[i], ref[i], 0.1f) << "mismatch at [" << i << "]";
  }

  XPU_CHECK(xpu_free(dev_fa));
  XPU_CHECK(xpu_free(dev_fb));
  XPU_CHECK(xpu_free(dev_fc));
  XPU_CHECK(xpu_free(dev_a));
  XPU_CHECK(xpu_free(dev_b));
  XPU_CHECK(xpu_free(dev_c));
}

// ═══════════════════════════════════════════════════════════════════════════════
// XpuBatchedMatMulInt8<bfloat16>
// C[M, B, N] = dequant(quant(A[M, B, K]) × B_int8[B, N, K]^T, a_scale, b_scale)
// scale format: max_abs (i.e., pre-multiplied by 127)
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(KunlunGemmKernelTest, BatchedMatMulInt8Bf16) {
  constexpr int64_t m = 4, n = 8, k = 64, batch = 2;
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // Activation in bf16 (stored as float for host reference)
  std::vector<float> host_a(m * batch * k);
  for (auto& v : host_a) v = dist(rng);

  // Generate float weights [B, N, K], then quantize to int8 + max_abs scale
  std::vector<float> host_b_float(batch * n * k);
  for (auto& v : host_b_float) v = dist(rng);

  std::vector<int8_t> host_b(batch * n * k);
  std::vector<float> host_b_scales(batch * n);  // max_abs format

  for (int b = 0; b < batch; ++b) {
    for (int j = 0; j < n; ++j) {
      float max_abs = 0.0f;
      for (int kk = 0; kk < k; ++kk) {
        max_abs = std::max(max_abs, std::fabs(host_b_float[b * n * k + j * k + kk]));
      }
      if (max_abs < 1e-8f) max_abs = 1e-8f;
      host_b_scales[b * n + j] = max_abs;
      for (int kk = 0; kk < k; ++kk) {
        float val = host_b_float[b * n * k + j * k + kk];
        int q = static_cast<int>(std::round(val / max_abs * 127.0f));
        q = std::max(-127, std::min(127, q));
        host_b[b * n * k + j * k + kk] = static_cast<int8_t>(q);
      }
    }
  }

  // CPU reference: fp32 matmul (the kernel should approximate this)
  // C[i, b, j] = sum_kk A[i, b, kk] * B_float[b, j, kk]
  std::vector<float> ref(m * batch * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int b = 0; b < batch; ++b) {
      for (int j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) {
          acc += host_a[i * batch * k + b * k + kk] * host_b_float[b * n * k + j * k + kk];
        }
        ref[i * batch * n + b * n + j] = acc;
      }
    }
  }

  float* dev_fa;
  bfloat16* dev_a;
  int8_t* dev_b;
  float* dev_b_scales;
  bfloat16* dev_c;
  float* dev_fc;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fa), m * batch * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_a), m * batch * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_b), batch * n * k * sizeof(int8_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_b_scales), batch * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_c), m * batch * n * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fc), m * batch * n * sizeof(float), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dev_fa, host_a.data(), m * batch * k * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fa, dev_a, m * batch * k)));
  XPU_CHECK(xpu_memcpy(dev_b, host_b.data(), batch * n * k * sizeof(int8_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_b_scales, host_b_scales.data(), batch * n * sizeof(float), XPU_HOST_TO_DEVICE));

  {
    XpuTimer timer("XpuBatchedMatMulInt8<bf16>", stream);
    ASSERT_EQ(0, (XpuBatchedMatMulInt8<bfloat16>(ctx, dev_a, dev_b, dev_b_scales, dev_c, m, n, k, batch)));
  }

  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_c, dev_fc, m * batch * n)));
  std::vector<float> host_c(m * batch * n);
  XPU_CHECK(xpu_memcpy(host_c.data(), dev_fc, m * batch * n * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int i = 0; i < m * batch * n; ++i) {
    float abs_err = std::fabs(host_c[i] - ref[i]);
    float scale = std::fabs(ref[i]) + 1.0f;
    EXPECT_LT(abs_err / scale, 0.3f) << "mismatch at [" << i << "] got=" << host_c[i] << " ref=" << ref[i];
  }

  XPU_CHECK(xpu_free(dev_fa));
  XPU_CHECK(xpu_free(dev_a));
  XPU_CHECK(xpu_free(dev_b));
  XPU_CHECK(xpu_free(dev_b_scales));
  XPU_CHECK(xpu_free(dev_c));
  XPU_CHECK(xpu_free(dev_fc));
}

// ═══════════════════════════════════════════════════════════════════════════════
// XpuBatchedMatMulInt8<bfloat16> with in_stride/out_stride (D-dim reservation).
//
// Models MLA decode layout: A is [M, B, K+D], C is [M, B, N+D], where D is the
// reserved qk_rope tail. Same-type path (bf16→bf16) must:
//   (1) compute the valid [0,N) region as a normal int8 batched matmul, AND
//   (2) copy A's reserved tail A[..., K:K+D] → C[..., N:N+D] (copy2d, requires
//       D_in == D_out).
// This test asserts BOTH the valid region (vs fp32 ref) and the copy relationship.
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunGemmKernelTest, BatchedMatMulInt8Bf16Strided) {
  // MLA-flavored dims: K=qk_nope, N=kv_lora_rank, D=qk_rope (D_in == D_out).
  constexpr int64_t m = 4, n = 128, k = 128, batch = 2, d = 64;
  constexpr int64_t a_ldn = k + d;  // in_stride
  constexpr int64_t c_ldn = n + d;  // out_stride
  std::mt19937 rng(2024);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // Activation A physically [M, B, K+D]: valid [0,K), reserved tail [K,K+D).
  std::vector<float> host_a(m * batch * a_ldn);
  for (auto& v : host_a) v = dist(rng);

  // Weights [B, N, K] (compact), quantized to int8 + max_abs scale.
  std::vector<float> host_b_float(batch * n * k);
  for (auto& v : host_b_float) v = dist(rng);
  std::vector<int8_t> host_b(batch * n * k);
  std::vector<float> host_b_scales(batch * n);
  for (int b = 0; b < batch; ++b) {
    for (int j = 0; j < n; ++j) {
      float max_abs = 0.0f;
      for (int kk = 0; kk < k; ++kk) {
        max_abs = std::max(max_abs, std::fabs(host_b_float[b * n * k + j * k + kk]));
      }
      if (max_abs < 1e-8f) max_abs = 1e-8f;
      host_b_scales[b * n + j] = max_abs;
      for (int kk = 0; kk < k; ++kk) {
        float val = host_b_float[b * n * k + j * k + kk];
        int q = static_cast<int>(std::round(val / max_abs * 127.0f));
        q = std::max(-127, std::min(127, q));
        host_b[b * n * k + j * k + kk] = static_cast<int8_t>(q);
      }
    }
  }

  // CPU reference (valid region only): C[i,b,j] = sum_kk A[i,b,kk] * B_float[b,j,kk],
  // reading A's valid [0,K) columns (stride a_ldn).
  std::vector<float> ref(m * batch * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int b = 0; b < batch; ++b) {
      for (int j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) {
          acc += host_a[(i * batch + b) * a_ldn + kk] * host_b_float[b * n * k + j * k + kk];
        }
        ref[i * batch * n + b * n + j] = acc;
      }
    }
  }

  float* dev_fa;
  bfloat16* dev_a;
  int8_t* dev_b;
  float* dev_b_scales;
  bfloat16* dev_c;
  float* dev_fc;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fa), m * batch * a_ldn * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_a), m * batch * a_ldn * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_b), batch * n * k * sizeof(int8_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_b_scales), batch * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_c), m * batch * c_ldn * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fc), m * batch * c_ldn * sizeof(float), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dev_fa, host_a.data(), m * batch * a_ldn * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fa, dev_a, m * batch * a_ldn)));
  XPU_CHECK(xpu_memcpy(dev_b, host_b.data(), batch * n * k * sizeof(int8_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_b_scales, host_b_scales.data(), batch * n * sizeof(float), XPU_HOST_TO_DEVICE));

  {
    XpuTimer timer("XpuBatchedMatMulInt8<bf16> strided", stream);
    ASSERT_EQ(0, (XpuBatchedMatMulInt8<bfloat16>(ctx, dev_a, dev_b, dev_b_scales, dev_c, m, n, k, batch,
                                                 /*in_stride=*/a_ldn, /*out_stride=*/c_ldn)));
  }

  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_c, dev_fc, m * batch * c_ldn)));
  std::vector<float> host_c(m * batch * c_ldn);
  XPU_CHECK(xpu_memcpy(host_c.data(), dev_fc, m * batch * c_ldn * sizeof(float), XPU_DEVICE_TO_HOST));

  // (1) Valid region [0,N) ≈ fp32 reference. Track the worst relative error so a
  // regression that merely nudges accuracy (without breaking the loose bound) is
  // still visible in the log for comparison across runs.
  float max_rel_err = 0.0f;
  int max_i = -1, max_b = -1, max_j = -1;
  for (int i = 0; i < m; ++i) {
    for (int b = 0; b < batch; ++b) {
      for (int j = 0; j < n; ++j) {
        float got = host_c[(i * batch + b) * c_ldn + j];
        float r = ref[i * batch * n + b * n + j];
        float abs_err = std::fabs(got - r);
        float scale = std::fabs(r) + 1.0f;
        float rel_err = abs_err / scale;
        if (rel_err > max_rel_err) {
          max_rel_err = rel_err;
          max_i = i;
          max_b = b;
          max_j = j;
        }
        EXPECT_LT(rel_err, 0.1f) << "valid mismatch at i=" << i << " b=" << b << " j=" << j << " got=" << got
                                 << " ref=" << r;
      }
    }
  }
  KLLM_LOG_INFO << fmt::format("XpuBatchedMatMulInt8<bf16> strided: max rel_err={:.4f} at (i={}, b={}, j={})",
                               max_rel_err, max_i, max_b, max_j);

  // (2) Reserved tail [N,N+D) == A's tail [K,K+D) (copy2d relationship).
  // A and C are both cast through bf16, so compare in bf16-rounded float space.
  // Read back A after its bf16 round-trip for an apples-to-apples tail comparison.
  std::vector<float> host_a_bf16(m * batch * a_ldn);
  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_a, dev_fa, m * batch * a_ldn)));
  XPU_CHECK(xpu_memcpy(host_a_bf16.data(), dev_fa, m * batch * a_ldn * sizeof(float), XPU_DEVICE_TO_HOST));
  for (int row = 0; row < m * batch; ++row) {
    for (int dd = 0; dd < d; ++dd) {
      float a_tail = host_a_bf16[row * a_ldn + k + dd];
      float c_tail = host_c[row * c_ldn + n + dd];
      EXPECT_FLOAT_EQ(c_tail, a_tail) << "tail copy mismatch at row=" << row << " dd=" << dd;
    }
  }

  XPU_CHECK(xpu_free(dev_fa));
  XPU_CHECK(xpu_free(dev_a));
  XPU_CHECK(xpu_free(dev_b));
  XPU_CHECK(xpu_free(dev_b_scales));
  XPU_CHECK(xpu_free(dev_c));
  XPU_CHECK(xpu_free(dev_fc));
}

// ═══════════════════════════════════════════════════════════════════════════════
// XpuInt8ScaledMM<bfloat16>
// y[m,n] = dequant(quant(x[m,k]) × w_int8[n,k]^T, scale_x, scale_w)
// scale_w format: max_abs per channel (pre-multiplied by 127)
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(KunlunGemmKernelTest, Int8ScaledMMBf16) {
  constexpr int64_t m = 4, n = 16, k = 64;
  std::mt19937 rng(200);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // Activation x [m, k] in bf16
  std::vector<float> host_x(m * k);
  for (auto& v : host_x) v = dist(rng);

  // Generate float weights [N, K], quantize to int8 + max_abs scale
  std::vector<float> host_w_float(n * k);
  for (auto& v : host_w_float) v = dist(rng);

  std::vector<int8_t> host_w(n * k);
  std::vector<float> host_scale_w(n);  // max_abs format

  for (int j = 0; j < n; ++j) {
    float max_abs = 0.0f;
    for (int kk = 0; kk < k; ++kk) {
      max_abs = std::max(max_abs, std::fabs(host_w_float[j * k + kk]));
    }
    if (max_abs < 1e-8f) max_abs = 1e-8f;
    host_scale_w[j] = max_abs;
    for (int kk = 0; kk < k; ++kk) {
      float val = host_w_float[j * k + kk];
      int q = static_cast<int>(std::round(val / max_abs * 127.0f));
      q = std::max(-127, std::min(127, q));
      host_w[j * k + kk] = static_cast<int8_t>(q);
    }
  }

  // CPU reference: y[i,j] = sum_kk(x[i,kk] * w_float[j,kk])
  std::vector<float> ref(m * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (int kk = 0; kk < k; ++kk) {
        acc += host_x[i * k + kk] * host_w_float[j * k + kk];
      }
      ref[i * n + j] = acc;
    }
  }

  float* dev_fx;
  float* dev_fy;
  bfloat16 *dev_x, *dev_y;
  int8_t* dev_w;
  float* dev_scale_w;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fx), m * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fy), m * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_x), m * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_y), m * n * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_w), n * k * sizeof(int8_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_scale_w), n * sizeof(float), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dev_fx, host_x.data(), m * k * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fx, dev_x, m * k)));
  XPU_CHECK(xpu_memcpy(dev_w, host_w.data(), n * k * sizeof(int8_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_scale_w, host_scale_w.data(), n * sizeof(float), XPU_HOST_TO_DEVICE));

  {
    XpuTimer timer("XpuInt8ScaledMM<bf16>", stream);
    ASSERT_EQ(0, (XpuInt8ScaledMM<bfloat16>(ctx, dev_x, dev_w, dev_scale_w, dev_y, m, n, k, /*bias=*/nullptr)));
  }

  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_y, dev_fy, m * n)));
  std::vector<float> host_y(m * n);
  XPU_CHECK(xpu_memcpy(host_y.data(), dev_fy, m * n * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int i = 0; i < m * n; ++i) {
    float abs_err = std::fabs(host_y[i] - ref[i]);
    float scale = std::fabs(ref[i]) + 1.0f;
    EXPECT_LT(abs_err / scale, 0.3f) << "mismatch at [" << i << "] got=" << host_y[i] << " ref=" << ref[i];
  }

  XPU_CHECK(xpu_free(dev_fx));
  XPU_CHECK(xpu_free(dev_fy));
  XPU_CHECK(xpu_free(dev_x));
  XPU_CHECK(xpu_free(dev_y));
  XPU_CHECK(xpu_free(dev_w));
  XPU_CHECK(xpu_free(dev_scale_w));
}

// ═══════════════════════════════════════════════════════════════════════════════
// XpuInt8ScaledMM<bfloat16> with bias
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(KunlunGemmKernelTest, Int8ScaledMMBf16WithBias) {
  constexpr int64_t m = 4, n = 16, k = 64;
  std::mt19937 rng(300);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> host_x(m * k);
  for (auto& v : host_x) v = dist(rng);

  // Generate float weights [N, K], quantize to int8 + max_abs scale
  std::vector<float> host_w_float(n * k);
  for (auto& v : host_w_float) v = dist(rng);

  std::vector<int8_t> host_w(n * k);
  std::vector<float> host_scale_w(n);

  for (int j = 0; j < n; ++j) {
    float max_abs = 0.0f;
    for (int kk = 0; kk < k; ++kk) {
      max_abs = std::max(max_abs, std::fabs(host_w_float[j * k + kk]));
    }
    if (max_abs < 1e-8f) max_abs = 1e-8f;
    host_scale_w[j] = max_abs;
    for (int kk = 0; kk < k; ++kk) {
      float val = host_w_float[j * k + kk];
      int q = static_cast<int>(std::round(val / max_abs * 127.0f));
      q = std::max(-127, std::min(127, q));
      host_w[j * k + kk] = static_cast<int8_t>(q);
    }
  }

  std::vector<float> host_bias(n);
  for (auto& v : host_bias) v = dist(rng) * 0.1f;

  // CPU reference with bias: y[i,j] = sum_kk(x[i,kk] * w_float[j,kk]) + bias[j]
  std::vector<float> ref(m * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (int kk = 0; kk < k; ++kk) {
        acc += host_x[i * k + kk] * host_w_float[j * k + kk];
      }
      ref[i * n + j] = acc + host_bias[j];
    }
  }

  float *dev_fx, *dev_fy;
  bfloat16 *dev_x, *dev_y;
  int8_t* dev_w;
  float *dev_scale_w, *dev_bias;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fx), m * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fy), m * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_x), m * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_y), m * n * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_w), n * k * sizeof(int8_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_scale_w), n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_bias), n * sizeof(float), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dev_fx, host_x.data(), m * k * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fx, dev_x, m * k)));
  XPU_CHECK(xpu_memcpy(dev_w, host_w.data(), n * k * sizeof(int8_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_scale_w, host_scale_w.data(), n * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_bias, host_bias.data(), n * sizeof(float), XPU_HOST_TO_DEVICE));

  {
    XpuTimer timer("XpuInt8ScaledMM<bf16> with bias", stream);
    ASSERT_EQ(0, (XpuInt8ScaledMM<bfloat16>(ctx, dev_x, dev_w, dev_scale_w, dev_y, m, n, k, dev_bias)));
  }

  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_y, dev_fy, m * n)));
  std::vector<float> host_y(m * n);
  XPU_CHECK(xpu_memcpy(host_y.data(), dev_fy, m * n * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int i = 0; i < m * n; ++i) {
    float abs_err = std::fabs(host_y[i] - ref[i]);
    float scale = std::fabs(ref[i]) + 1.0f;
    EXPECT_LT(abs_err / scale, 0.3f) << "mismatch at [" << i << "] got=" << host_y[i] << " ref=" << ref[i];
  }

  XPU_CHECK(xpu_free(dev_fx));
  XPU_CHECK(xpu_free(dev_fy));
  XPU_CHECK(xpu_free(dev_x));
  XPU_CHECK(xpu_free(dev_y));
  XPU_CHECK(xpu_free(dev_w));
  XPU_CHECK(xpu_free(dev_scale_w));
  XPU_CHECK(xpu_free(dev_bias));
}

// ═══════════════════════════════════════════════════════════════════════════════
// XpuFcFusion<bfloat16>
// y[m,n] = x[m,k] * w[k,n] (no transpose, no quant scaling)
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(KunlunGemmKernelTest, FcFusionBf16NoTrans) {
  constexpr int64_t m = 4, n = 16, k = 32;
  std::mt19937 rng(400);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> host_x(m * k), host_w(k * n);
  for (auto& v : host_x) v = dist(rng);
  for (auto& v : host_w) v = dist(rng);

  // CPU reference: naive matmul
  std::vector<float> ref(m * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (int kk = 0; kk < k; ++kk) acc += host_x[i * k + kk] * host_w[kk * n + j];
      ref[i * n + j] = acc;
    }
  }

  float *dev_fx, *dev_fw, *dev_fy;
  bfloat16 *dev_x, *dev_w, *dev_y;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fx), m * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fw), k * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fy), m * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_x), m * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_w), k * n * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_y), m * n * sizeof(bfloat16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dev_fx, host_x.data(), m * k * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_fw, host_w.data(), k * n * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fx, dev_x, m * k)));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fw, dev_w, k * n)));

  {
    XpuTimer timer("XpuFcFusion<bf16> no-trans", stream);
    ASSERT_EQ(0, (XpuFcFusion<bfloat16, bfloat16, bfloat16>(ctx, dev_x, dev_w, dev_y, m, n, k,
                                                            /*x_trans=*/false, /*w_trans=*/false,
                                                            /*x_maxptr=*/nullptr, /*w_maxptr=*/nullptr,
                                                            /*y_maxptr=*/nullptr)));
  }

  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_y, dev_fy, m * n)));
  std::vector<float> host_y(m * n);
  XPU_CHECK(xpu_memcpy(host_y.data(), dev_fy, m * n * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      EXPECT_NEAR(host_y[i * n + j], ref[i * n + j], 0.1f) << "mismatch at [" << i << "," << j << "]";
    }
  }

  XPU_CHECK(xpu_free(dev_fx));
  XPU_CHECK(xpu_free(dev_fw));
  XPU_CHECK(xpu_free(dev_fy));
  XPU_CHECK(xpu_free(dev_x));
  XPU_CHECK(xpu_free(dev_w));
  XPU_CHECK(xpu_free(dev_y));
}

// ═══════════════════════════════════════════════════════════════════════════════
// XpuFcFusion<bfloat16> with w_trans=true
// y[m,n] = x[m,k] * w^T where w is [n,k]
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(KunlunGemmKernelTest, FcFusionBf16WTrans) {
  constexpr int64_t m = 4, n = 16, k = 32;
  std::mt19937 rng(500);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> host_x(m * k), host_w(n * k);  // w stored as [n, k]
  for (auto& v : host_x) v = dist(rng);
  for (auto& v : host_w) v = dist(rng);

  // CPU reference: y[i,j] = sum_kk x[i,kk] * w[j,kk]
  std::vector<float> ref(m * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (int kk = 0; kk < k; ++kk) acc += host_x[i * k + kk] * host_w[j * k + kk];
      ref[i * n + j] = acc;
    }
  }

  float *dev_fx, *dev_fw, *dev_fy;
  bfloat16 *dev_x, *dev_w, *dev_y;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fx), m * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fw), n * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fy), m * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_x), m * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_w), n * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_y), m * n * sizeof(bfloat16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dev_fx, host_x.data(), m * k * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_fw, host_w.data(), n * k * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fx, dev_x, m * k)));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fw, dev_w, n * k)));

  {
    XpuTimer timer("XpuFcFusion<bf16> w_trans", stream);
    ASSERT_EQ(0, (XpuFcFusion<bfloat16, bfloat16, bfloat16>(ctx, dev_x, dev_w, dev_y, m, n, k,
                                                            /*x_trans=*/false, /*w_trans=*/true,
                                                            /*x_maxptr=*/nullptr, /*w_maxptr=*/nullptr,
                                                            /*y_maxptr=*/nullptr)));
  }

  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_y, dev_fy, m * n)));
  std::vector<float> host_y(m * n);
  XPU_CHECK(xpu_memcpy(host_y.data(), dev_fy, m * n * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      EXPECT_NEAR(host_y[i * n + j], ref[i * n + j], 0.1f) << "mismatch at [" << i << "," << j << "]";
    }
  }

  XPU_CHECK(xpu_free(dev_fx));
  XPU_CHECK(xpu_free(dev_fw));
  XPU_CHECK(xpu_free(dev_fy));
  XPU_CHECK(xpu_free(dev_x));
  XPU_CHECK(xpu_free(dev_w));
  XPU_CHECK(xpu_free(dev_y));
}

// ═══════════════════════════════════════════════════════════════════════════════
// XpuBatchedMatMulInt8Mixed — mixed-dtype int8 batched matmul (absorb bmm path)
//   C[M, B, N]<T_OUT> = dequant(quant(A[M, B, K]<T_IN>) × B_int8[B, N, K]^T)
// The activation is quantized in T_IN, the GEMM accumulates/outputs in T_OUT.
// Two instantiations exercise the fast-bf16 absorb bmm: w_uk_t (bf16→xbf16) and
// w_uv (xbf16→bf16). xbfloat16 shares float16's e5m10 layout, so a float32
// reference with the same relative tolerance as the bf16 int8 test applies.
//
// XpuCast has no xbfloat16_t instantiation; float↔xbf16 goes through the linked
// xdnn::cus_cast<float,xbfloat16> / cus_cast<xbfloat16,float> instances.
// ═══════════════════════════════════════════════════════════════════════════════

namespace {
inline int CastToXbf16(xdnn::Context* ctx, const float* in, xbfloat16_t* out, int64_t len) {
  return xdnn::cus_cast<float, xbfloat16>(ctx, in, reinterpret_cast<xbfloat16*>(out), len);
}
inline int CastFromXbf16(xdnn::Context* ctx, const xbfloat16_t* in, float* out, int64_t len) {
  return xdnn::cus_cast<xbfloat16, float>(ctx, reinterpret_cast<const xbfloat16*>(in), out, len);
}
}  // namespace

// ── XpuBatchedMatMulInt8Mixed<bfloat16, xbfloat16_t> (w_uk_t / decode q bmm) ──
TEST_F(KunlunGemmKernelTest, BatchedMatMulInt8MixedBf16ToXbf16) {
  constexpr int64_t m = 4, n = 8, k = 64, batch = 2;
  std::mt19937 rng(2024);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> host_a(m * batch * k);
  for (auto& v : host_a) v = dist(rng);

  std::vector<float> host_b_float(batch * n * k);
  for (auto& v : host_b_float) v = dist(rng);

  std::vector<int8_t> host_b(batch * n * k);
  std::vector<float> host_b_scales(batch * n);
  for (int b = 0; b < batch; ++b) {
    for (int j = 0; j < n; ++j) {
      float max_abs = 0.0f;
      for (int kk = 0; kk < k; ++kk) max_abs = std::max(max_abs, std::fabs(host_b_float[b * n * k + j * k + kk]));
      if (max_abs < 1e-8f) max_abs = 1e-8f;
      host_b_scales[b * n + j] = max_abs;
      for (int kk = 0; kk < k; ++kk) {
        int q = static_cast<int>(std::round(host_b_float[b * n * k + j * k + kk] / max_abs * 127.0f));
        q = std::max(-127, std::min(127, q));
        host_b[b * n * k + j * k + kk] = static_cast<int8_t>(q);
      }
    }
  }

  std::vector<float> ref(m * batch * n, 0.0f);
  for (int i = 0; i < m; ++i)
    for (int b = 0; b < batch; ++b)
      for (int j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) acc += host_a[i * batch * k + b * k + kk] * host_b_float[b * n * k + j * k + kk];
        ref[i * batch * n + b * n + j] = acc;
      }

  float *dev_fa, *dev_fc;
  bfloat16* dev_a;     // T_IN = bf16
  xbfloat16_t* dev_c;  // T_OUT = xbf16
  int8_t* dev_b;
  float* dev_b_scales;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fa), m * batch * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fc), m * batch * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_a), m * batch * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_c), m * batch * n * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_b), batch * n * k * sizeof(int8_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_b_scales), batch * n * sizeof(float), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dev_fa, host_a.data(), m * batch * k * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fa, dev_a, m * batch * k)));
  XPU_CHECK(xpu_memcpy(dev_b, host_b.data(), batch * n * k * sizeof(int8_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_b_scales, host_b_scales.data(), batch * n * sizeof(float), XPU_HOST_TO_DEVICE));

  {
    XpuTimer timer("XpuBatchedMatMulInt8Mixed<bf16->xbf16>", stream);
    ASSERT_EQ(
        0, (XpuBatchedMatMulInt8Mixed<bfloat16, xbfloat16_t>(ctx, dev_a, dev_b, dev_b_scales, dev_c, m, n, k, batch)));
  }

  ASSERT_EQ(0, CastFromXbf16(ctx, dev_c, dev_fc, m * batch * n));
  std::vector<float> host_c(m * batch * n);
  XPU_CHECK(xpu_memcpy(host_c.data(), dev_fc, m * batch * n * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int i = 0; i < m * batch * n; ++i) {
    ASSERT_TRUE(std::isfinite(host_c[i])) << "NaN/Inf at [" << i << "]";
    float abs_err = std::fabs(host_c[i] - ref[i]);
    float scale = std::fabs(ref[i]) + 1.0f;
    EXPECT_LT(abs_err / scale, 0.3f) << "mismatch at [" << i << "] got=" << host_c[i] << " ref=" << ref[i];
  }

  XPU_CHECK(xpu_free(dev_fa));
  XPU_CHECK(xpu_free(dev_fc));
  XPU_CHECK(xpu_free(dev_a));
  XPU_CHECK(xpu_free(dev_c));
  XPU_CHECK(xpu_free(dev_b));
  XPU_CHECK(xpu_free(dev_b_scales));
}

// ── XpuBatchedMatMulInt8Mixed<xbfloat16_t, bfloat16> (w_uv bmm) ──────────────
TEST_F(KunlunGemmKernelTest, BatchedMatMulInt8MixedXbf16ToBf16) {
  constexpr int64_t m = 4, n = 8, k = 64, batch = 2;
  std::mt19937 rng(2025);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> host_a(m * batch * k);
  for (auto& v : host_a) v = dist(rng);

  std::vector<float> host_b_float(batch * n * k);
  for (auto& v : host_b_float) v = dist(rng);

  std::vector<int8_t> host_b(batch * n * k);
  std::vector<float> host_b_scales(batch * n);
  for (int b = 0; b < batch; ++b) {
    for (int j = 0; j < n; ++j) {
      float max_abs = 0.0f;
      for (int kk = 0; kk < k; ++kk) max_abs = std::max(max_abs, std::fabs(host_b_float[b * n * k + j * k + kk]));
      if (max_abs < 1e-8f) max_abs = 1e-8f;
      host_b_scales[b * n + j] = max_abs;
      for (int kk = 0; kk < k; ++kk) {
        int q = static_cast<int>(std::round(host_b_float[b * n * k + j * k + kk] / max_abs * 127.0f));
        q = std::max(-127, std::min(127, q));
        host_b[b * n * k + j * k + kk] = static_cast<int8_t>(q);
      }
    }
  }

  std::vector<float> ref(m * batch * n, 0.0f);
  for (int i = 0; i < m; ++i)
    for (int b = 0; b < batch; ++b)
      for (int j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) acc += host_a[i * batch * k + b * k + kk] * host_b_float[b * n * k + j * k + kk];
        ref[i * batch * n + b * n + j] = acc;
      }

  float *dev_fa, *dev_fc;
  xbfloat16_t* dev_a;  // T_IN = xbf16
  bfloat16* dev_c;     // T_OUT = bf16
  int8_t* dev_b;
  float* dev_b_scales;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fa), m * batch * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fc), m * batch * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_a), m * batch * k * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_c), m * batch * n * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_b), batch * n * k * sizeof(int8_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_b_scales), batch * n * sizeof(float), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dev_fa, host_a.data(), m * batch * k * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, CastToXbf16(ctx, dev_fa, dev_a, m * batch * k));
  XPU_CHECK(xpu_memcpy(dev_b, host_b.data(), batch * n * k * sizeof(int8_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_b_scales, host_b_scales.data(), batch * n * sizeof(float), XPU_HOST_TO_DEVICE));

  {
    XpuTimer timer("XpuBatchedMatMulInt8Mixed<xbf16->bf16>", stream);
    ASSERT_EQ(
        0, (XpuBatchedMatMulInt8Mixed<xbfloat16_t, bfloat16>(ctx, dev_a, dev_b, dev_b_scales, dev_c, m, n, k, batch)));
  }

  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_c, dev_fc, m * batch * n)));
  std::vector<float> host_c(m * batch * n);
  XPU_CHECK(xpu_memcpy(host_c.data(), dev_fc, m * batch * n * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int i = 0; i < m * batch * n; ++i) {
    ASSERT_TRUE(std::isfinite(host_c[i])) << "NaN/Inf at [" << i << "]";
    float abs_err = std::fabs(host_c[i] - ref[i]);
    float scale = std::fabs(ref[i]) + 1.0f;
    EXPECT_LT(abs_err / scale, 0.3f) << "mismatch at [" << i << "] got=" << host_c[i] << " ref=" << ref[i];
  }

  XPU_CHECK(xpu_free(dev_fa));
  XPU_CHECK(xpu_free(dev_fc));
  XPU_CHECK(xpu_free(dev_a));
  XPU_CHECK(xpu_free(dev_c));
  XPU_CHECK(xpu_free(dev_b));
  XPU_CHECK(xpu_free(dev_b_scales));
}

// ═══════════════════════════════════════════════════════════════════════════════
// XpuBatchedMatMulInt8Mixed<bfloat16, xbfloat16_t> with in_stride/out_stride.
//
// Models the MLA fast-bf16 absorb/decode-q bmm with a reserved qk_rope tail:
//   A is [M, B, K+D] (bf16), C is [M, B, N+D] (xbf16).
// Mixed path (T_IN != T_OUT) does NOT copy2d the reserved tail — the caller
// (RoPE v2) fills C[..., N:N+D] separately. So this test asserts ONLY the valid
// [0,N) region against the fp32 reference and does NOT check the reserved region.
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunGemmKernelTest, BatchedMatMulInt8MixedBf16ToXbf16Strided) {
  // MLA-flavored dims: K=qk_nope, N=kv_lora_rank, D=qk_rope.
  constexpr int64_t m = 4, n = 128, k = 128, batch = 2, d = 64;
  constexpr int64_t a_ldn = k + d;  // in_stride
  constexpr int64_t c_ldn = n + d;  // out_stride
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // A physically [M, B, K+D]; only [0,K) participates in the matmul.
  std::vector<float> host_a(m * batch * a_ldn);
  for (auto& v : host_a) v = dist(rng);

  std::vector<float> host_b_float(batch * n * k);
  for (auto& v : host_b_float) v = dist(rng);
  std::vector<int8_t> host_b(batch * n * k);
  std::vector<float> host_b_scales(batch * n);
  for (int b = 0; b < batch; ++b) {
    for (int j = 0; j < n; ++j) {
      float max_abs = 0.0f;
      for (int kk = 0; kk < k; ++kk) max_abs = std::max(max_abs, std::fabs(host_b_float[b * n * k + j * k + kk]));
      if (max_abs < 1e-8f) max_abs = 1e-8f;
      host_b_scales[b * n + j] = max_abs;
      for (int kk = 0; kk < k; ++kk) {
        int q = static_cast<int>(std::round(host_b_float[b * n * k + j * k + kk] / max_abs * 127.0f));
        q = std::max(-127, std::min(127, q));
        host_b[b * n * k + j * k + kk] = static_cast<int8_t>(q);
      }
    }
  }

  // CPU reference (valid region only), reading A's valid [0,K) columns (stride a_ldn).
  std::vector<float> ref(m * batch * n, 0.0f);
  for (int i = 0; i < m; ++i)
    for (int b = 0; b < batch; ++b)
      for (int j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk)
          acc += host_a[(i * batch + b) * a_ldn + kk] * host_b_float[b * n * k + j * k + kk];
        ref[i * batch * n + b * n + j] = acc;
      }

  float *dev_fa, *dev_fc;
  bfloat16* dev_a;     // T_IN = bf16
  xbfloat16_t* dev_c;  // T_OUT = xbf16
  int8_t* dev_b;
  float* dev_b_scales;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fa), m * batch * a_ldn * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fc), m * batch * c_ldn * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_a), m * batch * a_ldn * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_c), m * batch * c_ldn * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_b), batch * n * k * sizeof(int8_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_b_scales), batch * n * sizeof(float), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dev_fa, host_a.data(), m * batch * a_ldn * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fa, dev_a, m * batch * a_ldn)));
  XPU_CHECK(xpu_memcpy(dev_b, host_b.data(), batch * n * k * sizeof(int8_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_b_scales, host_b_scales.data(), batch * n * sizeof(float), XPU_HOST_TO_DEVICE));

  {
    XpuTimer timer("XpuBatchedMatMulInt8Mixed<bf16->xbf16> strided", stream);
    ASSERT_EQ(0, (XpuBatchedMatMulInt8Mixed<bfloat16, xbfloat16_t>(ctx, dev_a, dev_b, dev_b_scales, dev_c, m, n, k,
                                                                   batch, /*in_stride=*/a_ldn, /*out_stride=*/c_ldn)));
  }

  ASSERT_EQ(0, CastFromXbf16(ctx, dev_c, dev_fc, m * batch * c_ldn));
  std::vector<float> host_c(m * batch * c_ldn);
  XPU_CHECK(xpu_memcpy(host_c.data(), dev_fc, m * batch * c_ldn * sizeof(float), XPU_DEVICE_TO_HOST));

  // Valid region [0,N) only (mixed path leaves the reserved tail to the caller).
  for (int i = 0; i < m; ++i)
    for (int b = 0; b < batch; ++b)
      for (int j = 0; j < n; ++j) {
        float got = host_c[(i * batch + b) * c_ldn + j];
        float r = ref[i * batch * n + b * n + j];
        ASSERT_TRUE(std::isfinite(got)) << "NaN/Inf at i=" << i << " b=" << b << " j=" << j;
        float abs_err = std::fabs(got - r);
        float scale = std::fabs(r) + 1.0f;
        EXPECT_LT(abs_err / scale, 0.3f) << "valid mismatch at i=" << i << " b=" << b << " j=" << j;
      }

  XPU_CHECK(xpu_free(dev_fa));
  XPU_CHECK(xpu_free(dev_fc));
  XPU_CHECK(xpu_free(dev_a));
  XPU_CHECK(xpu_free(dev_c));
  XPU_CHECK(xpu_free(dev_b));
  XPU_CHECK(xpu_free(dev_b_scales));
}

TEST_F(KunlunGemmKernelTest, InitTeAndFcFusionXbf16NullArgs) {
  EXPECT_EQ(-1, XpuInitTeWeight(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0));
  EXPECT_EQ(-1, XpuInitTePerToken(nullptr, nullptr, nullptr, nullptr, 0, 0));
  EXPECT_EQ(-1, XpuFcFusionXbf16(ctx, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 1));
  EXPECT_EQ(-1, XpuFcFusionXbf16Swiglu(ctx, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 1));

  // a_scale / b_scale 对称校验：只缺其中一个也要在解引用之前返回 -1。
  // 其余实参给非空哑指针即可 —— 守卫先于任何访问。
  const float dummy_f32 = 0.0f;
  ksana_llm::bfloat16 dummy_y = 0;
  const void* any_in = &dummy_f32;
  EXPECT_EQ(-1, XpuFcFusionXbf16(ctx, any_in, /*a_scale=*/nullptr, any_in, &dummy_f32, &dummy_y, 1, 1, 1));
  EXPECT_EQ(-1, XpuFcFusionXbf16Swiglu(ctx, any_in, /*a_scale=*/nullptr, any_in, &dummy_f32, &dummy_y, 1, 2, 1));
  EXPECT_EQ(-1, XpuFcFusionXbf16(ctx, any_in, &dummy_f32, any_in, /*b_scale=*/nullptr, &dummy_y, 1, 1, 1));
  EXPECT_EQ(-1, XpuFcFusionXbf16Swiglu(ctx, any_in, &dummy_f32, any_in, /*b_scale=*/nullptr, &dummy_y, 1, 2, 1));
}

// ── FC + SwiGLU 融合────────────────────────────
// 断言 XpuFcFusionXbf16Swiglu 逐元素等于 XpuFcFusionXbf16(LINEAR) + XpuRowBasedSiluMul。
//
// 这是唯一能钉住 **SWISH_GLU 半区顺序** 的检查：本仓的 gate_up 权重是 gate 在前、up 在后
// （AutoMergeWeight({gate_proj, up_proj})），而 fast_swiglu(turn=true) 的语义是
// silu(前半)*后半。若 xblas 的 SWISH_GLU 约定相反，两条路径的结果会**完全不同**，
// 本用例会直接失败 —— 而不是靠肉眼看输出。
TEST_F(KunlunGemmKernelTest, FcFusionXbf16SwigluMatchesUnfused) {
  constexpr int64_t m = 4, inter = 8, k = 16;
  const int64_t n = 2 * inter;  // gate_up 的 N = 2*inter

  std::mt19937 rng(733);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> host_x(m * k), host_w(n * k);
  for (auto& v : host_x) v = dist(rng);
  for (auto& v : host_w) v = dist(rng);

  const int64_t ncluster = ctx->ncluster() > 0 ? ctx->ncluster() : 1;
  float *dev_fx = nullptr, *dev_fw = nullptr, *dev_unfused = nullptr, *dev_fused = nullptr;
  float *dev_abs = nullptr, *dev_wscale = nullptr, *dev_ascale = nullptr;
  bfloat16 *dev_x = nullptr, *dev_w = nullptr, *dev_y = nullptr;
  void* dev_a_xbf16 = nullptr;

  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fx), m * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fw), n * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_unfused), m * inter * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fused), m * inter * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_x), m * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_w), n * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_y), m * n * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(&dev_a_xbf16, m * k * sizeof(uint16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_abs), ncluster * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_wscale), sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_ascale), m * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_memcpy(dev_fx, host_x.data(), m * k * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_fw, host_w.data(), n * k * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fx, dev_x, m * k)));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fw, dev_w, n * k)));
  setenv("XSGL_INTERTYPE_BFP16", "1", 0);

  {
    XpuTimer timer("XpuFcFusionXbf16 SwiGLU epilogue", stream);
    // 权重就地转 xbf16 一次，两条路径共用同一份 scale。
    ASSERT_EQ(0, XpuInitTeWeight(ctx, dev_w, dev_w, dev_wscale, dev_abs, ncluster, n * k));
    ASSERT_EQ(0, XpuInitTePerToken(ctx, dev_x, dev_a_xbf16, dev_ascale, m, k));

    // A：整宽 GEMM + 独立激活（基线语义）
    ASSERT_EQ(0, XpuFcFusionXbf16(ctx, dev_a_xbf16, dev_ascale, dev_w, dev_wscale, dev_y, m, n, k));
    ASSERT_EQ(0, (XpuRowBasedSiluMul<bfloat16>(ctx, dev_y, dev_y, m, inter)));
    ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_y, dev_unfused, m * inter)));

    // B：SwiGLU 折进 epilogue，直接出 [m, inter]
    ASSERT_EQ(0, XpuFcFusionXbf16Swiglu(ctx, dev_a_xbf16, dev_ascale, dev_w, dev_wscale, dev_y, m, n, k));
    ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_y, dev_fused, m * inter)));
  }

  std::vector<float> unfused(m * inter), fused(m * inter);
  XPU_CHECK(xpu_memcpy(unfused.data(), dev_unfused, m * inter * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(fused.data(), dev_fused, m * inter * sizeof(float), XPU_DEVICE_TO_HOST));
  for (int64_t i = 0; i < m * inter; ++i) {
    ASSERT_TRUE(std::isfinite(fused[i])) << "fused SwiGLU produced a non-finite value at " << i;
    const float abs_err = std::fabs(fused[i] - unfused[i]);
    const float rel_scale = std::fabs(unfused[i]) + 1.0f;
    EXPECT_LT(abs_err / rel_scale, 0.05f)
        << "SwiGLU epilogue mismatch at [" << i << "] fused=" << fused[i] << " unfused=" << unfused[i]
        << " (a large gap here means the SWISH_GLU half ordering differs from fast_swiglu(turn=true))";
  }

  XPU_CHECK(xpu_free(dev_fx));
  XPU_CHECK(xpu_free(dev_fw));
  XPU_CHECK(xpu_free(dev_unfused));
  XPU_CHECK(xpu_free(dev_fused));
  XPU_CHECK(xpu_free(dev_x));
  XPU_CHECK(xpu_free(dev_w));
  XPU_CHECK(xpu_free(dev_y));
  XPU_CHECK(xpu_free(dev_a_xbf16));
  XPU_CHECK(xpu_free(dev_abs));
  XPU_CHECK(xpu_free(dev_wscale));
  XPU_CHECK(xpu_free(dev_ascale));
}


// Weight [n,k] + activation [m,k] through init_te then XpuFcFusionXbf16 (Fast BFP16).
TEST_F(KunlunGemmKernelTest, FcFusionXbf16MatchesNaive) {
  constexpr int64_t m = 4, n = 8, k = 16;
  std::mt19937 rng(501);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> host_x(m * k), host_w(n * k);
  for (auto& v : host_x) v = dist(rng);
  for (auto& v : host_w) v = dist(rng);
  std::vector<float> ref(m * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (int kk = 0; kk < k; ++kk) acc += host_x[i * k + kk] * host_w[j * k + kk];
      ref[i * n + j] = acc;
    }
  }

  const int64_t ncluster = ctx->ncluster() > 0 ? ctx->ncluster() : 1;
  float *dev_fx, *dev_fw, *dev_fy, *dev_abs, *dev_wscale, *dev_ascale;
  bfloat16 *dev_x, *dev_w, *dev_y;
  void* dev_a_xbf16 = nullptr;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fx), m * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fw), n * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fy), m * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_x), m * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_w), n * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_y), m * n * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(&dev_a_xbf16, m * k * sizeof(uint16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_abs), ncluster * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_wscale), sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_ascale), m * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_memcpy(dev_fx, host_x.data(), m * k * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_fw, host_w.data(), n * k * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fx, dev_x, m * k)));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fw, dev_w, n * k)));
  setenv("XSGL_INTERTYPE_BFP16", "1", 0);

  {
    XpuTimer timer("XpuInitTeWeight+PerToken+FcFusionXbf16", stream);
    ASSERT_EQ(0, XpuInitTeWeight(ctx, dev_w, dev_w, dev_wscale, dev_abs, ncluster, n * k));
    ASSERT_EQ(0, XpuInitTePerToken(ctx, dev_x, dev_a_xbf16, dev_ascale, m, k));
    ASSERT_EQ(0, XpuFcFusionXbf16(ctx, dev_a_xbf16, dev_ascale, dev_w, dev_wscale, dev_y, m, n, k));
  }
  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_y, dev_fy, m * n)));
  std::vector<float> host_y(m * n);
  XPU_CHECK(xpu_memcpy(host_y.data(), dev_fy, m * n * sizeof(float), XPU_DEVICE_TO_HOST));
  for (int i = 0; i < m * n; ++i) {
    float abs_err = std::fabs(host_y[i] - ref[i]);
    float scale = std::fabs(ref[i]) + 1.0f;
    EXPECT_LT(abs_err / scale, 0.35f) << "mismatch at [" << i << "] got=" << host_y[i] << " ref=" << ref[i];
  }

  XPU_CHECK(xpu_free(dev_fx));
  XPU_CHECK(xpu_free(dev_fw));
  XPU_CHECK(xpu_free(dev_fy));
  XPU_CHECK(xpu_free(dev_x));
  XPU_CHECK(xpu_free(dev_w));
  XPU_CHECK(xpu_free(dev_y));
  XPU_CHECK(xpu_free(dev_a_xbf16));
  XPU_CHECK(xpu_free(dev_abs));
  XPU_CHECK(xpu_free(dev_wscale));
  XPU_CHECK(xpu_free(dev_ascale));
}

// ═══════════════════════════════════════════════════════════════════════════════
// GDN 投影二合一（in_proj_qkvz，默认路径）的等价性检查
//
// 把「合并权重 → 一次 GEMM → split」与「两个独立 GEMM」逐元素对比。这一层如果不等价，
// 问题一定在权重的行顺序合并或 xpukernel::split 的切分上，与下游的 conv/gating/
// delta rule 无关。
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(KunlunGemmKernelTest, FusedQkvzProjectionMatchesSeparateGemm) {
  // n1 = conv_dim, n2 = value_dim（0.8B 模型是 6144 : 2048，这里等比缩小）
  constexpr int64_t m = 8, n1 = 96, n2 = 32, k = 64;
  const int64_t n = n1 + n2;

  std::mt19937 rng(911);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> host_x(m * k), host_w1(n1 * k), host_w2(n2 * k);
  for (auto& v : host_x) v = dist(rng);
  for (auto& v : host_w1) v = dist(rng);
  for (auto& v : host_w2) v = dist(rng);

  float *dev_fx = nullptr, *dev_fw1 = nullptr, *dev_fw2 = nullptr;
  float *dev_y1 = nullptr, *dev_y2 = nullptr, *dev_yf1 = nullptr, *dev_yf2 = nullptr;
  bfloat16 *dev_x = nullptr, *dev_w1 = nullptr, *dev_w2 = nullptr, *dev_wf = nullptr;
  bfloat16 *dev_out1 = nullptr, *dev_out2 = nullptr, *dev_outf = nullptr;

  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fx), m * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fw1), n1 * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_fw2), n2 * k * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_y1), m * n1 * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_y2), m * n2 * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_yf1), m * n1 * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_yf2), m * n2 * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_x), m * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_w1), n1 * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_w2), n2 * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_wf), n * k * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_out1), m * n1 * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_out2), m * n2 * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dev_outf), m * n * sizeof(bfloat16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dev_fx, host_x.data(), m * k * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_fw1, host_w1.data(), n1 * k * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dev_fw2, host_w2.data(), n2 * k * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fx, dev_x, m * k)));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fw1, dev_w1, n1 * k)));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fw2, dev_w2, n2 * k)));
  // 合并权重：[w1 rows; w2 rows]。等价于 AutoMergeWeight 的 dim0 字节拼接 ——
  // bf16 是 float32 的子集，float→bf16 后再走 float→bf16 是幂等的，所以分别 cast 到
  // 同一缓冲的两段与「先各自 cast 再 D2D 拼接」逐字节相同。
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fw1, dev_wf, n1 * k)));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, dev_fw2, dev_wf + n1 * k, n2 * k)));

  const float* no_max = nullptr;
  std::vector<float> unfused1(m * n1), unfused2(m * n2), fused1(m * n1), fused2(m * n2);
  {
    XpuTimer timer("FusedQkvz projection equivalence", stream);
    // A：两个独立 GEMM（MatMulLayer 的 w_trans=true 约定）→ 落盘
    ASSERT_EQ(0, (XpuFcFusion<bfloat16, bfloat16, bfloat16>(ctx, dev_x, dev_w1, dev_out1, m, n1, k, false, true, no_max,
                                                            no_max, nullptr)));
    ASSERT_EQ(0, (XpuFcFusion<bfloat16, bfloat16, bfloat16>(ctx, dev_x, dev_w2, dev_out2, m, n2, k, false, true, no_max,
                                                            no_max, nullptr)));
    ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_out1, dev_y1, m * n1)));
    ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_out2, dev_y2, m * n2)));
    XPU_CHECK(xpu_memcpy(unfused1.data(), dev_y1, m * n1 * sizeof(float), XPU_DEVICE_TO_HOST));
    XPU_CHECK(xpu_memcpy(unfused2.data(), dev_y2, m * n2 * sizeof(float), XPU_DEVICE_TO_HOST));

    // B：合并权重一次 GEMM，再按 axis=1 split 成两块 → 落盘
    ASSERT_EQ(0, (XpuFcFusion<bfloat16, bfloat16, bfloat16>(ctx, dev_x, dev_wf, dev_outf, m, n, k, false, true, no_max,
                                                            no_max, nullptr)));
    ASSERT_EQ(0, (XpuSplit<bfloat16>(xpuctx, dev_outf, {dev_out1, dev_out2}, {m, n}, {n1, n2}, /*axis=*/1)));
    ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_out1, dev_yf1, m * n1)));
    ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dev_out2, dev_yf2, m * n2)));
    XPU_CHECK(xpu_memcpy(fused1.data(), dev_yf1, m * n1 * sizeof(float), XPU_DEVICE_TO_HOST));
    XPU_CHECK(xpu_memcpy(fused2.data(), dev_yf2, m * n2 * sizeof(float), XPU_DEVICE_TO_HOST));
  }

  for (int64_t i = 0; i < m * n1; ++i) {
    EXPECT_NEAR(fused1[i], unfused1[i], 0.02f)
        << "qkv block mismatch at " << i << " fused=" << fused1[i] << " separate=" << unfused1[i]
        << " (large gap => merged weight row order or split axis is wrong)";
  }
  for (int64_t i = 0; i < m * n2; ++i) {
    EXPECT_NEAR(fused2[i], unfused2[i], 0.02f)
        << "z block mismatch at " << i << " fused=" << fused2[i] << " separate=" << unfused2[i]
        << " (large gap => merged weight row order or split axis is wrong)";
  }

  for (int64_t i = 0; i < m * n1; ++i) {
    EXPECT_NEAR(fused1[i], unfused1[i], 0.02f)
        << "qkv block mismatch at " << i << " fused=" << fused1[i] << " separate=" << unfused1[i]
        << " (large gap => merged weight row order or split axis is wrong)";
  }
  for (int64_t i = 0; i < m * n2; ++i) {
    EXPECT_NEAR(fused2[i], unfused2[i], 0.02f)
        << "z block mismatch at " << i << " fused=" << fused2[i] << " separate=" << unfused2[i]
        << " (large gap => merged weight row order or split axis is wrong)";
  }

  XPU_CHECK(xpu_free(dev_fx));
  XPU_CHECK(xpu_free(dev_fw1));
  XPU_CHECK(xpu_free(dev_fw2));
  XPU_CHECK(xpu_free(dev_y1));
  XPU_CHECK(xpu_free(dev_y2));
  XPU_CHECK(xpu_free(dev_yf1));
  XPU_CHECK(xpu_free(dev_yf2));
  XPU_CHECK(xpu_free(dev_x));
  XPU_CHECK(xpu_free(dev_w1));
  XPU_CHECK(xpu_free(dev_w2));
  XPU_CHECK(xpu_free(dev_wf));
  XPU_CHECK(xpu_free(dev_out1));
  XPU_CHECK(xpu_free(dev_out2));
  XPU_CHECK(xpu_free(dev_outf));
}

#endif  // ENABLE_KUNLUN

}  // namespace ksana_llm
