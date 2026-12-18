/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// kunlun_gdn_kernel_test.cpp — Kunlun GDN (GatedDeltaNet) kernel-wrapper unit tests.
//
// 覆盖 qwen3.5 昆仑适配新增的 kernels/kunlun/gdn_kernel_wrapper.{h,cpp} 全部算子，
// 每个都对照一份 host 参考实现。由 csrc/kernels/CMakeLists.txt 的
// `file(GLOB .../kunlun/*test.cpp)` 自动并入 kunlun_kernel_test 目标。
//
// 运行：
//   cd build && cmake .. -DWITH_KUNLUN=ON -DWITH_TESTING=ON
//   make kunlun_kernel_test && ./bin/kunlun_kernel_test --gtest_filter='KunlunGdnKernelTest.*'
//
// 关键契约的回归用例：
//   RecGatherZeroedSlotTest      —— fresh slot 的 0 初始状态来自「整槽清零」，gather 照读不跳过
//   SplitQkvDenseTest            —— prefill 的 q/k/v 必须拆成连续张量再进 gated_delta_net
//   Conv1dUpdateMultiSeqTest     —— decode 的 conv1d seqlen 是每序列 1，不是 batch（多 batch）
//   RecGatherScatterFp16CastTest —— gather/scatter 是 state 的 dtype 转换边界（池 FP32 ↔ aux），
//                                    fp16 下的元素宽度 / cast 方向 / canary 越界
//   ChunkDeltaRulePrefillDtypeTest —— prefill 的 delta rule 两种 dtype 都走 chunked，
//                                    且 fp16 必须配 (fp16 qkv, fp16 aux) 这个注册组合
//   （partial-rotary 的 rot_dim 契约在 kunlun_attention_kernel_test.cpp 里）

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "test.h"

#include "device/device_types.h"
#include "device/kunlun/xpu_utils.h"  // XPU_CHECK
#include "kernels/kunlun/gdn_kernel_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"  // kunlun_host::Fp32ToHalf / HalfToFp32（header-only）
#include "runtime/xpu_context.h"            // xmlir_rt::getXpuKernelContext（XpuGdnSplitQKV 用）
#include "utils/logger.h"

namespace ksana_llm {

namespace {

using kunlun_host::Fp32ToHalf;
using kunlun_host::HalfToFp32;

// infer_ops::fused_gdn_gating 的 softplus：beta=1，threshold=20（超过阈值退化为线性）。
inline float Softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// 把 float 量化到目标 dtype 再转回来，让 host 参考和 device 输入用同一组值。
inline float RoundTripBf16(float v) { return HalfToFp32<bfloat16>(Fp32ToHalf<bfloat16>(v)); }
inline float RoundTripFp16(float v) { return HalfToFp32<float16>(Fp32ToHalf<float16>(v)); }

// bf16 的 1 ULP：|v| = f·2^e（f ∈ [0.5,1)，8 位有效数）⇒ ULP = 2^(e-8)。
// 用于和 device 侧 round-to-nearest 的 cast 解耦（host 的 Fp32ToHalf 是截断）。
inline float Bf16Ulp(float v) {
  const float a = std::fabs(v);
  if (!(a > 0.0f)) return 1e-30f;  // 0 / 非有限值的兜底
  int e = 0;
  std::frexp(a, &e);
  return std::ldexp(1.0f, e - 8);
}

// fp32 → fp16 的**位模式**，round-to-nearest-even —— 与设备侧 `xdnn::cast_v2` 的语义一致，
// 而 `kunlun_host::Fp32ToHalf<float16>` 是**截断**（差 1 ULP：0.6 → 截断 0.59960938、
// RNE 0.60009766）。想断言"设备的 cast 结果"时用这个：直接比位模式可以逐元素精确，不必引入
// ULP 容差（ULP 界在跨 2 的幂边界时还要额外小心）。bf16 侧的同类工具是 `Bf16Ulp`。
// 只覆盖 normal 范围（本测试的输入 |v| ∈ [0.1, 0.9]，不碰 subnormal）。
inline uint16_t Fp32ToFp16BitsRne(float v) {
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  const uint32_t sign = (u >> 31) & 0x1u;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
  uint32_t frac = u & 0x7FFFFFu;
  if (exp >= 16) return static_cast<uint16_t>((sign << 15) | 0x7C00u);  // 上溢 → inf
  if (exp <= -15) return static_cast<uint16_t>(sign << 15);             // 下溢 → ±0
  constexpr uint32_t kShift = 13;  // 23 - 10
  uint32_t mant = frac >> kShift;
  const uint32_t rem = frac & ((1u << kShift) - 1u);
  const uint32_t half = 1u << (kShift - 1u);
  if (rem > half || (rem == half && (mant & 1u))) {
    if (++mant == 0x400u) {  // 进位溢出到下一个 2 的幂
      mant = 0;
      if (++exp >= 16) return static_cast<uint16_t>((sign << 15) | 0x7C00u);
    }
  }
  return static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(exp + 15) << 10) | mant);
}

template <typename T>
T* DevAlloc(size_t count) {
  T* p = nullptr;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&p), count * sizeof(T), XPU_MEM_MAIN));
  return p;
}

// 设备侧清零（xpu runtime 没有 xpu_memset，走 H2D 全零缓冲）。
inline void DeviceZero(void* dst, size_t bytes) {
  const std::vector<uint8_t> zeros(bytes, 0);
  XPU_CHECK(xpu_memcpy(dst, zeros.data(), bytes, XPU_HOST_TO_DEVICE));
}

}  // namespace

// 与 kunlun_kernel_test.cpp / kunlun_attention_kernel_test.cpp 同款：进程级 stream +
// xdnn context（xdnn::Context 与 GdnContext = baidu::xpu::api::Context 是同一类型）。
class KunlunGdnKernelTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_current_device(&device_));
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
    // XpuGdnSplitQKV 走 xpukernel（split 算子），需要另一套 context。
    xpuctx_ = xmlir_rt::getXpuKernelContext(/*useCpu=*/false);
    xpuctx_->set_stream(stream_, false);
    XPU_CHECK(xpu_wait(stream_));
  }

  static void TearDownTestSuite() { XPU_CHECK(xpu_wait(stream_)); }

  void SetUp() override { XPU_CHECK(xpu_wait(stream_)); }
  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

 protected:
  static int device_;
  static XPUStream stream_;
  static xdnn::Context* ctx_;
  static xpytorch::xpu::api::Context* xpuctx_;
};

int KunlunGdnKernelTest::device_ = -1;
XPUStream KunlunGdnKernelTest::stream_ = nullptr;
xdnn::Context* KunlunGdnKernelTest::ctx_ = nullptr;
xpytorch::xpu::api::Context* KunlunGdnKernelTest::xpuctx_ = nullptr;

// ── XpuGdnSplitQKV ───────────────────────────────────────────────────────────
// prefill 的 q/k/v 必须从 packed mixed_qkv [T, conv_dim = 2*H*K + HV*V]
// 拆成**连续** [T,H,K] / [T,H,K] / [T,HV,V]，不能靠列偏移直接传给 gated_delta_net
// （该算子没有 stride 形参，契约是 dense）。本测试同时断言"列偏移当指针"的写法不等价：
// mixed_qkv + T*H*K 处按 dense 读到的不是 k。
TEST_F(KunlunGdnKernelTest, SplitQkvDenseTest) {
  // H != HV 且 K != V，避免 2*H*K == HV*V 时两种布局在数值上巧合相等。
  constexpr int64_t T = 5, H = 3, K = 4, HV = 2, V = 6;
  const int64_t q_dim = H * K;            // 12
  const int64_t v_dim = HV * V;           // 12
  const int64_t conv_dim = 2 * q_dim + v_dim;  // 36
  const size_t n = static_cast<size_t>(T) * conv_dim;

  // 每个通道给一个可区分且能精确表示的值（bf16 对 0.25 的整数倍精确）。
  std::vector<uint16_t> h_mixed(n);
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t c = 0; c < conv_dim; ++c) {
      const float val = 0.25f * static_cast<float>(1 + t * conv_dim + c);
      h_mixed[static_cast<size_t>(t) * conv_dim + c] = Fp32ToHalf<bfloat16>(val);
    }
  }

  uint16_t* d_mixed = DevAlloc<uint16_t>(n);
  uint16_t* d_q = DevAlloc<uint16_t>(static_cast<size_t>(T) * q_dim);
  uint16_t* d_k = DevAlloc<uint16_t>(static_cast<size_t>(T) * q_dim);
  uint16_t* d_v = DevAlloc<uint16_t>(static_cast<size_t>(T) * v_dim);
  XPU_CHECK(xpu_memcpy(d_mixed, h_mixed.data(), n * sizeof(uint16_t), XPU_HOST_TO_DEVICE));

  XpuGdnSplitQKV(xpuctx_, d_mixed, d_q, d_k, d_v, T, H, K, HV, V, DataType::TYPE_BF16);
  XPU_CHECK(xpu_wait(stream_));

  std::vector<uint16_t> h_q(static_cast<size_t>(T) * q_dim), h_k(static_cast<size_t>(T) * q_dim),
      h_v(static_cast<size_t>(T) * v_dim);
  XPU_CHECK(xpu_memcpy(h_q.data(), d_q, h_q.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_k.data(), d_k, h_k.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_v.data(), d_v, h_v.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST));

  bool dense_matches_packed_offsets = true;  // 列偏移当指针的写法只在 T == 1 时等价
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t c = 0; c < q_dim; ++c) {
      const size_t row = static_cast<size_t>(t) * conv_dim;
      // q[t] = mixed[t, 0:q_dim]，k[t] = mixed[t, q_dim:2*q_dim]
      EXPECT_EQ(h_q[static_cast<size_t>(t) * q_dim + c], h_mixed[row + c]) << "q mismatch t=" << t << " c=" << c;
      EXPECT_EQ(h_k[static_cast<size_t>(t) * q_dim + c], h_mixed[row + q_dim + c])
          << "k mismatch t=" << t << " c=" << c;
      // 列偏移写法等价于把 k 当 "mixed + T*q_dim 之后的 dense [T,q_dim]"。
      if (h_k[static_cast<size_t>(t) * q_dim + c] !=
          h_mixed[(static_cast<size_t>(T) * q_dim + static_cast<size_t>(t) * q_dim + c) % n]) {
        dense_matches_packed_offsets = false;
      }
    }
    for (int64_t c = 0; c < v_dim; ++c) {
      EXPECT_EQ(h_v[static_cast<size_t>(t) * v_dim + c], h_mixed[static_cast<size_t>(t) * conv_dim + 2 * q_dim + c])
          << "v mismatch t=" << t << " c=" << c;
    }
  }
  EXPECT_FALSE(dense_matches_packed_offsets)
      << "T > 1 时 mixed_qkv 的列偏移布局与 dense [T,H,K] 必须不同（否则本用例失去意义）";

  XPU_CHECK(xpu_free(d_mixed));
  XPU_CHECK(xpu_free(d_q));
  XPU_CHECK(xpu_free(d_k));
  XPU_CHECK(xpu_free(d_v));
}

// ── XpuGdnDeinterleaveBa ─────────────────────────────────────────────────────
// in_proj_ba 输出 [T, 2*HV]（每行前 HV 列 = b、后 HV 列 = a）
// → 连续 [2, T, HV]（行 0 = b、行 1 = a）。纯拷贝，按位比较。
TEST_F(KunlunGdnKernelTest, DeinterleaveBaTest) {
  constexpr int64_t T = 3, HV = 2;
  std::vector<uint16_t> h_ba(static_cast<size_t>(T) * 2 * HV);
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t h = 0; h < HV; ++h) {
      h_ba[static_cast<size_t>(t) * 2 * HV + h] = Fp32ToHalf<bfloat16>(10.0f * t + h + 1.0f);            // b
      h_ba[static_cast<size_t>(t) * 2 * HV + HV + h] = Fp32ToHalf<bfloat16>(100.0f + 10.0f * t + h);      // a
    }
  }

  uint16_t* d_ba = DevAlloc<uint16_t>(h_ba.size());
  uint16_t* d_ab = DevAlloc<uint16_t>(static_cast<size_t>(2) * T * HV);
  XPU_CHECK(xpu_memcpy(d_ba, h_ba.data(), h_ba.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE));

  XpuGdnDeinterleaveBa(ctx_, d_ba, d_ab, T, HV, DataType::TYPE_BF16);
  XPU_CHECK(xpu_wait(stream_));

  std::vector<uint16_t> h_ab(static_cast<size_t>(2) * T * HV);
  XPU_CHECK(xpu_memcpy(h_ab.data(), d_ab, h_ab.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST));

  for (int64_t t = 0; t < T; ++t) {
    for (int64_t h = 0; h < HV; ++h) {
      // 行 0 = b，行 1 = a（元素位完全相同，故用 EQ 而非 NEAR）
      EXPECT_EQ(h_ab[static_cast<size_t>(t) * HV + h], h_ba[static_cast<size_t>(t) * 2 * HV + h])
          << "b mismatch t=" << t << " h=" << h;
      EXPECT_EQ(h_ab[static_cast<size_t>(T) * HV + static_cast<size_t>(t) * HV + h],
                h_ba[static_cast<size_t>(t) * 2 * HV + HV + h])
          << "a mismatch t=" << t << " h=" << h;
    }
  }

  XPU_CHECK(xpu_free(d_ba));
  XPU_CHECK(xpu_free(d_ab));
}

// ── XpuGdnConv1dUpdate（decode）───────────────────────────────────────────────
// seqlen 是**每序列** token 数（decode 恒为 1），batch 才是序列数；填错会让 xpudnn
// 按 [batch, batch, dim] 读 x。本用例同时校验输出值与每条序列各自的 state 行。
TEST_F(KunlunGdnKernelTest, Conv1dUpdateMultiSeqTest) {
  constexpr int64_t dim = 128, width = 4, state_len = 3, num_cache_lines = 3, batch = 2;
  // 取值都落在 0.25 的整数倍上，bf16 可精确表示，便于用 EQ 校验 state。
  auto w_val = [](int64_t c, int64_t k) { return 0.25f * static_cast<float>(1 + (c + k) % 4); };  // 0.25..1.0
  auto x_val = [](int64_t b, int64_t c) { return 0.5f * static_cast<float>(1 + (b + c) % 4); };    // 0.5..2.0

  std::vector<uint16_t> h_w(static_cast<size_t>(dim) * width);
  for (int64_t c = 0; c < dim; ++c)
    for (int64_t k = 0; k < width; ++k)
      h_w[static_cast<size_t>(c) * width + k] = Fp32ToHalf<bfloat16>(w_val(c, k));

  std::vector<uint16_t> h_x(static_cast<size_t>(batch) * dim);
  for (int64_t b = 0; b < batch; ++b)
    for (int64_t c = 0; c < dim; ++c)
      h_x[static_cast<size_t>(b) * dim + c] = Fp32ToHalf<bfloat16>(x_val(b, c));

  const int32_t h_idx[batch] = {1, 2};  // slot 0 = NULL 哨兵
  const size_t pool_elems = static_cast<size_t>(num_cache_lines) * state_len * dim;
  // slot 内布局 = NWC 的 [state_len, dim]（xpudnn is_ncw=false 契约），slot 步长 = state_len*dim。
  const int64_t slot_stride = state_len * dim;

  uint16_t* d_x = DevAlloc<uint16_t>(h_x.size());
  uint16_t* d_w = DevAlloc<uint16_t>(h_w.size());
  uint16_t* d_pool = DevAlloc<uint16_t>(pool_elems);
  int32_t* d_idx = DevAlloc<int32_t>(batch);
  XPU_CHECK(xpu_memcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_idx, h_idx, batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  DeviceZero(d_pool, pool_elems * sizeof(uint16_t));

  XpuGdnConv1dUpdate(ctx_, d_x, d_w, d_pool, d_idx, dim, width, /*seqlen=*/1, num_cache_lines, state_len,
                     /*batch_size=*/batch, /*conv_state_stride0=*/slot_stride, /*silu_activation=*/true,
                     DataType::TYPE_BF16);
  XPU_CHECK(xpu_wait(stream_));

  std::vector<uint16_t> h_x_out(h_x.size()), h_pool(pool_elems);
  XPU_CHECK(xpu_memcpy(h_x_out.data(), d_x, h_x_out.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_pool.data(), d_pool, h_pool.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST));

  // 历史 state 全零 ⇒ 因果卷积只剩最后一个 tap：out[b][c] = silu(w[c][width-1] * x[b][c])。
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < dim; ++c) {
      const float xb = HalfToFp32<bfloat16>(h_x[static_cast<size_t>(b) * dim + c]);
      const float w_last = HalfToFp32<bfloat16>(h_w[static_cast<size_t>(c) * width + (width - 1)]);
      const float v = w_last * xb;
      const float ref = v / (1.0f + std::exp(-v));
      const float got = HalfToFp32<bfloat16>(h_x_out[static_cast<size_t>(b) * dim + c]);
      EXPECT_NEAR(got, ref, 0.02f + 0.01f * std::fabs(ref)) << "x out mismatch b=" << b << " c=" << c;

      // 状态滑动：新窗口 = [state[1], state[2], x_b] = [0, 0, x_b]，且必须落在自己的 slot 行。
      const size_t row = static_cast<size_t>(h_idx[b]) * state_len * dim;
      EXPECT_EQ(h_pool[row + 0 * dim + c], Fp32ToHalf<bfloat16>(0.0f)) << "state[0] b=" << b << " c=" << c;
      EXPECT_EQ(h_pool[row + 1 * dim + c], Fp32ToHalf<bfloat16>(0.0f)) << "state[1] b=" << b << " c=" << c;
      EXPECT_EQ(h_pool[row + 2 * dim + c], h_x[static_cast<size_t>(b) * dim + c])
          << "state[2] must be seq " << b << "'s token, c=" << c;
    }
  }
  // 两条序列输入不同 ⇒ 输出必须不同（相同说明只算了一条 / 读串了行）。
  EXPECT_NE(h_x_out[0], h_x_out[static_cast<size_t>(dim)])
      << "batch > 1 时各序列输出不应相同（seqlen 传错会退化成整段错位）";

  XPU_CHECK(xpu_free(d_x));
  XPU_CHECK(xpu_free(d_w));
  XPU_CHECK(xpu_free(d_pool));
  XPU_CHECK(xpu_free(d_idx));
}

// ── XpuGdnGating ─────────────────────────────────────────────────────────────
// g = -exp(A_log) * softplus(a + dt_bias)，beta = sigmoid(b)。
// BF16 路径 g/beta 为 FP32（aux=4）；FP16 路径为 FP16（aux=2）。
TEST_F(KunlunGdnKernelTest, GatingBf16Test) {
  constexpr int64_t T = 3, HV = 4;
  const size_t n = static_cast<size_t>(T) * HV;

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist_a(-2.0f, 2.0f), dist_dtb(-1.0f, 1.0f), dist_alog(-1.0f, 1.0f),
      dist_b(-3.0f, 3.0f);

  std::vector<uint16_t> h_a(n), h_b(n);
  std::vector<float> h_alog(HV), h_dtb(HV);
  for (size_t i = 0; i < n; ++i) {
    h_a[i] = Fp32ToHalf<bfloat16>(dist_a(rng));
    h_b[i] = Fp32ToHalf<bfloat16>(dist_b(rng));
  }
  for (int64_t h = 0; h < HV; ++h) {
    h_alog[h] = dist_alog(rng);
    h_dtb[h] = dist_dtb(rng);
  }

  uint16_t* d_a = DevAlloc<uint16_t>(n);
  uint16_t* d_b = DevAlloc<uint16_t>(n);
  float* d_alog = DevAlloc<float>(HV);
  float* d_dtb = DevAlloc<float>(HV);
  float* d_g = DevAlloc<float>(n);
  float* d_beta = DevAlloc<float>(n);
  XPU_CHECK(xpu_memcpy(d_a, h_a.data(), n * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_b, h_b.data(), n * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_alog, h_alog.data(), HV * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_dtb, h_dtb.data(), HV * sizeof(float), XPU_HOST_TO_DEVICE));

  XpuGdnGating(ctx_, d_a, d_b, d_alog, d_dtb, d_g, d_beta, T, HV, DataType::TYPE_BF16);
  XPU_CHECK(xpu_wait(stream_));

  std::vector<float> h_g(n), h_beta(n);
  XPU_CHECK(xpu_memcpy(h_g.data(), d_g, n * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_beta.data(), d_beta, n * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int64_t t = 0; t < T; ++t) {
    for (int64_t h = 0; h < HV; ++h) {
      const size_t i = static_cast<size_t>(t) * HV + h;
      // 参考用 bf16 量化后的 a/b（与 device 输入同值）
      const float a_q = RoundTripBf16(HalfToFp32<bfloat16>(h_a[i]));
      const float b_q = RoundTripBf16(HalfToFp32<bfloat16>(h_b[i]));
      const float g_ref = -std::exp(h_alog[h]) * Softplus(a_q + h_dtb[h]);
      const float beta_ref = 1.0f / (1.0f + std::exp(-b_q));
      EXPECT_NEAR(h_g[i], g_ref, 2e-3f) << "g mismatch i=" << i;
      EXPECT_NEAR(h_beta[i], beta_ref, 2e-3f) << "beta mismatch i=" << i;
    }
  }

  XPU_CHECK(xpu_free(d_a));
  XPU_CHECK(xpu_free(d_b));
  XPU_CHECK(xpu_free(d_alog));
  XPU_CHECK(xpu_free(d_dtb));
  XPU_CHECK(xpu_free(d_g));
  XPU_CHECK(xpu_free(d_beta));
}

TEST_F(KunlunGdnKernelTest, GatingFp16Test) {
  constexpr int64_t T = 3, HV = 4;
  const size_t n = static_cast<size_t>(T) * HV;

  std::mt19937 rng(11);
  std::uniform_real_distribution<float> dist_a(-2.0f, 2.0f), dist_dtb(-1.0f, 1.0f), dist_alog(-1.0f, 1.0f),
      dist_b(-3.0f, 3.0f);

  std::vector<uint16_t> h_a(n), h_b(n);
  std::vector<float> h_alog(HV), h_dtb(HV);
  for (size_t i = 0; i < n; ++i) {
    h_a[i] = Fp32ToHalf<float16>(dist_a(rng));
    h_b[i] = Fp32ToHalf<float16>(dist_b(rng));
  }
  for (int64_t h = 0; h < HV; ++h) {
    h_alog[h] = dist_alog(rng);
    h_dtb[h] = dist_dtb(rng);
  }

  uint16_t* d_a = DevAlloc<uint16_t>(n);
  uint16_t* d_b = DevAlloc<uint16_t>(n);
  float* d_alog = DevAlloc<float>(HV);
  float* d_dtb = DevAlloc<float>(HV);
  uint16_t* d_g = DevAlloc<uint16_t>(n);  // FP16 路径 aux = 2
  uint16_t* d_beta = DevAlloc<uint16_t>(n);
  XPU_CHECK(xpu_memcpy(d_a, h_a.data(), n * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_b, h_b.data(), n * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_alog, h_alog.data(), HV * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_dtb, h_dtb.data(), HV * sizeof(float), XPU_HOST_TO_DEVICE));

  XpuGdnGating(ctx_, d_a, d_b, d_alog, d_dtb, d_g, d_beta, T, HV, DataType::TYPE_FP16);
  XPU_CHECK(xpu_wait(stream_));

  // FP16 路径 g/beta 元素 = FP16（GdnAuxElemSize(TYPE_FP16) == 2），读回必须按 uint16_t 取，
  // 否则 D2H 要拷 2× 字节数、越界报 -707。
  std::vector<uint16_t> h_g(n), h_beta(n);
  XPU_CHECK(xpu_memcpy(h_g.data(), d_g, n * sizeof(uint16_t), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_beta.data(), d_beta, n * sizeof(uint16_t), XPU_DEVICE_TO_HOST));

  for (size_t i = 0; i < n; ++i) {
    const int64_t h = static_cast<int64_t>(i % HV);
    const float a_q = RoundTripFp16(HalfToFp32<float16>(h_a[i]));
    const float b_q = RoundTripFp16(HalfToFp32<float16>(h_b[i]));
    const float g_ref = -std::exp(h_alog[h]) * Softplus(a_q + h_dtb[h]);
    const float beta_ref = 1.0f / (1.0f + std::exp(-b_q));
    EXPECT_NEAR(HalfToFp32<float16>(h_g[i]), g_ref, 2e-2f) << "g mismatch i=" << i;
    EXPECT_NEAR(HalfToFp32<float16>(h_beta[i]), beta_ref, 2e-2f) << "beta mismatch i=" << i;
  }

  XPU_CHECK(xpu_free(d_a));
  XPU_CHECK(xpu_free(d_b));
  XPU_CHECK(xpu_free(d_alog));
  XPU_CHECK(xpu_free(d_dtb));
  XPU_CHECK(xpu_free(d_g));
  XPU_CHECK(xpu_free(d_beta));
}

// ── XpuGdnRmsNormGated ───────────────────────────────────────────────────────
// y = rms_norm(x) * silu(z)（norm_before_gate=true, is_rms_norm=true, group_size=n）。
TEST_F(KunlunGdnKernelTest, RmsNormGatedBf16Test) {
  constexpr int64_t m = 4, n = 8;
  constexpr float eps = 1e-6f;

  std::mt19937 rng(3);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  std::vector<uint16_t> h_x(m * n), h_z(m * n), h_w(n);
  for (size_t i = 0; i < h_x.size(); ++i) {
    h_x[i] = Fp32ToHalf<bfloat16>(dist(rng));
    h_z[i] = Fp32ToHalf<bfloat16>(dist(rng));
  }
  for (int64_t j = 0; j < n; ++j) h_w[j] = Fp32ToHalf<bfloat16>(0.5f + 0.1f * j);

  uint16_t* d_x = DevAlloc<uint16_t>(m * n);
  uint16_t* d_z = DevAlloc<uint16_t>(m * n);
  uint16_t* d_w = DevAlloc<uint16_t>(n);
  uint16_t* d_y = DevAlloc<uint16_t>(m * n);
  XPU_CHECK(xpu_memcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_z, h_z.data(), h_z.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_w, h_w.data(), n * sizeof(uint16_t), XPU_HOST_TO_DEVICE));

  XpuGdnRmsNormGated(ctx_, d_x, d_y, d_z, d_w, m, n, eps, DataType::TYPE_BF16);
  XPU_CHECK(xpu_wait(stream_));

  std::vector<uint16_t> h_y(m * n);
  XPU_CHECK(xpu_memcpy(h_y.data(), d_y, h_y.size() * sizeof(uint16_t), XPU_DEVICE_TO_HOST));

  for (int64_t i = 0; i < m; ++i) {
    float sumsq = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
      const float x = HalfToFp32<bfloat16>(h_x[i * n + j]);
      sumsq += x * x;
    }
    const float rstd = 1.0f / std::sqrt(sumsq / static_cast<float>(n) + eps);
    for (int64_t j = 0; j < n; ++j) {
      const float x = HalfToFp32<bfloat16>(h_x[i * n + j]);
      const float z = HalfToFp32<bfloat16>(h_z[i * n + j]);
      const float w = HalfToFp32<bfloat16>(h_w[j]);
      const float silu = z / (1.0f + std::exp(-z));
      const float ref = x * rstd * w * silu;
      EXPECT_NEAR(HalfToFp32<bfloat16>(h_y[i * n + j]), ref, 3e-2f) << "i=" << i << " j=" << j;
    }
  }

  XPU_CHECK(xpu_free(d_x));
  XPU_CHECK(xpu_free(d_z));
  XPU_CHECK(xpu_free(d_w));
  XPU_CHECK(xpu_free(d_y));
}

// ── XpuGdnCast ───────────────────────────────────────────────────────────────
TEST_F(KunlunGdnKernelTest, CastRoundTripTest) {
  constexpr int64_t n = 16;
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

  std::vector<float> h_src(n);
  for (auto& v : h_src) v = dist(rng);

  float* d_src = DevAlloc<float>(n);
  uint16_t* d_half = DevAlloc<uint16_t>(n);
  float* d_back = DevAlloc<float>(n);
  XPU_CHECK(xpu_memcpy(d_src, h_src.data(), n * sizeof(float), XPU_HOST_TO_DEVICE));

  XpuGdnCast(ctx_, d_src, d_half, n, DataType::TYPE_FP32, DataType::TYPE_BF16);
  XpuGdnCast(ctx_, d_half, d_back, n, DataType::TYPE_BF16, DataType::TYPE_FP32);
  XPU_CHECK(xpu_wait(stream_));

  std::vector<float> h_back(n);
  XPU_CHECK(xpu_memcpy(h_back.data(), d_back, n * sizeof(float), XPU_DEVICE_TO_HOST));
  // device 的 fp32→bf16 是 round-to-nearest，而 host 侧 kunlun_host::Fp32ToHalf<bfloat16>
  // 是**截断**（u >> 16），两者最多差 1 个 bf16 ULP —— 所以判据必须按 ULP，而不是绝对容差
  // （|v|≈3.5 时 1 ULP = 0.015625，用 1e-3 比必然"失败"）。
  for (int64_t i = 0; i < n; ++i) {
    EXPECT_LE(std::fabs(h_back[i] - h_src[i]), Bf16Ulp(h_src[i]))
        << "i=" << i << " src=" << h_src[i] << " back=" << h_back[i];
  }

  XPU_CHECK(xpu_free(d_src));
  XPU_CHECK(xpu_free(d_half));
  XPU_CHECK(xpu_free(d_back));
}

// ── XpuGdnRecGather：fresh slot 的 0 初始状态来自整槽清零 ────────────────────
// builder 分配 new slot 时把整块（conv + rec）一次清零（ResetFreshGdnSlot 的 slot-major
// 分支），所以 gather 对 fresh seq **不跳过池行** —— 那里就是 0，正是 delta rule 需要的
// h0。这个用例盯住该契约：池行是 0 ⇒ out 该行逐元素 0；且 gather 必须真的读池。
TEST_F(KunlunGdnKernelTest, RecGatherZeroedSlotTest) {
  constexpr int64_t HV = 2, K = 2, V = 2;
  constexpr int64_t num_slots = 3;
  const size_t per = static_cast<size_t>(HV) * K * V;  // 每 slot rec 元素数
  const int64_t row_stride_elems = static_cast<int64_t>(per);

  // slot 1 = 0（new slot 整槽清零后的样子）；slot 2 = 一组可辨识值；其余灌 NaN
  // —— 只要 gather 跨到别的行，输出立刻可见。
  std::vector<float> h_pool(static_cast<size_t>(num_slots) * per, std::nanf(""));
  for (size_t i = 0; i < per; ++i) h_pool[per + i] = 0.0f;
  for (size_t i = 0; i < per; ++i) h_pool[2 * per + i] = static_cast<float>(i) + 1.0f;

  float* d_pool = DevAlloc<float>(h_pool.size());
  XPU_CHECK(xpu_memcpy(d_pool, h_pool.data(), h_pool.size() * sizeof(float), XPU_HOST_TO_DEVICE));

  const int32_t h_slots[2] = {1, 2};
  float* d_out = DevAlloc<float>(2 * per);
  XpuGdnRecGather(ctx_, d_pool, h_slots, /*num_seqs=*/2, HV, K, V, row_stride_elems, d_out,
                  /*tmp_f32=*/nullptr, DataType::TYPE_BF16);
  XPU_CHECK(xpu_wait(stream_));

  std::vector<float> h_out(2 * per);
  XPU_CHECK(xpu_memcpy(h_out.data(), d_out, 2 * per * sizeof(float), XPU_DEVICE_TO_HOST));

  // seq 0（fresh slot 1）：整行必须是 0。
  for (size_t i = 0; i < per; ++i) {
    EXPECT_EQ(h_out[i], 0.0f) << "fresh (zeroed) slot must gather to zero, i=" << i;
  }
  // seq 1（有状态 slot 2）：out[1,h,k,v] = pool[slot][h,v,k]（[HV,V,K]→[HV,K,V]）
  for (int64_t h = 0; h < HV; ++h) {
    for (int64_t k = 0; k < K; ++k) {
      for (int64_t v = 0; v < V; ++v) {
        // 池内 [HV, V, K]
        const size_t src = 2 * per + static_cast<size_t>(h) * V * K + static_cast<size_t>(v) * K + k;
        // gather 输出 [HV, K, V]
        const size_t dst = per + static_cast<size_t>(h) * K * V + static_cast<size_t>(k) * V + v;
        EXPECT_EQ(h_out[dst], h_pool[src]) << "h=" << h << " k=" << k << " v=" << v;
      }
    }
  }

  XPU_CHECK(xpu_free(d_pool));
  XPU_CHECK(xpu_free(d_out));
}

// ── XpuGdnRecGather / Scatter：FP16 的 cast 边界（池 FP32 ↔ 算子侧 FP16）─────────
// 背景：state 池恒 FP32（decode 的 packed_decode 要求 h0_source 为 float*），而 fp16 激活下
// xfa::gated_delta_net 的 T_AUX 是 **fp16**（SDK 只注册 (fp16 qkv, fp16 aux)），所以
// gather/scatter 是「池 FP32 ↔ 算子侧 aux」的转换边界 —— 见 GdnAuxDtype。
//
// 这个用例盯住三件事（任何一件错了都会**每个 prefill 步**污染 state，症状是"精度慢慢变差"
// 而不是乱码，很难从整模型输出反推）：
//   1. **元素宽度**：out 只有 S*per*2 字节，gather 必须只写这么多 —— 用尾随 canary 检查；
//      宽度配错（把 fp16 当 fp32 写）会越界 2×。
//   2. **cast 方向与是否真的量化**：池(fp32) → out(fp16) → 池(fp32) 往返后，池必须等于原值
//      **量化到 fp16**，而不是被当同类型直接搬运（那样往返无损 ⇒ 根本没 cast）。
//   3. **fresh slot 读出来就是 0**（整槽清零的契约；fp16 下也是 0 位模式）。
//
// ⚠ 比较口径：host 的 `Fp32ToHalf<float16>` 是**截断**，设备 `xdnn::cast_v2` 是
// **round-to-nearest**，两者最多差 1 fp16 ULP —— 所以**不能**拿 `RoundTripFp16` 做逐元素
// 精确断言（0.6 就会挂：截断 0.59960938 vs RNE 0.60009766，差的正是 2^-11 = 1 ULP）。
// 这里用 `Fp32ToFp16BitsRne` 造一份与设备语义一致的参考，**直接比 fp16 位模式**。
TEST_F(KunlunGdnKernelTest, RecGatherScatterFp16CastTest) {
  constexpr int64_t num_seqs = 2, HV = 2, K = 3, V = 2;
  const size_t per = static_cast<size_t>(HV) * K * V;
  const int64_t row_stride_elems = static_cast<int64_t>(per);
  const int32_t h_slots[2] = {1, 2};

  // 池里的值取 fp16 不能精确表示的数（0.1 步长），这样"是否真的 cast 了"可判：
  // 若往返无损 ⇒ 根本没走 cast；若位模式等于 Fp32ToFp16BitsRne 的结果 ⇒ cast 正确。
  std::vector<float> h_pool(static_cast<size_t>(3) * per);
  for (size_t i = 0; i < h_pool.size(); ++i) h_pool[i] = 0.1f * static_cast<float>(i % 17) - 0.7f;
  // slot 2 = fresh slot（builder 整槽清零后的状态）：gather 照读，结果必须是 0。
  for (size_t i = 0; i < per; ++i) h_pool[2 * per + i] = 0.0f;

  float* d_pool = DevAlloc<float>(h_pool.size());
  XPU_CHECK(xpu_memcpy(d_pool, h_pool.data(), h_pool.size() * sizeof(float), XPU_HOST_TO_DEVICE));

  // out/in = fp16 [S*per] + 64 字节 canary（越界写检查）。
  const size_t out_bytes = static_cast<size_t>(num_seqs) * per * sizeof(uint16_t);
  const size_t canary_bytes = 64;
  constexpr uint8_t kCanary = 0xA5;
  uint8_t* d_out = DevAlloc<uint8_t>(out_bytes + canary_bytes);
  std::vector<uint8_t> h_canary(canary_bytes, kCanary);
  XPU_CHECK(xpu_memcpy(d_out + out_bytes, h_canary.data(), canary_bytes, XPU_HOST_TO_DEVICE));
  // FP16 路径必须给 tmp_f32（transpose 的 fp32 中转）。
  float* d_tmp = DevAlloc<float>(per);

  // (a) seq 1 落在 fresh slot 2（整槽已清零）⇒ 该行必须是 0。
  XpuGdnRecGather(ctx_, d_pool, h_slots, num_seqs, HV, K, V, row_stride_elems, d_out, d_tmp,
                  DataType::TYPE_FP16);
  XPU_CHECK(xpu_wait(stream_));

  std::vector<uint16_t> h_out(static_cast<size_t>(num_seqs) * per);
  XPU_CHECK(xpu_memcpy(h_out.data(), d_out, out_bytes, XPU_DEVICE_TO_HOST));

  // 1) canary 完好 ⇒ 没有越界写。
  std::vector<uint8_t> h_canary_out(canary_bytes);
  XPU_CHECK(xpu_memcpy(h_canary_out.data(), d_out + out_bytes, canary_bytes, XPU_DEVICE_TO_HOST));
  for (size_t i = 0; i < canary_bytes; ++i) {
    EXPECT_EQ(h_canary_out[i], kCanary) << "gather wrote past out[] at +" << i;
  }

  // 2) seq 0：out[h,k,v] = pool[slot 1][h,v,k]，且是 **RNE** 量化到 fp16 的位模式。
  size_t quantized = 0;  // 统计"确实被量化过"的元素数，用来证明 cast 真的发生了
  for (int64_t h = 0; h < HV; ++h) {
    for (int64_t k = 0; k < K; ++k) {
      for (int64_t v = 0; v < V; ++v) {
        const size_t src = per + static_cast<size_t>(h) * V * K + static_cast<size_t>(v) * K + k;
        const size_t dst = static_cast<size_t>(h) * K * V + static_cast<size_t>(k) * V + v;
        const uint16_t want_bits = Fp32ToFp16BitsRne(h_pool[src]);
        EXPECT_EQ(h_out[dst], want_bits) << "fp16 gather cast mismatch h=" << h << " k=" << k << " v=" << v
                                        << " src=" << h_pool[src] << " got=" << HalfToFp32<float16>(h_out[dst])
                                        << " want=" << HalfToFp32<float16>(want_bits);
        // fp16 表示不了的原值，量化后必须**变了**（否则说明根本没 cast，只是搬运 fp32）。
        if (HalfToFp32<float16>(want_bits) != h_pool[src]) {
          ++quantized;
          EXPECT_NE(HalfToFp32<float16>(h_out[dst]), h_pool[src])
              << "gather did not quantize to fp16 at h=" << h << " k=" << k << " v=" << v;
        }
      }
    }
  }
  EXPECT_GT(quantized, 0u) << "test inputs are all fp16-exact; the cast check would be vacuous";
  // 3) seq 1（fresh slot，池行被整槽清零）⇒ 整行为 0。
  for (size_t i = 0; i < per; ++i) {
    EXPECT_EQ(h_out[per + i], Fp32ToHalf<float16>(0.0f)) << "fresh (zeroed) fp16 row must be zero, i=" << i;
  }

  // (b) 往返：把 out 的 seq 0 行 scatter 回池，池里该行必须等于原值 RNE 量化到 fp16 再解回来。
  //     （若 scatter 把 fp16 当 fp32 读，池会被写成垃圾。）
  XpuGdnRecScatter(ctx_, d_pool, h_slots, /*num_seqs=*/1, HV, K, V, row_stride_elems, d_out, d_tmp,
                   DataType::TYPE_FP16, /*terminal_host=*/nullptr);
  XPU_CHECK(xpu_wait(stream_));

  std::vector<float> h_pool_out(h_pool.size());
  XPU_CHECK(xpu_memcpy(h_pool_out.data(), d_pool, h_pool.size() * sizeof(float), XPU_DEVICE_TO_HOST));
  size_t scatter_quantized = 0;
  for (size_t i = 0; i < per; ++i) {
    // 池内 slot 1 的 [h,v,k] 位置对应 out 的 [h,k,v]。
    const size_t h = i / (V * K);
    const size_t rem = i % (V * K);
    const size_t v = rem / K;
    const size_t k = rem % K;
    const size_t out_idx = h * K * V + k * V + v;
    // fp16→fp32 精确，所以池里必须**逐位**等于「RNE 量化到 fp16 再解回 fp32」的值。
    const float want = HalfToFp32<float16>(Fp32ToFp16BitsRne(h_pool[per + i]));
    EXPECT_FLOAT_EQ(h_pool_out[per + i], want)
        << "fp16 scatter round-trip mismatch at pool idx " << i << " (out_idx=" << out_idx << ") got="
        << h_pool_out[per + i] << " want=" << want;
    if (want != h_pool[per + i]) {
      ++scatter_quantized;
      EXPECT_NE(h_pool_out[per + i], h_pool[per + i]) << "scatter did not quantize to fp16 at pool idx " << i;
    }
  }
  EXPECT_GT(scatter_quantized, 0u) << "no element was actually quantized; the scatter cast check is vacuous";
  // seq 1 的池行（slot 2）没有被 scatter（num_seqs=1）⇒ 保持原值。
  for (size_t i = 0; i < per; ++i) {
    EXPECT_FLOAT_EQ(h_pool_out[2 * per + i], h_pool[2 * per + i]) << "untouched pool row changed at " << i;
  }

  XPU_CHECK(xpu_free(d_pool));
  XPU_CHECK(xpu_free(d_out));
  XPU_CHECK(xpu_free(d_tmp));
}

// ── XpuGdnRecScatter / Gather 往返（BF16：aux = FP32，纯 transpose，无 cast）─────
// scatter 写池（[HV,K,V] → 池内 [HV,V,K]），gather 再读回，必须逐元素还原。
TEST_F(KunlunGdnKernelTest, RecScatterGatherRoundTripTest) {
  constexpr int64_t num_seqs = 2, HV = 2, K = 3, V = 2;
  const size_t per = static_cast<size_t>(HV) * K * V;
  const int64_t row_stride_elems = static_cast<int64_t>(per);

  std::vector<float> h_src(static_cast<size_t>(num_seqs) * per);
  for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = static_cast<float>(i) * 0.25f - 3.0f;

  const int32_t h_slots[2] = {1, 2};

  float* d_pool = DevAlloc<float>(static_cast<size_t>(3) * per);
  float* d_src = DevAlloc<float>(h_src.size());
  float* d_dst = DevAlloc<float>(h_src.size());
  XPU_CHECK(xpu_memcpy(d_pool, std::vector<float>(static_cast<size_t>(3) * per, 0.0f).data(),
                       static_cast<size_t>(3) * per * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_src, h_src.data(), h_src.size() * sizeof(float), XPU_HOST_TO_DEVICE));

  XpuGdnRecScatter(ctx_, d_pool, h_slots, num_seqs, HV, K, V, row_stride_elems, d_src, /*tmp_f32=*/nullptr,
                   DataType::TYPE_BF16, /*terminal_host=*/nullptr);
  // 不预零 d_dst：gather 会写满所有行，漏写会以"未初始化值"直接失败。
  XpuGdnRecGather(ctx_, d_pool, h_slots, num_seqs, HV, K, V, row_stride_elems, d_dst,
                  /*tmp_f32=*/nullptr, DataType::TYPE_BF16);
  XPU_CHECK(xpu_wait(stream_));

  std::vector<float> h_dst(h_src.size());
  XPU_CHECK(xpu_memcpy(h_dst.data(), d_dst, h_dst.size() * sizeof(float), XPU_DEVICE_TO_HOST));
  for (size_t i = 0; i < h_src.size(); ++i) {
    EXPECT_EQ(h_dst[i], h_src[i]) << "round-trip mismatch i=" << i;
  }

  XPU_CHECK(xpu_free(d_pool));
  XPU_CHECK(xpu_free(d_src));
  XPU_CHECK(xpu_free(d_dst));
}

// ── XpuGdnRecScatter：terminal seq 跳过回写 ───────────────────────────────────
// terminal_host[s] == 1 的 seq 不得写池 —— 该请求在本步之后结束（判据见 builder 里的
// prefill_terminal），池里那一行不会再被读。本用例同时覆盖「跳过的 seq 保持原值」与
// 「未跳过的 seq 正常写回」，以及「全 terminal ⇒ 整个调用 no-op」。
TEST_F(KunlunGdnKernelTest, RecScatterSkipsTerminalSeqTest) {
  constexpr int64_t num_seqs = 2, HV = 2, K = 3, V = 2;
  const size_t per = static_cast<size_t>(HV) * K * V;
  const int64_t row_stride_elems = static_cast<int64_t>(per);
  const int32_t h_slots[2] = {1, 2};

  std::vector<float> h_src(static_cast<size_t>(num_seqs) * per);
  for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = static_cast<float>(i) * 0.25f + 1.0f;
  // 池内两行先填一个可辨识的哨兵：跳过的行必须原样保留。
  constexpr float kSentinel = -7.0f;
  std::vector<float> h_pool(static_cast<size_t>(3) * per, kSentinel);

  float* d_pool = DevAlloc<float>(h_pool.size());
  float* d_src = DevAlloc<float>(h_src.size());
  XPU_CHECK(xpu_memcpy(d_pool, h_pool.data(), h_pool.size() * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_src, h_src.data(), h_src.size() * sizeof(float), XPU_HOST_TO_DEVICE));

  // seq 0 terminal（跳过）、seq 1 需要回写。
  const uint8_t h_terminal[2] = {1, 0};
  XpuGdnRecScatter(ctx_, d_pool, h_slots, num_seqs, HV, K, V, row_stride_elems, d_src, /*tmp_f32=*/nullptr,
                   DataType::TYPE_BF16, h_terminal);
  XPU_CHECK(xpu_wait(stream_));

  std::vector<float> h_out(h_pool.size());
  XPU_CHECK(xpu_memcpy(h_out.data(), d_pool, h_out.size() * sizeof(float), XPU_DEVICE_TO_HOST));
  for (size_t i = 0; i < per; ++i) {
    EXPECT_EQ(h_out[static_cast<size_t>(h_slots[0]) * per + i], kSentinel)
        << "terminal seq 0 的池行不得被写 i=" << i;
  }
  for (size_t i = 0; i < per; ++i) {
    EXPECT_NE(h_out[static_cast<size_t>(h_slots[1]) * per + i], kSentinel)
        << "非 terminal seq 1 的池行必须被写 i=" << i;
  }

  // 全 terminal ⇒ 整段 no-op：两行都保持哨兵。
  std::vector<float> h_pool2(h_pool.size(), kSentinel);
  XPU_CHECK(xpu_memcpy(d_pool, h_pool2.data(), h_pool2.size() * sizeof(float), XPU_HOST_TO_DEVICE));
  const uint8_t h_all_terminal[2] = {1, 1};
  XpuGdnRecScatter(ctx_, d_pool, h_slots, num_seqs, HV, K, V, row_stride_elems, d_src, /*tmp_f32=*/nullptr,
                   DataType::TYPE_BF16, h_all_terminal);
  XPU_CHECK(xpu_wait(stream_));
  XPU_CHECK(xpu_memcpy(h_out.data(), d_pool, h_out.size() * sizeof(float), XPU_DEVICE_TO_HOST));
  for (size_t i = 0; i < h_out.size(); ++i) {
    EXPECT_EQ(h_out[i], kSentinel) << "全 terminal 时不得有任何回写 i=" << i;
  }

  XPU_CHECK(xpu_free(d_pool));
  XPU_CHECK(xpu_free(d_src));
}

// ── XpuGdnPackedDecode：(H, HV, K, V) 契约 smoke + 状态回写检查 ────────────────
// XpuGdnPackedDecode 的维度顺序沿用 infer_ops 原算子的 (H, HV, K, V)，而兄弟算子
// XpuGdnChunkDeltaRule 是 (H, K, HV, V)。本用例取 H != HV 且 K != V 的几何（唯一能区分
// 两种顺序的办法），确认 kernel 接受该实参、o 的文档范围 [B,T,HV,V] 为有限值、且池内
// 被寻址的那一行确实被回写。
//
// 不做 "o 之后放 canary 检查越界写"：kernel 会在 [B,T,HV,V] 之后继续写一段（填 0），
// canary 被踩无法区分"kernel 自身填充"与"维度顺序传错"。调用方也不能假设 o 只被写到
// HV*V —— 生产里 o 落在很大的 hidden buffer 内。
TEST_F(KunlunGdnKernelTest, PackedDecodeDimOrderContractTest) {
  constexpr int64_t H = 2, HV = 3, K = 4, V = 5;
  constexpr int64_t B = 1, T = 1, num_states = 2;
  const int64_t qkv_dim = 2 * H * K + HV * V;
  const int64_t o_elems = B * T * HV * V;
  const int64_t row_stride = HV * V * K;  // 池 slot 行距（float 元素）

  std::vector<uint16_t> h_qkv(static_cast<size_t>(qkv_dim));
  for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = Fp32ToHalf<bfloat16>(0.1f * (static_cast<float>(i % 7) - 3.0f));
  std::vector<float> h_a(HV), h_b(HV), h_alog(HV), h_dtb(HV);
  for (int64_t i = 0; i < HV; ++i) {
    h_a[i] = 0.2f * static_cast<float>(i);
    h_b[i] = 0.3f - 0.1f * static_cast<float>(i);
    h_alog[i] = -0.5f + 0.1f * static_cast<float>(i);
    h_dtb[i] = 0.05f * static_cast<float>(i);
  }
  std::vector<float> h_pool(static_cast<size_t>(num_states) * row_stride, 0.0f);
  for (size_t i = 0; i < h_pool.size(); ++i) h_pool[i] = 0.01f * static_cast<float>(i % 13);
  const int32_t h_idx[B] = {1};

  uint16_t* d_qkv = DevAlloc<uint16_t>(qkv_dim);
  float* d_a = DevAlloc<float>(HV);
  float* d_b = DevAlloc<float>(HV);
  float* d_alog = DevAlloc<float>(HV);
  float* d_dtb = DevAlloc<float>(HV);
  float* d_pool = DevAlloc<float>(h_pool.size());
  int32_t* d_idx = DevAlloc<int32_t>(B);
  // o 按 [B,T,HV,V] 分配；多余余量给 kernel 的尾部写入（见上）。
  uint16_t* d_o = DevAlloc<uint16_t>(static_cast<size_t>(o_elems) + 1024);

  XPU_CHECK(xpu_memcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_a, h_a.data(), HV * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_b, h_b.data(), HV * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_alog, h_alog.data(), HV * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_dtb, h_dtb.data(), HV * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_pool, h_pool.data(), h_pool.size() * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_idx, h_idx, B * sizeof(int32_t), XPU_HOST_TO_DEVICE));

  XpuGdnPackedDecode(ctx_, d_alog, d_a, d_dtb, d_qkv, d_b, d_o, d_pool, d_idx, /*cu_seqlens=*/nullptr,
                     /*softplus_beta=*/1.0f, /*softplus_threshold=*/20.0f,
                     /*scale=*/1.0f / std::sqrt(static_cast<float>(K)),
                     /*N=*/B, /*T=*/T, /*B=*/B,
                     /*H=*/H, /*HV=*/HV, /*K=*/K, /*V=*/V,
                     /*num_states=*/num_states, /*use_initial_state=*/true, /*use_qk_l2norm=*/true,
                     /*is_varlen=*/false, /*is_h0_transposed=*/true, /*stride_h0_token=*/row_stride,
                     DataType::TYPE_BF16);
  XPU_CHECK(xpu_wait(stream_));

  // o 的文档范围必须为有限值（NaN 说明 h0 / g / beta 读错了）。
  std::vector<uint16_t> h_o(o_elems);
  XPU_CHECK(xpu_memcpy(h_o.data(), d_o, o_elems * sizeof(uint16_t), XPU_DEVICE_TO_HOST));
  for (int64_t i = 0; i < o_elems; ++i) {
    EXPECT_TRUE(std::isfinite(HalfToFp32<bfloat16>(h_o[i]))) << "o not finite at " << i;
  }

  // 被寻址的池行（h0_indices[0] = 1）必须被回写成有限值 —— 证明递推真的执行了。
  std::vector<float> h_pool_out(h_pool.size());
  XPU_CHECK(xpu_memcpy(h_pool_out.data(), d_pool, h_pool.size() * sizeof(float), XPU_DEVICE_TO_HOST));
  for (int64_t i = 0; i < row_stride; ++i) {
    EXPECT_TRUE(std::isfinite(h_pool_out[row_stride + i])) << "pool row not updated/finite at " << i;
  }

  XPU_CHECK(xpu_free(d_qkv));
  XPU_CHECK(xpu_free(d_a));
  XPU_CHECK(xpu_free(d_b));
  XPU_CHECK(xpu_free(d_alog));
  XPU_CHECK(xpu_free(d_dtb));
  XPU_CHECK(xpu_free(d_pool));
  XPU_CHECK(xpu_free(d_idx));
  XPU_CHECK(xpu_free(d_o));
}

// ── XpuGdnChunkDeltaRule：prefill 的 delta rule（varlen, T>1, 多序列, 两种 dtype）───
// 背景：prefill 的 delta rule **两种激活 dtype 都走 chunked**（xfa::gated_delta_net），
// 算子侧 g/beta 与 h0/ht 都是 aux（bf16 激活 → FP32，fp16 激活 → FP16），
// 而 state 池恒 FP32 —— 转换发生在 XpuGdnRecGather/Scatter。
//
// 这个算子此前**没有任何用例**（它一直只在整模型里跑），而 fp16 走通它的前提是
// 「模板组合必须是 SDK 注册过的 (fp16 qkv, fp16 aux)」：传成 fp32 aux 不会被设备拒绝，
// 而是按错误元素宽度读写 h0/ht ⇒ 越界 + 数值错乱。所以这里把两种 dtype 都对齐一份
// host 参考，并额外做一次 **fp16 vs bf16 交叉核对**（同一份数学、同一份初态，只换精度）——
// 这正是"fp16 的 prefill 数值对不对"的直接判据。
//
// 几何沿用 SDK 自己测过的用例（vllm/test/xtorch_ops/fusion/test_chunk_gated_delta_rule.py
// 里的 `(1, [0,1,5,11,21], 16, 32, 128, 128, torch.float16, True)`）：
// K = V = 128（= qwen3.5 的 head_k_dim / head_v_dim）、H != HV（覆盖 GQA 分组）、
// l2norm 打开、多序列 varlen 打包。**不要**把 K 缩小：该用例的 128 是 SDK 覆盖过的配置。
//
// host 参考（RefGatedDeltaRule）：q/k 先 L2 归一化（inv = 1/sqrt(sum_sq + 1e-6)），q 再乘
// scale；然后 h *= exp(g) → v = (v - hᵀk) * beta → h += k·vᵀ → o = hᵀq。h 全程 double。
// 参考按 double 算（"理想数学"），而 chunked 算子内部分块累加、且 fp16 路径的中间量是
// fp16，所以容差取 SDK 自己用的那组（o: atol/rtol 5e-2；ht: atol 0.1, rtol 5e-2）——
// 松到不会因累加顺序而抖动，但仍能抓住布局/元素宽度错（那种错是 O(1)~O(10) 量级）。
void RefGatedDeltaRule(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                       const std::vector<float>& g, const std::vector<float>& beta, const std::vector<float>& h0,
                       const std::vector<int32_t>& cu_seqlens, int64_t N, int64_t T, int64_t H, int64_t HV, int64_t K,
                       int64_t V, float scale, std::vector<float>* o, std::vector<float>* ht) {
  o->assign(static_cast<size_t>(T) * HV * V, 0.0f);
  ht->assign(static_cast<size_t>(N) * HV * K * V, 0.0f);
  const int64_t group = std::max<int64_t>(1, HV / H);
  for (int64_t n = 0; n < N; ++n) {
    const int64_t bos = cu_seqlens[static_cast<size_t>(n)];
    const int64_t eos = cu_seqlens[static_cast<size_t>(n) + 1];
    for (int64_t hv = 0; hv < HV; ++hv) {
      const int64_t h = hv / group;
      std::vector<double> hbuf(static_cast<size_t>(K) * V);
      for (int64_t ki = 0; ki < K; ++ki) {
        for (int64_t vj = 0; vj < V; ++vj) {
          hbuf[static_cast<size_t>(ki) * V + vj] = h0[static_cast<size_t>((n * HV + hv) * K + ki) * V + vj];
        }
      }
      for (int64_t pos = bos; pos < eos; ++pos) {
        const double eg = std::exp(static_cast<double>(g[static_cast<size_t>(pos) * HV + hv]));
        std::vector<double> qv(K), kv(K), vv(V);
        for (int64_t ki = 0; ki < K; ++ki) {
          qv[ki] = q[static_cast<size_t>(pos * H + h) * K + ki];
          kv[ki] = k[static_cast<size_t>(pos * H + h) * K + ki];
        }
        for (int64_t vj = 0; vj < V; ++vj) vv[vj] = v[static_cast<size_t>(pos * HV + hv) * V + vj];
        double sq = 0.0;
        for (double x : qv) sq += x * x;
        const double iq = 1.0 / std::sqrt(sq + 1e-6);
        sq = 0.0;
        for (double x : kv) sq += x * x;
        const double ik = 1.0 / std::sqrt(sq + 1e-6);
        for (int64_t ki = 0; ki < K; ++ki) {
          qv[ki] *= iq * scale;
          kv[ki] *= ik;
        }
        for (auto& x : hbuf) x *= eg;
        const double bval = beta[static_cast<size_t>(pos) * HV + hv];
        for (int64_t vj = 0; vj < V; ++vj) {
          double acc = 0.0;
          for (int64_t ki = 0; ki < K; ++ki) acc += hbuf[static_cast<size_t>(ki) * V + vj] * kv[ki];
          vv[vj] = (vv[vj] - acc) * bval;
        }
        for (int64_t ki = 0; ki < K; ++ki) {
          for (int64_t vj = 0; vj < V; ++vj) hbuf[static_cast<size_t>(ki) * V + vj] += kv[ki] * vv[vj];
        }
        for (int64_t vj = 0; vj < V; ++vj) {
          double acc = 0.0;
          for (int64_t ki = 0; ki < K; ++ki) acc += hbuf[static_cast<size_t>(ki) * V + vj] * qv[ki];
          (*o)[static_cast<size_t>(pos * HV + hv) * V + vj] = static_cast<float>(acc);
        }
      }
      for (int64_t ki = 0; ki < K; ++ki) {
        for (int64_t vj = 0; vj < V; ++vj) {
          (*ht)[static_cast<size_t>((n * HV + hv) * K + ki) * V + vj] =
              static_cast<float>(hbuf[static_cast<size_t>(ki) * V + vj]);
        }
      }
    }
  }
}

// 按 dtype 把 [lo,hi) 的元素数写进 16 位缓冲（qkv 用激活 dtype、aux 用 aux dtype）。
namespace {
inline void PackHalf(const std::vector<float>& src, DataType dtype, std::vector<uint16_t>* dst) {
  dst->resize(src.size());
  for (size_t i = 0; i < src.size(); ++i) {
    (*dst)[i] = (dtype == DataType::TYPE_FP16) ? Fp32ToHalf<float16>(src[i]) : Fp32ToHalf<bfloat16>(src[i]);
  }
}
inline float UnpackHalf(uint16_t bits, DataType dtype) {
  return (dtype == DataType::TYPE_FP16) ? HalfToFp32<float16>(bits) : HalfToFp32<bfloat16>(bits);
}
}  // namespace

TEST_F(KunlunGdnKernelTest, ChunkDeltaRulePrefillDtypeTest) {
  constexpr int64_t H = 16, HV = 32, K = 128, V = 128;  // SDK 覆盖过的几何（H != HV）
  const int32_t h_cu_seqlens[5] = {0, 1, 5, 11, 21};
  constexpr int64_t N = 4, T = 21;
  const float scale = 1.0f / std::sqrt(static_cast<float>(K));

  // ── host 侧输入（小量级，与 SDK 测试同风格：qkv ×0.1、state ×0.01）──
  std::vector<float> h_q(static_cast<size_t>(T) * H * K), h_k(static_cast<size_t>(T) * H * K);
  std::vector<float> h_v(static_cast<size_t>(T) * HV * V), h_g(static_cast<size_t>(T) * HV);
  std::vector<float> h_beta(static_cast<size_t>(T) * HV), h_h0(static_cast<size_t>(N) * HV * K * V);
  for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = 0.25f * static_cast<float>(static_cast<int>(i % 9) - 4) * 0.1f;
  for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = 0.25f * static_cast<float>(static_cast<int>(i % 7) - 3) * 0.1f;
  for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = 0.25f * static_cast<float>(static_cast<int>(i % 5) - 2) * 0.1f;
  for (size_t i = 0; i < h_g.size(); ++i) h_g[i] = -0.25f * static_cast<float>(i % 4);
  for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = 0.25f + 0.25f * static_cast<float>(i % 3);
  for (size_t i = 0; i < h_h0.size(); ++i) h_h0[i] = 0.5f * static_cast<float>(static_cast<int>(i % 7) - 3) * 0.01f;

  std::vector<float> ref_o, ref_ht;
  RefGatedDeltaRule(h_q, h_k, h_v, h_g, h_beta, h_h0, std::vector<int32_t>(h_cu_seqlens, h_cu_seqlens + N + 1), N, T, H,
                    HV, K, V, scale, &ref_o, &ref_ht);

  const size_t qk_elems = static_cast<size_t>(T) * H * K;
  const size_t vo_elems = static_cast<size_t>(T) * HV * V;
  const size_t ht_elems = static_cast<size_t>(N) * HV * K * V;

  // 两种 dtype 各跑一遍；同时记录 o 供交叉核对。
  std::vector<float> o_by_dtype[2];  // [0] = bf16, [1] = fp16
  for (int variant = 0; variant < 2; ++variant) {
    const DataType dt = (variant == 0) ? DataType::TYPE_BF16 : DataType::TYPE_FP16;
    // 用生产代码里的同一个 helper 取 aux，避免测试自己维护一份"应该是什么"的假设。
    const DataType aux = GdnAuxDtype(dt);
    const size_t aux_elem = GdnAuxElemSize(dt);

    std::vector<uint16_t> q_bits, k_bits, v_bits, g_bits, beta_bits;
    PackHalf(h_q, dt, &q_bits);
    PackHalf(h_k, dt, &k_bits);
    PackHalf(h_v, dt, &v_bits);
    PackHalf(h_g, aux, &g_bits);
    PackHalf(h_beta, aux, &beta_bits);

    uint16_t* d_q = DevAlloc<uint16_t>(qk_elems);
    uint16_t* d_k = DevAlloc<uint16_t>(qk_elems);
    uint16_t* d_v = DevAlloc<uint16_t>(vo_elems);
    uint16_t* d_g = DevAlloc<uint16_t>(g_bits.size());
    uint16_t* d_beta = DevAlloc<uint16_t>(beta_bits.size());
    uint16_t* d_o = DevAlloc<uint16_t>(vo_elems);
    // h0/ht 的元素宽度 = aux：bf16 路径 FP32、fp16 路径 FP16（见 GdnAuxDtype）。
    std::vector<uint8_t> h0_bytes(ht_elems * aux_elem), ht_zero(ht_elems * aux_elem, 0);
    if (variant == 0) {
      std::memcpy(h0_bytes.data(), h_h0.data(), ht_elems * sizeof(float));
    } else {
      for (size_t i = 0; i < ht_elems; ++i) {
        reinterpret_cast<uint16_t*>(h0_bytes.data())[i] = Fp32ToHalf<float16>(h_h0[i]);
      }
    }
    uint8_t* d_h0 = DevAlloc<uint8_t>(ht_elems * aux_elem);
    uint8_t* d_ht = DevAlloc<uint8_t>(ht_elems * aux_elem);
    int32_t* d_cu = DevAlloc<int32_t>(N + 1);

    XPU_CHECK(xpu_memcpy(d_q, q_bits.data(), qk_elems * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_k, k_bits.data(), qk_elems * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_v, v_bits.data(), vo_elems * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_g, g_bits.data(), g_bits.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_beta, beta_bits.data(), beta_bits.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_h0, h0_bytes.data(), h0_bytes.size(), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_cu, h_cu_seqlens, (N + 1) * sizeof(int32_t), XPU_HOST_TO_DEVICE));
    DeviceZero(d_o, vo_elems * sizeof(uint16_t));
    DeviceZero(d_ht, ht_zero.size());

    // 维度实参顺序 = (H, K, HV, V)（**与 XpuGdnPackedDecode 的 (H, HV, K, V) 不同**）。
    XpuGdnChunkDeltaRule(ctx_, d_q, d_k, d_v, d_h0, d_g, d_beta, d_ht, d_o, /*num_seqs=*/N, /*max_seq_len=*/T,
                         /*H=*/H, /*K=*/K, /*HV=*/HV, /*V=*/V, h_cu_seqlens, d_cu, scale, dt);
    XPU_CHECK(xpu_wait(stream_));

    std::vector<uint16_t> out_o(vo_elems);
    XPU_CHECK(xpu_memcpy(out_o.data(), d_o, vo_elems * sizeof(uint16_t), XPU_DEVICE_TO_HOST));
    o_by_dtype[variant].resize(vo_elems);
    for (size_t i = 0; i < vo_elems; ++i) o_by_dtype[variant][i] = UnpackHalf(out_o[i], dt);

    // o 对照 host 参考（SDK 同款容差）。
    size_t o_bad = 0;
    float o_worst = 0.0f;
    for (size_t i = 0; i < vo_elems; ++i) {
      const float diff = std::fabs(o_by_dtype[variant][i] - ref_o[i]);
      o_worst = std::max(o_worst, diff);
      if (diff > 5e-2f) ++o_bad;
    }
    EXPECT_EQ(o_bad, 0u) << "chunked prefill o mismatch, variant=" << (variant == 0 ? "bf16" : "fp16")
                         << " worst |diff|=" << o_worst;

    // ht 对照：aux 宽度读回后转 float。容差按 SDK（0.1 绝对）——state 累积误差比 o 大。
    std::vector<uint8_t> ht_out(ht_elems * aux_elem);
    XPU_CHECK(xpu_memcpy(ht_out.data(), d_ht, ht_out.size(), XPU_DEVICE_TO_HOST));
    size_t ht_bad = 0;
    float ht_worst = 0.0f;
    for (size_t i = 0; i < ht_elems; ++i) {
      const float got = (variant == 0) ? reinterpret_cast<const float*>(ht_out.data())[i]
                                       : HalfToFp32<float16>(reinterpret_cast<const uint16_t*>(ht_out.data())[i]);
      const float diff = std::fabs(got - ref_ht[i]);
      ht_worst = std::max(ht_worst, diff);
      if (diff > 0.1f) ++ht_bad;
    }
    EXPECT_EQ(ht_bad, 0u) << "chunked prefill ht mismatch, variant=" << (variant == 0 ? "bf16" : "fp16")
                          << " worst |diff|=" << ht_worst;

    XPU_CHECK(xpu_free(d_q));
    XPU_CHECK(xpu_free(d_k));
    XPU_CHECK(xpu_free(d_v));
    XPU_CHECK(xpu_free(d_g));
    XPU_CHECK(xpu_free(d_beta));
    XPU_CHECK(xpu_free(d_o));
    XPU_CHECK(xpu_free(d_h0));
    XPU_CHECK(xpu_free(d_ht));
    XPU_CHECK(xpu_free(d_cu));
  }

  // ── 交叉核对：同一份数学、只换精度，fp16 与 bf16 的 o 必须一致 ──
  // 这是"fp16 的 prefill 是否真的按 (fp16 qkv, fp16 aux) 组合在算"的直接判据：
  // 若 fp16 误配了 fp32 aux（或反之），元素宽度错位会让两者差出 O(1) 量级。
  size_t x_bad = 0;
  float x_worst = 0.0f;
  for (size_t i = 0; i < vo_elems; ++i) {
    const float diff = std::fabs(o_by_dtype[1][i] - o_by_dtype[0][i]);
    x_worst = std::max(x_worst, diff);
    if (diff > 5e-2f) ++x_bad;
  }
  EXPECT_EQ(x_bad, 0u) << "fp16 vs bf16 chunked prefill disagree (worst |diff| = " << x_worst << ")";
}

}  // namespace ksana_llm
