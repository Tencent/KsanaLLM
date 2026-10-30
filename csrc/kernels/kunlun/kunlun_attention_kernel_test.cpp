/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Unit tests for attention kernel wrappers in attention_kernel_wrapper.
// MLA shapes aligned with DeepSeek V2 config:
//   kv_lora_rank = 512, qk_rope_head_dim = 64, qk_nope_head_dim = 128, v_head_dim = 128
// Uses minimal token/batch counts with pre-computed baselines to avoid CPU cost.

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "test.h"

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "runtime/xpu_context.h"
#include "utils/logger.h"

// xbfloat16 (Kunlunxin "fast bf16 / InITTE" 2-byte type) lives in the xfa SDK,
// not in KsanaLLM. flash_api.h (pulled in via attention_kernel_wrapper.h)
// transitively exposes it, but include the header explicitly so the direct
// xfa::speculative_multi_latent_attention<xbfloat16,...> call below compiles
// even if that transitive path changes. `namespace xfa` alias mirrors
// attention_kernel_wrapper.cpp.
#include "xpu/refactor/util/xtdk_xbf16.h"
namespace xfa = baidu::xpu::xfa;

// ── Lightweight .npy loader (inlined from former npy_loader.h) ──────────────
// Supports float32, int32, int64 scalar and array data.
// Format reference: https://numpy.org/neps/nep-0001-npy-format.html
namespace ksana_llm {
namespace test_npy {

enum NpyDtype { NPY_F32, NPY_I32, NPY_I64, NPY_UNKNOWN };

struct npy_data_t {
  std::vector<char> raw;  // raw bytes (host)
  std::vector<int64_t> shape;
  NpyDtype dtype = NPY_UNKNOWN;
  int64_t numel = 0;

  // Typed accessors (no copy — pointers into raw)
  float* as_f32() { return reinterpret_cast<float*>(raw.data()); }
  int32_t* as_i32() { return reinterpret_cast<int32_t*>(raw.data()); }
  int64_t* as_i64() { return reinterpret_cast<int64_t*>(raw.data()); }

  // Scalar convenience
  float scalar_f32() { return *as_f32(); }
  int32_t scalar_i32() { return *as_i32(); }
  int64_t scalar_i64() { return *as_i64(); }
};

// Trim leading/trailing whitespace from a substring.
static inline std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n'");
  size_t b = s.find_last_not_of(" \t\r\n',");
  if (a == std::string::npos) return "";
  return s.substr(a, b - a + 1);
}

// Parse the python dict header to extract descr and shape.
// Example header: {'descr': '<f4', 'fortran_order': False, 'shape': (8, 4, 192),}
static inline bool parse_npy_header(const std::string& header, NpyDtype& dtype, std::vector<int64_t>& shape) {
  // Find descr
  size_t pos = header.find("'descr'");
  if (pos == std::string::npos) return false;
  pos = header.find(':', pos);
  if (pos == std::string::npos) return false;
  pos = header.find('\'', pos);
  if (pos == std::string::npos) return false;
  ++pos;
  char byteorder = header[pos];     // '<' (little-endian) or '>' (big-endian)
  char typechar = header[pos + 1];  // 'f', 'i', 'u', ...
  std::string size_str = header.substr(pos + 2, header.find('\'', pos + 2) - (pos + 2));
  int itemsize = std::atoi(size_str.c_str());

  if (typechar == 'f' && itemsize == 4) {
    dtype = NPY_F32;
  } else if (typechar == 'i' && itemsize == 4) {
    dtype = NPY_I32;
  } else if (typechar == 'i' && itemsize == 8) {
    dtype = NPY_I64;
  } else {
    dtype = NPY_UNKNOWN;
  }

  // Find shape
  size_t sp = header.find("'shape'");
  if (sp == std::string::npos) return false;
  sp = header.find('(', sp);
  if (sp == std::string::npos) return false;
  size_t ep = header.find(')', sp);
  if (ep == std::string::npos) return false;
  std::string shape_str = header.substr(sp + 1, ep - sp - 1);

  shape.clear();
  std::stringstream ss(shape_str);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    tok = trim(tok);
    if (tok.empty()) continue;
    shape.push_back(std::stoll(tok));
  }
  return dtype != NPY_UNKNOWN;
}

// Load a .npy file from disk. Returns empty data on failure.
static inline npy_data_t load_npy(const std::string& path) {
  npy_data_t result;
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) return result;

  // Magic: \x93NUMPY
  char magic[6];
  f.read(magic, 6);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) return result;

  uint8_t major, minor;
  f.read(reinterpret_cast<char*>(&major), 1);
  f.read(reinterpret_cast<char*>(&minor), 1);

  uint32_t header_len = 0;
  if (major == 1) {
    uint16_t hlen;
    f.read(reinterpret_cast<char*>(&hlen), 2);
    header_len = hlen;
  } else if (major == 2) {
    uint32_t hlen;
    f.read(reinterpret_cast<char*>(&hlen), 4);
    header_len = hlen;
  } else {
    return result;
  }

  std::string header(header_len, '\0');
  f.read(&header[0], header_len);

  if (!parse_npy_header(header, result.dtype, result.shape)) return result;

  // Compute numel
  result.numel = 1;
  for (int64_t d : result.shape) {
    if (d > 0) {
      result.numel *= d;
    } else if (d == 0) {
      result.numel = 0;
      break;
    }
  }

  // Read data
  int itemsize = 4;
  if (result.dtype == NPY_I64) itemsize = 8;
  result.raw.resize(result.numel * itemsize);
  if (result.numel > 0) {
    f.read(result.raw.data(), result.numel * itemsize);
  }
  return result;
}

// Helper: join path components
static inline std::string join(const std::string& a, const std::string& b) {
  if (a.empty()) return b;
  if (a.back() == '/') return a + b;
  return a + "/" + b;
}

}  // namespace test_npy
}  // namespace ksana_llm

namespace ksana_llm {

// XPU wall-clock timer (xdnn has no elapsed-time event API)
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

class KunlunAttentionKernelTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_current_device(&device_));
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
    xpuctx_ = xmlir_rt::getXpuKernelContext(/*useCpu=*/false);
    xpuctx_->set_stream(stream_, false);
    XPU_CHECK(xpu_wait(stream_));

    // Generate PyTorch baselines for MLA attention numeric tests.
    // The Python script writes .npy files under <source_dir>/mla_baselines/,
    // where <source_dir> is the directory of this .cpp file (via __FILE__).
    // Baselines are NOT stored in the repo — they are regenerated on every
    // test run and removed in TearDownTestSuite. Using __FILE__-based path
    // decouples the test from the runtime working directory (cwd).
    GenerateBaselines();
  }

  static void TearDownTestSuite() {
    XPU_CHECK(xpu_wait(stream_));
    CleanupBaselines();
  }

  void SetUp() override { XPU_CHECK(xpu_wait(stream_)); }
  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

 protected:
  XPUStream& stream = stream_;
  xdnn::Context*& ctx = ctx_;
  xpytorch::xpu::api::Context*& xpuctx = xpuctx_;

  static int device_;
  static XPUStream stream_;
  static xdnn::Context* ctx_;
  static xpytorch::xpu::api::Context* xpuctx_;

  // Baselines directory is anchored to this source file's directory (via
  // __FILE__), NOT to the runtime cwd. This makes dump and load paths
  // consistent regardless of where the test binary is invoked from.
  // Layout: <source_dir>/mla_baselines/<case>/*.npy
  static std::string BaselinesDir() {
    std::filesystem::path src(__FILE__);
    return (src.parent_path() / "mla_baselines").string();
  }

 private:
  // Locate generate_mla_baselines.py relative to this source file:
  //   <repo>/csrc/kernels/kunlun/generate_mla_baselines.py
  static std::string FindPythonScript() {
    std::filesystem::path src(__FILE__);
    return (src.parent_path() / "generate_mla_baselines.py").string();
  }

  // Invoke the Python script to regenerate baselines under
  // <source_dir>/mla_baselines/. Fast (~2-3s with torch on CPU), so always
  // regenerate fresh — no caching.
  static void GenerateBaselines() {
    std::string baselines_dir = BaselinesDir();
    std::filesystem::remove_all(baselines_dir);

    std::string script = FindPythonScript();
    if (!std::filesystem::exists(script)) {
      KLLM_LOG_WARNING << "generate_mla_baselines.py not found at " << script << ", MLA numeric tests will be skipped.";
      return;
    }

    std::string command = fmt::format("python3 {} --outdir {}", script, baselines_dir);
    KLLM_LOG_INFO << "Generating MLA baselines: " << command;
    int rc = std::system(command.c_str());
    if (rc != 0 || !WIFEXITED(rc) || WEXITSTATUS(rc) != 0) {
      KLLM_LOG_WARNING << "Baseline generation failed (rc=" << rc << "), MLA numeric tests will be skipped.";
    } else {
      KLLM_LOG_INFO << "MLA baselines generated at " << baselines_dir;
    }
  }

  // Remove the generated baselines directory (called after all tests finish).
  static void CleanupBaselines() {
    std::string baselines_dir = BaselinesDir();
    if (!baselines_dir.empty() && std::filesystem::exists(baselines_dir)) {
      std::error_code ec;
      std::filesystem::remove_all(baselines_dir, ec);
      if (ec) {
        KLLM_LOG_WARNING << "Failed to remove baselines dir " << baselines_dir << ": " << ec.message();
      } else {
        KLLM_LOG_INFO << "Cleaned up MLA baselines: " << baselines_dir;
      }
    }
  }
};

int KunlunAttentionKernelTest::device_ = -1;
XPUStream KunlunAttentionKernelTest::stream_ = nullptr;
xdnn::Context* KunlunAttentionKernelTest::ctx_ = nullptr;
xpytorch::xpu::api::Context* KunlunAttentionKernelTest::xpuctx_ = nullptr;

#ifdef ENABLE_KUNLUN

// ── XpuRotaryEmbeddingNeox (float16 precision test) ──────────────────────────
// Cache layout (from host-fallback in flash_attention_layer.cpp):
//   cos_sin_cache[pos * rot_dim + i]            = cos(pos, dim_i)  i in [0, half_dim)
//   cos_sin_cache[pos * rot_dim + half_dim + i]  = sin(pos, dim_i)  i in [0, half_dim)
// Neox RoPE formula:
//   q_out[i]          = q[i]          * cos - q[i+half] * sin
//   q_out[i+half_dim] = q[i+half_dim] * cos + q[i]      * sin
// Compute float32 reference, cast to float16, compare (atol=3e-3 for fp16 precision).

TEST_F(KunlunAttentionKernelTest, RotaryEmbeddingNeoxTest) {
  constexpr int num_tokens = 4, num_heads = 2, num_kv_heads = 1;
  constexpr int head_size = 16, rot_dim = 16, half_dim = rot_dim / 2;
  constexpr int max_pos = num_tokens;
  constexpr int64_t q_size = static_cast<int64_t>(num_tokens) * num_heads * head_size;
  constexpr int64_t k_size = static_cast<int64_t>(num_tokens) * num_kv_heads * head_size;
  constexpr int64_t cs_size = static_cast<int64_t>(max_pos) * rot_dim;  // cos_sin_cache

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // Build cos_sin_cache: simple freq = 1/(10000^(2j/rot_dim))
  std::vector<float> hcache_f(cs_size);
  for (int pos = 0; pos < max_pos; ++pos) {
    for (int j = 0; j < half_dim; ++j) {
      float freq = 1.0f / std::pow(10000.0f, 2.0f * j / rot_dim);
      hcache_f[pos * rot_dim + j] = std::cos(pos * freq);
      hcache_f[pos * rot_dim + half_dim + j] = std::sin(pos * freq);
    }
  }

  std::vector<float> hq_f(q_size), hk_f(k_size);
  std::vector<int64_t> hpos(num_tokens);
  for (auto& v : hq_f) v = dist(rng);
  for (auto& v : hk_f) v = dist(rng);
  for (int i = 0; i < num_tokens; ++i) hpos[i] = i;

  // CPU reference (float32)
  auto apply_rope = [&](std::vector<float>& h, int nheads) {
    std::vector<float> ref(h.size());
    for (int t = 0; t < num_tokens; ++t) {
      int pos = static_cast<int>(hpos[t]);
      const float* cs = hcache_f.data() + pos * rot_dim;
      for (int hh = 0; hh < nheads; ++hh) {
        float* head = h.data() + t * nheads * head_size + hh * head_size;
        float* rhead = ref.data() + t * nheads * head_size + hh * head_size;
        for (int j = 0; j < half_dim; ++j) {
          float cv = cs[j], sv = cs[half_dim + j];
          rhead[j] = head[j] * cv - head[half_dim + j] * sv;
          rhead[half_dim + j] = head[half_dim + j] * cv + head[j] * sv;
        }
      }
    }
    return ref;
  };
  std::vector<float> ref_q = apply_rope(hq_f, num_heads);
  std::vector<float> ref_k = apply_rope(hk_f, num_kv_heads);

  // Upload float, cast to float16 on device
  float *df_q, *df_k, *df_cache, *df_q_out, *df_k_out;
  float16 *dq, *dk, *dcache;
  int64_t* dpos;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_size * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k), k_size * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_cache), cs_size * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q_out), q_size * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k_out), k_size * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_size * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk), k_size * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dcache), cs_size * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dpos), num_tokens * sizeof(int64_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_q, hq_f.data(), q_size * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k, hk_f.data(), k_size * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_cache, hcache_f.data(), cs_size * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dpos, hpos.data(), num_tokens * sizeof(int64_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq, q_size)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_k, dk, k_size)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_cache, dcache, cs_size)));
  XPU_CHECK(xpu_wait(stream));

  {
    XpuTimer timer("XpuRotaryEmbeddingNeox<float16>", stream);
    ASSERT_EQ(0, (XpuRotaryEmbeddingNeox<float16>(ctx, dpos, dq, dk, dcache, rot_dim, num_heads, num_kv_heads,
                                                  head_size, num_tokens)));
  }
  XPU_CHECK(xpu_wait(stream));

  // Cast output back to float, compare with reference
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, dq, df_q_out, q_size)));
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, dk, df_k_out, k_size)));
  XPU_CHECK(xpu_wait(stream));

  std::vector<float> out_q(q_size), out_k(k_size);
  XPU_CHECK(xpu_memcpy(out_q.data(), df_q_out, q_size * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(out_k.data(), df_k_out, k_size * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int i = 0; i < q_size; ++i) EXPECT_NEAR(out_q[i], ref_q[i], 3e-3f) << "q mismatch at [" << i << "]";
  for (int i = 0; i < k_size; ++i) EXPECT_NEAR(out_k[i], ref_k[i], 3e-3f) << "k mismatch at [" << i << "]";

  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_k));
  XPU_CHECK(xpu_free(df_cache));
  XPU_CHECK(xpu_free(df_q_out));
  XPU_CHECK(xpu_free(df_k_out));
  XPU_CHECK(xpu_free(dq));
  XPU_CHECK(xpu_free(dk));
  XPU_CHECK(xpu_free(dcache));
  XPU_CHECK(xpu_free(dpos));
}

// ── XpuRotaryEmbeddingNeox：partial rotary（rot_dim < head_size）────────────────
// Qwen3.5 full-attention 的 head_dim=256 但 rotary_dim=64（partial_rotary_factor=0.25）。
// 调用方必须把 `rot_dim` 与 `head_size` 分开传：把 head_size 当成 rot_dim 会让 kernel
// 按 head_size 去 stride cos/sin cache（cache 只有 rot_dim 宽）→ 越界读 → device fault。
//
// 断言三件事：
//   (a) [rot_dim, head_size) 的维度**逐位不变**（未被旋转）——这正是被破坏的契约；
//   (b) [0, rot_dim) 按 NeoX 配对 (j, j+half_dim) 精确旋转（用外部灌入的
//       cos/sin 表，故不依赖 kernel 的频率约定）；
//   (c) 逐 token 的 position 索引正确。
TEST_F(KunlunAttentionKernelTest, RotaryEmbeddingNeoxPartialRotaryTest) {
  constexpr int num_tokens = 4, num_heads = 2, num_kv_heads = 1;
  // 用生产的 partial-rotary 几何（head_dim=256、rotary_dim=64 = 256*0.25）。
  // 注意 rot_dim 不能取太小：试过 head_size=16/rot_dim=4，kernel 直接返回 1
  // （校验失败），说明它对该维度有最小/对齐要求，而非"只支持 rot_dim == head_size"。
  constexpr int head_size = 256, rot_dim = 64, half_dim = rot_dim / 2;
  constexpr int max_pos = num_tokens;
  constexpr int64_t q_size = static_cast<int64_t>(num_tokens) * num_heads * head_size;
  constexpr int64_t k_size = static_cast<int64_t>(num_tokens) * num_kv_heads * head_size;
  constexpr int64_t cs_size = static_cast<int64_t>(max_pos) * rot_dim;  // cos_sin_cache [max_pos, rot_dim]

  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // 外部灌入的 cos/sin 表：[cos_half | sin_half]，随 position 变化（同时验证 position 索引）。
  std::vector<float> hcache_f(cs_size);
  auto cos_at = [](int pos, int j) { return std::cos(0.5f * pos * (j + 1)); };
  auto sin_at = [](int pos, int j) { return std::sin(0.5f * pos * (j + 1)); };
  for (int pos = 0; pos < max_pos; ++pos) {
    for (int j = 0; j < half_dim; ++j) {
      hcache_f[pos * rot_dim + j] = cos_at(pos, j);
      hcache_f[pos * rot_dim + half_dim + j] = sin_at(pos, j);
    }
  }

  std::vector<float> hq_f(q_size), hk_f(k_size);
  std::vector<int64_t> hpos(num_tokens);
  for (auto& v : hq_f) v = dist(rng);
  for (auto& v : hk_f) v = dist(rng);
  for (int i = 0; i < num_tokens; ++i) hpos[i] = i;

  // CPU 参考：NeoX 配对 (j, j+half_dim)；[rot_dim, head_size) 原样保留。
  auto apply_rope = [&](const std::vector<float>& h, int nheads) {
    std::vector<float> ref(h.size());
    for (int t = 0; t < num_tokens; ++t) {
      const int pos = static_cast<int>(hpos[t]);
      for (int hh = 0; hh < nheads; ++hh) {
        const float* head = h.data() + static_cast<int64_t>(t) * nheads * head_size + hh * head_size;
        float* rhead = ref.data() + static_cast<int64_t>(t) * nheads * head_size + hh * head_size;
        for (int j = 0; j < half_dim; ++j) {
          const float cv = cos_at(pos, j), sv = sin_at(pos, j);
          rhead[j] = head[j] * cv - head[half_dim + j] * sv;
          rhead[half_dim + j] = head[half_dim + j] * cv + head[j] * sv;
        }
        for (int j = rot_dim; j < head_size; ++j) rhead[j] = head[j];  // 不旋转的尾部
      }
    }
    return ref;
  };
  const std::vector<float> ref_q = apply_rope(hq_f, num_heads);
  const std::vector<float> ref_k = apply_rope(hk_f, num_kv_heads);

  float *df_q, *df_k, *df_cache, *df_q_out, *df_k_out;
  float16 *dq, *dk, *dcache;
  int64_t* dpos;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_size * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k), k_size * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_cache), cs_size * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q_out), q_size * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k_out), k_size * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_size * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk), k_size * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dcache), cs_size * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dpos), num_tokens * sizeof(int64_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_q, hq_f.data(), q_size * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k, hk_f.data(), k_size * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_cache, hcache_f.data(), cs_size * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dpos, hpos.data(), num_tokens * sizeof(int64_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq, q_size)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_k, dk, k_size)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_cache, dcache, cs_size)));
  XPU_CHECK(xpu_wait(stream));

  {
    XpuTimer timer("XpuRotaryEmbeddingNeox<float16, partial>", stream);
    ASSERT_EQ(0, (XpuRotaryEmbeddingNeox<float16>(ctx, dpos, dq, dk, dcache, rot_dim, num_heads, num_kv_heads,
                                                  head_size, num_tokens)))
        << "kernel rejected rot_dim=" << rot_dim << " head_size=" << head_size
        << "; if a large rot_dim < head_size is also rejected then the standalone (non-fused) rope path "
           "cannot do partial rotary at all and the rotary_dim_ change there must be revisited.";
  }
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, dq, df_q_out, q_size)));
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, dk, df_k_out, k_size)));
  XPU_CHECK(xpu_wait(stream));

  std::vector<float> out_q(q_size), out_k(k_size);
  XPU_CHECK(xpu_memcpy(out_q.data(), df_q_out, q_size * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(out_k.data(), df_k_out, k_size * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int64_t i = 0; i < q_size; ++i) EXPECT_NEAR(out_q[i], ref_q[i], 3e-3f) << "q mismatch at [" << i << "]";
  for (int64_t i = 0; i < k_size; ++i) EXPECT_NEAR(out_k[i], ref_k[i], 3e-3f) << "k mismatch at [" << i << "]";

  // (a) 显式断言：rot_dim 之后的维度**逐位不变**。
  // 比较对象必须是"设备自己 cast 出来的 fp16 原始副本"：out_q 是 fp16 往返后的 fp32，
  // 直接跟未量化的 fp32 参考比会差 1 个 fp16 ULP（那是量化误差，不是旋转）。
  // df_q 未被 kernel 触碰（kernel 原地改的是 dq），所以这里重新 cast 一份即可。
  {
    float16* dq_ref = nullptr;
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq_ref), q_size * sizeof(float16), XPU_MEM_MAIN));
    ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq_ref, q_size)));
    XPU_CHECK(xpu_wait(stream));
    std::vector<uint16_t> h_dq(q_size), h_dq_ref(q_size);
    XPU_CHECK(xpu_memcpy(h_dq.data(), dq, q_size * sizeof(float16), XPU_DEVICE_TO_HOST));
    XPU_CHECK(xpu_memcpy(h_dq_ref.data(), dq_ref, q_size * sizeof(float16), XPU_DEVICE_TO_HOST));

    // 尾部 [rot_dim, head_size) 逐位不变；前 rot_dim 维必须被旋转过。
    // 注意 pos == 0 时 cos=1、sin=0 ⇒ 旋转退化为恒等变换，前 rot_dim 维**本来就该不变**，
    // 所以"被旋转"的判据必须按 token 分开（首版漏了这点，把 pos=0 的 128 维当成了异常）。
    int tail_mismatch = 0;
    int pos0_unchanged = 0, pos0_total = 0;   // t=0：整个 head_size 都应不变
    int rot_changed_per_pos = 0;              // t>0：每个 (token, head) 至少一维要变
    for (int t = 0; t < num_tokens; ++t) {
      for (int hh = 0; hh < num_heads; ++hh) {
        const int64_t base = static_cast<int64_t>(t) * num_heads * head_size + hh * head_size;
        for (int j = rot_dim; j < head_size; ++j) {
          if (h_dq[base + j] != h_dq_ref[base + j]) ++tail_mismatch;
        }
        int changed = 0;
        for (int j = 0; j < rot_dim; ++j) {
          if (h_dq[base + j] != h_dq_ref[base + j]) ++changed;
        }
        if (hpos[t] == 0) {
          pos0_unchanged += changed;
          pos0_total += rot_dim;
        } else if (changed > 0) {
          ++rot_changed_per_pos;
        }
      }
    }
    EXPECT_EQ(tail_mismatch, 0) << "dims [" << rot_dim << ", " << head_size << ") must be untouched";
    EXPECT_EQ(pos0_unchanged, 0) << "pos 0 is an identity rotation (cos=1, sin=0): nothing may change";
    EXPECT_EQ(pos0_total, num_heads * rot_dim);  // sanity: 上面的计数确实覆盖了 t=0
    EXPECT_EQ(rot_changed_per_pos, (num_tokens - 1) * num_heads)
        << "every (token>0, head) must have at least one rotated dim changed";
    XPU_CHECK(xpu_free(dq_ref));
  }

  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_k));
  XPU_CHECK(xpu_free(df_cache));
  XPU_CHECK(xpu_free(df_q_out));
  XPU_CHECK(xpu_free(df_k_out));
  XPU_CHECK(xpu_free(dq));
  XPU_CHECK(xpu_free(dk));
  XPU_CHECK(xpu_free(dcache));
  XPU_CHECK(xpu_free(dpos));
}

// ── XpuReshapeCachedKV (float16) ──────────────────────────────────────────────
// Scatter k/v into paged cache via slot_mapping.
// k: [num_tokens, num_heads, head_size]
// k_cache: [num_blocks, num_heads, block_size, head_size]
// slot s -> k_cache[s/block_size, h, s%block_size, d] = k[token, h, d]

TEST_F(KunlunAttentionKernelTest, ReshapeCachedKVTest) {
  constexpr int64_t num_tokens = 4, num_heads = 2, head_size = 8;
  constexpr int64_t block_size = 4, num_blocks = 2;
  // slot_mapping: token i -> slot i (all in block 0). SDK slot id is int32.
  std::vector<int32_t> hslots = {0, 1, 2, 3};

  std::mt19937 rng(88);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> hk_f(num_tokens * num_heads * head_size);
  std::vector<float> hv_f(num_tokens * num_heads * head_size);
  for (auto& v : hk_f) v = dist(rng);
  for (auto& v : hv_f) v = dist(rng);

  // Upload float, cast to float16
  float *dfk, *dfv;
  float16 *dk, *dv, *dk_cache, *dv_cache;
  int32_t* dslots;
  int64_t kv_elems = num_tokens * num_heads * head_size;
  int64_t cache_elems = num_blocks * num_heads * block_size * head_size;

  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dfk), kv_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dfv), kv_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk), kv_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dv), kv_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dv_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dslots), num_tokens * sizeof(int32_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(dfk, hk_f.data(), kv_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dfv, hv_f.data(), kv_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(dslots, hslots.data(), num_tokens * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, dfk, dk, kv_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, dfv, dv, kv_elems)));
  XPU_CHECK(xpu_wait(stream));

  {
    XpuTimer timer("XpuReshapeCachedKV<float16>", stream);
    ASSERT_EQ(0, (XpuReshapeCachedKV<float16>(ctx, dk, dv, dk_cache, dv_cache, dslots, num_tokens, num_blocks,
                                              num_heads, head_size, block_size)));
  }
  XPU_CHECK(xpu_wait(stream));

  // Read back cache as float16, cast to float, verify against input
  std::vector<float16> hk_cache_f16(cache_elems), hv_cache_f16(cache_elems);
  XPU_CHECK(xpu_memcpy(hk_cache_f16.data(), dk_cache, cache_elems * sizeof(float16), XPU_DEVICE_TO_HOST));

  // Cast float16 cache back to float for comparison
  float* dfk_cache_out;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dfk_cache_out), cache_elems * sizeof(float), XPU_MEM_MAIN));
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, dk_cache, dfk_cache_out, cache_elems)));
  std::vector<float> hk_cache_f(cache_elems);
  XPU_CHECK(xpu_memcpy(hk_cache_f.data(), dfk_cache_out, cache_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  // Verify: k_cache[blk, h, pos, d] == k[token, h, d]  (blk=0, pos=token for slots 0..3)
  for (int token = 0; token < num_tokens; ++token) {
    int slot = hslots[token];
    int blk = slot / block_size, pos = slot % block_size;
    for (int h = 0; h < num_heads; ++h) {
      for (int d = 0; d < head_size; ++d) {
        int cache_idx = ((blk * num_heads + h) * block_size + pos) * head_size + d;
        int kv_idx = (token * num_heads + h) * head_size + d;
        EXPECT_NEAR(hk_cache_f[cache_idx], hk_f[kv_idx], 2e-3f)
            << "k_cache mismatch token=" << token << " h=" << h << " d=" << d;
      }
    }
  }

  XPU_CHECK(xpu_free(dfk));
  XPU_CHECK(xpu_free(dfv));
  XPU_CHECK(xpu_free(dk));
  XPU_CHECK(xpu_free(dv));
  XPU_CHECK(xpu_free(dk_cache));
  XPU_CHECK(xpu_free(dv_cache));
  XPU_CHECK(xpu_free(dslots));
  XPU_CHECK(xpu_free(dfk_cache_out));
}

// ── XpuPagedAttention (float16 smoke test) ────────────────────────────────────
// Decode path: one query token per request, attends to paged KV cache.
// query:   [batch, num_heads * head_dim]
// k/v_cache: [num_blocks, num_kv_heads, block_size, head_dim]
// block_table: [batch, max_blocks_per_seq]
// context_len: [batch]  — number of KV tokens to attend to

TEST_F(KunlunAttentionKernelTest, PagedAttentionTest) {
  constexpr int64_t batch = 2;
  constexpr int64_t num_heads = 4, num_kv_heads = 2, head_dim = 16;
  constexpr int64_t block_size = 4, num_blocks = 4;
  constexpr int64_t ctx_len = 4;     // each seq has 4 KV tokens (fills 1 block)
  constexpr int64_t max_blocks = 2;  // max blocks per sequence
  constexpr float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  constexpr int64_t q_elems = batch * num_heads * head_dim;
  constexpr int64_t cache_elems = num_blocks * num_kv_heads * block_size * head_dim;
  constexpr int64_t out_elems = batch * num_heads * head_dim;

  std::mt19937 rng(77);
  std::uniform_real_distribution<float> flt(-0.5f, 0.5f);

  // Build float host data, cast to float16 on device
  std::vector<float> hq_f(q_elems), hkc_f(cache_elems), hvc_f(cache_elems);
  for (auto& v : hq_f) v = flt(rng);
  for (auto& v : hkc_f) v = flt(rng);
  for (auto& v : hvc_f) v = flt(rng);

  // block_table: seq0 → block 0, seq1 → block 1
  std::vector<int32_t> h_btable(batch * max_blocks, -1);
  h_btable[0 * max_blocks + 0] = 0;  // seq0, block0
  h_btable[1 * max_blocks + 0] = 1;  // seq1, block1

  std::vector<int32_t> h_ctxlen(batch, static_cast<int32_t>(ctx_len));

  float *df_q, *df_kc, *df_vc, *df_out;
  float16 *dq, *dk_cache, *dv_cache, *dout;
  int32_t *d_btable, *d_ctxlen;

  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_kc), cache_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_vc), cache_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dv_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_btable), batch * max_blocks * sizeof(int32_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_ctxlen), batch * sizeof(int32_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_q, hq_f.data(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_kc, hkc_f.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_vc, hvc_f.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_btable, h_btable.data(), batch * max_blocks * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_ctxlen, h_ctxlen.data(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq, q_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_kc, dk_cache, cache_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_vc, dv_cache, cache_elems)));
  XPU_CHECK(xpu_wait(stream));

  {
    XpuTimer timer("XpuPagedAttention<float16>", stream);
    ASSERT_EQ(0, (XpuPagedAttention<float16, int32_t>(ctx, dout, dq, dk_cache, dv_cache, num_kv_heads, scale, d_btable,
                                                      d_ctxlen, block_size, ctx_len, batch, num_heads, head_dim,
                                                      max_blocks)));
  }
  XPU_CHECK(xpu_wait(stream));

  // Cast output to float and verify finite + nonzero
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, dout, df_out, out_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(out_elems);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  int nonzero = 0;
  for (int i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite(h_out[i])) << "NaN/Inf at output[" << i << "]";
    if (std::fabs(h_out[i]) > 1e-7f) ++nonzero;
  }
  EXPECT_GT(nonzero, 0) << "All outputs zero — paged attention likely not running";

  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_kc));
  XPU_CHECK(xpu_free(df_vc));
  XPU_CHECK(xpu_free(df_out));
  XPU_CHECK(xpu_free(dq));
  XPU_CHECK(xpu_free(dk_cache));
  XPU_CHECK(xpu_free(dv_cache));
  XPU_CHECK(xpu_free(dout));
  XPU_CHECK(xpu_free(d_btable));
  XPU_CHECK(xpu_free(d_ctxlen));
}

// ── XpuMlaReshapeCachedKV ────────────────────────────────────────────────────
// MLA stores [latent|k_pe] as single head (num_heads=1, block_size=1).
// kv_cache_dim = kv_lora_rank + qk_rope_head_dim = 576 for DeepSeek V2.


// 空列 block_table 保持 0（dummy ATB page 0 / 物理 0 第 0 层），不要填最后一个真块。
// 昆仑 xfa 不接受 -1；xsglang free_pages 从 1 起。
// 若 kernel 按 max_context_len == table 宽扫空列，last-valid pad 会重复 attend 真 KV（乱码回环）；
// dummy 零向量不会。
TEST_F(KunlunAttentionKernelTest, PagedAttentionDummyPagePad) {
  constexpr int64_t batch = 1;
  constexpr int64_t num_heads = 4, num_kv_heads = 2, head_dim = 16;
  constexpr int64_t block_size = 4, num_blocks = 3;
  constexpr int64_t ctx_len = 4;      // one real block
  constexpr int64_t max_blocks = 4;   // wide table, like mixed-batch / graph replay
  constexpr int64_t table_capacity = max_blocks * block_size;
  constexpr float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  constexpr int64_t q_elems = batch * num_heads * head_dim;
  constexpr int64_t cache_elems = num_blocks * num_kv_heads * block_size * head_dim;
  constexpr int64_t out_elems = batch * num_heads * head_dim;
  constexpr int64_t block_elems = num_kv_heads * block_size * head_dim;

  std::mt19937 rng(101);
  std::uniform_real_distribution<float> flt(-0.5f, 0.5f);

  std::vector<float> hq_f(q_elems), hkc_f(cache_elems, 0.f), hvc_f(cache_elems, 0.f);
  for (auto& v : hq_f) v = flt(rng);
  // block 0 保持全零（dummy）。block 1 = 真 KV。block 2 = poison。
  for (int64_t i = 0; i < block_elems; ++i) {
    hkc_f[block_elems + i] = flt(rng);
    hvc_f[block_elems + i] = flt(rng);
    hkc_f[2 * block_elems + i] = 8.0f;
    hvc_f[2 * block_elems + i] = 8.0f;
  }

  auto run = [&](const std::vector<int32_t>& h_btable, int64_t max_ctx) {
    float *df_q, *df_kc, *df_vc, *df_out;
    float16 *dq, *dk_cache, *dv_cache, *dout;
    int32_t *d_btable, *d_ctxlen;
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_kc), cache_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_vc), cache_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dv_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_btable), batch * max_blocks * sizeof(int32_t), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_ctxlen), batch * sizeof(int32_t), XPU_MEM_MAIN));
    std::vector<int32_t> h_ctxlen(batch, static_cast<int32_t>(ctx_len));
    XPU_CHECK(xpu_memcpy(df_q, hq_f.data(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(df_kc, hkc_f.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(df_vc, hvc_f.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_btable, h_btable.data(), batch * max_blocks * sizeof(int32_t), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_ctxlen, h_ctxlen.data(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
    EXPECT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq, q_elems)));
    EXPECT_EQ(0, (XpuCast<float, float16>(xpuctx, df_kc, dk_cache, cache_elems)));
    EXPECT_EQ(0, (XpuCast<float, float16>(xpuctx, df_vc, dv_cache, cache_elems)));
    XPU_CHECK(xpu_wait(stream));
    EXPECT_EQ(0, (XpuPagedAttention<float16, int32_t>(ctx, dout, dq, dk_cache, dv_cache, num_kv_heads, scale, d_btable,
                                                      d_ctxlen, block_size, max_ctx, batch, num_heads, head_dim,
                                                      max_blocks)));
    XPU_CHECK(xpu_wait(stream));
    EXPECT_EQ(0, (XpuCast<float16, float>(xpuctx, dout, df_out, out_elems)));
    XPU_CHECK(xpu_wait(stream));
    std::vector<float> h_out(out_elems);
    XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));
    XPU_CHECK(xpu_free(df_q));
    XPU_CHECK(xpu_free(df_kc));
    XPU_CHECK(xpu_free(df_vc));
    XPU_CHECK(xpu_free(df_out));
    XPU_CHECK(xpu_free(dq));
    XPU_CHECK(xpu_free(dk_cache));
    XPU_CHECK(xpu_free(dv_cache));
    XPU_CHECK(xpu_free(dout));
    XPU_CHECK(xpu_free(d_btable));
    XPU_CHECK(xpu_free(d_ctxlen));
    return h_out;
  };

  std::vector<int32_t> dummy_pad(max_blocks, 0);
  dummy_pad[0] = 1;  // real block, rest dummy page 0

  const auto out_dummy = run(dummy_pad, table_capacity);
  const auto out_exact = run(dummy_pad, ctx_len);

  int dummy_finite = 0, exact_diff = 0;
  for (int64_t i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite(out_dummy[i])) << "dummy pad NaN at " << i;
    ASSERT_TRUE(std::isfinite(out_exact[i])) << "exact-ctx NaN at " << i;
    if (std::fabs(out_dummy[i]) > 1e-7f) ++dummy_finite;
    if (std::fabs(out_dummy[i] - out_exact[i]) > 2e-2f) ++exact_diff;
  }
  EXPECT_GT(dummy_finite, 0) << "dummy page 0 pad produced all-zero output";
  EXPECT_EQ(exact_diff, 0) << "dummy zeros at unused table slots changed attention";
}


// Intra-page dirty tails: ctx_len=2 inside block_size=4, poison slots 2..3.
// xsglang does not memset last-page tails; it relies on context_len.
// If poison vs zeros change the output, the kernel attends leftover tokens
// in the same page and Ksana would need a write-path fix (not a wrapper scalar).
TEST_F(KunlunAttentionKernelTest, PagedAttentionIntraPageContextLen) {
  constexpr int64_t batch = 1;
  constexpr int64_t num_heads = 4, num_kv_heads = 2, head_dim = 16;
  constexpr int64_t block_size = 4, num_blocks = 1;
  constexpr int64_t ctx_len = 2;
  constexpr int64_t max_blocks = 1;
  constexpr float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  constexpr int64_t q_elems = batch * num_heads * head_dim;
  constexpr int64_t cache_elems = num_blocks * num_kv_heads * block_size * head_dim;
  constexpr int64_t out_elems = batch * num_heads * head_dim;

  std::mt19937 rng(202);
  std::uniform_real_distribution<float> flt(-0.5f, 0.5f);
  std::vector<float> hq_f(q_elems), hkc_live(cache_elems, 0.f), hvc_live(cache_elems, 0.f);
  for (auto& v : hq_f) v = flt(rng);
  // cache layout [num_blocks, num_kv_heads, block_size, head_dim]
  for (int64_t h = 0; h < num_kv_heads; ++h) {
    for (int64_t t = 0; t < ctx_len; ++t) {
      for (int64_t d = 0; d < head_dim; ++d) {
        const int64_t idx = ((h * block_size) + t) * head_dim + d;
        hkc_live[idx] = flt(rng);
        hvc_live[idx] = flt(rng);
      }
    }
  }
  std::vector<float> hkc_poison = hkc_live, hvc_poison = hvc_live;
  for (int64_t h = 0; h < num_kv_heads; ++h) {
    for (int64_t t = ctx_len; t < block_size; ++t) {
      for (int64_t d = 0; d < head_dim; ++d) {
        const int64_t idx = ((h * block_size) + t) * head_dim + d;
        hkc_poison[idx] = 8.0f;
        hvc_poison[idx] = 8.0f;
      }
    }
  }

  auto run = [&](const std::vector<float>& hkc, const std::vector<float>& hvc) {
    float *df_q, *df_kc, *df_vc, *df_out;
    float16 *dq, *dk_cache, *dv_cache, *dout;
    int32_t *d_btable, *d_ctxlen;
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_kc), cache_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_vc), cache_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dv_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_btable), batch * max_blocks * sizeof(int32_t), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_ctxlen), batch * sizeof(int32_t), XPU_MEM_MAIN));
    std::vector<int32_t> h_btable(batch * max_blocks, 0);
    std::vector<int32_t> h_ctxlen(batch, static_cast<int32_t>(ctx_len));
    XPU_CHECK(xpu_memcpy(df_q, hq_f.data(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(df_kc, hkc.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(df_vc, hvc.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_btable, h_btable.data(), batch * max_blocks * sizeof(int32_t), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_ctxlen, h_ctxlen.data(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
    EXPECT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq, q_elems)));
    EXPECT_EQ(0, (XpuCast<float, float16>(xpuctx, df_kc, dk_cache, cache_elems)));
    EXPECT_EQ(0, (XpuCast<float, float16>(xpuctx, df_vc, dv_cache, cache_elems)));
    XPU_CHECK(xpu_wait(stream));
    EXPECT_EQ(0, (XpuPagedAttention<float16, int32_t>(ctx, dout, dq, dk_cache, dv_cache, num_kv_heads, scale, d_btable,
                                                      d_ctxlen, block_size, /*max_ctx=*/64, batch, num_heads, head_dim,
                                                      max_blocks)));
    XPU_CHECK(xpu_wait(stream));
    EXPECT_EQ(0, (XpuCast<float16, float>(xpuctx, dout, df_out, out_elems)));
    XPU_CHECK(xpu_wait(stream));
    std::vector<float> h_out(out_elems);
    XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));
    XPU_CHECK(xpu_free(df_q));
    XPU_CHECK(xpu_free(df_kc));
    XPU_CHECK(xpu_free(df_vc));
    XPU_CHECK(xpu_free(df_out));
    XPU_CHECK(xpu_free(dq));
    XPU_CHECK(xpu_free(dk_cache));
    XPU_CHECK(xpu_free(dv_cache));
    XPU_CHECK(xpu_free(dout));
    XPU_CHECK(xpu_free(d_btable));
    XPU_CHECK(xpu_free(d_ctxlen));
    return h_out;
  };

  const auto out_zero = run(hkc_live, hvc_live);
  const auto out_poison = run(hkc_poison, hvc_poison);
  int diff = 0, finite = 0;
  for (int64_t i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite(out_zero[i])) << "zero-tail NaN at " << i;
    ASSERT_TRUE(std::isfinite(out_poison[i])) << "poison-tail NaN at " << i;
    if (std::fabs(out_zero[i]) > 1e-7f) ++finite;
    if (std::fabs(out_zero[i] - out_poison[i]) > 2e-2f) ++diff;
  }
  EXPECT_GT(finite, 0) << "intra-page test produced all-zero output";
  EXPECT_EQ(diff, 0) << "kernel attended intra-page dirty tails (poison vs zeros differ)";
}

// Fork F: freeze max_context_len far past the row stride, batch=2, one real block
// per row. If req0's output changes when row1's KV is poisoned, xfa::paged_attention
// scanned past max_num_blocks_per_seq into the next row (neighbor KV). That is the
// graph-off 3/32 mechanism: production freezes max_ctx at max_position_embeddings
// while eager table width is only the step's longest request.
// This probe must stay batch=2 + stride=1; batch=1 cannot observe a next row.
TEST_F(KunlunAttentionKernelTest, PagedAttentionCrossRowMaxCtx) {
  constexpr int64_t batch = 2;
  constexpr int64_t num_heads = 4, num_kv_heads = 2, head_dim = 16;
  constexpr int64_t block_size = 4, num_blocks = 2;
  constexpr int64_t ctx_len = 4;     // one full real page per row
  constexpr int64_t max_blocks = 1;  // row stride = 1 column
  constexpr int64_t max_ctx = 64;    // tokens: covers into row1 if kernel ignores stride
  constexpr float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  constexpr int64_t q_elems = batch * num_heads * head_dim;
  constexpr int64_t cache_elems = num_blocks * num_kv_heads * block_size * head_dim;
  constexpr int64_t out_elems = batch * num_heads * head_dim;
  constexpr int64_t req0_elems = num_heads * head_dim;
  constexpr int64_t block_elems = num_kv_heads * block_size * head_dim;

  std::mt19937 rng(303);
  std::uniform_real_distribution<float> flt(-0.5f, 0.5f);
  std::vector<float> hq_f(q_elems), hkc_a(cache_elems, 0.f), hvc_a(cache_elems, 0.f);
  for (auto& v : hq_f) v = flt(rng);
  // block 0 = pattern A (req0). block 1 starts as zeros (control).
  for (int64_t i = 0; i < block_elems; ++i) {
    hkc_a[i] = flt(rng);
    hvc_a[i] = flt(rng);
  }
  std::vector<float> hkc_poison = hkc_a, hvc_poison = hvc_a;
  for (int64_t i = 0; i < block_elems; ++i) {
    hkc_poison[block_elems + i] = 8.0f;
    hvc_poison[block_elems + i] = 8.0f;
  }
  // Packed table: row0 -> block 0, row1 -> block 1. Size = batch * 1.
  const std::vector<int32_t> h_btable = {0, 1};

  auto run = [&](const std::vector<float>& hkc, const std::vector<float>& hvc) {
    float *df_q, *df_kc, *df_vc, *df_out;
    float16 *dq, *dk_cache, *dv_cache, *dout;
    int32_t *d_btable, *d_ctxlen;
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_kc), cache_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_vc), cache_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dv_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(float16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_btable), batch * max_blocks * sizeof(int32_t), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_ctxlen), batch * sizeof(int32_t), XPU_MEM_MAIN));
    std::vector<int32_t> h_ctxlen(batch, static_cast<int32_t>(ctx_len));
    XPU_CHECK(xpu_memcpy(df_q, hq_f.data(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(df_kc, hkc.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(df_vc, hvc.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_btable, h_btable.data(), batch * max_blocks * sizeof(int32_t), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_ctxlen, h_ctxlen.data(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
    EXPECT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq, q_elems)));
    EXPECT_EQ(0, (XpuCast<float, float16>(xpuctx, df_kc, dk_cache, cache_elems)));
    EXPECT_EQ(0, (XpuCast<float, float16>(xpuctx, df_vc, dv_cache, cache_elems)));
    XPU_CHECK(xpu_wait(stream));
    const int ret = XpuPagedAttention<float16, int32_t>(
        ctx, dout, dq, dk_cache, dv_cache, num_kv_heads, scale, d_btable, d_ctxlen, block_size, max_ctx, batch,
        num_heads, head_dim, max_blocks);
    EXPECT_EQ(0, ret) << "paged_attention ret=" << ret << " (719/OOB counts as F)";
    XPU_CHECK(xpu_wait(stream));
    EXPECT_EQ(0, (XpuCast<float16, float>(xpuctx, dout, df_out, out_elems)));
    XPU_CHECK(xpu_wait(stream));
    std::vector<float> h_out(out_elems);
    XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));
    XPU_CHECK(xpu_free(df_q));
    XPU_CHECK(xpu_free(df_kc));
    XPU_CHECK(xpu_free(df_vc));
    XPU_CHECK(xpu_free(df_out));
    XPU_CHECK(xpu_free(dq));
    XPU_CHECK(xpu_free(dk_cache));
    XPU_CHECK(xpu_free(dv_cache));
    XPU_CHECK(xpu_free(dout));
    XPU_CHECK(xpu_free(d_btable));
    XPU_CHECK(xpu_free(d_ctxlen));
    return h_out;
  };

  const auto out_zero = run(hkc_a, hvc_a);
  const auto out_poison = run(hkc_poison, hvc_poison);
  int req0_diff = 0, req0_finite = 0;
  for (int64_t i = 0; i < req0_elems; ++i) {
    ASSERT_TRUE(std::isfinite(out_zero[i])) << "req0 zero-row1 NaN at " << i;
    ASSERT_TRUE(std::isfinite(out_poison[i])) << "req0 poison-row1 NaN at " << i;
    if (std::fabs(out_zero[i]) > 1e-7f) ++req0_finite;
    if (std::fabs(out_zero[i] - out_poison[i]) > 2e-2f) ++req0_diff;
  }
  EXPECT_GT(req0_finite, 0) << "req0 output all-zero; probe invalid";
  // 2026-09-01: measured F does not hold (req0_diff==0, ret==0). Lock the stride bound.
  RecordProperty("cross_row_req0_diff", req0_diff);
  EXPECT_EQ(req0_diff, 0) << "F holds: frozen max_ctx scanned into next row, diffs=" << req0_diff;
  if (req0_diff > 0) {
    KLLM_LOG_WARNING << "[F] HOLDS: req0 output changed with row1 poison, diffs=" << req0_diff << "/" << req0_elems
                     << " (frozen max_ctx scanned past stride into next row)";
  } else {
    KLLM_LOG_INFO << "[F] DOES_NOT_HOLD: req0 output unchanged with row1 poison "
                  << "(scan bound is row stride, not frozen max_ctx)";
  }
}

TEST_F(KunlunAttentionKernelTest, MlaReshapeCachedKVFp16) {
  constexpr int64_t kv_lora_rank = 512;
  constexpr int64_t qk_rope_head_dim = 64;
  constexpr int64_t kv_cache_dim = kv_lora_rank + qk_rope_head_dim;  // 576
  constexpr int64_t num_tokens = 2;
  constexpr int64_t num_blocks = 4;
  constexpr int64_t block_size = 1;

  // slot_mapping: token 0 → slot 2, token 1 → slot 0 (int32 SDK slot id)
  std::vector<int32_t> h_slots = {2, 0};

  // Input: sequential pattern so we can identify each token's data
  // token0: all 1.0, token1: all -1.0
  std::vector<float> h_kv_data(num_tokens * kv_cache_dim);
  std::fill(h_kv_data.begin(), h_kv_data.begin() + kv_cache_dim, 1.0f);
  std::fill(h_kv_data.begin() + kv_cache_dim, h_kv_data.end(), -1.0f);

  int64_t data_elems = num_tokens * kv_cache_dim;
  // cache layout: [num_blocks, 1, kv_cache_dim] (block_size=1 for MLA)
  int64_t cache_elems = num_blocks * kv_cache_dim;

  float *df_data, *df_cache;
  float16 *d_data, *d_cache;
  int32_t* d_slots;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_data), data_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_cache), cache_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_data), data_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_slots), num_tokens * sizeof(int32_t), XPU_MEM_MAIN));

  // Zero-init cache
  std::vector<float> zeros(cache_elems, 0.0f);
  XPU_CHECK(xpu_memcpy(df_cache, zeros.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_cache, d_cache, cache_elems)));

  XPU_CHECK(xpu_memcpy(df_data, h_kv_data.data(), data_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_data, d_data, data_elems)));
  XPU_CHECK(xpu_memcpy(d_slots, h_slots.data(), num_tokens * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuMlaReshapeCachedKV<float16, float16>(ctx, d_data, d_cache, d_slots, num_tokens, num_blocks,
                                                        kv_cache_dim, block_size)));
  XPU_CHECK(xpu_wait(stream));

  // Read back
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_cache, df_cache, cache_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_cache(cache_elems);
  XPU_CHECK(xpu_memcpy(h_cache.data(), df_cache, cache_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  // Verify: slot 2 (block 2) should contain token0 data (1.0)
  //         slot 0 (block 0) should contain token1 data (-1.0)
  for (int64_t d = 0; d < kv_cache_dim; ++d) {
    EXPECT_NEAR(h_cache[2 * kv_cache_dim + d], 1.0f, 2e-3f) << "slot2 mismatch at d=" << d;
    EXPECT_NEAR(h_cache[0 * kv_cache_dim + d], -1.0f, 2e-3f) << "slot0 mismatch at d=" << d;
  }
  // Untouched slots (1 and 3) should remain 0
  for (int64_t d = 0; d < kv_cache_dim; ++d) {
    EXPECT_NEAR(h_cache[1 * kv_cache_dim + d], 0.0f, 2e-3f) << "slot1 not zero at d=" << d;
    EXPECT_NEAR(h_cache[3 * kv_cache_dim + d], 0.0f, 2e-3f) << "slot3 not zero at d=" << d;
  }

  XPU_CHECK(xpu_free(df_data));
  XPU_CHECK(xpu_free(df_cache));
  XPU_CHECK(xpu_free(d_data));
  XPU_CHECK(xpu_free(d_cache));
  XPU_CHECK(xpu_free(d_slots));
}

// ── XpuKpeExpand ─────────────────────────────────────────────────────────────
// Broadcasts k_pe from [tokens, 1, k_rope_dim] → written at offset (v_head_dim + k_nope_dim)
// in output buffer [tokens, head_num, v_head_dim + k_nope_dim + k_rope_dim].
// DeepSeek V2: v_head_dim=128, k_nope_dim=128, k_rope_dim=64, total=320.

TEST_F(KunlunAttentionKernelTest, KpeExpandFp16) {
  constexpr int64_t tokens = 2;
  constexpr int64_t head_num = 4;
  constexpr int64_t v_head_dim = 128;
  constexpr int64_t k_nope_dim = 128;
  constexpr int64_t k_rope_dim = 64;
  constexpr int64_t total_head_dim = v_head_dim + k_nope_dim + k_rope_dim;  // 320

  // k_pe input: [tokens, 1, k_rope_dim]. Fill with distinct per-token pattern.
  constexpr int64_t kpe_elems = tokens * 1 * k_rope_dim;
  std::vector<float> h_kpe(kpe_elems);
  // token0: all 0.5, token1: all -0.5
  std::fill(h_kpe.begin(), h_kpe.begin() + k_rope_dim, 0.5f);
  std::fill(h_kpe.begin() + k_rope_dim, h_kpe.end(), -0.5f);

  // Output buffer: [tokens, head_num, total_head_dim]
  constexpr int64_t out_elems = tokens * head_num * total_head_dim;
  // Pre-fill output with zeros (the non-rope region should stay untouched)
  std::vector<float> h_vk_init(out_elems, 0.0f);

  float *df_kpe, *df_vk;
  float16 *d_kpe, *d_vk;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_kpe), kpe_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_vk), out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_kpe), kpe_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_vk), out_elems * sizeof(float16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_kpe, h_kpe.data(), kpe_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_vk, h_vk_init.data(), out_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_kpe, d_kpe, kpe_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_vk, d_vk, out_elems)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuKpeExpand<float16>(ctx, d_kpe, d_vk, tokens, head_num, v_head_dim, k_nope_dim, k_rope_dim)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_vk, df_vk, out_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(out_elems);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_vk, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  // Verify: for each token t and each head h, the rope region at offset (v_head_dim + k_nope_dim)
  // should equal the token's k_pe value (broadcast from head 0 to all heads).
  constexpr int64_t rope_offset = v_head_dim + k_nope_dim;
  for (int64_t t = 0; t < tokens; ++t) {
    float expected = (t == 0) ? 0.5f : -0.5f;
    for (int64_t h = 0; h < head_num; ++h) {
      for (int64_t d = 0; d < k_rope_dim; ++d) {
        int64_t idx = (t * head_num + h) * total_head_dim + rope_offset + d;
        EXPECT_NEAR(h_out[idx], expected, 2e-3f) << "token=" << t << " head=" << h << " d=" << d;
      }
    }
  }

  XPU_CHECK(xpu_free(df_kpe));
  XPU_CHECK(xpu_free(df_vk));
  XPU_CHECK(xpu_free(d_kpe));
  XPU_CHECK(xpu_free(d_vk));
}

// ── XpuKpeExpand with v_head_dim=0 ──────────────────────────────────────────
// When v_head_dim=0, the output buffer is [tokens, head_num, k_nope_dim + k_rope_dim]
// and k_rope is written at offset k_nope_dim (=128).

TEST_F(KunlunAttentionKernelTest, KpeExpandFp16VHeadDimZero) {
  constexpr int64_t tokens = 2;
  constexpr int64_t head_num = 4;
  constexpr int64_t v_head_dim = 0;
  constexpr int64_t k_nope_dim = 128;
  constexpr int64_t k_rope_dim = 64;
  constexpr int64_t total_head_dim = v_head_dim + k_nope_dim + k_rope_dim;  // 192

  constexpr int64_t kpe_elems = tokens * 1 * k_rope_dim;
  std::vector<float> h_kpe(kpe_elems);
  std::fill(h_kpe.begin(), h_kpe.begin() + k_rope_dim, 0.5f);
  std::fill(h_kpe.begin() + k_rope_dim, h_kpe.end(), -0.5f);

  constexpr int64_t out_elems = tokens * head_num * total_head_dim;
  std::vector<float> h_vk_init(out_elems, 0.0f);

  float *df_kpe, *df_vk;
  float16 *d_kpe, *d_vk;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_kpe), kpe_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_vk), out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_kpe), kpe_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_vk), out_elems * sizeof(float16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_kpe, h_kpe.data(), kpe_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_vk, h_vk_init.data(), out_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_kpe, d_kpe, kpe_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_vk, d_vk, out_elems)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuKpeExpand<float16>(ctx, d_kpe, d_vk, tokens, head_num, v_head_dim, k_nope_dim, k_rope_dim)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_vk, df_vk, out_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(out_elems);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_vk, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  constexpr int64_t rope_offset = v_head_dim + k_nope_dim;  // 128
  for (int64_t t = 0; t < tokens; ++t) {
    float expected = (t == 0) ? 0.5f : -0.5f;
    for (int64_t h = 0; h < head_num; ++h) {
      for (int64_t d = 0; d < k_rope_dim; ++d) {
        int64_t idx = (t * head_num + h) * total_head_dim + rope_offset + d;
        EXPECT_NEAR(h_out[idx], expected, 2e-3f) << "token=" << t << " head=" << h << " d=" << d;
      }
    }
  }

  XPU_CHECK(xpu_free(df_kpe));
  XPU_CHECK(xpu_free(df_vk));
  XPU_CHECK(xpu_free(d_kpe));
  XPU_CHECK(xpu_free(d_vk));
}

// ── XpuRmsnormSplitCol ───────────────────────────────────────────────────────
// Fused RMSNorm + column split on qkv_proj output:
//   input [rows, q_lora_rank + kv_lora_rank + qk_rope_head_dim]
// Outputs:
//   output_q: [rows, q_lora_rank] — RMSNorm(q_part) with weight0
//   output_kv: [rows, kv_lora_rank] — RMSNorm(kv_part) with weight1
//   output_latent: [rows, kv_lora_rank + qk_rope_head_dim] — normed_kv concat raw_rope
// DeepSeek V2: q_lora_rank=1536, kv_lora_rank=512, qk_rope_head_dim=64

TEST_F(KunlunAttentionKernelTest, RmsnormSplitColFp16) {
  constexpr int64_t rows = 2;
  constexpr int64_t q_dim = 1536;                   // q_lora_rank (DeepSeek V2)
  constexpr int64_t kv_dim = 512;                   // kv_lora_rank
  constexpr int64_t rot_dim = 64;                   // qk_rope_head_dim
  constexpr int64_t n = q_dim + kv_dim + rot_dim;   // 2112
  constexpr int64_t latent_dim = kv_dim + rot_dim;  // 576
  constexpr float eps = 1e-5f;

  // Input: all 1.0 → RMS = sqrt(mean(1^2)) = 1.0, rmsnorm(x) = x * weight / sqrt(1+eps) ≈ weight
  std::vector<float> h_input(rows * n, 1.0f);
  // weight0 (for q): all 0.5
  std::vector<float> h_weight0(q_dim, 0.5f);
  // weight1 (for kv): all 0.25
  std::vector<float> h_weight1(kv_dim, 0.25f);

  // Pre-computed baseline: RMSNorm(all-ones, dim=n=2112) with eps=1e-5
  // rms = sqrt(sum(1^2)/n + eps) = sqrt(1 + eps) ≈ 1.0
  // output_q[i] = 1.0 / sqrt(1 + eps) * weight0 ≈ 0.5
  // output_kv[i] = 1.0 / sqrt(1 + eps) * weight1 ≈ 0.25
  float rms_inv = 1.0f / std::sqrt(1.0f + eps);
  float expected_q = rms_inv * 0.5f;
  float expected_kv = rms_inv * 0.25f;
  // output_latent: [kv_dim + rot_dim] = cat(rmsnorm(kv_part) with weight1, raw_rope_part)
  // The kv part is rmsnorm with weight1, the rope part is raw (not normalized).
  // Based on the kernel signature: output_latent = [rmsnorm(kv), raw_rope]
  // raw_rope is the last rot_dim elements of input row = 1.0 (unchanged)
  float expected_latent_kv = expected_kv;
  float expected_latent_rope = 1.0f;  // raw, not normalized

  float *df_input, *df_w0, *df_w1, *df_oq, *df_okv, *df_olat;
  float16 *d_input, *d_oq, *d_okv, *d_olat;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_input), rows * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_w0), q_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_w1), kv_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_oq), rows * q_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_okv), rows * kv_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_olat), rows * latent_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_input), rows * n * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_oq), rows * q_dim * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_okv), rows * kv_dim * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_olat), rows * latent_dim * sizeof(float16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_input, h_input.data(), rows * n * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_w0, h_weight0.data(), q_dim * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_w1, h_weight1.data(), kv_dim * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_input, d_input, rows * n)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuRmsnormSplitCol<float16, float>(ctx, d_input, df_w0, df_w1, d_oq, d_okv, d_olat, rows, q_dim, kv_dim,
                                                   rot_dim, eps)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_oq, df_oq, rows * q_dim)));
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_okv, df_okv, rows * kv_dim)));
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_olat, df_olat, rows * latent_dim)));
  XPU_CHECK(xpu_wait(stream));

  std::vector<float> h_oq(rows * q_dim), h_okv(rows * kv_dim), h_olat(rows * latent_dim);
  XPU_CHECK(xpu_memcpy(h_oq.data(), df_oq, rows * q_dim * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_okv.data(), df_okv, rows * kv_dim * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_olat.data(), df_olat, rows * latent_dim * sizeof(float), XPU_DEVICE_TO_HOST));

  // Verify output_q
  for (int64_t i = 0; i < rows * q_dim; ++i) {
    EXPECT_NEAR(h_oq[i], expected_q, 5e-3f) << "output_q mismatch at " << i;
  }
  // Verify output_kv
  for (int64_t i = 0; i < rows * kv_dim; ++i) {
    EXPECT_NEAR(h_okv[i], expected_kv, 5e-3f) << "output_kv mismatch at " << i;
  }
  // Verify output_latent: first kv_dim elements should match kv norm, last rot_dim should be raw
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t d = 0; d < kv_dim; ++d) {
      EXPECT_NEAR(h_olat[row * latent_dim + d], expected_latent_kv, 5e-3f)
          << "latent_kv mismatch row=" << row << " d=" << d;
    }
    for (int64_t d = 0; d < rot_dim; ++d) {
      EXPECT_NEAR(h_olat[row * latent_dim + kv_dim + d], expected_latent_rope, 5e-3f)
          << "latent_rope mismatch row=" << row << " d=" << d;
    }
  }

  XPU_CHECK(xpu_free(df_input));
  XPU_CHECK(xpu_free(df_w0));
  XPU_CHECK(xpu_free(df_w1));
  XPU_CHECK(xpu_free(df_oq));
  XPU_CHECK(xpu_free(df_okv));
  XPU_CHECK(xpu_free(df_olat));
  XPU_CHECK(xpu_free(d_input));
  XPU_CHECK(xpu_free(d_oq));
  XPU_CHECK(xpu_free(d_okv));
  XPU_CHECK(xpu_free(d_olat));
}

// Same as RmsnormSplitColFp16 but with 16-bit (TW=T) norm weights — this mirrors the
// production path after commit 5416bef, where q_a/kv_a_layernorm weights keep their
// native fp16/bf16 dtype instead of being cast to fp32. Guards against the NaN caused by
// reading 16-bit weight bytes through a float*.
TEST_F(KunlunAttentionKernelTest, RmsnormSplitColFp16WeightFp16) {
  constexpr int64_t rows = 2;
  constexpr int64_t q_dim = 1536;                   // q_lora_rank (DeepSeek V2)
  constexpr int64_t kv_dim = 512;                   // kv_lora_rank
  constexpr int64_t rot_dim = 64;                   // qk_rope_head_dim
  constexpr int64_t n = q_dim + kv_dim + rot_dim;   // 2112
  constexpr int64_t latent_dim = kv_dim + rot_dim;  // 576
  constexpr float eps = 1e-5f;

  std::vector<float> h_input(rows * n, 1.0f);
  std::vector<float> h_weight0(q_dim, 0.5f);
  std::vector<float> h_weight1(kv_dim, 0.25f);

  float rms_inv = 1.0f / std::sqrt(1.0f + eps);
  float expected_q = rms_inv * 0.5f;
  float expected_kv = rms_inv * 0.25f;
  float expected_latent_kv = expected_kv;
  float expected_latent_rope = 1.0f;  // raw, not normalized

  // fp32 scratch used only to seed device buffers via XpuCast.
  float *df_input, *df_w0, *df_w1, *df_oq, *df_okv, *df_olat;
  // 16-bit device buffers: input, weights (TW=T), and outputs.
  float16 *d_input, *d_w0, *d_w1, *d_oq, *d_okv, *d_olat;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_input), rows * n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_w0), q_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_w1), kv_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_oq), rows * q_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_okv), rows * kv_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_olat), rows * latent_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_input), rows * n * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_w0), q_dim * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_w1), kv_dim * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_oq), rows * q_dim * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_okv), rows * kv_dim * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_olat), rows * latent_dim * sizeof(float16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_input, h_input.data(), rows * n * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_w0, h_weight0.data(), q_dim * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_w1, h_weight1.data(), kv_dim * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_input, d_input, rows * n)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_w0, d_w0, q_dim)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_w1, d_w1, kv_dim)));
  XPU_CHECK(xpu_wait(stream));

  // TW=T (16-bit) overload — the variant now used by KunlunRmsnormSplitColLayer.
  ASSERT_EQ(0, (XpuRmsnormSplitCol<float16, float16>(ctx, d_input, d_w0, d_w1, d_oq, d_okv, d_olat, rows, q_dim, kv_dim,
                                                     rot_dim, eps)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_oq, df_oq, rows * q_dim)));
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_okv, df_okv, rows * kv_dim)));
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_olat, df_olat, rows * latent_dim)));
  XPU_CHECK(xpu_wait(stream));

  std::vector<float> h_oq(rows * q_dim), h_okv(rows * kv_dim), h_olat(rows * latent_dim);
  XPU_CHECK(xpu_memcpy(h_oq.data(), df_oq, rows * q_dim * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_okv.data(), df_okv, rows * kv_dim * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_olat.data(), df_olat, rows * latent_dim * sizeof(float), XPU_DEVICE_TO_HOST));

  // Inputs (1.0) and weights (0.5 / 0.25) are all exactly representable in fp16, so
  // the only error is the single fp16 rounding of each output. fp16 ULP near 0.5 is
  // ~2^-11 (~4.9e-4) and near 0.25 ~2^-12, so a few ULP of slack (2e-3) is plenty and
  // still tight enough to catch a several-percent precision regression.
  constexpr float kTol = 2e-3f;
  for (int64_t i = 0; i < rows * q_dim; ++i) {
    EXPECT_NEAR(h_oq[i], expected_q, kTol) << "output_q mismatch at " << i;
  }
  for (int64_t i = 0; i < rows * kv_dim; ++i) {
    EXPECT_NEAR(h_okv[i], expected_kv, kTol) << "output_kv mismatch at " << i;
  }
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t d = 0; d < kv_dim; ++d) {
      EXPECT_NEAR(h_olat[row * latent_dim + d], expected_latent_kv, kTol)
          << "latent_kv mismatch row=" << row << " d=" << d;
    }
    for (int64_t d = 0; d < rot_dim; ++d) {
      EXPECT_NEAR(h_olat[row * latent_dim + kv_dim + d], expected_latent_rope, kTol)
          << "latent_rope mismatch row=" << row << " d=" << d;
    }
  }

  XPU_CHECK(xpu_free(df_input));
  XPU_CHECK(xpu_free(df_w0));
  XPU_CHECK(xpu_free(df_w1));
  XPU_CHECK(xpu_free(df_oq));
  XPU_CHECK(xpu_free(df_okv));
  XPU_CHECK(xpu_free(df_olat));
  XPU_CHECK(xpu_free(d_input));
  XPU_CHECK(xpu_free(d_w0));
  XPU_CHECK(xpu_free(d_w1));
  XPU_CHECK(xpu_free(d_oq));
  XPU_CHECK(xpu_free(d_okv));
  XPU_CHECK(xpu_free(d_olat));
}

// ── XpuDpskDecodeRotaryEmbedding (v1, in-place) ──────────────────────────────
// Numeric correctness over several distinct non-zero positions with random q/k.
// v1 is the stable non-neox (GPT-J interleaved) decode RoPE: dim pair (2j, 2j+1)
// is rotated by frequency j — the SAME convention v2 uses (verified by the
// v2 vs v1 cross-check in DpskDecodeRotaryEmbeddingV2Numeric). Both query and key
// are rotated in place at offset [.., offset:offset+rot_dim]; the nope region
// [0:offset) must stay untouched.
//
// Host float32 reference (interleaved), with j in [0, half_dim):
//   out[2j]   = x[2j]   * cos_j - x[2j+1] * sin_j
//   out[2j+1] = x[2j+1] * cos_j + x[2j]   * sin_j
// cos_j / sin_j come from cos_sin_cache laid out [cos_half | sin_half], exactly
// as AttentionLayer::Init builds it (freqs[j] = 1/10000^(2j/rot_dim)).

TEST_F(KunlunAttentionKernelTest, DpskDecodeRotaryEmbeddingNumeric) {
  constexpr int64_t kv_lora_rank = 512;
  constexpr int64_t qk_rope_head_dim = 64;
  constexpr int64_t rot_dim = qk_rope_head_dim;
  constexpr int64_t query_stride = kv_lora_rank + qk_rope_head_dim;  // 576
  constexpr int64_t key_stride = kv_lora_rank + qk_rope_head_dim;    // 576
  constexpr int64_t query_offset = kv_lora_rank;                     // rope applied at last 64 dims
  constexpr int64_t key_offset = kv_lora_rank;
  constexpr int64_t num_heads = 4;
  constexpr int64_t num_kv_heads = 1;
  constexpr int64_t num_tokens = 6;
  constexpr int64_t max_seq_len = 128;
  constexpr int64_t half_dim = rot_dim / 2;  // 32

  // cos_sin_cache [max_seq_len, rot_dim] laid out [cos_half | sin_half].
  std::vector<float> h_emb(max_seq_len * rot_dim, 0.0f);
  std::vector<float> freqs(half_dim);
  for (int64_t j = 0; j < half_dim; ++j) freqs[j] = 1.0f / std::pow(10000.0f, 2.0f * j / rot_dim);
  for (int64_t pos = 0; pos < max_seq_len; ++pos) {
    for (int64_t j = 0; j < half_dim; ++j) {
      float angle = static_cast<float>(pos) * freqs[j];
      h_emb[pos * rot_dim + j] = std::cos(angle);
      h_emb[pos * rot_dim + half_dim + j] = std::sin(angle);
    }
  }

  constexpr int64_t q_elems = num_tokens * num_heads * query_stride;
  constexpr int64_t k_elems = num_tokens * num_kv_heads * key_stride;

  std::mt19937 rng(11);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> h_query(q_elems);
  for (auto& v : h_query) v = dist(rng);
  std::vector<float> h_key(k_elems);
  for (auto& v : h_key) v = dist(rng);

  // Distinct, non-zero positions to exercise real rotations.
  std::vector<int64_t> h_pos(num_tokens);
  for (int64_t t = 0; t < num_tokens; ++t) h_pos[t] = 3 + t * 17;  // 3, 20, 37, ... < max_seq_len

  // ── Host float32 reference: non-neox (interleaved) rotation ───────────────
  auto rope_tail = [&](const float* in_tail, int64_t pos, float* out_tail) {
    const float* cs = h_emb.data() + pos * rot_dim;
    for (int64_t j = 0; j < half_dim; ++j) {
      float c = cs[j], s = cs[half_dim + j];
      float x0 = in_tail[2 * j], x1 = in_tail[2 * j + 1];
      out_tail[2 * j] = x0 * c - x1 * s;
      out_tail[2 * j + 1] = x1 * c + x0 * s;
    }
  };

  // Reference roped q tail per (token, head): read from query's rope region.
  std::vector<float> ref_q_tail(num_tokens * num_heads * rot_dim);
  for (int64_t t = 0; t < num_tokens; ++t) {
    for (int64_t h = 0; h < num_heads; ++h) {
      const float* in_row = h_query.data() + (t * num_heads + h) * query_stride + query_offset;
      float* out_row = ref_q_tail.data() + (t * num_heads + h) * rot_dim;
      rope_tail(in_row, h_pos[t], out_row);
    }
  }
  // Reference roped key tail per token (single kv head).
  std::vector<float> ref_k_tail(num_tokens * rot_dim);
  for (int64_t t = 0; t < num_tokens; ++t) {
    const float* in_row = h_key.data() + t * key_stride + key_offset;
    float* out_row = ref_k_tail.data() + t * rot_dim;
    rope_tail(in_row, h_pos[t], out_row);
  }

  float *df_emb, *df_q, *df_k;
  float16 *d_q, *d_k;
  int64_t* d_pos;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_emb), max_seq_len * rot_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k), k_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_q), q_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_k), k_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_pos), num_tokens * sizeof(int64_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_emb, h_emb.data(), max_seq_len * rot_dim * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_q, h_query.data(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k, h_key.data(), k_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_pos, h_pos.data(), num_tokens * sizeof(int64_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, d_q, q_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_k, d_k, k_elems)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuDpskDecodeRotaryEmbedding<float16, float, int64_t>(
                   ctx, d_q, d_k, reinterpret_cast<const float*>(df_emb), d_pos, max_seq_len, rot_dim, query_stride,
                   key_stride, query_offset, key_offset, num_heads, num_kv_heads, num_tokens)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_q, df_q, q_elems)));
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_k, df_k, k_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_q_out(q_elems), h_k_out(k_elems);
  XPU_CHECK(xpu_memcpy(h_q_out.data(), df_q, q_elems * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_k_out.data(), df_k, k_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int64_t i = 0; i < q_elems; ++i) ASSERT_TRUE(std::isfinite(h_q_out[i])) << "query NaN/Inf at " << i;
  for (int64_t i = 0; i < k_elems; ++i) ASSERT_TRUE(std::isfinite(h_k_out[i])) << "key NaN/Inf at " << i;

  // (1) q roped tail == host reference; q nope region [0:query_offset) untouched.
  for (int64_t t = 0; t < num_tokens; ++t) {
    for (int64_t h = 0; h < num_heads; ++h) {
      const float* base = h_q_out.data() + (t * num_heads + h) * query_stride;
      const float* got_tail = base + query_offset;
      const float* ref = ref_q_tail.data() + (t * num_heads + h) * rot_dim;
      for (int64_t d = 0; d < rot_dim; ++d) {
        EXPECT_NEAR(got_tail[d], ref[d], 3e-3f) << "q rope tail t=" << t << " h=" << h << " d=" << d;
      }
      const float* in_nope = h_query.data() + (t * num_heads + h) * query_stride;
      for (int64_t d = 0; d < query_offset; ++d) {
        EXPECT_NEAR(base[d], in_nope[d], 3e-3f) << "q nope changed t=" << t << " h=" << h << " d=" << d;
      }
    }
  }
  // (2) key roped tail == host reference; key nope region untouched.
  for (int64_t t = 0; t < num_tokens; ++t) {
    const float* base = h_k_out.data() + t * key_stride;
    const float* got_tail = base + key_offset;
    const float* ref = ref_k_tail.data() + t * rot_dim;
    for (int64_t d = 0; d < rot_dim; ++d) {
      EXPECT_NEAR(got_tail[d], ref[d], 3e-3f) << "k rope tail t=" << t << " d=" << d;
    }
    const float* in_nope = h_key.data() + t * key_stride;
    for (int64_t d = 0; d < key_offset; ++d) {
      EXPECT_NEAR(base[d], in_nope[d], 3e-3f) << "k nope changed t=" << t << " d=" << d;
    }
  }

  XPU_CHECK(xpu_free(df_emb));
  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_k));
  XPU_CHECK(xpu_free(d_q));
  XPU_CHECK(xpu_free(d_k));
  XPU_CHECK(xpu_free(d_pos));
}

// ── XpuGatherMlaCache ────────────────────────────────────────────────────────
// Gathers kv_c and k_pe from paged cache.
// kv_cache: [NUM_BLOCKS, BLOCK_SIZE, kv_lora_rank + qk_rope_dim]
// Output: kv_c [sum_tokens, kv_lora_rank], k_pe [sum_tokens, qk_rope_dim]

TEST_F(KunlunAttentionKernelTest, GatherMlaCacheFp16) {
  constexpr int64_t kv_lora_rank = 512;
  constexpr int64_t qk_rope_dim = 64;
  constexpr int64_t cache_dim = kv_lora_rank + qk_rope_dim;  // 576
  constexpr int64_t block_size = 1;
  constexpr int64_t num_blocks = 4;
  constexpr int64_t max_num_blocks_per_seq = 2;

  // 2 sequences: seq0 has 1 token, seq1 has 1 token → sum_tokens = 2
  // seq_lod = [0, 1, 2] (CSR-style offsets)
  constexpr int batch_num = 2;
  constexpr int seq_lod_len = batch_num + 1;
  std::vector<int32_t> h_seq_lod = {0, 1, 2};
  // block_table: [batch, max_blocks_per_seq]
  // seq0 uses block 1, seq1 uses block 3
  std::vector<int32_t> h_block_table = {1, -1, 3, -1};

  constexpr int64_t sum_tokens = 2;

  // Fill cache: block[b] position [0] has (kv_c = b*0.1, k_pe = b*0.2) pattern
  int64_t cache_elems = num_blocks * block_size * cache_dim;
  std::vector<float> h_cache(cache_elems, 0.0f);
  for (int64_t b = 0; b < num_blocks; ++b) {
    float* row = h_cache.data() + b * cache_dim;
    for (int64_t d = 0; d < kv_lora_rank; ++d) row[d] = static_cast<float>(b) * 0.1f;
    for (int64_t d = 0; d < qk_rope_dim; ++d) row[kv_lora_rank + d] = static_cast<float>(b) * 0.2f;
  }

  float *df_cache, *df_kvc, *df_kpe;
  float16 *d_cache, *d_kvc, *d_kpe;
  int32_t *d_seq_lod, *d_block_table;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_cache), cache_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_kvc), sum_tokens * kv_lora_rank * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_kpe), sum_tokens * qk_rope_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_kvc), sum_tokens * kv_lora_rank * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_kpe), sum_tokens * qk_rope_dim * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_seq_lod), seq_lod_len * sizeof(int32_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_block_table), batch_num * max_num_blocks_per_seq * sizeof(int32_t),
                       XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_cache, h_cache.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_cache, d_cache, cache_elems)));
  XPU_CHECK(xpu_memcpy(d_seq_lod, h_seq_lod.data(), seq_lod_len * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_block_table, h_block_table.data(), batch_num * max_num_blocks_per_seq * sizeof(int32_t),
                       XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuGatherMlaCache<float16, int32_t>(ctx, d_cache, d_kvc, d_kpe, kv_lora_rank, qk_rope_dim,
                                                    h_seq_lod.data(), seq_lod_len, d_seq_lod, d_block_table, block_size,
                                                    max_num_blocks_per_seq)));
  XPU_CHECK(xpu_wait(stream));

  // Read back
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_kvc, df_kvc, sum_tokens * kv_lora_rank)));
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_kpe, df_kpe, sum_tokens * qk_rope_dim)));
  XPU_CHECK(xpu_wait(stream));

  std::vector<float> h_kvc(sum_tokens * kv_lora_rank), h_kpe(sum_tokens * qk_rope_dim);
  XPU_CHECK(xpu_memcpy(h_kvc.data(), df_kvc, sum_tokens * kv_lora_rank * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_kpe.data(), df_kpe, sum_tokens * qk_rope_dim * sizeof(float), XPU_DEVICE_TO_HOST));

  // Seq0 gathered from block 1: kv_c = 1*0.1 = 0.1, k_pe = 1*0.2 = 0.2
  for (int64_t d = 0; d < kv_lora_rank; ++d) {
    EXPECT_NEAR(h_kvc[0 * kv_lora_rank + d], 0.1f, 3e-3f) << "seq0 kv_c at d=" << d;
  }
  for (int64_t d = 0; d < qk_rope_dim; ++d) {
    EXPECT_NEAR(h_kpe[0 * qk_rope_dim + d], 0.2f, 3e-3f) << "seq0 k_pe at d=" << d;
  }
  // Seq1 gathered from block 3: kv_c = 3*0.1 = 0.3, k_pe = 3*0.2 = 0.6
  for (int64_t d = 0; d < kv_lora_rank; ++d) {
    EXPECT_NEAR(h_kvc[1 * kv_lora_rank + d], 0.3f, 3e-3f) << "seq1 kv_c at d=" << d;
  }
  for (int64_t d = 0; d < qk_rope_dim; ++d) {
    EXPECT_NEAR(h_kpe[1 * qk_rope_dim + d], 0.6f, 3e-3f) << "seq1 k_pe at d=" << d;
  }

  XPU_CHECK(xpu_free(df_cache));
  XPU_CHECK(xpu_free(df_kvc));
  XPU_CHECK(xpu_free(df_kpe));
  XPU_CHECK(xpu_free(d_cache));
  XPU_CHECK(xpu_free(d_kvc));
  XPU_CHECK(xpu_free(d_kpe));
  XPU_CHECK(xpu_free(d_seq_lod));
  XPU_CHECK(xpu_free(d_block_table));
}

// ── XpuAttentionMergeState ───────────────────────────────────────────────────
// Merges two attention outputs using their log-sum-exp values.
// Formula: merged = (exp(sa - smax)*va + exp(sb - smax)*vb) / (exp(sa-smax) + exp(sb-smax))
// When sa == sb: merged = (va + vb) / 2 (simple average)

TEST_F(KunlunAttentionKernelTest, AttentionMergeStateAverage) {
  constexpr int64_t num_tokens = 2;
  constexpr int64_t num_heads = 4;
  constexpr int64_t head_dim = 128;  // DeepSeek v_head_dim
  constexpr int64_t v_elems = num_tokens * num_heads * head_dim;
  constexpr int64_t s_elems = num_tokens * num_heads;

  // v_a: all 1.0, v_b: all 3.0 → average = 2.0 when LSEs are equal
  std::vector<float> h_va(v_elems, 1.0f);
  std::vector<float> h_vb(v_elems, 3.0f);
  // Equal LSEs → equal weights → average
  std::vector<float> h_sa(s_elems, 0.0f);
  std::vector<float> h_sb(s_elems, 0.0f);

  float *df_va, *df_vb, *d_sa, *d_sb, *df_merged, *d_s_merged;
  float16 *d_va, *d_vb, *d_merged;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_va), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_vb), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_sa), s_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_sb), s_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_merged), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_s_merged), s_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_va), v_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_vb), v_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_merged), v_elems * sizeof(float16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_va, h_va.data(), v_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_vb, h_vb.data(), v_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_sa, h_sa.data(), s_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_sb, h_sb.data(), s_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_va, d_va, v_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_vb, d_vb, v_elems)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuAttentionMergeState<float16>(ctx, d_va, d_sa, d_vb, d_sb, d_merged, d_s_merged, num_tokens,
                                                num_heads, head_dim)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_merged, df_merged, v_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_merged(v_elems);
  XPU_CHECK(xpu_memcpy(h_merged.data(), df_merged, v_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  // Pre-computed baseline: average of 1.0 and 3.0 = 2.0
  for (int64_t i = 0; i < v_elems; ++i) {
    EXPECT_NEAR(h_merged[i], 2.0f, 5e-3f) << "merge mismatch at " << i;
  }

  // Verify merged LSE: log(exp(0) + exp(0)) = log(2) ≈ 0.6931
  std::vector<float> h_s_merged(s_elems);
  XPU_CHECK(xpu_memcpy(h_s_merged.data(), d_s_merged, s_elems * sizeof(float), XPU_DEVICE_TO_HOST));
  float expected_lse = std::log(2.0f);
  for (int64_t i = 0; i < s_elems; ++i) {
    EXPECT_NEAR(h_s_merged[i], expected_lse, 1e-4f) << "merged LSE mismatch at " << i;
  }

  XPU_CHECK(xpu_free(df_va));
  XPU_CHECK(xpu_free(df_vb));
  XPU_CHECK(xpu_free(d_sa));
  XPU_CHECK(xpu_free(d_sb));
  XPU_CHECK(xpu_free(df_merged));
  XPU_CHECK(xpu_free(d_s_merged));
  XPU_CHECK(xpu_free(d_va));
  XPU_CHECK(xpu_free(d_vb));
  XPU_CHECK(xpu_free(d_merged));
}

// ── XpuAttentionMergeState with unequal LSE ──────────────────────────────────
// sa >> sb → merged ≈ va (va dominates)

TEST_F(KunlunAttentionKernelTest, AttentionMergeStateDominant) {
  constexpr int64_t num_tokens = 1;
  constexpr int64_t num_heads = 2;
  constexpr int64_t head_dim = 128;
  constexpr int64_t v_elems = num_tokens * num_heads * head_dim;
  constexpr int64_t s_elems = num_tokens * num_heads;

  std::vector<float> h_va(v_elems, 1.0f);
  std::vector<float> h_vb(v_elems, 99.0f);
  // sa = 10.0 >> sb = -10.0 → exp(10)/exp(-10) ratio ~e^20, va dominates
  std::vector<float> h_sa(s_elems, 10.0f);
  std::vector<float> h_sb(s_elems, -10.0f);

  float *df_va, *df_vb, *d_sa, *d_sb, *df_merged;
  float16 *d_va, *d_vb, *d_merged;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_va), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_vb), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_sa), s_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_sb), s_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_merged), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_va), v_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_vb), v_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_merged), v_elems * sizeof(float16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_va, h_va.data(), v_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_vb, h_vb.data(), v_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_sa, h_sa.data(), s_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_sb, h_sb.data(), s_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_va, d_va, v_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_vb, d_vb, v_elems)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuAttentionMergeState<float16>(ctx, d_va, d_sa, d_vb, d_sb, d_merged, /*s_merged=*/nullptr, num_tokens,
                                                num_heads, head_dim)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_merged, df_merged, v_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_merged(v_elems);
  XPU_CHECK(xpu_memcpy(h_merged.data(), df_merged, v_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  // va dominates: merged ≈ 1.0
  for (int64_t i = 0; i < v_elems; ++i) {
    EXPECT_NEAR(h_merged[i], 1.0f, 0.01f) << "dominant merge mismatch at " << i;
  }

  XPU_CHECK(xpu_free(df_va));
  XPU_CHECK(xpu_free(df_vb));
  XPU_CHECK(xpu_free(d_sa));
  XPU_CHECK(xpu_free(d_sb));
  XPU_CHECK(xpu_free(df_merged));
  XPU_CHECK(xpu_free(d_va));
  XPU_CHECK(xpu_free(d_vb));
  XPU_CHECK(xpu_free(d_merged));
}

// ── XpuDpskPrefillRotaryEmbedding (smoke test) ──────────────────────────────
// Verifies the kernel runs without error and produces finite outputs.
// Uses DeepSeek V2 MLA dimensions with position=0 (identity RoPE).

TEST_F(KunlunAttentionKernelTest, DpskPrefillRotaryEmbeddingSmoke) {
  constexpr int64_t num_tokens = 2;
  constexpr int64_t q_head_num = 4;
  constexpr int64_t kv_head_num = 1;
  constexpr int64_t qk_nope_head_dim = 128;
  constexpr int64_t qk_rope_head_dim = 64;
  constexpr int64_t v_head_dim = 128;
  constexpr int64_t q_head_dim = qk_nope_head_dim + qk_rope_head_dim;  // 192
  constexpr int64_t kv_head_dim = v_head_dim;                          // 128
  constexpr int64_t latent_cache_dim = 512;                            // kv_lora_rank
  constexpr int64_t rot_dim = qk_rope_head_dim;                        // 64
  constexpr int64_t max_seq_len = 4;

  // kv input: [num_tokens, kv_head_num, kv_head_dim * 2]
  constexpr int64_t kv_elems = num_tokens * kv_head_num * kv_head_dim * 2;
  // q: [num_tokens, q_head_num, q_head_dim]
  constexpr int64_t q_elems = num_tokens * q_head_num * q_head_dim;
  // latent_cache: [num_tokens, 1, latent_cache_dim + rot_dim]
  constexpr int64_t lc_inner = latent_cache_dim + rot_dim;
  constexpr int64_t lc_elems = num_tokens * 1 * lc_inner;
  // k output: [num_tokens, kv_head_num, kv_head_dim + rot_dim]
  constexpr int64_t k_inner = kv_head_dim + rot_dim;
  constexpr int64_t k_elems = num_tokens * kv_head_num * k_inner;
  // v output: [num_tokens, kv_head_num, kv_head_dim]
  constexpr int64_t v_elems = num_tokens * kv_head_num * kv_head_dim;
  // rotary_pos_emb: [max_seq_len, rot_dim]
  constexpr int64_t emb_elems = max_seq_len * rot_dim;

  // Fill inputs with small values
  std::vector<float> h_kv(kv_elems, 0.1f);
  std::vector<float> h_q(q_elems, 0.2f);
  std::vector<float> h_lc(lc_elems, 0.3f);
  // pos=0: cos=1, sin=0 (identity rope)
  std::vector<float> h_emb(emb_elems, 0.0f);
  int64_t half_dim = rot_dim / 2;
  for (int64_t pos = 0; pos < max_seq_len; ++pos) {
    for (int64_t j = 0; j < half_dim; ++j) {
      float freq = 1.0f / std::pow(10000.0f, 2.0f * j / rot_dim);
      h_emb[pos * rot_dim + j] = std::cos(pos * freq);
      h_emb[pos * rot_dim + half_dim + j] = std::sin(pos * freq);
    }
  }
  std::vector<int64_t> h_pos = {0, 0};

  float *df_kv, *df_q, *df_lc, *d_emb, *df_k, *df_v;
  float16 *d_kv, *d_q, *d_lc, *d_k, *d_v;
  int64_t* d_pos;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_kv), kv_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_lc), lc_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_emb), emb_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k), k_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_v), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_kv), kv_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_q), q_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_lc), lc_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_k), k_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_v), v_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_pos), num_tokens * sizeof(int64_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_kv, h_kv.data(), kv_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_q, h_q.data(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_lc, h_lc.data(), lc_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_emb, h_emb.data(), emb_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_pos, h_pos.data(), num_tokens * sizeof(int64_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_kv, d_kv, kv_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, d_q, q_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_lc, d_lc, lc_elems)));
  XPU_CHECK(xpu_wait(stream));

  int ret = XpuDpskPrefillRotaryEmbedding<float16, float, int64_t>(ctx, d_kv, d_emb, d_q, d_lc, d_k, d_v, d_pos,
                                                                   q_head_num, kv_head_num, q_head_dim, kv_head_dim,
                                                                   latent_cache_dim, rot_dim, num_tokens);
  ASSERT_EQ(0, ret) << "XpuDpskPrefillRotaryEmbedding failed with ret=" << ret;
  XPU_CHECK(xpu_wait(stream));

  // Verify outputs are finite
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_k, df_k, k_elems)));
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_v, df_v, v_elems)));
  XPU_CHECK(xpu_wait(stream));

  std::vector<float> h_k(k_elems), h_v(v_elems);
  XPU_CHECK(xpu_memcpy(h_k.data(), df_k, k_elems * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_v.data(), df_v, v_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  int finite_k = 0, finite_v = 0;
  for (int64_t i = 0; i < k_elems; ++i) {
    ASSERT_TRUE(std::isfinite(h_k[i])) << "k NaN/Inf at " << i;
    if (std::fabs(h_k[i]) > 1e-7f) ++finite_k;
  }
  for (int64_t i = 0; i < v_elems; ++i) {
    ASSERT_TRUE(std::isfinite(h_v[i])) << "v NaN/Inf at " << i;
    if (std::fabs(h_v[i]) > 1e-7f) ++finite_v;
  }
  EXPECT_GT(finite_k, 0) << "k output all zeros";
  EXPECT_GT(finite_v, 0) << "v output all zeros";

  // With position=0 (identity rope), v should equal the second half of kv (split)
  // v = kv[:, :, kv_head_dim:2*kv_head_dim] → all 0.1
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_v, df_v, v_elems)));
  XPU_CHECK(xpu_wait(stream));
  XPU_CHECK(xpu_memcpy(h_v.data(), df_v, v_elems * sizeof(float), XPU_DEVICE_TO_HOST));
  for (int64_t i = 0; i < v_elems; ++i) {
    EXPECT_NEAR(h_v[i], 0.1f, 3e-3f) << "v mismatch at " << i;
  }

  XPU_CHECK(xpu_free(df_kv));
  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_lc));
  XPU_CHECK(xpu_free(d_emb));
  XPU_CHECK(xpu_free(df_k));
  XPU_CHECK(xpu_free(df_v));
  XPU_CHECK(xpu_free(d_kv));
  XPU_CHECK(xpu_free(d_q));
  XPU_CHECK(xpu_free(d_lc));
  XPU_CHECK(xpu_free(d_k));
  XPU_CHECK(xpu_free(d_v));
  XPU_CHECK(xpu_free(d_pos));
}

// ── XpuMlaReshapeCachedKV bfloat16 ──────────────────────────────────────────

TEST_F(KunlunAttentionKernelTest, MlaReshapeCachedKVBf16) {
  constexpr int64_t kv_lora_rank = 512;
  constexpr int64_t qk_rope_head_dim = 64;
  constexpr int64_t kv_cache_dim = kv_lora_rank + qk_rope_head_dim;
  constexpr int64_t num_tokens = 2;
  constexpr int64_t num_blocks = 4;
  constexpr int64_t block_size = 1;

  std::vector<int32_t> h_slots = {3, 1};
  int64_t data_elems = num_tokens * kv_cache_dim;
  int64_t cache_elems = num_blocks * kv_cache_dim;

  std::vector<float> h_kv_data(data_elems);
  std::fill(h_kv_data.begin(), h_kv_data.begin() + kv_cache_dim, 2.0f);
  std::fill(h_kv_data.begin() + kv_cache_dim, h_kv_data.end(), -2.0f);

  float *df_data, *df_cache;
  bfloat16 *d_data, *d_cache;
  int32_t* d_slots;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_data), data_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_cache), cache_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_data), data_elems * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_cache), cache_elems * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_slots), num_tokens * sizeof(int32_t), XPU_MEM_MAIN));

  std::vector<float> zeros(cache_elems, 0.0f);
  XPU_CHECK(xpu_memcpy(df_cache, zeros.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_cache, d_cache, cache_elems)));
  XPU_CHECK(xpu_memcpy(df_data, h_kv_data.data(), data_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_data, d_data, data_elems)));
  XPU_CHECK(xpu_memcpy(d_slots, h_slots.data(), num_tokens * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuMlaReshapeCachedKV<bfloat16, bfloat16>(ctx, d_data, d_cache, d_slots, num_tokens, num_blocks,
                                                          kv_cache_dim, block_size)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, d_cache, df_cache, cache_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_cache(cache_elems);
  XPU_CHECK(xpu_memcpy(h_cache.data(), df_cache, cache_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  // slot 3 → token0 (2.0), slot 1 → token1 (-2.0)
  for (int64_t d = 0; d < kv_cache_dim; ++d) {
    EXPECT_NEAR(h_cache[3 * kv_cache_dim + d], 2.0f, 1e-2f) << "slot3 d=" << d;
    EXPECT_NEAR(h_cache[1 * kv_cache_dim + d], -2.0f, 1e-2f) << "slot1 d=" << d;
  }

  XPU_CHECK(xpu_free(df_data));
  XPU_CHECK(xpu_free(df_cache));
  XPU_CHECK(xpu_free(d_data));
  XPU_CHECK(xpu_free(d_cache));
  XPU_CHECK(xpu_free(d_slots));
}

// ── XpuFlashMlaAttention (fp16 numeric correctness) ────────────────────────
// Loads input tensors + PyTorch baseline output from mla_baselines/flash_mla_attention/
//   q: [total_q_tokens, head_num, qk_head_dim]
//   k: [total_kv_tokens, kv_head_num, qk_head_dim]
//   v: [total_kv_tokens, kv_head_num, v_head_dim]
//   output: [total_q_tokens, head_num, v_head_dim]
// Compares kernel output against torch reference (atol=2e-2 for fp16).

TEST_F(KunlunAttentionKernelTest, FlashMlaAttentionFp16Numeric) {
  using namespace test_npy;
  const std::string base = join(BaselinesDir(), "flash_mla_attention");

  npy_data_t nq = load_npy(join(base, "q.npy"));
  if (nq.raw.empty()) {
    GTEST_SKIP() << "Baselines not found at " << base << " (baseline generation failed or python3 unavailable)";
  }
  npy_data_t nk = load_npy(join(base, "k.npy"));
  npy_data_t nv = load_npy(join(base, "v.npy"));
  npy_data_t nqlod = load_npy(join(base, "qlod.npy"));
  npy_data_t nkvlod = load_npy(join(base, "kvlod.npy"));
  npy_data_t nout_ref = load_npy(join(base, "output.npy"));
  npy_data_t nscale = load_npy(join(base, "scale.npy"));
  ASSERT_FALSE(nout_ref.raw.empty()) << "Failed to load output.npy";

  const int64_t q_elems = nq.numel;
  const int64_t k_elems = nk.numel;
  const int64_t v_elems = nv.numel;
  const int64_t out_elems = nout_ref.numel;
  const int64_t qlod_len = nqlod.numel;
  const int64_t kvlod_len = nkvlod.numel;
  const int64_t batch = nqlod.as_i32()[qlod_len - 1] / nqlod.as_i32()[1];  // infer batch
  const int64_t max_seq_q = nqlod.as_i32()[1];
  const int64_t max_seq_kv = nkvlod.as_i32()[1];
  const int64_t head_num = nq.shape[1];
  const int64_t kv_head_num = nk.shape[1];
  const int64_t qk_head_dim = nq.shape[2];
  const int64_t v_head_dim = nv.shape[2];
  const int64_t block_size = 1;
  const float scale = nscale.scalar_f32();
  // xfa::flash_attention_context_vllm internally divides by sqrt(head_dim),
  // so the alpha parameter must be pre-multiplied to compensate.
  const float alpha = scale * std::sqrt(static_cast<float>(qk_head_dim));

  // Copy host → device as fp16
  float *df_q, *df_k, *df_v, *df_out;
  float16 *dq, *dk, *dv, *dout;
  int32_t *d_qlod, *d_kvlod;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k), k_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_v), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk), k_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dv), v_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_qlod), qlod_len * sizeof(int32_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_kvlod), kvlod_len * sizeof(int32_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_q, nq.as_f32(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k, nk.as_f32(), k_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_v, nv.as_f32(), v_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_qlod, nqlod.as_i32(), qlod_len * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_kvlod, nkvlod.as_i32(), kvlod_len * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq, q_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_k, dk, k_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_v, dv, v_elems)));
  XPU_CHECK(xpu_wait(stream));

  {
    XpuTimer timer("XpuFlashMlaAttention<float16>", stream);
    ASSERT_EQ(0, (XpuFlashMlaAttention<float16, int32_t>(
                     ctx, dq, dk, dv, dout, batch, max_seq_q, max_seq_kv, head_num, kv_head_num, qk_head_dim,
                     v_head_dim, /*is_causal=*/true, alpha, nqlod.as_i32(), static_cast<int>(qlod_len), nkvlod.as_i32(),
                     static_cast<int>(kvlod_len), block_size, d_qlod, d_kvlod)));
  }
  XPU_CHECK(xpu_wait(stream));

  // Compare with torch baseline
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, dout, df_out, out_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(out_elems);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  const float* ref = nout_ref.as_f32();
  int mismatches = 0;
  for (int64_t i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite(h_out[i])) << "NaN/Inf at output[" << i << "]";
    if (!std::isfinite(ref[i])) continue;  // skip NaN ref (shouldn't happen)
    if (std::fabs(h_out[i] - ref[i]) > 2e-2f) {
      if (mismatches < 5) {  // print first 5 mismatches
        KLLM_LOG_INFO << fmt::format("FlashMla mismatch at [{}]: got={:.5f} ref={:.5f}", i, h_out[i], ref[i]);
      }
      ++mismatches;
    }
  }
  // Allow up to 5% mismatches (fp16 + different softmax implementations)
  EXPECT_LT(mismatches, out_elems / 20) << "Too many mismatches: " << mismatches << "/" << out_elems;

  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_k));
  XPU_CHECK(xpu_free(df_v));
  XPU_CHECK(xpu_free(df_out));
  XPU_CHECK(xpu_free(dq));
  XPU_CHECK(xpu_free(dk));
  XPU_CHECK(xpu_free(dv));
  XPU_CHECK(xpu_free(dout));
  XPU_CHECK(xpu_free(d_qlod));
  XPU_CHECK(xpu_free(d_kvlod));
}

// ── XpuPagedMlaAttention (fp16 numeric correctness) ─────────────────────────
// Loads input tensors + PyTorch baseline output from mla_baselines/paged_mla_attention/
//   query:    [batch * q_seq_len, num_heads, kv_lora_rank + qk_rope_dim]
//   kv_cache: [num_blocks, block_size, kv_lora_rank + qk_rope_dim]
//   output:   [batch * q_seq_len, num_heads, kv_lora_rank]
// Compares kernel output against torch reference (atol=2e-2 for fp16).

TEST_F(KunlunAttentionKernelTest, PagedMlaAttentionFp16Numeric) {
  using namespace test_npy;
  const std::string base = join(BaselinesDir(), "paged_mla_attention");

  npy_data_t nq = load_npy(join(base, "query.npy"));
  if (nq.raw.empty()) {
    GTEST_SKIP() << "Baselines not found at " << base << " (baseline generation failed or python3 unavailable)";
  }
  npy_data_t ncache = load_npy(join(base, "kv_cache.npy"));
  npy_data_t nbtable = load_npy(join(base, "block_table.npy"));
  npy_data_t nctxlen = load_npy(join(base, "context_len.npy"));
  npy_data_t nout_ref = load_npy(join(base, "output.npy"));
  npy_data_t nscale = load_npy(join(base, "scale.npy"));
  ASSERT_FALSE(nout_ref.raw.empty()) << "Failed to load output.npy";

  const int64_t q_elems = nq.numel;
  const int64_t cache_elems = ncache.numel;
  const int64_t out_elems = nout_ref.numel;
  const int64_t batch = nq.shape[0];
  const int64_t num_heads = nq.shape[1];
  const int64_t q_head_dim = nq.shape[2];
  // kv_lora_rank = output's last dim (MLA decode outputs the latent rank)
  const int64_t kv_lora_rank = nout_ref.shape[2];
  const int64_t qk_rope_dim = q_head_dim - kv_lora_rank;
  const int64_t block_size = 1;
  const int64_t ctx_len = nctxlen.as_i32()[0];
  const int64_t max_ctx_len = ctx_len;
  const int64_t max_blocks_per_seq = nbtable.shape[1];
  const float scale = nscale.scalar_f32();

  // Copy host → device as fp16
  float *df_q, *df_cache, *df_out;
  float16 *dq, *d_cache, *dout;
  int32_t *d_block_table, *d_ctxlen, *d_valid;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_cache), cache_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_cache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(
      xpu_malloc(reinterpret_cast<void**>(&d_block_table), batch * max_blocks_per_seq * sizeof(int32_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_ctxlen), batch * sizeof(int32_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_valid), batch * sizeof(int32_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_q, nq.as_f32(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_cache, ncache.as_f32(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(
      xpu_memcpy(d_block_table, nbtable.as_i32(), batch * max_blocks_per_seq * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_ctxlen, nctxlen.as_i32(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  // valid_batch: [0, 1, ..., batch-1] prefix sequence for xfa MLA kernel
  std::vector<int32_t> h_valid(batch);
  std::iota(h_valid.begin(), h_valid.end(), 0);
  XPU_CHECK(xpu_memcpy(d_valid, h_valid.data(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq, q_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_cache, d_cache, cache_elems)));
  XPU_CHECK(xpu_wait(stream));

  {
    XpuTimer timer("XpuPagedMlaAttention<float16>", stream);
    ASSERT_EQ(0, (XpuPagedMlaAttention<float16, int32_t>(ctx, dout, dq, d_cache, d_block_table, d_ctxlen,
                                                         nctxlen.as_i32(), h_valid.data(), d_valid, batch,
                                                         /*q_seq_len=*/1, num_heads, kv_lora_rank, qk_rope_dim, scale,
                                                         block_size, max_ctx_len, max_blocks_per_seq)));
  }
  XPU_CHECK(xpu_wait(stream));

  // Compare with torch baseline
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, dout, df_out, out_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(out_elems);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  const float* ref = nout_ref.as_f32();
  int mismatches = 0;
  for (int64_t i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite(h_out[i])) << "NaN/Inf at output[" << i << "]";
    if (!std::isfinite(ref[i])) continue;
    if (std::fabs(h_out[i] - ref[i]) > 2e-2f) {
      if (mismatches < 5) {
        KLLM_LOG_INFO << fmt::format("PagedMla mismatch at [{}]: got={:.5f} ref={:.5f}", i, h_out[i], ref[i]);
      }
      ++mismatches;
    }
  }
  EXPECT_LT(mismatches, out_elems / 20) << "Too many mismatches: " << mismatches << "/" << out_elems;

  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_cache));
  XPU_CHECK(xpu_free(df_out));
  XPU_CHECK(xpu_free(dq));
  XPU_CHECK(xpu_free(d_cache));
  XPU_CHECK(xpu_free(dout));
  XPU_CHECK(xpu_free(d_block_table));
  XPU_CHECK(xpu_free(d_ctxlen));
  XPU_CHECK(xpu_free(d_valid));
}

// ── XpuFlashMlaAttentionWithLse (is_causal=true, fp16 numeric correctness) ──
// Loads input tensors + PyTorch baseline from mla_baselines/flash_mla_with_lse_causal/
// Self-attention: Q × K/V from same tokens, causal mask.
//   softmax_lse: [total_q_tokens, head_num] (unpadded)
//   output: [total_q_tokens, head_num, v_head_dim]
// Compares kernel output AND LSE against torch reference.

TEST_F(KunlunAttentionKernelTest, FlashMlaAttentionWithLseCausalFp16Numeric) {
  using namespace test_npy;
  const std::string base = join(BaselinesDir(), "flash_mla_with_lse_causal");

  npy_data_t nq = load_npy(join(base, "q.npy"));
  if (nq.raw.empty()) {
    GTEST_SKIP() << "Baselines not found at " << base << " (baseline generation failed or python3 unavailable)";
  }
  npy_data_t nk = load_npy(join(base, "k.npy"));
  npy_data_t nv = load_npy(join(base, "v.npy"));
  npy_data_t nqlod = load_npy(join(base, "qlod.npy"));
  npy_data_t nkvlod = load_npy(join(base, "kvlod.npy"));
  npy_data_t nout_ref = load_npy(join(base, "output.npy"));
  npy_data_t nlse_ref = load_npy(join(base, "lse.npy"));
  npy_data_t nscale = load_npy(join(base, "scale.npy"));
  ASSERT_FALSE(nout_ref.raw.empty()) << "Failed to load output.npy";

  const int64_t q_elems = nq.numel;
  const int64_t k_elems = nk.numel;
  const int64_t v_elems = nv.numel;
  const int64_t out_elems = nout_ref.numel;
  const int64_t lse_elems = nlse_ref.numel;
  const int64_t qlod_len = nqlod.numel;
  const int64_t kvlod_len = nkvlod.numel;
  const int64_t batch = nqlod.as_i32()[qlod_len - 1] / nqlod.as_i32()[1];
  const int64_t max_seq_q = nqlod.as_i32()[1];
  const int64_t max_seq_kv = nkvlod.as_i32()[1];
  const int64_t head_num = nq.shape[1];
  const int64_t kv_head_num = nk.shape[1];
  const int64_t qk_head_dim = nq.shape[2];
  const int64_t v_head_dim = nv.shape[2];
  const int64_t block_size = 1;
  const float scale = nscale.scalar_f32();
  // xfa::flash_attention_context_vllm internally divides by sqrt(head_dim),
  // so the alpha parameter must be pre-multiplied to compensate.
  const float alpha = scale * std::sqrt(static_cast<float>(qk_head_dim));

  float *df_q, *df_k, *df_v, *df_out, *d_lse;
  float16 *dq, *dk, *dv, *dout;
  int32_t *d_qlod, *d_kvlod;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k), k_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_v), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_lse), lse_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk), k_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dv), v_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_qlod), qlod_len * sizeof(int32_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_kvlod), kvlod_len * sizeof(int32_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_q, nq.as_f32(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k, nk.as_f32(), k_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_v, nv.as_f32(), v_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_qlod, nqlod.as_i32(), qlod_len * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_kvlod, nkvlod.as_i32(), kvlod_len * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq, q_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_k, dk, k_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_v, dv, v_elems)));
  XPU_CHECK(xpu_wait(stream));

  {
    XpuTimer timer("XpuFlashMlaAttentionWithLse<causal=true>", stream);
    ASSERT_EQ(
        0, (XpuFlashMlaAttentionWithLse<float16, int32_t>(
               ctx, dq, dk, dv, dout, d_lse, /*unpadded_lse=*/true, batch, max_seq_q, max_seq_kv, head_num, kv_head_num,
               qk_head_dim, v_head_dim, /*is_causal=*/true, alpha, nqlod.as_i32(), static_cast<int>(qlod_len),
               nkvlod.as_i32(), static_cast<int>(kvlod_len), block_size, d_qlod, d_kvlod)));
  }
  XPU_CHECK(xpu_wait(stream));

  // Compare output
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, dout, df_out, out_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(out_elems);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  const float* ref_out = nout_ref.as_f32();
  int out_mismatches = 0;
  for (int64_t i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite(h_out[i])) << "output NaN/Inf at [" << i << "]";
    if (!std::isfinite(ref_out[i])) continue;
    if (std::fabs(h_out[i] - ref_out[i]) > 2e-2f) {
      if (out_mismatches < 5) {
        KLLM_LOG_INFO << fmt::format("CausalLSE output mismatch [{}]: got={:.5f} ref={:.5f}", i, h_out[i], ref_out[i]);
      }
      ++out_mismatches;
    }
  }
  EXPECT_LT(out_mismatches, out_elems / 20) << "Too many output mismatches: " << out_mismatches << "/" << out_elems;

  // Compare LSE
  // xfa outputs LSE in [head_num, batch, max_seq_q] layout;
  // reference is in [total_tokens, head_num] layout. Reorder for comparison.
  std::vector<float> h_lse(lse_elems);
  XPU_CHECK(xpu_memcpy(h_lse.data(), d_lse, lse_elems * sizeof(float), XPU_DEVICE_TO_HOST));
  const float* ref_lse = nlse_ref.as_f32();
  int lse_mismatches = 0;
  for (int64_t h = 0; h < head_num; ++h) {
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t s = 0; s < max_seq_q; ++s) {
        int64_t kernel_idx = h * batch * max_seq_q + b * max_seq_q + s;
        int64_t ref_idx = (b * max_seq_q + s) * head_num + h;
        ASSERT_TRUE(std::isfinite(h_lse[kernel_idx])) << "LSE NaN/Inf at [" << kernel_idx << "]";
        if (!std::isfinite(ref_lse[ref_idx])) continue;
        if (std::fabs(h_lse[kernel_idx] - ref_lse[ref_idx]) > 5e-2f) {
          if (lse_mismatches < 5) {
            KLLM_LOG_INFO << fmt::format("CausalLSE lse mismatch h={} b={} s={}: got={:.5f} ref={:.5f}", h, b, s,
                                         h_lse[kernel_idx], ref_lse[ref_idx]);
          }
          ++lse_mismatches;
        }
      }
    }
  }
  EXPECT_LT(lse_mismatches, lse_elems / 20) << "Too many LSE mismatches: " << lse_mismatches << "/" << lse_elems;

  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_k));
  XPU_CHECK(xpu_free(df_v));
  XPU_CHECK(xpu_free(df_out));
  XPU_CHECK(xpu_free(d_lse));
  XPU_CHECK(xpu_free(dq));
  XPU_CHECK(xpu_free(dk));
  XPU_CHECK(xpu_free(dv));
  XPU_CHECK(xpu_free(dout));
  XPU_CHECK(xpu_free(d_qlod));
  XPU_CHECK(xpu_free(d_kvlod));
}

// ── XpuFlashMlaAttentionWithLse (is_causal=false, fp16 numeric correctness) ─
// Loads input tensors + PyTorch baseline from mla_baselines/flash_mla_with_lse_noncausal/
// Cross-attention: Q × prefix K/V, no causal mask.
//   qlod ≠ kvlod: Q=4 tokens/batch, KV=6 tokens/batch (prefix cache scenario)
// Compares kernel output AND LSE against torch reference.

TEST_F(KunlunAttentionKernelTest, FlashMlaAttentionWithLseNonCausalFp16Numeric) {
  using namespace test_npy;
  const std::string base = join(BaselinesDir(), "flash_mla_with_lse_noncausal");

  npy_data_t nq = load_npy(join(base, "q.npy"));
  if (nq.raw.empty()) {
    GTEST_SKIP() << "Baselines not found at " << base << " (baseline generation failed or python3 unavailable)";
  }
  npy_data_t nk = load_npy(join(base, "k.npy"));
  npy_data_t nv = load_npy(join(base, "v.npy"));
  npy_data_t nqlod = load_npy(join(base, "qlod.npy"));
  npy_data_t nkvlod = load_npy(join(base, "kvlod.npy"));
  npy_data_t nout_ref = load_npy(join(base, "output.npy"));
  npy_data_t nlse_ref = load_npy(join(base, "lse.npy"));
  npy_data_t nscale = load_npy(join(base, "scale.npy"));
  ASSERT_FALSE(nout_ref.raw.empty()) << "Failed to load output.npy";

  const int64_t q_elems = nq.numel;
  const int64_t k_elems = nk.numel;
  const int64_t v_elems = nv.numel;
  const int64_t out_elems = nout_ref.numel;
  const int64_t lse_elems = nlse_ref.numel;
  const int64_t qlod_len = nqlod.numel;
  const int64_t kvlod_len = nkvlod.numel;
  const int64_t batch = nqlod.as_i32()[qlod_len - 1] / nqlod.as_i32()[1];
  const int64_t max_seq_q = nqlod.as_i32()[1];
  const int64_t max_seq_kv = nkvlod.as_i32()[1];
  const int64_t head_num = nq.shape[1];
  const int64_t kv_head_num = nk.shape[1];
  const int64_t qk_head_dim = nq.shape[2];
  const int64_t v_head_dim = nv.shape[2];
  const int64_t block_size = 1;
  const float scale = nscale.scalar_f32();
  // xfa::flash_attention_context_vllm internally divides by sqrt(head_dim),
  // so the alpha parameter must be pre-multiplied to compensate.
  const float alpha = scale * std::sqrt(static_cast<float>(qk_head_dim));

  float *df_q, *df_k, *df_v, *df_out, *d_lse;
  float16 *dq, *dk, *dv, *dout;
  int32_t *d_qlod, *d_kvlod;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k), k_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_v), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_lse), lse_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk), k_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dv), v_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(float16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_qlod), qlod_len * sizeof(int32_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_kvlod), kvlod_len * sizeof(int32_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_q, nq.as_f32(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k, nk.as_f32(), k_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_v, nv.as_f32(), v_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_qlod, nqlod.as_i32(), qlod_len * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_kvlod, nkvlod.as_i32(), kvlod_len * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq, q_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_k, dk, k_elems)));
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_v, dv, v_elems)));
  XPU_CHECK(xpu_wait(stream));

  {
    XpuTimer timer("XpuFlashMlaAttentionWithLse<causal=false>", stream);
    ASSERT_EQ(
        0, (XpuFlashMlaAttentionWithLse<float16, int32_t>(
               ctx, dq, dk, dv, dout, d_lse, /*unpadded_lse=*/true, batch, max_seq_q, max_seq_kv, head_num, kv_head_num,
               qk_head_dim, v_head_dim, /*is_causal=*/false, alpha, nqlod.as_i32(), static_cast<int>(qlod_len),
               nkvlod.as_i32(), static_cast<int>(kvlod_len), block_size, d_qlod, d_kvlod)));
  }
  XPU_CHECK(xpu_wait(stream));

  // Compare output
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, dout, df_out, out_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(out_elems);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  const float* ref_out = nout_ref.as_f32();
  int out_mismatches = 0;
  for (int64_t i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite(h_out[i])) << "output NaN/Inf at [" << i << "]";
    if (!std::isfinite(ref_out[i])) continue;
    if (std::fabs(h_out[i] - ref_out[i]) > 2e-2f) {
      if (out_mismatches < 5) {
        KLLM_LOG_INFO << fmt::format("NonCausalLSE output mismatch [{}]: got={:.5f} ref={:.5f}", i, h_out[i],
                                     ref_out[i]);
      }
      ++out_mismatches;
    }
  }
  EXPECT_LT(out_mismatches, out_elems / 20) << "Too many output mismatches: " << out_mismatches << "/" << out_elems;

  // Compare LSE
  // xfa outputs LSE in [head_num, batch, max_seq_q] layout;
  // reference is in [total_tokens, head_num] layout. Reorder for comparison.
  std::vector<float> h_lse(lse_elems);
  XPU_CHECK(xpu_memcpy(h_lse.data(), d_lse, lse_elems * sizeof(float), XPU_DEVICE_TO_HOST));
  const float* ref_lse = nlse_ref.as_f32();
  int lse_mismatches = 0;
  for (int64_t h = 0; h < head_num; ++h) {
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t s = 0; s < max_seq_q; ++s) {
        int64_t kernel_idx = h * batch * max_seq_q + b * max_seq_q + s;
        int64_t ref_idx = (b * max_seq_q + s) * head_num + h;
        ASSERT_TRUE(std::isfinite(h_lse[kernel_idx])) << "LSE NaN/Inf at [" << kernel_idx << "]";
        if (!std::isfinite(ref_lse[ref_idx])) continue;
        if (std::fabs(h_lse[kernel_idx] - ref_lse[ref_idx]) > 5e-2f) {
          if (lse_mismatches < 5) {
            KLLM_LOG_INFO << fmt::format("NonCausalLSE lse mismatch h={} b={} s={}: got={:.5f} ref={:.5f}", h, b, s,
                                         h_lse[kernel_idx], ref_lse[ref_idx]);
          }
          ++lse_mismatches;
        }
      }
    }
  }
  EXPECT_LT(lse_mismatches, lse_elems / 20) << "Too many LSE mismatches: " << lse_mismatches << "/" << lse_elems;

  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_k));
  XPU_CHECK(xpu_free(df_v));
  XPU_CHECK(xpu_free(df_out));
  XPU_CHECK(xpu_free(d_lse));
  XPU_CHECK(xpu_free(dq));
  XPU_CHECK(xpu_free(dk));
  XPU_CHECK(xpu_free(dv));
  XPU_CHECK(xpu_free(dout));
  XPU_CHECK(xpu_free(d_qlod));
  XPU_CHECK(xpu_free(d_kvlod));
}

// ── XpuPagedMlaAttention: bf16 vs fp16 vs xbf16 latency + accuracy sweep ─────
// Benchmarks THREE instances of the SAME xfa kernel
// (xfa::speculative_multi_latent_attention, from the deployed torch_xmlir
// libxpu_flash_attention.so — i.e. the exact kernel this environment runs):
//
//   bf16  : <bfloat16 , bfloat16 , bfloat16 , float     , float     , float, int, 0>
//           (KsanaLLM XpuPagedMlaAttention<bfloat16>)
//   fp16  : <float16  , float16  , float16  , float16   , float16   , float, int, 0>
//           (KsanaLLM XpuPagedMlaAttention<float16>, TEW=float)
//   xbf16 : <xbfloat16, xbfloat16, xbfloat16, xbfloat16 , xbfloat16 , float, int, 0>
//           (Kunlunxin "fast bf16 / InITTE"; xsglang path — not wrapped by
//            KsanaLLM, so called directly here)
//
// Paged single-token decode (max_qlen = 1, i.e. NON-MTP forward), sweeping the
// KV sequence length. For each instance it reports the averaged XPU latency
// (warmup + timed loop) and the max / mean absolute error against an fp32 CPU
// reference (the xfa <float,...,0> instance run on a kCPU api::Context over the
// SAME pre-quant float inputs). Inputs are drawn from a fixed per-seqlen seed,
// so the fp32 golden is identical across the three instances and the error
// columns are directly comparable.
//
// The xbf16-vs-bf16 error columns answer the "storage vs compute" question:
// xbfloat16 has the SAME 2-byte storage footprint as bfloat16 but a different
// value encoding + compute path (its own host xbfloat16(float) ctor /
// operator float()). If it were a mis-storage / bit-reinterpret of bf16 the
// error vs fp32 would be O(1)/garbage; a legit 16-bit float shows error on the
// same order as bf16.

// Disabled by default: perf-only sweep, re-enable via
// --gtest_also_run_disabled_tests + filter DISABLED_PagedMlaDecodePerfSweep.
TEST_F(KunlunAttentionKernelTest, DISABLED_PagedMlaDecodePerfSweep) {
  namespace api = baidu::xpu::api;

  // ---- fixed MLA decode shape (DeepSeek-V3 style) --------------------------
  // Swept over batch: batch=1 => m (query rows = batch*q_seq_len) = 1, i.e. a
  // single request with a single new token; batch=8 is the multi-request case.
  const std::vector<int64_t> batches = {1, 8};
  const int64_t num_heads = 128;
  const int64_t kv_lora_rank = 512;
  const int64_t qk_rope_dim = 64;
  const int64_t q_head_dim = kv_lora_rank + qk_rope_dim;  // 576
  const int64_t block_size = 64;
  const int64_t q_seq_len = 1;  // single-token / non-MTP decode
  const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(q_head_dim)));

  // Iteration counts (overridable via env for quick smoke runs).
  auto env_int = [](const char* name, int fallback) -> int {
    const char* v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : fallback;
  };
  const int iters = std::max(1, env_int("MLA_PERF_ITERS", 50));
  const int warmup = std::max(0, env_int("MLA_PERF_WARMUP", 10));

  const std::vector<int64_t> seqlens = {2048, 4096, 8192};

  struct Row {
    int64_t batch;
    int64_t seqlen;
    const char* inst;
    double avg_us;
    double max_err;
    double mean_err;
    bool has_acc;
  };
  std::vector<Row> table;

  // fp32 CPU reference context (same kernel family, float instance).
  api::Context cpu_ctx(api::kCPU);

  for (int64_t batch : batches) {
    for (int64_t S : seqlens) {
      const int64_t max_blocks_per_seq = (S + block_size - 1) / block_size;
      const int64_t num_blocks = batch * max_blocks_per_seq;  // each seq its own blocks
      const int64_t q_elems = batch * q_seq_len * num_heads * q_head_dim;
      const int64_t cache_elems = num_blocks * block_size * q_head_dim;
      const int64_t out_elems = batch * q_seq_len * num_heads * kv_lora_rank;

      // ---- deterministic host inputs (identical across all instances) --------
      std::mt19937 gen(static_cast<uint32_t>(1234 + S));
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      std::vector<float> hq(q_elems), hcache(cache_elems);
      for (auto& x : hq) x = dist(gen);
      for (auto& x : hcache) x = dist(gen);

      std::vector<int32_t> h_block_table(batch * max_blocks_per_seq);
      for (int64_t b = 0; b < batch; ++b) {
        for (int64_t j = 0; j < max_blocks_per_seq; ++j) {
          h_block_table[b * max_blocks_per_seq + j] = static_cast<int32_t>(b * max_blocks_per_seq + j);
        }
      }
      std::vector<int32_t> h_ctxlen(batch, static_cast<int32_t>(S));
      std::vector<int32_t> h_valid(batch);
      std::iota(h_valid.begin(), h_valid.end(), 0);

      // ---- fp32 CPU golden ----------------------------------------------------
      // VectorParam on a CPU context: host ptr doubles as the "device" ptr.
      std::vector<float> h_ref(out_elems, 0.0f);
      api::VectorParam<int32_t> seq_lengths_cpu = {h_ctxlen.data(), batch, h_ctxlen.data()};
      api::VectorParam<int32_t> valid_batch_cpu = {h_valid.data(), batch, h_valid.data()};
      int ref_ret = xfa::speculative_multi_latent_attention<float, float, float, float, float, float, int32_t, 0>(
          &cpu_ctx, h_ref.data(), hq.data(), /*kv=*/nullptr, hcache.data(), h_block_table.data(), seq_lengths_cpu,
          valid_batch_cpu, batch, q_seq_len, /*max_seq_len=*/S, num_heads, kv_lora_rank, qk_rope_dim,
          /*attn_mask=*/nullptr, scale, block_size, max_blocks_per_seq, /*max_window_size=*/-1,
          /*q_maxptr=*/nullptr, /*kv_cache_maxptr=*/nullptr, /*o_maxptr=*/nullptr);
      const bool have_ref = (ref_ret == 0);
      if (!have_ref) {
        KLLM_LOG_WARNING << "fp32 CPU reference failed (ret=" << ref_ret << ") at seqlen=" << S
                         << "; accuracy columns will be n/a.";
      }

      // ---- device float inputs (shared by bf16/fp16 casts) -------------------
      float *df_q, *df_cache;
      int32_t *d_block_table, *d_ctxlen, *d_valid;
      XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
      XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_cache), cache_elems * sizeof(float), XPU_MEM_MAIN));
      XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_block_table), batch * max_blocks_per_seq * sizeof(int32_t),
                           XPU_MEM_MAIN));
      XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_ctxlen), batch * sizeof(int32_t), XPU_MEM_MAIN));
      XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_valid), batch * sizeof(int32_t), XPU_MEM_MAIN));
      XPU_CHECK(xpu_memcpy(df_q, hq.data(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
      XPU_CHECK(xpu_memcpy(df_cache, hcache.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
      XPU_CHECK(xpu_memcpy(d_block_table, h_block_table.data(), batch * max_blocks_per_seq * sizeof(int32_t),
                           XPU_HOST_TO_DEVICE));
      XPU_CHECK(xpu_memcpy(d_ctxlen, h_ctxlen.data(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
      XPU_CHECK(xpu_memcpy(d_valid, h_valid.data(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
      XPU_CHECK(xpu_wait(stream));

      // averaged wall-clock (µs) over `iters` runs, after `warmup` runs.
      auto bench = [&](auto&& run) -> double {
        for (int i = 0; i < warmup; ++i) run();
        XPU_CHECK(xpu_wait(stream));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run();
        XPU_CHECK(xpu_wait(stream));
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
      };

      // max / mean abs error of a host-fp32 output vs the golden.
      auto acc = [&](const std::vector<float>& out) -> std::pair<double, double> {
        double mx = 0.0, sum = 0.0;
        for (int64_t i = 0; i < out_elems; ++i) {
          double d = std::fabs(static_cast<double>(out[i]) - static_cast<double>(h_ref[i]));
          mx = std::max(mx, d);
          sum += d;
        }
        return {mx, out_elems ? sum / out_elems : 0.0};
      };

      // ---- bf16 (KsanaLLM wrapper) -------------------------------------------
      {
        bfloat16 *dq, *dcache, *dout;
        float* df_out;
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(bfloat16), XPU_MEM_MAIN));
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dcache), cache_elems * sizeof(bfloat16), XPU_MEM_MAIN));
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(bfloat16), XPU_MEM_MAIN));
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
        ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_q, dq, q_elems)));
        ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_cache, dcache, cache_elems)));
        XPU_CHECK(xpu_wait(stream));
        double us = bench([&] {
          XpuPagedMlaAttention<bfloat16, int32_t>(ctx, dout, dq, dcache, d_block_table, d_ctxlen, h_ctxlen.data(),
                                                  h_valid.data(), d_valid, batch, q_seq_len, num_heads, kv_lora_rank,
                                                  qk_rope_dim, scale, block_size, S, max_blocks_per_seq);
        });
        std::vector<float> h_out(out_elems);
        ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, dout, df_out, out_elems)));
        XPU_CHECK(xpu_wait(stream));
        XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));
        auto [mx, mean] = acc(h_out);
        table.push_back({batch, S, "bf16", us, mx, mean, have_ref});
        XPU_CHECK(xpu_free(dq));
        XPU_CHECK(xpu_free(dcache));
        XPU_CHECK(xpu_free(dout));
        XPU_CHECK(xpu_free(df_out));
      }

      // ---- fp16 (KsanaLLM wrapper) -------------------------------------------
      {
        float16 *dq, *dcache, *dout;
        float* df_out;
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(float16), XPU_MEM_MAIN));
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dcache), cache_elems * sizeof(float16), XPU_MEM_MAIN));
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(float16), XPU_MEM_MAIN));
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
        ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_q, dq, q_elems)));
        ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_cache, dcache, cache_elems)));
        XPU_CHECK(xpu_wait(stream));
        double us = bench([&] {
          XpuPagedMlaAttention<float16, int32_t>(ctx, dout, dq, dcache, d_block_table, d_ctxlen, h_ctxlen.data(),
                                                 h_valid.data(), d_valid, batch, q_seq_len, num_heads, kv_lora_rank,
                                                 qk_rope_dim, scale, block_size, S, max_blocks_per_seq);
        });
        std::vector<float> h_out(out_elems);
        ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, dout, df_out, out_elems)));
        XPU_CHECK(xpu_wait(stream));
        XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));
        auto [mx, mean] = acc(h_out);
        table.push_back({batch, S, "fp16", us, mx, mean, have_ref});
        XPU_CHECK(xpu_free(dq));
        XPU_CHECK(xpu_free(dcache));
        XPU_CHECK(xpu_free(dout));
        XPU_CHECK(xpu_free(df_out));
      }

      // ---- xbf16 (direct xfa call; on-device float<->xbf16 conversion) -------
      // Convert on-device with the deployed baidu::xpu::api::cus_cast<> kernels
      // (exported by libxpuapi.so) — the same encoding path the runtime uses —
      // rather than the host xbfloat16(float) ctor/operator float() (whose
      // xbf16_ieee_* helpers live only in the XTDK host lib, not linked here).
      {
        xbfloat16 *dq, *dcache, *dout;
        float* df_out;
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(xbfloat16), XPU_MEM_MAIN));
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dcache), cache_elems * sizeof(xbfloat16), XPU_MEM_MAIN));
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(xbfloat16), XPU_MEM_MAIN));
        XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
        ASSERT_EQ(0, (xdnn::cus_cast<float, xbfloat16>(ctx, df_q, dq, q_elems)));
        ASSERT_EQ(0, (xdnn::cus_cast<float, xbfloat16>(ctx, df_cache, dcache, cache_elems)));
        XPU_CHECK(xpu_wait(stream));

        api::VectorParam<int32_t> seq_lengths = {h_ctxlen.data(), batch, d_ctxlen};
        api::VectorParam<int32_t> valid_batch = {h_valid.data(), batch, nullptr};
        double us = bench([&] {
          xfa::speculative_multi_latent_attention<xbfloat16, xbfloat16, xbfloat16, xbfloat16, xbfloat16, float, int32_t,
                                                  0>(
              ctx, dout, dq, /*kv=*/nullptr, dcache, d_block_table, seq_lengths, valid_batch, batch, q_seq_len,
              /*max_seq_len=*/S, num_heads, kv_lora_rank, qk_rope_dim, /*attn_mask=*/nullptr, scale, block_size,
              max_blocks_per_seq, /*max_window_size=*/-1, /*q_maxptr=*/nullptr, /*kv_cache_maxptr=*/nullptr,
              /*o_maxptr=*/nullptr);
        });
        std::vector<float> h_out(out_elems);
        ASSERT_EQ(0, (xdnn::cus_cast<xbfloat16, float>(ctx, dout, df_out, out_elems)));
        XPU_CHECK(xpu_wait(stream));
        XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));
        auto [mx, mean] = acc(h_out);
        table.push_back({batch, S, "xbf16", us, mx, mean, have_ref});
        XPU_CHECK(xpu_free(df_out));
        XPU_CHECK(xpu_free(dq));
        XPU_CHECK(xpu_free(dcache));
        XPU_CHECK(xpu_free(dout));
      }

      XPU_CHECK(xpu_free(df_q));
      XPU_CHECK(xpu_free(df_cache));
      XPU_CHECK(xpu_free(d_block_table));
      XPU_CHECK(xpu_free(d_ctxlen));
      XPU_CHECK(xpu_free(d_valid));
    }
  }

  // ---- results table -------------------------------------------------------
  KLLM_LOG_INFO << "===== XpuPagedMlaAttention paged single-token decode (max_qlen=1) — "
                << "heads=" << num_heads << " kv_lora=" << kv_lora_rank << " rope=" << qk_rope_dim
                << " block=" << block_size << " iters=" << iters << " =====";
  KLLM_LOG_INFO << fmt::format("{:>6}  {:>8}  {:<6}  {:>12}  {:>9}  {:>14}  {:>14}", "batch", "seqlen", "inst",
                               "avg_us", "vs_bf16", "max_abs_err", "mean_abs_err");
  double base_us = 0.0;
  for (const Row& r : table) {
    if (std::string(r.inst) == "bf16") base_us = r.avg_us;
    double speedup = (r.avg_us > 0.0 && base_us > 0.0) ? base_us / r.avg_us : 0.0;
    std::string emax = r.has_acc ? fmt::format("{:.6f}", r.max_err) : "n/a";
    std::string emean = r.has_acc ? fmt::format("{:.6f}", r.mean_err) : "n/a";
    KLLM_LOG_INFO << fmt::format("{:>6}  {:>8}  {:<6}  {:>12.3f}  {:>8.2f}x  {:>14}  {:>14}", r.batch, r.seqlen, r.inst,
                                 r.avg_us, speedup, emax, emean);
  }
  KLLM_LOG_INFO << "note: xbf16 shares bf16's 2-byte storage but a different encoding/compute path; "
                   "max_abs_err(xbf16) on the same order as bf16 (both << O(1)) => a real 16-bit float, "
                   "not a re-storage of bf16.";

  // Sanity: no instance should diverge to garbage vs the fp32 reference.
  for (const Row& r : table) {
    if (r.has_acc) {
      EXPECT_LT(r.max_err, 0.5) << r.inst << " (seqlen=" << r.seqlen << ") diverges from fp32 reference";
    }
  }
}

// ── xbfloat16 bit-layout probe (exponent / mantissa width) ──────────────────
// Determines the on-wire format of xbfloat16 by round-tripping probe values
// through the DEPLOYED device kernels baidu::xpu::api::cus_cast<float,xbfloat16>
// and reading back the raw 2-byte pattern. Decodes each pattern under the
// hypothesis "IEEE half (1 sign / 5 exp / 10 mantissa, bias 15)" and prints the
// reconstructed value + the exact float you get back through cus_cast.
//
// The decisive discriminator is dynamic range:
//   * e5m10 (fp16 layout): max finite = 65504; anything larger -> +Inf (0x7c00).
//   * e8m7  (bf16 layout): range ~ fp32; 1e30 stays finite.
// If 65504 stays finite and 131072 / 1e30 become Inf, the layout is fp16's.
TEST_F(KunlunAttentionKernelTest, Xbf16LayoutProbe) {
  const std::vector<float> probes = {
      1.0f,
      2.0f,
      -2.0f,
      3.0f,
      0.5f,
      1.0f + 1.0f / 1024.0f,  // 1 + 2^-10 : representable iff >=10 mantissa bits
      1.0f + 1.0f / 256.0f,   // 1 + 2^-8  : representable by both fp16 and bf16
      65504.0f,               // fp16 max finite
      131072.0f,              // 2^17 : > fp16 max -> Inf iff 5 exp bits
      1e30f                   // huge : finite iff 8 exp bits (bf16), Inf iff 5 (fp16)
  };
  const int n = static_cast<int>(probes.size());

  float *df, *dback;
  xbfloat16* dx;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df), n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dx), n * sizeof(xbfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dback), n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_memcpy(df, probes.data(), n * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (xdnn::cus_cast<float, xbfloat16>(ctx, df, dx, n)));
  ASSERT_EQ(0, (xdnn::cus_cast<xbfloat16, float>(ctx, dx, dback, n)));
  XPU_CHECK(xpu_wait(stream));

  std::vector<uint16_t> raw(n);
  std::vector<float> back(n);
  XPU_CHECK(xpu_memcpy(raw.data(), dx, n * sizeof(xbfloat16), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(back.data(), dback, n * sizeof(float), XPU_DEVICE_TO_HOST));

  KLLM_LOG_INFO << "===== xbfloat16 bit-layout probe (device cus_cast) — decoding as e5m10 (IEEE half) =====";
  KLLM_LOG_INFO << fmt::format("{:>14}  {:>8}  {:>4} {:>4} {:>6}  {:>16}  {:>16}", "input", "raw", "s", "exp5", "man10",
                               "e5m10_value", "cast_back");
  bool inf_65504 = false, inf_131072 = false, inf_1e30 = false, has_2m10 = false;
  for (int i = 0; i < n; ++i) {
    uint16_t h = raw[i];
    int sign = (h >> 15) & 0x1;
    int exp5 = (h >> 10) & 0x1f;
    int man10 = h & 0x3ff;
    // reconstruct assuming IEEE half (bias 15)
    double val;
    const char* tag = "";
    if (exp5 == 0x1f) {
      val = man10 ? std::nan("") : std::numeric_limits<double>::infinity();
      tag = man10 ? " NaN" : " Inf";
    } else if (exp5 == 0) {
      val = std::ldexp(static_cast<double>(man10) / 1024.0, -14);  // subnormal
    } else {
      val = std::ldexp(1.0 + static_cast<double>(man10) / 1024.0, exp5 - 15);
    }
    if (sign) val = -val;
    KLLM_LOG_INFO << fmt::format("{:>14.6g}  {:#06x}  {:>4} {:>4} {:>6}  {:>16.6g}  {:>16.6g}{}", probes[i], h, sign,
                                 exp5, man10, val, back[i], tag);
    if (probes[i] == 65504.0f && std::isinf(back[i])) inf_65504 = true;
    if (probes[i] == 131072.0f && std::isinf(back[i])) inf_131072 = true;
    if (probes[i] == 1e30f && std::isinf(back[i])) inf_1e30 = true;
    if (probes[i] == 1.0f + 1.0f / 1024.0f && back[i] != 1.0f) has_2m10 = true;
  }
  KLLM_LOG_INFO << "verdict: exp bits distinguished by range — fp16(e5m10) saturates >65504 to Inf; "
                   "bf16(e8m7) keeps ~fp32 range.";
  KLLM_LOG_INFO << fmt::format("  65504->Inf: {}  |  131072->Inf: {}  |  1e30->Inf: {}  |  1+2^-10 representable: {}",
                               inf_65504, inf_131072, inf_1e30, has_2m10);

  // Assertions encoding the e5m10 (IEEE-half) hypothesis:
  //   - 65504 is the largest finite half -> must survive.
  //   - 131072 and 1e30 exceed it -> must overflow to Inf (proves 5 exponent bits).
  //   - 1 + 2^-10 must be representable -> proves >=10 mantissa bits (bf16's 7 could not).
  EXPECT_FALSE(inf_65504) << "65504 should be finite in fp16-layout xbf16";
  EXPECT_TRUE(inf_131072) << "2^17 should overflow to Inf if xbf16 has only 5 exponent bits";
  EXPECT_TRUE(inf_1e30) << "1e30 should overflow to Inf if xbf16 has only 5 exponent bits (bf16 would keep it finite)";
  EXPECT_TRUE(has_2m10) << "1 + 2^-10 should be representable if xbf16 has >=10 mantissa bits";

  XPU_CHECK(xpu_free(df));
  XPU_CHECK(xpu_free(dx));
  XPU_CHECK(xpu_free(dback));
}

// ═══════════════════════════════════════════════════════════════════════════════
// xbfloat16 ("fast bf16") kernel tests
//
// xbfloat16 is the SDK ::xbfloat16 struct (see basic_kernel_wrapper.h). The
// Xbf16LayoutProbe above proves it has an e5m10 (IEEE-half) bit layout, identical
// to float16 — so a float32 reference rounds to xbf16 exactly as it rounds to
// float16, and the fp16 tolerances carry over verbatim.
//
// XpuCast has no xbfloat16_t instantiation (it is not a KsanaLLM alias of
// uint16_t but the SDK struct itself), so float↔xbf16 conversions go through the
// linked xdnn::cus_cast<float,xbfloat16> / cus_cast<xbfloat16,float> instances
// (the same pair exercised by Xbf16LayoutProbe), wrapped here for readability.
// ═══════════════════════════════════════════════════════════════════════════════

namespace {
// float → xbf16 (device). Mirrors XpuCast<float, float16> for the xbf16 path.
inline int CastToXbf16(xdnn::Context* ctx, const float* in, xbfloat16_t* out, int64_t len) {
  return xdnn::cus_cast<float, xbfloat16>(ctx, in, reinterpret_cast<xbfloat16*>(out), len);
}
// xbf16 → float (device). Mirrors XpuCast<float16, float> for the xbf16 path.
inline int CastFromXbf16(xdnn::Context* ctx, const xbfloat16_t* in, float* out, int64_t len) {
  return xdnn::cus_cast<xbfloat16, float>(ctx, reinterpret_cast<const xbfloat16*>(in), out, len);
}
}  // namespace

// ── XpuBf16ToXbf16 (bf16 → xbf16 cast helper) ────────────────────────────────
// Exercises the bf16 → xbf16 kernel across the fp16 range/precision boundaries and
// pins its output to a bf16 → fp16 reference (XpuCast<float, float16>). xbf16 shares
// fp16's e5m10 layout (proven by Xbf16LayoutProbe), so casting the SAME bf16 value to
// xbf16 and to fp16 must agree bit-for-bit — Inf where fp16 overflows, subnormal where
// fp16 underflows. That equivalence is the regression guard; hard-coded exact-value
// probes could not catch an xbf16-vs-fp16 divergence at the edges.
//
// CAVEAT — every probe first passes through bf16 (XpuCast<float, bfloat16>), so it only
// reaches the kernel intact if it is bf16-representable. bf16 (e8m7, step 2^-7 near 1.0,
// step 256 near 65536) is COARSER in mantissa but WIDER in range than fp16. Consequences:
//   * 65504 / 65520 are NOT bf16-exact → bf16 promotes them to 65536, which then
//     overflows e5m10 → Inf (so they do NOT "stay finite" on this bf16→xbf16 path).
//   * 65280 IS bf16-exact and fp16-finite → the genuine "largest value that stays finite".
//   * 1+2^-10 and 1+2^-12 both round to 1.0 already at the bf16 stage (2^-7 granularity),
//     so this path cannot exhibit fp16's finer 2^-10 mantissa — the fp16 reference,
//     computed on the same bf16 value, collapses identically, and we assert that match.
TEST_F(KunlunAttentionKernelTest, Xbf16CastBf16ToXbf16RoundTrip) {
  struct Probe {
    float in;
    const char* note;
  };
  const std::vector<Probe> probes = {
      {1.0f, "unit, exact in both"},
      {-0.75f, "small negative, exact in both"},
      {65280.0f, "bf16-exact & fp16-finite -> largest value that stays finite here"},
      {65504.0f, "fp16 max finite, but NOT bf16-exact -> bf16 promotes to 65536 -> Inf"},
      {65520.0f, "rounds above fp16 max -> Inf"},
      {131072.0f, "2^17: bf16-exact, exceeds fp16 range -> Inf"},
      {1e-5f, "below fp16 min-normal (6.1e-5) -> fp16/xbf16 subnormal, stays finite"},
      {1.0f + 1.0f / 4096.0f, "1+2^-12: rounds to 1.0 in bf16(2^-7) AND fp16(2^-10)"},
      {1.0f + 1.0f / 1024.0f, "1+2^-10: fp16-representable, but bf16 pre-rounds to 1.0"},
  };
  const int64_t n = static_cast<int64_t>(probes.size());
  std::vector<float> h_in(n);
  for (int64_t i = 0; i < n; ++i) h_in[i] = probes[i].in;

  float *df_in, *df_bf, *df_xbf, *df_fp16;
  bfloat16* d_bf;
  xbfloat16_t* d_xbf;
  float16* d_fp16;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_in), n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_bf), n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_xbf), n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_fp16), n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_bf), n * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_xbf), n * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_fp16), n * sizeof(float16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_in, h_in.data(), n * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_in, d_bf, n)));
  XPU_CHECK(xpu_wait(stream));

  // Kernel under test: bf16 → xbf16.
  ASSERT_EQ(0, (XpuBf16ToXbf16<bfloat16, xbfloat16_t>(ctx, d_bf, d_xbf, n)));
  // Read the bf16 value back to float — it is the common input to both the xbf16 kernel
  // and the fp16 reference, so the comparison is apples-to-apples.
  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, d_bf, df_bf, n)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, CastFromXbf16(ctx, d_xbf, df_xbf, n));
  XPU_CHECK(xpu_wait(stream));

  // Reference: cast the same bf16 value to fp16 and back (XpuCast<float, float16>).
  ASSERT_EQ(0, (XpuCast<float, float16>(xpuctx, df_bf, d_fp16, n)));
  ASSERT_EQ(0, (XpuCast<float16, float>(xpuctx, d_fp16, df_fp16, n)));
  XPU_CHECK(xpu_wait(stream));

  std::vector<float> h_bf(n), h_xbf(n), h_fp16(n);
  XPU_CHECK(xpu_memcpy(h_bf.data(), df_bf, n * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_xbf.data(), df_xbf, n * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_fp16.data(), df_fp16, n * sizeof(float), XPU_DEVICE_TO_HOST));

  KLLM_LOG_INFO << "===== bf16→xbf16 vs bf16→fp16 boundary probes =====";
  KLLM_LOG_INFO << fmt::format("{:>16}  {:>16}  {:>16}  {:>16}  {:>10}  {:>10}", "input", "bf16", "xbf16(test)",
                               "fp16(ref)", "abs_err", "rel_err");
  float max_abs_err = 0.0f, max_rel_err = 0.0f;
  for (int64_t i = 0; i < n; ++i) {
    const bool xbf_inf = std::isinf(h_xbf[i]);
    const bool fp16_inf = std::isinf(h_fp16[i]);
    float abs_err = 0.0f, rel_err = 0.0f;
    if (!xbf_inf && !fp16_inf) {
      abs_err = std::fabs(h_xbf[i] - h_fp16[i]);
      rel_err = abs_err / (std::fabs(h_fp16[i]) + 1e-30f);
      max_abs_err = std::max(max_abs_err, abs_err);
      max_rel_err = std::max(max_rel_err, rel_err);
    }
    KLLM_LOG_INFO << fmt::format("{:>16.8g}  {:>16.8g}  {:>16.8g}  {:>16.8g}  {:>10.3g}  {:>10.3g}  ({})", probes[i].in,
                                 h_bf[i], h_xbf[i], h_fp16[i], abs_err, rel_err, probes[i].note);

    // Primary invariant: xbf16 (e5m10) must match the fp16 reference on the same bf16 input.
    EXPECT_EQ(xbf_inf, fp16_inf) << "xbf16/fp16 finiteness diverges at " << i << " (in=" << probes[i].in << ")";
    if (xbf_inf && fp16_inf) {
      EXPECT_EQ(std::signbit(h_xbf[i]), std::signbit(h_fp16[i])) << "Inf sign mismatch at " << i;
    } else if (!xbf_inf && !fp16_inf) {
      // Same layout + same input → expect bit-identical; allow a hair for the round-trip cast.
      EXPECT_NEAR(h_xbf[i], h_fp16[i], 1e-6f * (std::fabs(h_fp16[i]) + 1.0f))
          << "xbf16 diverges from fp16 reference at " << i << " (in=" << probes[i].in << ")";
    }
  }
  KLLM_LOG_INFO << fmt::format("max abs_err={:.3g}  max rel_err={:.3g} (finite entries, xbf16 vs fp16)", max_abs_err,
                               max_rel_err);

  // Semantic boundary assertions (values chosen so bf16 pre-rounding does not surprise):
  //   131072 = 2^17 is bf16-exact and exceeds e5m10 range → both paths overflow to Inf.
  EXPECT_TRUE(std::isinf(h_xbf[5]) && std::isinf(h_fp16[5])) << "2^17 should overflow to Inf in e5m10";
  //   65280 is bf16-exact and ≤ fp16 max → stays finite and lands on 65280 in both paths.
  EXPECT_TRUE(std::isfinite(h_xbf[2])) << "65280 should stay finite in xbf16";
  EXPECT_NEAR(h_xbf[2], 65280.0f, 1.0f) << "65280 should be exactly representable in e5m10";
  //   1e-5 underflows fp16's normal range but stays a (finite, nonzero) subnormal.
  EXPECT_TRUE(std::isfinite(h_xbf[6]) && h_xbf[6] > 0.0f) << "1e-5 should be a finite fp16/xbf16 subnormal";

  XPU_CHECK(xpu_free(df_in));
  XPU_CHECK(xpu_free(df_bf));
  XPU_CHECK(xpu_free(df_xbf));
  XPU_CHECK(xpu_free(df_fp16));
  XPU_CHECK(xpu_free(d_bf));
  XPU_CHECK(xpu_free(d_xbf));
  XPU_CHECK(xpu_free(d_fp16));
}

// ── XpuXbf16ToBf16 (xbf16 → bf16 cast helper) ────────────────────────────────
// Symmetric counterpart: float→xbf16→bf16→float. Same exact-representable probes,
// so the round-trip is lossless.

TEST_F(KunlunAttentionKernelTest, Xbf16CastXbf16ToBf16RoundTrip) {
  const std::vector<float> probes = {1.0f, -1.0f, 2.0f, -2.0f, 0.5f, 0.25f, 3.0f, -0.75f};
  const int64_t n = static_cast<int64_t>(probes.size());

  float *df_in, *df_out;
  xbfloat16_t* d_xbf;
  bfloat16* d_bf;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_in), n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_xbf), n * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_bf), n * sizeof(bfloat16), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_in, probes.data(), n * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, CastToXbf16(ctx, df_in, d_xbf, n));
  XPU_CHECK(xpu_wait(stream));

  // Kernel under test: xbf16 → bf16.
  ASSERT_EQ(0, (XpuXbf16ToBf16<xbfloat16_t, bfloat16>(ctx, d_xbf, d_bf, n)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, d_bf, df_out, n)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(n);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_out, n * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int64_t i = 0; i < n; ++i) {
    EXPECT_NEAR(h_out[i], probes[i], 1e-3f) << "xbf16→bf16 round-trip mismatch at " << i;
  }

  XPU_CHECK(xpu_free(df_in));
  XPU_CHECK(xpu_free(df_out));
  XPU_CHECK(xpu_free(d_xbf));
  XPU_CHECK(xpu_free(d_bf));
}

// ── XpuBf16ToXbf16 / XpuXbf16ToBf16 in-place (input pointer == output pointer) ─
// Question under test: do the bf16↔xbf16 "fast bf16" cast helpers survive aliasing
// input and output at the SAME device address? bf16 (uint16_t) and xbf16 (the SDK
// ::xbfloat16 struct) are both 2-byte, so a single allocation can serve as both
// source and destination.
//
// Method (per direction): build the source from an fp32 host vector, take an
// OUT-OF-PLACE golden conversion into a separate buffer, then re-run the SAME
// conversion IN-PLACE on an aliased buffer seeded with the identical source bits.
// Identical inputs through identical kernels ⇒ if in-place is supported the two
// device buffers must be BIT-IDENTICAL; a raw uint16 mismatch is an aliasing
// hazard, not rounding. Green = in-place supported; red = not supported.
TEST_F(KunlunAttentionKernelTest, Xbf16CastInPlaceTest) {
  static_assert(sizeof(bfloat16) == 2 && sizeof(xbfloat16_t) == 2, "bf16/xbf16 must be 2-byte to alias in-place");
  const std::vector<float> probes = {1.0f, -1.0f, 2.0f, -2.0f, 0.5f, 0.25f, 3.0f, -0.75f, 0.125f, -4.0f, 1.1f, -0.3f};
  const int64_t n = static_cast<int64_t>(probes.size());

  float* df_in;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_in), n * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_memcpy(df_in, probes.data(), n * sizeof(float), XPU_HOST_TO_DEVICE));

  // ---- Direction 1: XpuBf16ToXbf16 (bf16 → xbf16) in-place ----
  {
    bfloat16* d_bf_src;
    xbfloat16_t* d_xbf_golden;
    uint16_t* d_io;  // aliased bf16-in / xbf16-out buffer
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_bf_src), n * sizeof(bfloat16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_xbf_golden), n * sizeof(xbfloat16_t), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_io), n * sizeof(uint16_t), XPU_MEM_MAIN));

    // bf16 source, and an identical copy in the aliased buffer (same deterministic cast).
    ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_in, d_bf_src, n)));
    ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_in, reinterpret_cast<bfloat16*>(d_io), n)));
    XPU_CHECK(xpu_wait(stream));
    // Out-of-place golden: bf16 → xbf16 into a distinct buffer.
    ASSERT_EQ(0, (XpuBf16ToXbf16<bfloat16, xbfloat16_t>(ctx, d_bf_src, d_xbf_golden, n)));
    // In-place: bf16 → xbf16 with in and out at the same allocation.
    ASSERT_EQ(0, (XpuBf16ToXbf16<bfloat16, xbfloat16_t>(ctx, reinterpret_cast<const bfloat16*>(d_io),
                                                        reinterpret_cast<xbfloat16_t*>(d_io), n)));
    XPU_CHECK(xpu_wait(stream));

    std::vector<uint16_t> h_golden(n), h_inplace(n);
    XPU_CHECK(xpu_memcpy(h_golden.data(), d_xbf_golden, n * sizeof(uint16_t), XPU_DEVICE_TO_HOST));
    XPU_CHECK(xpu_memcpy(h_inplace.data(), d_io, n * sizeof(uint16_t), XPU_DEVICE_TO_HOST));
    int mismatches = 0;
    for (int64_t i = 0; i < n; ++i) {
      if (h_golden[i] != h_inplace[i]) ++mismatches;
    }
    KLLM_LOG_INFO << fmt::format("XpuBf16ToXbf16 in-place: {}/{} bit mismatches vs out-of-place golden", mismatches, n);
    EXPECT_EQ(mismatches, 0) << "XpuBf16ToXbf16 in-place diverged from out-of-place (aliasing not supported)";

    // Independent correctness anchor: the out-of-place golden must be a REAL,
    // value-preserving conversion. bf16 and xbf16 have DIFFERENT bit layouts
    // (bf16 = e8m7, xbf16 = e5m10), so a no-op or a silent bit-copy (which would
    // make in-place==golden trivially and pass the check above) lands far from
    // the input here and is caught.
    float* df_golden;
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_golden), n * sizeof(float), XPU_MEM_MAIN));
    ASSERT_EQ(0, CastFromXbf16(ctx, d_xbf_golden, df_golden, n));
    XPU_CHECK(xpu_wait(stream));
    std::vector<float> h_golden_f32(n);
    XPU_CHECK(xpu_memcpy(h_golden_f32.data(), df_golden, n * sizeof(float), XPU_DEVICE_TO_HOST));
    for (int64_t i = 0; i < n; ++i) {
      EXPECT_NEAR(h_golden_f32[i], probes[i], 3e-2f * (std::fabs(probes[i]) + 1.0f))
          << "bf16→xbf16 golden is not a value-preserving conversion at [" << i << "]";
    }
    XPU_CHECK(xpu_free(df_golden));

    XPU_CHECK(xpu_free(d_bf_src));
    XPU_CHECK(xpu_free(d_xbf_golden));
    XPU_CHECK(xpu_free(d_io));
  }

  // ---- Direction 2: XpuXbf16ToBf16 (xbf16 → bf16) in-place ----
  {
    xbfloat16_t* d_xbf_src;
    bfloat16* d_bf_golden;
    uint16_t* d_io;  // aliased xbf16-in / bf16-out buffer
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_xbf_src), n * sizeof(xbfloat16_t), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_bf_golden), n * sizeof(bfloat16), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_io), n * sizeof(uint16_t), XPU_MEM_MAIN));

    // xbf16 source, and an identical copy in the aliased buffer (same deterministic cast).
    ASSERT_EQ(0, CastToXbf16(ctx, df_in, d_xbf_src, n));
    ASSERT_EQ(0, CastToXbf16(ctx, df_in, reinterpret_cast<xbfloat16_t*>(d_io), n));
    XPU_CHECK(xpu_wait(stream));
    // Out-of-place golden: xbf16 → bf16 into a distinct buffer.
    ASSERT_EQ(0, (XpuXbf16ToBf16<xbfloat16_t, bfloat16>(ctx, d_xbf_src, d_bf_golden, n)));
    // In-place: xbf16 → bf16 with in and out at the same allocation.
    ASSERT_EQ(0, (XpuXbf16ToBf16<xbfloat16_t, bfloat16>(ctx, reinterpret_cast<const xbfloat16_t*>(d_io),
                                                        reinterpret_cast<bfloat16*>(d_io), n)));
    XPU_CHECK(xpu_wait(stream));

    std::vector<uint16_t> h_golden(n), h_inplace(n);
    XPU_CHECK(xpu_memcpy(h_golden.data(), d_bf_golden, n * sizeof(uint16_t), XPU_DEVICE_TO_HOST));
    XPU_CHECK(xpu_memcpy(h_inplace.data(), d_io, n * sizeof(uint16_t), XPU_DEVICE_TO_HOST));
    int mismatches = 0;
    for (int64_t i = 0; i < n; ++i) {
      if (h_golden[i] != h_inplace[i]) ++mismatches;
    }
    KLLM_LOG_INFO << fmt::format("XpuXbf16ToBf16 in-place: {}/{} bit mismatches vs out-of-place golden", mismatches, n);
    EXPECT_EQ(mismatches, 0) << "XpuXbf16ToBf16 in-place diverged from out-of-place (aliasing not supported)";

    // Independent correctness anchor (see Direction 1): golden bf16 back to fp32
    // must track the input, else a silent bit-copy / no-op would pass unnoticed.
    float* df_golden;
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_golden), n * sizeof(float), XPU_MEM_MAIN));
    ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, d_bf_golden, df_golden, n)));
    XPU_CHECK(xpu_wait(stream));
    std::vector<float> h_golden_f32(n);
    XPU_CHECK(xpu_memcpy(h_golden_f32.data(), df_golden, n * sizeof(float), XPU_DEVICE_TO_HOST));
    for (int64_t i = 0; i < n; ++i) {
      EXPECT_NEAR(h_golden_f32[i], probes[i], 3e-2f * (std::fabs(probes[i]) + 1.0f))
          << "xbf16→bf16 golden is not a value-preserving conversion at [" << i << "]";
    }
    XPU_CHECK(xpu_free(df_golden));

    XPU_CHECK(xpu_free(d_xbf_src));
    XPU_CHECK(xpu_free(d_bf_golden));
    XPU_CHECK(xpu_free(d_io));
  }

  XPU_CHECK(xpu_free(df_in));
}

// ── XpuMlaReshapeCachedKV<xbfloat16_t> (xbf16 → xbf16 direct copy) ───────────
// Same-dtype path: reshape_and_cache scatters compressed [latent|k_pe] rows into
// paged slots. Mirrors MlaReshapeCachedKVFp16 with xbf16 storage.

TEST_F(KunlunAttentionKernelTest, MlaReshapeCachedKVXbf16) {
  constexpr int64_t kv_lora_rank = 512;
  constexpr int64_t qk_rope_head_dim = 64;
  constexpr int64_t kv_cache_dim = kv_lora_rank + qk_rope_head_dim;  // 576
  constexpr int64_t num_tokens = 2;
  constexpr int64_t num_blocks = 4;
  constexpr int64_t block_size = 1;

  // slot_mapping: token 0 → slot 2, token 1 → slot 0
  std::vector<int32_t> h_slots = {2, 0};

  std::vector<float> h_kv_data(num_tokens * kv_cache_dim);
  std::fill(h_kv_data.begin(), h_kv_data.begin() + kv_cache_dim, 1.0f);
  std::fill(h_kv_data.begin() + kv_cache_dim, h_kv_data.end(), -1.0f);

  int64_t data_elems = num_tokens * kv_cache_dim;
  int64_t cache_elems = num_blocks * kv_cache_dim;

  float *df_data, *df_cache;
  xbfloat16_t *d_data, *d_cache;
  int32_t* d_slots;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_data), data_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_cache), cache_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_data), data_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_cache), cache_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_slots), num_tokens * sizeof(int32_t), XPU_MEM_MAIN));

  std::vector<float> zeros(cache_elems, 0.0f);
  XPU_CHECK(xpu_memcpy(df_cache, zeros.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, CastToXbf16(ctx, df_cache, d_cache, cache_elems));
  XPU_CHECK(xpu_memcpy(df_data, h_kv_data.data(), data_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, CastToXbf16(ctx, df_data, d_data, data_elems));
  XPU_CHECK(xpu_memcpy(d_slots, h_slots.data(), num_tokens * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuMlaReshapeCachedKV<xbfloat16_t>(ctx, d_data, d_cache, d_slots, num_tokens, num_blocks, kv_cache_dim,
                                                   block_size)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, CastFromXbf16(ctx, d_cache, df_cache, cache_elems));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_cache(cache_elems);
  XPU_CHECK(xpu_memcpy(h_cache.data(), df_cache, cache_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int64_t d = 0; d < kv_cache_dim; ++d) {
    EXPECT_NEAR(h_cache[2 * kv_cache_dim + d], 1.0f, 2e-3f) << "slot2 mismatch at d=" << d;
    EXPECT_NEAR(h_cache[0 * kv_cache_dim + d], -1.0f, 2e-3f) << "slot0 mismatch at d=" << d;
    EXPECT_NEAR(h_cache[1 * kv_cache_dim + d], 0.0f, 2e-3f) << "slot1 not zero at d=" << d;
    EXPECT_NEAR(h_cache[3 * kv_cache_dim + d], 0.0f, 2e-3f) << "slot3 not zero at d=" << d;
  }

  XPU_CHECK(xpu_free(df_data));
  XPU_CHECK(xpu_free(df_cache));
  XPU_CHECK(xpu_free(d_data));
  XPU_CHECK(xpu_free(d_cache));
  XPU_CHECK(xpu_free(d_slots));
}

// ── XpuMlaReshapeCachedKV<bfloat16, xbfloat16_t> (fused bf16→xbf16 cast+write) ─
// Mixed-dtype path: reshape_and_cache_cast reads bf16 input and writes an xbf16
// cache in one launch. Values chosen exact-in-bf16 so the fused cast is lossless.

TEST_F(KunlunAttentionKernelTest, MlaReshapeCachedKVBf16ToXbf16) {
  constexpr int64_t kv_lora_rank = 512;
  constexpr int64_t qk_rope_head_dim = 64;
  constexpr int64_t kv_cache_dim = kv_lora_rank + qk_rope_head_dim;  // 576
  constexpr int64_t num_tokens = 2;
  constexpr int64_t num_blocks = 4;
  constexpr int64_t block_size = 1;

  std::vector<int32_t> h_slots = {3, 1};
  int64_t data_elems = num_tokens * kv_cache_dim;
  int64_t cache_elems = num_blocks * kv_cache_dim;

  std::vector<float> h_kv_data(data_elems);
  std::fill(h_kv_data.begin(), h_kv_data.begin() + kv_cache_dim, 2.0f);
  std::fill(h_kv_data.begin() + kv_cache_dim, h_kv_data.end(), -2.0f);

  float *df_data, *df_cache;
  bfloat16* d_data;      // bf16 input
  xbfloat16_t* d_cache;  // xbf16 cache
  int32_t* d_slots;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_data), data_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_cache), cache_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_data), data_elems * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_cache), cache_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_slots), num_tokens * sizeof(int32_t), XPU_MEM_MAIN));

  std::vector<float> zeros(cache_elems, 0.0f);
  XPU_CHECK(xpu_memcpy(df_cache, zeros.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, CastToXbf16(ctx, df_cache, d_cache, cache_elems));
  XPU_CHECK(xpu_memcpy(df_data, h_kv_data.data(), data_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_data, d_data, data_elems)));
  XPU_CHECK(xpu_memcpy(d_slots, h_slots.data(), num_tokens * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuMlaReshapeCachedKV<bfloat16, xbfloat16_t>(ctx, d_data, d_cache, d_slots, num_tokens, num_blocks,
                                                             kv_cache_dim, block_size)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, CastFromXbf16(ctx, d_cache, df_cache, cache_elems));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_cache(cache_elems);
  XPU_CHECK(xpu_memcpy(h_cache.data(), df_cache, cache_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  // slot 3 → token0 (2.0), slot 1 → token1 (-2.0)
  for (int64_t d = 0; d < kv_cache_dim; ++d) {
    EXPECT_NEAR(h_cache[3 * kv_cache_dim + d], 2.0f, 2e-3f) << "slot3 d=" << d;
    EXPECT_NEAR(h_cache[1 * kv_cache_dim + d], -2.0f, 2e-3f) << "slot1 d=" << d;
  }

  XPU_CHECK(xpu_free(df_data));
  XPU_CHECK(xpu_free(df_cache));
  XPU_CHECK(xpu_free(d_data));
  XPU_CHECK(xpu_free(d_cache));
  XPU_CHECK(xpu_free(d_slots));
}

// ── XpuKpeExpand<xbfloat16_t> ────────────────────────────────────────────────
// Broadcasts k_pe across heads into the rope slot of the output. Mirrors KpeExpandFp16.

TEST_F(KunlunAttentionKernelTest, KpeExpandXbf16) {
  constexpr int64_t tokens = 2;
  constexpr int64_t head_num = 4;
  constexpr int64_t v_head_dim = 128;
  constexpr int64_t k_nope_dim = 128;
  constexpr int64_t k_rope_dim = 64;
  constexpr int64_t total_head_dim = v_head_dim + k_nope_dim + k_rope_dim;  // 320

  constexpr int64_t kpe_elems = tokens * 1 * k_rope_dim;
  std::vector<float> h_kpe(kpe_elems);
  std::fill(h_kpe.begin(), h_kpe.begin() + k_rope_dim, 0.5f);
  std::fill(h_kpe.begin() + k_rope_dim, h_kpe.end(), -0.5f);

  constexpr int64_t out_elems = tokens * head_num * total_head_dim;
  std::vector<float> h_vk_init(out_elems, 0.0f);

  float *df_kpe, *df_vk;
  xbfloat16_t *d_kpe, *d_vk;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_kpe), kpe_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_vk), out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_kpe), kpe_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_vk), out_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_kpe, h_kpe.data(), kpe_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_vk, h_vk_init.data(), out_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, CastToXbf16(ctx, df_kpe, d_kpe, kpe_elems));
  ASSERT_EQ(0, CastToXbf16(ctx, df_vk, d_vk, out_elems));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuKpeExpand<xbfloat16_t>(ctx, d_kpe, d_vk, tokens, head_num, v_head_dim, k_nope_dim, k_rope_dim)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, CastFromXbf16(ctx, d_vk, df_vk, out_elems));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(out_elems);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_vk, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  constexpr int64_t rope_offset = v_head_dim + k_nope_dim;
  for (int64_t t = 0; t < tokens; ++t) {
    float expected = (t == 0) ? 0.5f : -0.5f;
    for (int64_t h = 0; h < head_num; ++h) {
      for (int64_t d = 0; d < k_rope_dim; ++d) {
        int64_t idx = (t * head_num + h) * total_head_dim + rope_offset + d;
        EXPECT_NEAR(h_out[idx], expected, 2e-3f) << "token=" << t << " head=" << h << " d=" << d;
      }
    }
  }

  XPU_CHECK(xpu_free(df_kpe));
  XPU_CHECK(xpu_free(df_vk));
  XPU_CHECK(xpu_free(d_kpe));
  XPU_CHECK(xpu_free(d_vk));
}

// ── XpuAttentionMergeState<xbfloat16_t> ──────────────────────────────────────
// Equal LSEs → simple average of the two attention outputs. Mirrors
// AttentionMergeStateAverage; v (merged output) is xbf16, LSEs stay float.

TEST_F(KunlunAttentionKernelTest, AttentionMergeStateXbf16Average) {
  constexpr int64_t num_tokens = 2;
  constexpr int64_t num_heads = 4;
  constexpr int64_t head_dim = 128;
  constexpr int64_t v_elems = num_tokens * num_heads * head_dim;
  constexpr int64_t s_elems = num_tokens * num_heads;

  std::vector<float> h_va(v_elems, 1.0f);
  std::vector<float> h_vb(v_elems, 3.0f);
  std::vector<float> h_sa(s_elems, 0.0f);
  std::vector<float> h_sb(s_elems, 0.0f);

  float *df_va, *df_vb, *d_sa, *d_sb, *df_merged, *d_s_merged;
  xbfloat16_t *d_va, *d_vb, *d_merged;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_va), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_vb), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_sa), s_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_sb), s_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_merged), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_s_merged), s_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_va), v_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_vb), v_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_merged), v_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_va, h_va.data(), v_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_vb, h_vb.data(), v_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_sa, h_sa.data(), s_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_sb, h_sb.data(), s_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, CastToXbf16(ctx, df_va, d_va, v_elems));
  ASSERT_EQ(0, CastToXbf16(ctx, df_vb, d_vb, v_elems));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuAttentionMergeState<xbfloat16_t>(ctx, d_va, d_sa, d_vb, d_sb, d_merged, d_s_merged, num_tokens,
                                                    num_heads, head_dim)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, CastFromXbf16(ctx, d_merged, df_merged, v_elems));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_merged(v_elems);
  XPU_CHECK(xpu_memcpy(h_merged.data(), df_merged, v_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  for (int64_t i = 0; i < v_elems; ++i) {
    EXPECT_NEAR(h_merged[i], 2.0f, 5e-3f) << "merge mismatch at " << i;
  }

  std::vector<float> h_s_merged(s_elems);
  XPU_CHECK(xpu_memcpy(h_s_merged.data(), d_s_merged, s_elems * sizeof(float), XPU_DEVICE_TO_HOST));
  float expected_lse = std::log(2.0f);
  for (int64_t i = 0; i < s_elems; ++i) {
    EXPECT_NEAR(h_s_merged[i], expected_lse, 1e-4f) << "merged LSE mismatch at " << i;
  }

  XPU_CHECK(xpu_free(df_va));
  XPU_CHECK(xpu_free(df_vb));
  XPU_CHECK(xpu_free(d_sa));
  XPU_CHECK(xpu_free(d_sb));
  XPU_CHECK(xpu_free(df_merged));
  XPU_CHECK(xpu_free(d_s_merged));
  XPU_CHECK(xpu_free(d_va));
  XPU_CHECK(xpu_free(d_vb));
  XPU_CHECK(xpu_free(d_merged));
}

// ── XpuDpskDecodeRotaryEmbeddingV2 (mixed-dtype decode RoPE, numeric) ────────
// Layout mirrors paged_mla_attention_layer.cpp's fast-bf16 call:
//   query_in  (bf16): [tokens, num_heads,    nope_dim      + rope_dim]  (raw q)
//   query_out (xbf16):[tokens, num_heads,    kv_lora_rank  + rope_dim]  (roped tail only)
//   key_inplace(bf16):[tokens, num_kv_heads, kv_lora_rank  + rope_dim]  (roped in place)
// The rope tail is read from query_in at offset nope_dim and written to query_out
// at offset kv_lora_rank; the key rope sits in place at offset kv_lora_rank.
//
// Random q/k over several distinct positions exercise real (non-identity) rotations.
// Verification is two-pronged (plan B):
//   1. Absolute — a host float32 reference applies the DeepSeek split-half rotation
//      (dim j paired with j+half; the cos_sin_cache is laid out [cos_half|sin_half]
//      exactly as AttentionLayer::Init builds it), compared at fp16 tolerance.
//   2. Cross-check — the pre-existing, stable v1 kernel XpuDpskDecodeRotaryEmbedding
//      (same non-neox rotation, in-place bf16) is run on the same inputs; the v2
//      roped q tail and roped key must match v1. This pins v2 to v1's behavior even
//      if the split-half assumption in (1) were subtly off.
//
// The cos_sin_cache follows AttentionLayer::Init exactly:
//   freqs[j] = 1 / theta^(2j / rope_dim),  angle = pos * freqs[j],  theta = 10000
//   cache[pos, j]          = cos(angle)     (j in [0, half_dim))
//   cache[pos, half_dim+j] = sin(angle)

TEST_F(KunlunAttentionKernelTest, DpskDecodeRotaryEmbeddingV2Numeric) {
  constexpr int64_t kv_lora_rank = 512;
  constexpr int64_t rope_dim = 64;
  constexpr int64_t nope_dim = 128;  // query_in nope (qk_nope_head_dim)
  constexpr int64_t num_heads = 4;
  constexpr int64_t num_kv_heads = 1;
  constexpr int64_t num_tokens = 6;
  constexpr int64_t max_seq_len = 128;
  constexpr int64_t half_dim = rope_dim / 2;  // 32

  constexpr int64_t q_in_stride = nope_dim + rope_dim;       // 192
  constexpr int64_t q_out_stride = kv_lora_rank + rope_dim;  // 576
  constexpr int64_t k_stride = kv_lora_rank + rope_dim;      // 576

  // cos_sin_cache [max_seq_len, rope_dim] laid out [cos_half | sin_half], per
  // AttentionLayer::Init (theta=10000, no scaling).
  std::vector<float> h_emb(max_seq_len * rope_dim, 0.0f);
  std::vector<float> freqs(half_dim);
  for (int64_t j = 0; j < half_dim; ++j) freqs[j] = 1.0f / std::pow(10000.0f, 2.0f * j / rope_dim);
  for (int64_t pos = 0; pos < max_seq_len; ++pos) {
    for (int64_t j = 0; j < half_dim; ++j) {
      float angle = static_cast<float>(pos) * freqs[j];
      h_emb[pos * rope_dim + j] = std::cos(angle);
      h_emb[pos * rope_dim + half_dim + j] = std::sin(angle);
    }
  }

  const int64_t q_in_elems = num_tokens * num_heads * q_in_stride;
  const int64_t q_out_elems = num_tokens * num_heads * q_out_stride;
  const int64_t k_elems = num_tokens * num_kv_heads * k_stride;

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // query_in: random nope + rope regions.
  std::vector<float> h_q_in(q_in_elems);
  for (auto& v : h_q_in) v = dist(rng);
  // key: random nope + rope (single compressed kv head).
  std::vector<float> h_key(k_elems);
  for (auto& v : h_key) v = dist(rng);

  // Distinct, non-zero positions to exercise real rotations.
  std::vector<int64_t> h_pos(num_tokens);
  for (int64_t t = 0; t < num_tokens; ++t) h_pos[t] = 3 + t * 17;  // 3, 20, 37, ... < max_seq_len

  // ── Host float32 reference: DeepSeek non-neox (GPT-J interleaved) rotation ──
  // XpuDpskDecodeRotaryEmbeddingV2 wraps dpsk_decode_rotary_embedding_v2, the
  // NON-neox variant (the SDK exposes dpsk_decode_rotary_embedding_neox_v2
  // separately). Non-neox pairs adjacent dims (2j, 2j+1) — GPT-J interleaved,
  // NOT the split-half rotate_half of the neox variant. For the rope tail with
  // j in [0, half_dim), frequency j drives the pair (2j, 2j+1):
  //   out[2j]   = x[2j]   * cos_j - x[2j+1] * sin_j
  //   out[2j+1] = x[2j+1] * cos_j + x[2j]   * sin_j
  // cos_j / sin_j come from the cache laid out [cos_half | sin_half].
  auto rope_tail = [&](const float* in_tail, int64_t pos, float* out_tail) {
    const float* cs = h_emb.data() + pos * rope_dim;
    for (int64_t j = 0; j < half_dim; ++j) {
      float c = cs[j], s = cs[half_dim + j];
      float x0 = in_tail[2 * j], x1 = in_tail[2 * j + 1];
      out_tail[2 * j] = x0 * c - x1 * s;
      out_tail[2 * j + 1] = x1 * c + x0 * s;
    }
  };

  // Reference roped q tail per (token, head): read from query_in rope region.
  std::vector<float> ref_q_tail(num_tokens * num_heads * rope_dim);
  for (int64_t t = 0; t < num_tokens; ++t) {
    for (int64_t h = 0; h < num_heads; ++h) {
      const float* in_row = h_q_in.data() + (t * num_heads + h) * q_in_stride + nope_dim;
      float* out_row = ref_q_tail.data() + (t * num_heads + h) * rope_dim;
      rope_tail(in_row, h_pos[t], out_row);
    }
  }
  // Reference roped key tail per token (single kv head): rope region at kv_lora_rank.
  std::vector<float> ref_k_tail(num_tokens * rope_dim);
  for (int64_t t = 0; t < num_tokens; ++t) {
    const float* in_row = h_key.data() + t * k_stride + kv_lora_rank;
    float* out_row = ref_k_tail.data() + t * rope_dim;
    rope_tail(in_row, h_pos[t], out_row);
  }

  // ── Device buffers (v2) ───────────────────────────────────────────────────
  float *df_emb, *df_q_in, *df_q_out, *df_k;
  bfloat16 *d_q_in, *d_k;
  xbfloat16_t* d_q_out;
  int64_t* d_pos;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_emb), max_seq_len * rope_dim * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q_in), q_in_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q_out), q_out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k), k_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_q_in), q_in_elems * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_q_out), q_out_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_k), k_elems * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_pos), num_tokens * sizeof(int64_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_emb, h_emb.data(), max_seq_len * rope_dim * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_q_in, h_q_in.data(), q_in_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k, h_key.data(), k_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_pos, h_pos.data(), num_tokens * sizeof(int64_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_q_in, d_q_in, q_in_elems)));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_k, d_k, k_elems)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuDpskDecodeRotaryEmbeddingV2<bfloat16, xbfloat16_t, float, int64_t>(
                   ctx, d_q_in, d_q_out, d_k, reinterpret_cast<const float*>(df_emb), d_pos, max_seq_len, rope_dim,
                   nope_dim, kv_lora_rank, num_heads, num_kv_heads, num_tokens)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, CastFromXbf16(ctx, d_q_out, df_q_out, q_out_elems));
  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, d_k, df_k, k_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_q_out_res(q_out_elems), h_k_out(k_elems);
  XPU_CHECK(xpu_memcpy(h_q_out_res.data(), df_q_out, q_out_elems * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_k_out.data(), df_k, k_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  // ── Cross-check reference: run v1 (bf16, in-place) on the same inputs ──────
  // v1 layout: q_nope [tokens, num_heads, kv_lora_rank + rope_dim] with the raw q
  // rope tail already sitting at offset kv_lora_rank (copy2d'd in production); key
  // identical to v2's key. We stage q so its rope tail at kv_lora_rank equals the
  // raw query_in rope tail, then rotate in place and compare tails against v2.
  const int64_t q_v1_stride = kv_lora_rank + rope_dim;  // 576
  const int64_t q_v1_elems = num_tokens * num_heads * q_v1_stride;
  std::vector<float> h_q_v1(q_v1_elems, 0.0f);
  for (int64_t t = 0; t < num_tokens; ++t) {
    for (int64_t h = 0; h < num_heads; ++h) {
      const float* src_tail = h_q_in.data() + (t * num_heads + h) * q_in_stride + nope_dim;
      float* dst_tail = h_q_v1.data() + (t * num_heads + h) * q_v1_stride + kv_lora_rank;
      for (int64_t d = 0; d < rope_dim; ++d) dst_tail[d] = src_tail[d];
    }
  }

  float *df_q_v1, *df_k_v1;
  bfloat16 *d_q_v1, *d_k_v1;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q_v1), q_v1_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k_v1), k_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_q_v1), q_v1_elems * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_k_v1), k_elems * sizeof(bfloat16), XPU_MEM_MAIN));
  XPU_CHECK(xpu_memcpy(df_q_v1, h_q_v1.data(), q_v1_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k_v1, h_key.data(), k_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_q_v1, d_q_v1, q_v1_elems)));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, df_k_v1, d_k_v1, k_elems)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuDpskDecodeRotaryEmbedding<bfloat16, float, int64_t>(
                   ctx, d_q_v1, d_k_v1, reinterpret_cast<const float*>(df_emb), d_pos, max_seq_len, rope_dim,
                   /*query_stride=*/q_v1_stride, /*key_stride=*/k_stride, /*query_offset=*/kv_lora_rank,
                   /*key_offset=*/kv_lora_rank, num_heads, num_kv_heads, num_tokens)));
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, d_q_v1, df_q_v1, q_v1_elems)));
  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, d_k_v1, df_k_v1, k_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_q_v1_out(q_v1_elems), h_k_v1_out(k_elems);
  XPU_CHECK(xpu_memcpy(h_q_v1_out.data(), df_q_v1, q_v1_elems * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_k_v1_out.data(), df_k_v1, k_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  // ── Assertions ────────────────────────────────────────────────────────────
  // query_out[0:kv_lora_rank] is prewritten by the upstream BMM in production; RoPE v2 only owns the tail.
  for (int64_t i = 0; i < k_elems; ++i) ASSERT_TRUE(std::isfinite(h_k_out[i])) << "key NaN/Inf at " << i;

  // (1) Absolute: v2 roped q tail == host split-half reference.
  for (int64_t t = 0; t < num_tokens; ++t) {
    for (int64_t h = 0; h < num_heads; ++h) {
      const float* got = h_q_out_res.data() + (t * num_heads + h) * q_out_stride + kv_lora_rank;
      const float* ref = ref_q_tail.data() + (t * num_heads + h) * rope_dim;
      for (int64_t d = 0; d < rope_dim; ++d) {
        EXPECT_NEAR(got[d], ref[d], 2e-2f) << "q rope tail (abs) t=" << t << " h=" << h << " d=" << d;
      }
    }
  }
  // (1) Absolute: v2 roped key tail == host reference; key nope region untouched.
  for (int64_t t = 0; t < num_tokens; ++t) {
    const float* got_tail = h_k_out.data() + t * k_stride + kv_lora_rank;
    const float* ref = ref_k_tail.data() + t * rope_dim;
    for (int64_t d = 0; d < rope_dim; ++d) {
      EXPECT_NEAR(got_tail[d], ref[d], 2e-2f) << "k rope tail (abs) t=" << t << " d=" << d;
    }
    const float* got_nope = h_k_out.data() + t * k_stride;
    const float* in_nope = h_key.data() + t * k_stride;
    for (int64_t d = 0; d < kv_lora_rank; ++d) {
      EXPECT_NEAR(got_nope[d], in_nope[d], 2e-2f) << "k nope changed t=" << t << " d=" << d;
    }
  }

  // (2) Cross-check: v2 tail == v1 tail (same non-neox rotation).
  for (int64_t t = 0; t < num_tokens; ++t) {
    for (int64_t h = 0; h < num_heads; ++h) {
      const float* got = h_q_out_res.data() + (t * num_heads + h) * q_out_stride + kv_lora_rank;
      const float* v1 = h_q_v1_out.data() + (t * num_heads + h) * q_v1_stride + kv_lora_rank;
      for (int64_t d = 0; d < rope_dim; ++d) {
        EXPECT_NEAR(got[d], v1[d], 1e-2f) << "q rope tail (v2 vs v1) t=" << t << " h=" << h << " d=" << d;
      }
    }
  }
  for (int64_t i = 0; i < k_elems; ++i) {
    EXPECT_NEAR(h_k_out[i], h_k_v1_out[i], 1e-2f) << "key (v2 vs v1) idx=" << i;
  }

  XPU_CHECK(xpu_free(df_emb));
  XPU_CHECK(xpu_free(df_q_in));
  XPU_CHECK(xpu_free(df_q_out));
  XPU_CHECK(xpu_free(df_k));
  XPU_CHECK(xpu_free(d_q_in));
  XPU_CHECK(xpu_free(d_q_out));
  XPU_CHECK(xpu_free(d_k));
  XPU_CHECK(xpu_free(d_pos));
  XPU_CHECK(xpu_free(df_q_v1));
  XPU_CHECK(xpu_free(df_k_v1));
  XPU_CHECK(xpu_free(d_q_v1));
  XPU_CHECK(xpu_free(d_k_v1));
}

// ── XpuFlashMlaAttention<xbfloat16_t> (numeric correctness) ─────────────────
// Reuses the flash_mla_attention baseline (fp32 reference); xbf16 shares fp16's
// e5m10 layout so the 2e-2 tolerance and 5% mismatch budget carry over.

TEST_F(KunlunAttentionKernelTest, FlashMlaAttentionXbf16Numeric) {
  using namespace test_npy;
  const std::string base = join(BaselinesDir(), "flash_mla_attention");

  npy_data_t nq = load_npy(join(base, "q.npy"));
  if (nq.raw.empty()) {
    GTEST_SKIP() << "Baselines not found at " << base << " (baseline generation failed or python3 unavailable)";
  }
  npy_data_t nk = load_npy(join(base, "k.npy"));
  npy_data_t nv = load_npy(join(base, "v.npy"));
  npy_data_t nqlod = load_npy(join(base, "qlod.npy"));
  npy_data_t nkvlod = load_npy(join(base, "kvlod.npy"));
  npy_data_t nout_ref = load_npy(join(base, "output.npy"));
  npy_data_t nscale = load_npy(join(base, "scale.npy"));
  ASSERT_FALSE(nout_ref.raw.empty()) << "Failed to load output.npy";

  const int64_t q_elems = nq.numel;
  const int64_t k_elems = nk.numel;
  const int64_t v_elems = nv.numel;
  const int64_t out_elems = nout_ref.numel;
  const int64_t qlod_len = nqlod.numel;
  const int64_t kvlod_len = nkvlod.numel;
  const int64_t batch = nqlod.as_i32()[qlod_len - 1] / nqlod.as_i32()[1];
  const int64_t max_seq_q = nqlod.as_i32()[1];
  const int64_t max_seq_kv = nkvlod.as_i32()[1];
  const int64_t head_num = nq.shape[1];
  const int64_t kv_head_num = nk.shape[1];
  const int64_t qk_head_dim = nq.shape[2];
  const int64_t v_head_dim = nv.shape[2];
  const int64_t block_size = 1;
  const float scale = nscale.scalar_f32();
  const float alpha = scale * std::sqrt(static_cast<float>(qk_head_dim));

  float *df_q, *df_k, *df_v, *df_out;
  xbfloat16_t *dq, *dk, *dv, *dout;
  int32_t *d_qlod, *d_kvlod;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k), k_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_v), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk), k_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dv), v_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_qlod), qlod_len * sizeof(int32_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_kvlod), kvlod_len * sizeof(int32_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_q, nq.as_f32(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k, nk.as_f32(), k_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_v, nv.as_f32(), v_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_qlod, nqlod.as_i32(), qlod_len * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_kvlod, nkvlod.as_i32(), kvlod_len * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, CastToXbf16(ctx, df_q, dq, q_elems));
  ASSERT_EQ(0, CastToXbf16(ctx, df_k, dk, k_elems));
  ASSERT_EQ(0, CastToXbf16(ctx, df_v, dv, v_elems));
  XPU_CHECK(xpu_wait(stream));

  {
    XpuTimer timer("XpuFlashMlaAttention<xbfloat16>", stream);
    ASSERT_EQ(0, (XpuFlashMlaAttention<xbfloat16_t, int32_t>(
                     ctx, dq, dk, dv, dout, batch, max_seq_q, max_seq_kv, head_num, kv_head_num, qk_head_dim,
                     v_head_dim, /*is_causal=*/true, alpha, nqlod.as_i32(), static_cast<int>(qlod_len), nkvlod.as_i32(),
                     static_cast<int>(kvlod_len), block_size, d_qlod, d_kvlod)));
  }
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, CastFromXbf16(ctx, dout, df_out, out_elems));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(out_elems);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  const float* ref = nout_ref.as_f32();
  int mismatches = 0;
  for (int64_t i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite(h_out[i])) << "NaN/Inf at output[" << i << "]";
    if (!std::isfinite(ref[i])) continue;
    if (std::fabs(h_out[i] - ref[i]) > 2e-2f) {
      if (mismatches < 5) {
        KLLM_LOG_INFO << fmt::format("FlashMla(xbf16) mismatch at [{}]: got={:.5f} ref={:.5f}", i, h_out[i], ref[i]);
      }
      ++mismatches;
    }
  }
  EXPECT_LT(mismatches, out_elems / 20) << "Too many mismatches: " << mismatches << "/" << out_elems;

  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_k));
  XPU_CHECK(xpu_free(df_v));
  XPU_CHECK(xpu_free(df_out));
  XPU_CHECK(xpu_free(dq));
  XPU_CHECK(xpu_free(dk));
  XPU_CHECK(xpu_free(dv));
  XPU_CHECK(xpu_free(dout));
  XPU_CHECK(xpu_free(d_qlod));
  XPU_CHECK(xpu_free(d_kvlod));
}

// ── XpuPagedMlaAttention<xbfloat16_t> (numeric correctness) ─────────────────
// Reuses the paged_mla_attention baseline. Mirrors PagedMlaAttentionFp16Numeric.

TEST_F(KunlunAttentionKernelTest, PagedMlaAttentionXbf16Numeric) {
  using namespace test_npy;
  const std::string base = join(BaselinesDir(), "paged_mla_attention");

  npy_data_t nq = load_npy(join(base, "query.npy"));
  if (nq.raw.empty()) {
    GTEST_SKIP() << "Baselines not found at " << base << " (baseline generation failed or python3 unavailable)";
  }
  npy_data_t ncache = load_npy(join(base, "kv_cache.npy"));
  npy_data_t nbtable = load_npy(join(base, "block_table.npy"));
  npy_data_t nctxlen = load_npy(join(base, "context_len.npy"));
  npy_data_t nout_ref = load_npy(join(base, "output.npy"));
  npy_data_t nscale = load_npy(join(base, "scale.npy"));
  ASSERT_FALSE(nout_ref.raw.empty()) << "Failed to load output.npy";

  const int64_t q_elems = nq.numel;
  const int64_t cache_elems = ncache.numel;
  const int64_t out_elems = nout_ref.numel;
  const int64_t batch = nq.shape[0];
  const int64_t num_heads = nq.shape[1];
  const int64_t q_head_dim = nq.shape[2];
  const int64_t kv_lora_rank = nout_ref.shape[2];
  const int64_t qk_rope_dim = q_head_dim - kv_lora_rank;
  const int64_t block_size = 1;
  const int64_t ctx_len = nctxlen.as_i32()[0];
  const int64_t max_ctx_len = ctx_len;
  const int64_t max_blocks_per_seq = nbtable.shape[1];
  const float scale = nscale.scalar_f32();

  float *df_q, *df_cache, *df_out;
  xbfloat16_t *dq, *d_cache, *dout;
  int32_t *d_block_table, *d_ctxlen, *d_valid;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_cache), cache_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_cache), cache_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(
      xpu_malloc(reinterpret_cast<void**>(&d_block_table), batch * max_blocks_per_seq * sizeof(int32_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_ctxlen), batch * sizeof(int32_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_valid), batch * sizeof(int32_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_q, nq.as_f32(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_cache, ncache.as_f32(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(
      xpu_memcpy(d_block_table, nbtable.as_i32(), batch * max_blocks_per_seq * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_ctxlen, nctxlen.as_i32(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  std::vector<int32_t> h_valid(batch);
  std::iota(h_valid.begin(), h_valid.end(), 0);
  XPU_CHECK(xpu_memcpy(d_valid, h_valid.data(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, CastToXbf16(ctx, df_q, dq, q_elems));
  ASSERT_EQ(0, CastToXbf16(ctx, df_cache, d_cache, cache_elems));
  XPU_CHECK(xpu_wait(stream));

  {
    XpuTimer timer("XpuPagedMlaAttention<xbfloat16>", stream);
    ASSERT_EQ(0, (XpuPagedMlaAttention<xbfloat16_t, int32_t>(ctx, dout, dq, d_cache, d_block_table, d_ctxlen,
                                                             nctxlen.as_i32(), h_valid.data(), d_valid, batch,
                                                             /*q_seq_len=*/1, num_heads, kv_lora_rank, qk_rope_dim,
                                                             scale, block_size, max_ctx_len, max_blocks_per_seq)));
  }
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, CastFromXbf16(ctx, dout, df_out, out_elems));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(out_elems);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  const float* ref = nout_ref.as_f32();
  int mismatches = 0;
  for (int64_t i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite(h_out[i])) << "NaN/Inf at output[" << i << "]";
    if (!std::isfinite(ref[i])) continue;
    if (std::fabs(h_out[i] - ref[i]) > 2e-2f) {
      if (mismatches < 5) {
        KLLM_LOG_INFO << fmt::format("PagedMla(xbf16) mismatch at [{}]: got={:.5f} ref={:.5f}", i, h_out[i], ref[i]);
      }
      ++mismatches;
    }
  }
  EXPECT_LT(mismatches, out_elems / 20) << "Too many mismatches: " << mismatches << "/" << out_elems;

  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_cache));
  XPU_CHECK(xpu_free(df_out));
  XPU_CHECK(xpu_free(dq));
  XPU_CHECK(xpu_free(d_cache));
  XPU_CHECK(xpu_free(dout));
  XPU_CHECK(xpu_free(d_block_table));
  XPU_CHECK(xpu_free(d_ctxlen));
  XPU_CHECK(xpu_free(d_valid));
}

// ── XpuPagedMlaAttention batch>1 × q_seq_len>1 consistency (isolates verify batch bug) ─────
// The production EAGLE3/MTP target-verify path calls XpuPagedMlaAttention with q_seq_len>1
// (draft_num + 1 query tokens per request) AND batch>1 — but that combination has no other
// test coverage: gen_paged_mla_attention uses q_seq_len=1, and the only q_seq_len=4 baseline
// exercises the FLASH kernel (a different entry), not the paged one. Single-request verify
// (batch=1, q_seq_len=4) is known-good in production; batch>1 produces garbage that only
// surfaces after the two requests' content diverges. This test uses the KNOWN-GOOD batch=1
// path as an ORACLE: a correct attention kernel must produce identical per-sequence output
// whether a sequence is run alone or as one member of a larger batch (batching is pure
// parallelization — it must not change per-sequence numerics). We build two independent
// sequences with DIFFERENT context lengths (so each must index its own context_len /
// block_table), run each alone (batch=1) and both together (batch=2), and assert the batched
// output rows match the standalone rows. A mismatch localizes the bug to per-sequence
// query/KV/block_table segmentation under batch>1 — no PyTorch reference or causal-mask
// assumption required (both runs share whatever causal semantics the kernel implements).
TEST_F(KunlunAttentionKernelTest, PagedMlaAttentionBatchQSeqLenConsistencyXbf16) {
  constexpr int64_t q_seq_len = 4;      // draft_num + 1, as in production verify
  constexpr int64_t num_heads = 8;      // Kimi K2.6 MLA heads/TP (from executor logs)
  constexpr int64_t kv_lora_rank = 512;
  constexpr int64_t qk_rope_dim = 64;
  constexpr int64_t q_head_dim = kv_lora_rank + qk_rope_dim;  // 576
  constexpr int64_t block_size = 4;     // small blocks so each seq spans 2 blocks (multi-block gather)
  constexpr int64_t max_blocks_per_seq = 2;
  constexpr int64_t num_blocks = 4;     // seq0 -> blocks {0,1}, seq1 -> blocks {2,3} (disjoint)
  const float scale = 1.0f / std::sqrt(static_cast<float>(q_head_dim));

  // Per-sequence context lengths differ (6 vs 8) and both cross the block boundary at 4, so a
  // cross-contamination bug (seq1 reading seq0's context_len / block_table) surfaces here.
  const std::vector<int32_t> ctx_seq0 = {6};
  const std::vector<int32_t> ctx_seq1 = {8};
  const int64_t max_ctx_len = 8;

  const int64_t q_rows = 2 * q_seq_len;                       // 8 query rows total, batch-major
  const int64_t q_elems = q_rows * num_heads * q_head_dim;
  const int64_t cache_elems = num_blocks * block_size * q_head_dim;

  // Host random inputs (values ~[-0.2, 0.2], matching gen_paged_mla_attention scale).
  std::mt19937 rng(20260928);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<float> hq(q_elems), hcache(cache_elems);
  for (auto& v : hq) v = dist(rng);
  for (auto& v : hcache) v = dist(rng);

  // Shared device query + kv cache, cast once to xbf16 (the production fast path).
  float *df_q, *df_cache;
  xbfloat16_t *dq, *d_cache;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_cache), cache_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_cache), cache_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_memcpy(df_q, hq.data(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_cache, hcache.data(), cache_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, CastToXbf16(ctx, df_q, dq, q_elems));
  ASSERT_EQ(0, CastToXbf16(ctx, df_cache, d_cache, cache_elems));
  XPU_CHECK(xpu_wait(stream));

  // Run the paged MLA kernel for `batch` sequences whose query starts at q_dev, returning the
  // float output [batch * q_seq_len * num_heads * kv_lora_rank]. Allocates/frees its own
  // per-run buffers; d_cache is shared (each sequence's block_table selects disjoint blocks).
  auto run_paged = [&](const xbfloat16_t* q_dev, int64_t batch, const std::vector<int32_t>& h_ctx,
                       const std::vector<int32_t>& h_btable) -> std::vector<float> {
    const int64_t out_elems = batch * q_seq_len * num_heads * kv_lora_rank;
    xbfloat16_t* d_out = nullptr;
    float* df_out = nullptr;
    int32_t *d_bt = nullptr, *d_cl = nullptr, *d_vl = nullptr;
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_out), out_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_bt), batch * max_blocks_per_seq * sizeof(int32_t), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_cl), batch * sizeof(int32_t), XPU_MEM_MAIN));
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_vl), batch * sizeof(int32_t), XPU_MEM_MAIN));
    XPU_CHECK(xpu_memcpy(d_bt, h_btable.data(), batch * max_blocks_per_seq * sizeof(int32_t), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_memcpy(d_cl, h_ctx.data(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
    std::vector<int32_t> h_valid(batch);
    std::iota(h_valid.begin(), h_valid.end(), 0);
    XPU_CHECK(xpu_memcpy(d_vl, h_valid.data(), batch * sizeof(int32_t), XPU_HOST_TO_DEVICE));
    XPU_CHECK(xpu_wait(stream));

    EXPECT_EQ(0, (XpuPagedMlaAttention<xbfloat16_t, int32_t>(
                     ctx, d_out, q_dev, d_cache, d_bt, d_cl, h_ctx.data(), h_valid.data(), d_vl, batch, q_seq_len,
                     num_heads, kv_lora_rank, qk_rope_dim, scale, block_size, max_ctx_len, max_blocks_per_seq)));
    XPU_CHECK(xpu_wait(stream));

    EXPECT_EQ(0, CastFromXbf16(ctx, d_out, df_out, out_elems));
    XPU_CHECK(xpu_wait(stream));
    std::vector<float> h_out(out_elems);
    XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

    XPU_CHECK(xpu_free(d_out));
    XPU_CHECK(xpu_free(df_out));
    XPU_CHECK(xpu_free(d_bt));
    XPU_CHECK(xpu_free(d_cl));
    XPU_CHECK(xpu_free(d_vl));
    return h_out;
  };

  const xbfloat16_t* q_seq0 = dq;                                    // rows 0..3
  const xbfloat16_t* q_seq1 = dq + q_seq_len * num_heads * q_head_dim;  // rows 4..7

  // Oracle: each sequence run alone (the known-good batch=1 verify path).
  const std::vector<float> out_seq0 = run_paged(q_seq0, /*batch=*/1, ctx_seq0, /*block_table=*/{0, 1});
  const std::vector<float> out_seq1 = run_paged(q_seq1, /*batch=*/1, ctx_seq1, /*block_table=*/{2, 3});
  // Under test: both sequences batched together (the failing batch>1 verify path).
  const std::vector<int32_t> ctx_both = {ctx_seq0[0], ctx_seq1[0]};
  const std::vector<float> out_both = run_paged(dq, /*batch=*/2, ctx_both, /*block_table=*/{0, 1, 2, 3});

  // A correct kernel is batch-invariant: batched rows must equal the standalone rows. xbf16 has
  // ~1e-2 quantization noise, so allow a small per-element tolerance; a segmentation bug pulls
  // the wrong sequence's KV/query and produces order-of-magnitude differences, not 1e-2 noise.
  auto compare = [&](const std::vector<float>& standalone, int64_t row_offset, const char* tag) {
    const int64_t n = static_cast<int64_t>(standalone.size());
    const int64_t base = row_offset * num_heads * kv_lora_rank;
    int mismatches = 0;
    float max_abs_diff = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
      ASSERT_TRUE(std::isfinite(out_both[base + i])) << tag << ": NaN/Inf in batched output at [" << i << "]";
      ASSERT_TRUE(std::isfinite(standalone[i])) << tag << ": NaN/Inf in standalone output at [" << i << "]";
      const float d = std::fabs(out_both[base + i] - standalone[i]);
      max_abs_diff = std::max(max_abs_diff, d);
      if (d > 3e-2f) {
        if (mismatches < 5) {
          KLLM_LOG_INFO << fmt::format("{} mismatch at [{}]: batched={:.5f} standalone={:.5f} diff={:.5f}", tag, i,
                                       out_both[base + i], standalone[i], d);
        }
        ++mismatches;
      }
    }
    KLLM_LOG_INFO << fmt::format("{}: max_abs_diff={:.5f} mismatches={}/{}", tag, max_abs_diff, mismatches, n);
    EXPECT_LT(mismatches, n / 20) << tag
                                  << ": batched (batch=2) output diverges from standalone (batch=1) — "
                                     "per-sequence segmentation bug in XpuPagedMlaAttention at q_seq_len>1 & batch>1";
  };
  compare(out_seq0, /*row_offset=*/0, "seq0 (batched vs standalone)");
  compare(out_seq1, /*row_offset=*/q_seq_len, "seq1 (batched vs standalone)");

  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_cache));
  XPU_CHECK(xpu_free(dq));
  XPU_CHECK(xpu_free(d_cache));
}

// ── XpuFlashMlaAttentionWithLse<xbfloat16_t> (causal, numeric correctness) ──
// Reuses the flash_mla_with_lse_causal baseline. Mirrors the fp16 causal LSE test.

TEST_F(KunlunAttentionKernelTest, FlashMlaAttentionWithLseXbf16Numeric) {
  using namespace test_npy;
  const std::string base = join(BaselinesDir(), "flash_mla_with_lse_causal");

  npy_data_t nq = load_npy(join(base, "q.npy"));
  if (nq.raw.empty()) {
    GTEST_SKIP() << "Baselines not found at " << base << " (baseline generation failed or python3 unavailable)";
  }
  npy_data_t nk = load_npy(join(base, "k.npy"));
  npy_data_t nv = load_npy(join(base, "v.npy"));
  npy_data_t nqlod = load_npy(join(base, "qlod.npy"));
  npy_data_t nkvlod = load_npy(join(base, "kvlod.npy"));
  npy_data_t nout_ref = load_npy(join(base, "output.npy"));
  npy_data_t nlse_ref = load_npy(join(base, "lse.npy"));
  npy_data_t nscale = load_npy(join(base, "scale.npy"));
  ASSERT_FALSE(nout_ref.raw.empty()) << "Failed to load output.npy";

  const int64_t q_elems = nq.numel;
  const int64_t k_elems = nk.numel;
  const int64_t v_elems = nv.numel;
  const int64_t out_elems = nout_ref.numel;
  const int64_t lse_elems = nlse_ref.numel;
  const int64_t qlod_len = nqlod.numel;
  const int64_t kvlod_len = nkvlod.numel;
  const int64_t batch = nqlod.as_i32()[qlod_len - 1] / nqlod.as_i32()[1];
  const int64_t max_seq_q = nqlod.as_i32()[1];
  const int64_t max_seq_kv = nkvlod.as_i32()[1];
  const int64_t head_num = nq.shape[1];
  const int64_t kv_head_num = nk.shape[1];
  const int64_t qk_head_dim = nq.shape[2];
  const int64_t v_head_dim = nv.shape[2];
  const int64_t block_size = 1;
  const float scale = nscale.scalar_f32();
  const float alpha = scale * std::sqrt(static_cast<float>(qk_head_dim));

  float *df_q, *df_k, *df_v, *df_out, *d_lse;
  xbfloat16_t *dq, *dk, *dv, *dout;
  int32_t *d_qlod, *d_kvlod;
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_q), q_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_k), k_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_v), v_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&df_out), out_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_lse), lse_elems * sizeof(float), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dq), q_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dk), k_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dv), v_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&dout), out_elems * sizeof(xbfloat16_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_qlod), qlod_len * sizeof(int32_t), XPU_MEM_MAIN));
  XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(&d_kvlod), kvlod_len * sizeof(int32_t), XPU_MEM_MAIN));

  XPU_CHECK(xpu_memcpy(df_q, nq.as_f32(), q_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k, nk.as_f32(), k_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_v, nv.as_f32(), v_elems * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_qlod, nqlod.as_i32(), qlod_len * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_kvlod, nkvlod.as_i32(), kvlod_len * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, CastToXbf16(ctx, df_q, dq, q_elems));
  ASSERT_EQ(0, CastToXbf16(ctx, df_k, dk, k_elems));
  ASSERT_EQ(0, CastToXbf16(ctx, df_v, dv, v_elems));
  XPU_CHECK(xpu_wait(stream));

  {
    XpuTimer timer("XpuFlashMlaAttentionWithLse<xbfloat16, causal=true>", stream);
    ASSERT_EQ(
        0, (XpuFlashMlaAttentionWithLse<xbfloat16_t, int32_t>(
               ctx, dq, dk, dv, dout, d_lse, /*unpadded_lse=*/true, batch, max_seq_q, max_seq_kv, head_num, kv_head_num,
               qk_head_dim, v_head_dim, /*is_causal=*/true, alpha, nqlod.as_i32(), static_cast<int>(qlod_len),
               nkvlod.as_i32(), static_cast<int>(kvlod_len), block_size, d_qlod, d_kvlod)));
  }
  XPU_CHECK(xpu_wait(stream));

  ASSERT_EQ(0, CastFromXbf16(ctx, dout, df_out, out_elems));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out(out_elems);
  XPU_CHECK(xpu_memcpy(h_out.data(), df_out, out_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  const float* ref_out = nout_ref.as_f32();
  int out_mismatches = 0;
  for (int64_t i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite(h_out[i])) << "output NaN/Inf at [" << i << "]";
    if (!std::isfinite(ref_out[i])) continue;
    if (std::fabs(h_out[i] - ref_out[i]) > 2e-2f) {
      if (out_mismatches < 5) {
        KLLM_LOG_INFO << fmt::format("CausalLSE(xbf16) output mismatch [{}]: got={:.5f} ref={:.5f}", i, h_out[i],
                                     ref_out[i]);
      }
      ++out_mismatches;
    }
  }
  EXPECT_LT(out_mismatches, out_elems / 20) << "Too many output mismatches: " << out_mismatches << "/" << out_elems;

  std::vector<float> h_lse(lse_elems);
  XPU_CHECK(xpu_memcpy(h_lse.data(), d_lse, lse_elems * sizeof(float), XPU_DEVICE_TO_HOST));
  const float* ref_lse = nlse_ref.as_f32();
  int lse_mismatches = 0;
  for (int64_t h = 0; h < head_num; ++h) {
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t s = 0; s < max_seq_q; ++s) {
        int64_t kernel_idx = h * batch * max_seq_q + b * max_seq_q + s;
        int64_t ref_idx = (b * max_seq_q + s) * head_num + h;
        ASSERT_TRUE(std::isfinite(h_lse[kernel_idx])) << "LSE NaN/Inf at [" << kernel_idx << "]";
        if (!std::isfinite(ref_lse[ref_idx])) continue;
        if (std::fabs(h_lse[kernel_idx] - ref_lse[ref_idx]) > 5e-2f) {
          if (lse_mismatches < 5) {
            KLLM_LOG_INFO << fmt::format("CausalLSE(xbf16) lse mismatch h={} b={} s={}: got={:.5f} ref={:.5f}", h, b, s,
                                         h_lse[kernel_idx], ref_lse[ref_idx]);
          }
          ++lse_mismatches;
        }
      }
    }
  }
  EXPECT_LT(lse_mismatches, lse_elems / 20) << "Too many LSE mismatches: " << lse_mismatches << "/" << lse_elems;

  XPU_CHECK(xpu_free(df_q));
  XPU_CHECK(xpu_free(df_k));
  XPU_CHECK(xpu_free(df_v));
  XPU_CHECK(xpu_free(df_out));
  XPU_CHECK(xpu_free(d_lse));
  XPU_CHECK(xpu_free(dq));
  XPU_CHECK(xpu_free(dk));
  XPU_CHECK(xpu_free(dv));
  XPU_CHECK(xpu_free(dout));
  XPU_CHECK(xpu_free(d_qlod));
  XPU_CHECK(xpu_free(d_kvlod));
}

// ── XpuFlashAttentionContext extend (q_seq_len != kv_seq_len) numeric consistency ──────────
// Production EAGLE3 draft_step=0 (right after the previous verify step accepted draft tokens) feeds
// the draft FlashAttentionLayer a batch where q = the (n_accepted+1) NEW tokens while kv = the cached
// prefix (already in the paged draft pool) + those new tokens, i.e. q_seq_len < kv_seq_len ("extend").
// flash_attention_layer.cpp routes this to XpuFlashAttentionContext with block_table set and
// kvlod (full length) != qlod (new length); the kernel derives prefix_len = kvlod[i]-qlod[i] per seq,
// reads the prefix from k_cache/v_cache via block_table (non-causal) and the new k/v from the input
// buffers (causal), fusing the two by online-softmax/LSE. This combination has no other coverage:
// every other flash test keeps kvlod==qlod (pure prefill).
//
// Oracle: the SAME kernel run as a plain causal prefill over the FULL contiguous (prefix ‖ new) K/V
// with kvlod==qlod and no cache/block_table. Attention is position-local — query row r attends keys
// 0..r regardless of whether the prefix lives in a paged cache or inline — so a correct extend must
// produce, for each sequence, new-token outputs identical to the full-prefill output rows at the same
// absolute positions. Two sequences with DIFFERENT prefix/new splits (5+3 and 2+2) force per-seq
// prefix_len / block_table segmentation, so a batch>1 addressing bug yields order-of-magnitude diffs,
// not the ~1e-2 quantization noise this comparison tolerates. Covers both production instantiations
// (float16 and bfloat16).
template <typename T>
void RunFlashAttentionContextExtendConsistency(xdnn::Context* ctx, xpytorch::xpu::api::Context* xpuctx,
                                               XPUStream stream, float tol, const char* dtype_tag) {
  constexpr int64_t H = 4;    // num_heads (draft standard MHA: q heads == kv heads)
  constexpr int64_t KVH = 4;  // num_kv_heads
  constexpr int64_t D = 16;   // head_dim
  constexpr int64_t block_size = 4;
  constexpr int64_t num_blocks = 4;         // seq0 -> blocks {0,1}, seq1 -> block {2}; block 3 unused
  constexpr int64_t max_blocks_per_seq = 2;
  // seq0: prefix=5 new=3 full=8 ; seq1: prefix=2 new=2 full=4 (unequal splits stress segmentation)
  constexpr int64_t P0 = 5, N0 = 3, F0 = 8;
  constexpr int64_t P1 = 2, N1 = 2, F1 = 4;
  constexpr int64_t qrow = H * D;    // floats per query token
  constexpr int64_t kvrow = KVH * D;  // floats per kv token
  constexpr int64_t orow = H * D;    // floats per output token (vo_head_dim == D)

  const int64_t full_tokens = F0 + F1;      // 12
  const int64_t new_tokens = N0 + N1;       // 5
  const int64_t prefix_tokens = P0 + P1;    // 7

  // Full-sequence host inputs (small magnitude, matching the other kernel tests' scale).
  std::mt19937 rng(20260930);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<float> hq_full(full_tokens * qrow), hk_full(full_tokens * kvrow), hv_full(full_tokens * kvrow);
  for (auto& x : hq_full) x = dist(rng);
  for (auto& x : hk_full) x = dist(rng);
  for (auto& x : hv_full) x = dist(rng);

  // Packed-row layout of the full buffer: seq0 rows [0,F0), seq1 rows [F0,F0+F1). Within a seq the
  // first P rows are the prefix, the last N rows are the new tokens.
  auto copy_rows = [](const std::vector<float>& src, int64_t src_row0, int64_t nrows, int64_t rowsz,
                      std::vector<float>& dst, int64_t dst_row0) {
    std::copy(src.begin() + src_row0 * rowsz, src.begin() + (src_row0 + nrows) * rowsz,
              dst.begin() + dst_row0 * rowsz);
  };

  // Extend NEW inputs = concat(seq0 new, seq1 new).
  std::vector<float> hq_new(new_tokens * qrow), hk_new(new_tokens * kvrow), hv_new(new_tokens * kvrow);
  copy_rows(hq_full, P0, N0, qrow, hq_new, 0);
  copy_rows(hk_full, P0, N0, kvrow, hk_new, 0);
  copy_rows(hv_full, P0, N0, kvrow, hv_new, 0);
  copy_rows(hq_full, F0 + P1, N1, qrow, hq_new, N0);
  copy_rows(hk_full, F0 + P1, N1, kvrow, hk_new, N0);
  copy_rows(hv_full, F0 + P1, N1, kvrow, hv_new, N0);

  // Extend PREFIX (written into the paged draft pool ahead of time) = concat(seq0 prefix, seq1 prefix).
  std::vector<float> hk_prefix(prefix_tokens * kvrow), hv_prefix(prefix_tokens * kvrow);
  copy_rows(hk_full, 0, P0, kvrow, hk_prefix, 0);
  copy_rows(hv_full, 0, P0, kvrow, hv_prefix, 0);
  copy_rows(hk_full, F0, P1, kvrow, hk_prefix, P0);
  copy_rows(hv_full, F0, P1, kvrow, hv_prefix, P0);

  // slot_mapping for the prefix write: seq0 -> block0 slots 0..3 + block1 slot 4; seq1 -> block2 slots 8,9.
  std::vector<int32_t> h_slots = {0, 1, 2, 3, 4, 8, 9};
  // Per-seq block table (row-major [batch, max_blocks_per_seq]); seq1 needs only one block (prefix=2).
  std::vector<int32_t> h_block_table = {0, 1, 2, -1};

  // lods. qlod = cumulative NEW-token count; kvlod = cumulative FULL (prefix+new) length.
  std::vector<int32_t> h_qlod_full = {0, static_cast<int32_t>(F0), static_cast<int32_t>(F0 + F1)};  // {0,8,12}
  std::vector<int32_t> h_qlod_new = {0, static_cast<int32_t>(N0), static_cast<int32_t>(N0 + N1)};   // {0,3,5}
  std::vector<int32_t> h_kvlod_new = h_qlod_full;  // {0,8,12} == full length per seq

  const int64_t out_full_elems = full_tokens * orow;
  const int64_t out_new_elems = new_tokens * orow;
  const int64_t cache_elems = num_blocks * block_size * KVH * D;
  const float softmax_scale = 1.0f;  // xfa kernel applies 1/sqrt(head_dim) internally (see prod layer)

  // ── Device buffers ──────────────────────────────────────────────────────────
  float *df_q_full, *df_k_full, *df_v_full, *df_out_full;
  float *df_q_new, *df_k_new, *df_v_new, *df_out_new;
  float *df_k_prefix, *df_v_prefix;
  T *dq_full, *dk_full, *dv_full, *d_out_full;
  T *dq_new, *dk_new, *dv_new, *d_out_new;
  T *dk_prefix, *dv_prefix, *k_cache, *v_cache;
  int32_t *d_slots, *d_block_table, *d_qlod_full, *d_qlod_new, *d_kvlod_new;

  auto malloc_f = [](float** p, int64_t n) {
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(p), n * sizeof(float), XPU_MEM_MAIN));
  };
  auto malloc_t = [](T** p, int64_t n) {
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(p), n * sizeof(T), XPU_MEM_MAIN));
  };
  auto malloc_i = [](int32_t** p, int64_t n) {
    XPU_CHECK(xpu_malloc(reinterpret_cast<void**>(p), n * sizeof(int32_t), XPU_MEM_MAIN));
  };

  malloc_f(&df_q_full, full_tokens * qrow);
  malloc_f(&df_k_full, full_tokens * kvrow);
  malloc_f(&df_v_full, full_tokens * kvrow);
  malloc_f(&df_out_full, out_full_elems);
  malloc_f(&df_q_new, new_tokens * qrow);
  malloc_f(&df_k_new, new_tokens * kvrow);
  malloc_f(&df_v_new, new_tokens * kvrow);
  malloc_f(&df_out_new, out_new_elems);
  malloc_f(&df_k_prefix, prefix_tokens * kvrow);
  malloc_f(&df_v_prefix, prefix_tokens * kvrow);
  malloc_t(&dq_full, full_tokens * qrow);
  malloc_t(&dk_full, full_tokens * kvrow);
  malloc_t(&dv_full, full_tokens * kvrow);
  malloc_t(&d_out_full, out_full_elems);
  malloc_t(&dq_new, new_tokens * qrow);
  malloc_t(&dk_new, new_tokens * kvrow);
  malloc_t(&dv_new, new_tokens * kvrow);
  malloc_t(&d_out_new, out_new_elems);
  malloc_t(&dk_prefix, prefix_tokens * kvrow);
  malloc_t(&dv_prefix, prefix_tokens * kvrow);
  malloc_t(&k_cache, cache_elems);
  malloc_t(&v_cache, cache_elems);
  malloc_i(&d_slots, prefix_tokens);
  malloc_i(&d_block_table, static_cast<int64_t>(h_block_table.size()));
  malloc_i(&d_qlod_full, static_cast<int64_t>(h_qlod_full.size()));
  malloc_i(&d_qlod_new, static_cast<int64_t>(h_qlod_new.size()));
  malloc_i(&d_kvlod_new, static_cast<int64_t>(h_kvlod_new.size()));

  // Upload floats, cast to T.
  XPU_CHECK(xpu_memcpy(df_q_full, hq_full.data(), full_tokens * qrow * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k_full, hk_full.data(), full_tokens * kvrow * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_v_full, hv_full.data(), full_tokens * kvrow * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_q_new, hq_new.data(), new_tokens * qrow * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k_new, hk_new.data(), new_tokens * kvrow * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_v_new, hv_new.data(), new_tokens * kvrow * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_k_prefix, hk_prefix.data(), prefix_tokens * kvrow * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(df_v_prefix, hv_prefix.data(), prefix_tokens * kvrow * sizeof(float), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_slots, h_slots.data(), prefix_tokens * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(
      xpu_memcpy(d_block_table, h_block_table.data(), h_block_table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_qlod_full, h_qlod_full.data(), h_qlod_full.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_qlod_new, h_qlod_new.data(), h_qlod_new.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  XPU_CHECK(xpu_memcpy(d_kvlod_new, h_kvlod_new.data(), h_kvlod_new.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE));
  ASSERT_EQ(0, (XpuCast<float, T>(xpuctx, df_q_full, dq_full, full_tokens * qrow)));
  ASSERT_EQ(0, (XpuCast<float, T>(xpuctx, df_k_full, dk_full, full_tokens * kvrow)));
  ASSERT_EQ(0, (XpuCast<float, T>(xpuctx, df_v_full, dv_full, full_tokens * kvrow)));
  ASSERT_EQ(0, (XpuCast<float, T>(xpuctx, df_q_new, dq_new, new_tokens * qrow)));
  ASSERT_EQ(0, (XpuCast<float, T>(xpuctx, df_k_new, dk_new, new_tokens * kvrow)));
  ASSERT_EQ(0, (XpuCast<float, T>(xpuctx, df_v_new, dv_new, new_tokens * kvrow)));
  ASSERT_EQ(0, (XpuCast<float, T>(xpuctx, df_k_prefix, dk_prefix, prefix_tokens * kvrow)));
  ASSERT_EQ(0, (XpuCast<float, T>(xpuctx, df_v_prefix, dv_prefix, prefix_tokens * kvrow)));
  XPU_CHECK(xpu_wait(stream));

  // Write the prefix K/V into the paged draft pool exactly as production step 4 does.
  ASSERT_EQ(0, (XpuReshapeCachedKV<T>(ctx, dk_prefix, dv_prefix, k_cache, v_cache, d_slots, prefix_tokens, num_blocks,
                                      KVH, D, block_size)));
  XPU_CHECK(xpu_wait(stream));

  // Oracle: plain causal prefill over the full contiguous (prefix ‖ new) K/V (kvlod == qlod, no cache).
  {
    XpuTimer timer(fmt::format("XpuFlashAttentionContext<{}> full-prefill oracle", dtype_tag), stream);
    ASSERT_EQ(0, (XpuFlashAttentionContext<T, T, int32_t>(
                     ctx, dq_full, dk_full, dv_full, /*k_cache=*/nullptr, /*v_cache=*/nullptr, d_out_full,
                     /*batch_num=*/2, /*max_seq_q=*/F0, /*max_seq_kv=*/F0, /*max_seq_cache=*/0, H, KVH, D,
                     /*is_causal=*/true, softmax_scale, h_qlod_full.data(), static_cast<int>(h_qlod_full.size()),
                     h_qlod_full.data(), static_cast<int>(h_qlod_full.size()), /*cachelod=*/nullptr,
                     /*cachelod_len=*/0, /*block_table=*/nullptr, /*block_size=*/-1, /*max_blocks_per_seq=*/-1,
                     /*qlod_device=*/d_qlod_full, /*kvlod_device=*/d_qlod_full)));
  }
  XPU_CHECK(xpu_wait(stream));

  // Under test: extend — q = new tokens, kv = cached prefix (via block_table) + new tokens.
  {
    XpuTimer timer(fmt::format("XpuFlashAttentionContext<{}> extend", dtype_tag), stream);
    ASSERT_EQ(0, (XpuFlashAttentionContext<T, T, int32_t>(
                     ctx, dq_new, dk_new, dv_new, k_cache, v_cache, d_out_new, /*batch_num=*/2, /*max_seq_q=*/N0,
                     /*max_seq_kv=*/F0, /*max_seq_cache=*/0, H, KVH, D, /*is_causal=*/true, softmax_scale,
                     h_qlod_new.data(), static_cast<int>(h_qlod_new.size()), h_kvlod_new.data(),
                     static_cast<int>(h_kvlod_new.size()), /*cachelod=*/nullptr, /*cachelod_len=*/0, d_block_table,
                     block_size, max_blocks_per_seq, /*qlod_device=*/d_qlod_new, /*kvlod_device=*/d_kvlod_new)));
  }
  XPU_CHECK(xpu_wait(stream));

  // Cast outputs back to float, copy to host.
  ASSERT_EQ(0, (XpuCast<T, float>(xpuctx, d_out_full, df_out_full, out_full_elems)));
  ASSERT_EQ(0, (XpuCast<T, float>(xpuctx, d_out_new, df_out_new, out_new_elems)));
  XPU_CHECK(xpu_wait(stream));
  std::vector<float> h_out_full(out_full_elems), h_out_new(out_new_elems);
  XPU_CHECK(xpu_memcpy(h_out_full.data(), df_out_full, out_full_elems * sizeof(float), XPU_DEVICE_TO_HOST));
  XPU_CHECK(xpu_memcpy(h_out_new.data(), df_out_new, out_new_elems * sizeof(float), XPU_DEVICE_TO_HOST));

  // extend row -> oracle row (same absolute position within its sequence).
  const std::vector<std::pair<int64_t, int64_t>> row_map = {
      {0, P0}, {1, P0 + 1}, {2, P0 + 2},           // seq0 new tokens -> full rows 5,6,7
      {3, F0 + P1}, {4, F0 + P1 + 1}};             // seq1 new tokens -> full rows 10,11
  int mismatches = 0;
  float max_abs_diff = 0.0f;
  const int64_t n = static_cast<int64_t>(row_map.size()) * orow;
  for (const auto& [ext_row, ora_row] : row_map) {
    for (int64_t c = 0; c < orow; ++c) {
      const float a = h_out_new[ext_row * orow + c];
      const float b = h_out_full[ora_row * orow + c];
      ASSERT_TRUE(std::isfinite(a)) << dtype_tag << ": NaN/Inf in extend output row " << ext_row << " col " << c;
      ASSERT_TRUE(std::isfinite(b)) << dtype_tag << ": NaN/Inf in oracle output row " << ora_row << " col " << c;
      const float d = std::fabs(a - b);
      max_abs_diff = std::max(max_abs_diff, d);
      if (d > tol) {
        if (mismatches < 5) {
          KLLM_LOG_INFO << fmt::format("{} extend mismatch ext_row={} ora_row={} col={}: extend={:.5f} oracle={:.5f} "
                                       "diff={:.5f}",
                                       dtype_tag, ext_row, ora_row, c, a, b, d);
        }
        ++mismatches;
      }
    }
  }
  KLLM_LOG_INFO << fmt::format("FlashAttentionContext extend<{}>: max_abs_diff={:.5f} mismatches={}/{}", dtype_tag,
                               max_abs_diff, mismatches, n);
  EXPECT_LT(mismatches, n / 20) << dtype_tag
                                << ": extend (q_seq_len!=kv_seq_len, cached prefix via block_table) diverges from the "
                                   "full-prefill oracle — per-seq prefix_len/block_table segmentation bug in "
                                   "XpuFlashAttentionContext extend mode";

  XPU_CHECK(xpu_free(df_q_full));
  XPU_CHECK(xpu_free(df_k_full));
  XPU_CHECK(xpu_free(df_v_full));
  XPU_CHECK(xpu_free(df_out_full));
  XPU_CHECK(xpu_free(df_q_new));
  XPU_CHECK(xpu_free(df_k_new));
  XPU_CHECK(xpu_free(df_v_new));
  XPU_CHECK(xpu_free(df_out_new));
  XPU_CHECK(xpu_free(df_k_prefix));
  XPU_CHECK(xpu_free(df_v_prefix));
  XPU_CHECK(xpu_free(dq_full));
  XPU_CHECK(xpu_free(dk_full));
  XPU_CHECK(xpu_free(dv_full));
  XPU_CHECK(xpu_free(d_out_full));
  XPU_CHECK(xpu_free(dq_new));
  XPU_CHECK(xpu_free(dk_new));
  XPU_CHECK(xpu_free(dv_new));
  XPU_CHECK(xpu_free(d_out_new));
  XPU_CHECK(xpu_free(dk_prefix));
  XPU_CHECK(xpu_free(dv_prefix));
  XPU_CHECK(xpu_free(k_cache));
  XPU_CHECK(xpu_free(v_cache));
  XPU_CHECK(xpu_free(d_slots));
  XPU_CHECK(xpu_free(d_block_table));
  XPU_CHECK(xpu_free(d_qlod_full));
  XPU_CHECK(xpu_free(d_qlod_new));
  XPU_CHECK(xpu_free(d_kvlod_new));
}

TEST_F(KunlunAttentionKernelTest, FlashAttentionContextExtendFp16Consistency) {
  RunFlashAttentionContextExtendConsistency<float16>(ctx, xpuctx, stream, /*tol=*/2e-2f, "fp16");
}

TEST_F(KunlunAttentionKernelTest, FlashAttentionContextExtendBf16Consistency) {
  RunFlashAttentionContextExtendConsistency<bfloat16>(ctx, xpuctx, stream, /*tol=*/5e-2f, "bf16");
}

#endif  // ENABLE_KUNLUN

}  // namespace ksana_llm
