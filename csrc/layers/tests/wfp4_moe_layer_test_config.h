/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#pragma once

// FP4 MoE test — configuration types and constants: backend enum/spec type,
// model configs, token sizes, benchmark iteration constants, and shared
// derived-dimension helpers.
//
// Backend metadata table (MasterBackendSpecs) and FP4_BACKENDS env parsing
// (ParseRequestedBackends) live in common.h — they are runtime selection
// logic used only by the driver, not configuration.
//
// Expected to be included after the layer/kernel/torch headers from
// wfp4_moe_layer_test.cpp's ENABLE_CUDA block (uses
// llm_kernels::nvidia::humming::KernelMeta in BackendSpec).

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <vector>

namespace ksana_llm {

// ===========================================================================
// Backend enum
// ===========================================================================
#if (defined(HAS_SM120) || defined(HAS_SM120A))
enum class Fp4Backend {
  kTriton = 0,
  kMarlin = 1,
  kHummingW4A16 = 2,
  kHummingW4A8 = 3,
  kHummingW4A4 = 4,
  kHummingFusedW4A4 = 5
};
#else
enum class Fp4Backend { kTriton = 0, kMarlin = 1, kHummingW4A16 = 2, kHummingW4A8 = 3 };
#endif

// ===========================================================================
// Backend descriptor — single source of truth for backend metadata.
// Drives the run loop, all print tables, and accuracy verification.
// ===========================================================================
struct BackendSpec {
  Fp4Backend backend;
  const char* name;      // display name for table headers
  const char* env_name;  // canonical name for FP4_BACKENDS matching
  const char* alias;     // short alias for FP4_BACKENDS matching (may be null)
  float cos_threshold;   // accuracy cosine-similarity threshold
  bool is_humming;       // true for humming-only tables
  bool needs_fp8_ref;    // true for W4A8 (selects FP8 GPU reference)
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  bool needs_fp4_ref;    // true for W4A4 (selects FP4 GPU reference)
#endif
};

// ===========================================================================
// Model type — identifies which family of model a config targets.
// Each type fixes the model-level dimensions (hidden/inter/experts/topk) and
// the scoring function, so per-config instances only need to specify the
// parallelism strategy (tp_size / expert_para_size).
// ===========================================================================
enum class ModelType { kV4Flash = 0, kV41 = 1, kV41Dspark = 2 };

struct ModelSpec {
  ModelType type;
  const char* name;  // short tag used in config names
  size_t hidden_size;
  size_t inter_size;
  size_t num_experts;
  size_t topk;
  const char* scoring_func;     // "sqrtsoftplus" for both DeepSeek families
  float swiglu_limit;           // SwiGLU clamp limit
  float routed_scaling_factor;  // routing weight scale
  bool use_e_score_correction_bias;
};

// Fixed model-level parameters for each model family.
inline const ModelSpec& GetModelSpec(ModelType type) {
  static const ModelSpec kSpecs[] = {
      // V4 Flash: DSv4 flash model — sqrtsoftplus scoring + SwiGLU (limit=10).
      {ModelType::kV4Flash, "v4flash", 4096, 2048, 256, 6, "sqrtsoftplus", 10.0f, 1.5f, false},
      // V4.1: match the checkpoint text_config in deepseek_v41_config_parser_test.cpp.
      // Unlike V4, V4.1 adds correction bias before selecting the top-k experts.
      {ModelType::kV41, "v41", 5120, 2304, 384, 6, "sqrtsoftplus", 10.0f, 1.5f, true},
      {ModelType::kV41Dspark, "v41_dspark", 5120, 2304, 128, 3, "sqrtsoftplus", 10.0f, 1.5f, true},
  };
  return kSpecs[static_cast<size_t>(type)];
}

// ===========================================================================
// Model configuration
// ===========================================================================
struct Fp4MoeTestConfig {
  std::string name;
  ModelType model_type;  // fixes hidden/inter/experts/topk/scoring
  size_t tp_size;
  size_t expert_para_size;

  // Accessors delegating to the fixed ModelSpec.
  const ModelSpec& spec() const { return GetModelSpec(model_type); }
  size_t hidden_size() const { return spec().hidden_size; }
  size_t inter_size() const { return spec().inter_size; }
  size_t num_experts() const { return spec().num_experts; }
  size_t topk() const { return spec().topk; }
  const char* scoring_func() const { return spec().scoring_func; }
  float swiglu_limit() const { return spec().swiglu_limit; }
  float routed_scaling_factor() const { return spec().routed_scaling_factor; }
  bool use_e_score_correction_bias() const { return spec().use_e_score_correction_bias; }
};

static const Fp4MoeTestConfig kV4FlashTP4 = {"v4flash_TP4", ModelType::kV4Flash, 4, 1};
static const Fp4MoeTestConfig kV4FlashEP4 = {"v4flash_EP4", ModelType::kV4Flash, 1, 4};
static const Fp4MoeTestConfig kV41TP4 = {"v41_TP4", ModelType::kV41, 4, 1};
static const Fp4MoeTestConfig kV41DsparkTP4 = {"v41_dspark_TP4", ModelType::kV41Dspark, 4, 1};
static const Fp4MoeTestConfig kV41EP4 = {"v41_EP4", ModelType::kV41, 1, 4};
static const Fp4MoeTestConfig kV41EP8 = {"v41_EP8", ModelType::kV41, 1, 8};

// ===========================================================================
// Token sizes for benchmarking
// NOTE(jinxcwu) 可以多加一点做完整的性能测试覆盖，目前为了节省测试时间设置的比较小
//
// Two preset sets coexist: kTokenSizesFast (CI/quick) and kTokenSizesFull
// (complete coverage).  Select at runtime via TEST_TOKEN_RANGE env var:
//   unset or "fast" → kTokenSizesFast (default)
//   "full"          → kTokenSizesFull
//   "32" / "32,16384" / "1-64" → explicit subset or inclusive range
// ===========================================================================
static const std::vector<size_t> kTokenSizesFast = {1, 4, 16};
static const std::vector<size_t> kTokenSizesFull = {1,   2,   4,    8,    16,   32,   64,    128,
                                                    256, 512, 1024, 2048, 4096, 8192, 16384, 32768};

// Host-only helper (not SM120-specific): allows TEST_TOKEN_RANGE sweeps on H20/SM90 too;
// only GetDtypePeakTFLOPS below remains guarded by HAS_SM120/HAS_SM120A.
namespace test_internal {
// Parse TEST_TOKEN_RANGE as a comma-separated list of integers or inclusive
// start-end ranges (e.g. "1-64" or "32,16384"). Returns an empty vector
// unless every entry parses cleanly with 1 <= v <= kTokenSizesFull.back().
inline std::vector<size_t> ParseExplicitTokenRange() {
  std::vector<size_t> sizes;
  const char* env = std::getenv("TEST_TOKEN_RANGE");
  if (env == nullptr) return sizes;
  std::string s(env);
  if (s.empty() || s == "fast" || s == "full") return sizes;
  auto parse_pos_int = [](const std::string& tok, size_t& out) -> bool {
    if (tok.empty() || tok.find_first_not_of("0123456789") != std::string::npos) return false;
    size_t v = static_cast<size_t>(std::strtoull(tok.c_str(), nullptr, 10));
    if (v == 0 || v > kTokenSizesFull.back()) return false;
    out = v;
    return true;
  };
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    std::string tok = s.substr(pos, (comma == std::string::npos ? s.size() : comma) - pos);
    pos = (comma == std::string::npos) ? s.size() : comma + 1;
    size_t dash = tok.find('-');
    if (dash != std::string::npos) {
      size_t lo = 0, hi = 0;
      if (!parse_pos_int(tok.substr(0, dash), lo) || !parse_pos_int(tok.substr(dash + 1), hi) || lo > hi) return {};
      for (size_t v = lo; v <= hi; ++v) sizes.push_back(v);
    } else {
      size_t v = 0;
      if (!parse_pos_int(tok, v)) return {};
      sizes.push_back(v);
    }
  }
  return sizes;
}
}  // namespace test_internal

inline const std::vector<size_t>& GetTokenSizes() {
  // Explicit subset/range list (dense small-M sweeps or ncu calibration). Note:
  // inputs are pre-generated for max_ntok = sizes.back() (seed 888), and
  // gate_full is generated after hs_full, so its Philox offset — and therefore
  // the exact routing — depends on max_ntok. Explicit runs are internally
  // self-consistent (model + layer see the same gate), though exact routing
  // may differ from a full-range run.
  static const std::vector<size_t> kExplicit = test_internal::ParseExplicitTokenRange();
  if (!kExplicit.empty()) return kExplicit;
  if (const char* env = std::getenv("TEST_TOKEN_RANGE"); env != nullptr && std::string(env) == "full") {
    return kTokenSizesFull;
  }
  return kTokenSizesFast;
}

#if (defined(HAS_SM120) || defined(HAS_SM120A))
// ===========================================================================
// Peak dense-GEMM TFLOPS per compute dtype on the target device (PRO5000,
// sm120a, 110 SM). Used by the cost-model sanity checks (Real TFLOPS must not
// exceed the dtype peak). BF16 (HMMA) = 258; FP8 (QMMA e4m3) = 2× BF16 = 516;
// FP4 (MXF4 block-scaled) = 2× FP8 = 1032. Empirically anchored: the W4A16
// GEMM1 at M=32768 measures ~257–258.6 TFLOPS (≈100% of 258) once the cost
// model's padded-row count matches the kernel's real tile schedule.
// ===========================================================================
inline double GetDtypePeakTFLOPS(Fp4Backend backend) {
  if (backend == Fp4Backend::kHummingW4A8) return 516.0;
  if (backend == Fp4Backend::kHummingW4A4 || backend == Fp4Backend::kHummingFusedW4A4) return 1032.0;
  return 258.0;  // marlin, humming_w4a16 (BF16 HMMA)
}
#endif

static constexpr int kWarmupIters = 20;
static constexpr int kBenchIters = 50;

// ===========================================================================
// Derived dimensions
// ===========================================================================
inline size_t ComputeMoeTp(const Fp4MoeTestConfig& cfg) {
  return std::max(size_t(1), cfg.tp_size / cfg.expert_para_size);
}
inline size_t ComputeInterPerRank(const Fp4MoeTestConfig& cfg) {
  size_t moe_tp = ComputeMoeTp(cfg);
  return (cfg.inter_size() + moe_tp - 1) / moe_tp;
}
inline size_t ComputeExpertsPerRank(const Fp4MoeTestConfig& cfg) {
  return (cfg.num_experts() + cfg.expert_para_size - 1) / cfg.expert_para_size;
}

}  // namespace ksana_llm
