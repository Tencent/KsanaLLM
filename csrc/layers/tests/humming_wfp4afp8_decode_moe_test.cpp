/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <vector>

#include "layers/humming_fused_wfp4afp8_moe_layer.h"
#include "layers/layer_test_base.h"
#include "layers/moe_perf_stats.h"

#ifdef ENABLE_CUDA
#  include <cuda_bf16.h>
#  include <cuda_fp16.h>
#  include <torch/torch.h>

#  include "configure/schedule_config_parser.h"
#  include "csrc/kernels/nvidia/moe/fp8_to_mxfp4_quant/fp8_to_mxfp4_quant.h"
#  include "csrc/kernels/nvidia/moe/humming_fp4_moe_ops/humming_fp4_moe_ops.h"
#  include "csrc/kernels/nvidia/moe/humming_wfp4afp8_decode_moe/humming_wfp4afp8_decode_moe.h"
#  include "csrc/kernels/nvidia/moe_utils/moe_utils.h"
#  include "csrc/kernels/nvidia/others/humming/preprocess/humming_preprocess.h"
#  include "csrc/kernels/nvidia/others/sglang/main/marlin_moe_wna16/marlin_moe_wna16_preprocess.h"
#  include "csrc/utils/nvidia/workspace.h"
#  include "device/nvidia/cuda_utils.h"
#  include "layers/base_moe_layer.h"
#  include "layers/humming_fused_wfp4a16_moe_layer.h"
#  include "layers/humming_fused_wfp4a4_moe_layer.h"
#  include "layers/humming_grouped_wfp4a4_moe_layer.h"
#  include "layers/marlin_fused_wfp4a16_moe_layer.h"
#  include "layers/moe_layer.h"
#  include "layers/moe_layer_factory.h"
#  include "utils/tensor.h"
#  include "wfp4_moe_layer_test_common.h"
#  include "wfp4_moe_layer_test_config.h"
#  include "wfp4_moe_layer_test_perf.h"
#  include "wfp4_moe_layer_test_ref.h"

namespace ksana_llm {
using namespace llm_kernels::nvidia::moe;
namespace {

static const Fp4MoeTestConfig kDsparkCfg = {"v41_dspark", ModelType::kV41Dspark, 1, 1};

float ComputeCosineSimF32(const torch::Tensor& a, const torch::Tensor& b) {
  auto af = a.reshape({-1}).to(torch::kFloat64);
  auto bf = b.reshape({-1}).to(torch::kFloat64);
  double denom = af.norm().item<double>() * bf.norm().item<double>();
  if (denom == 0.0) {
    return (af.norm().item<double>() == 0.0 && bf.norm().item<double>() == 0.0) ? 1.0f : 0.0f;
  }
  return static_cast<float>(torch::dot(af, bf).item<double>() / denom);
}

// Standalone reference via baseline Humming W4A8 kernels vs Decode launcher for arbitrary routing
void RunDirectKernelComparison(std::shared_ptr<Context> context, RuntimeConfig runtime_config,
                                 const Fp4MoeTestConfig& cfg, int32_t m, const std::vector<int32_t>& host_topk_ids,
                                 const std::vector<float>& host_topk_weights, float swiglu_limit,
                                 bool expect_all_zero) {
  if (context->device->ext->GetComputeCapacity() < 89) {
    GTEST_SKIP() << "Requires SM89+ FP8 tensor cores";
  }
  cudaStream_t stream = GetStream(context);
  torch::manual_seed(2026 + m);
  torch::cuda::manual_seed(2026 + m);

  auto base = GenerateBaseWeights(cfg, 119, 123);
  ProcessedWeights pw = ProcessWeightsHummingW4A8(base, cfg, stream);
  const size_t E = ComputeExpertsPerRank(cfg);
  const size_t N = ComputeInterPerRank(cfg);
  const size_t K = cfg.hidden_size();
  const size_t topk = cfg.topk();

  auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto f32 = bf16.dtype(torch::kFloat32);
  auto i32 = bf16.dtype(torch::kInt32);
  auto u8 = bf16.dtype(torch::kUInt8);

  torch::Tensor hs = torch::randn({m, static_cast<int64_t>(K)}, bf16);
  torch::Tensor topk_ids_dev =
      torch::from_blob(const_cast<int32_t*>(host_topk_ids.data()), {static_cast<int64_t>(host_topk_ids.size())},
                       torch::TensorOptions().dtype(torch::kInt32))
          .to(i32);
  torch::Tensor topk_weights_dev =
      torch::from_blob(const_cast<float*>(host_topk_weights.data()), {static_cast<int64_t>(host_topk_weights.size())},
                       torch::TensorOptions().dtype(torch::kFloat32))
          .to(f32);

  // Decode output
  torch::Tensor out_decode = torch::full({m, static_cast<int64_t>(K)}, -77.0f, bf16);
  const size_t scratch_bytes = std::max<size_t>(GetDecodeMoeMinScratchBytes(N, topk), 32ULL * 1024 * 1024);
  torch::Tensor scratch = torch::empty({static_cast<int64_t>(scratch_bytes)}, u8);
  torch::Tensor fp8_act = torch::empty({std::max<int64_t>(m * K, m * topk * N)}, u8);
  torch::Tensor fp8_scale = torch::empty({static_cast<int64_t>(m * topk)}, f32);

  DecodeMoeLaunchParams<__nv_bfloat16> dp;
  dp.hidden_states = reinterpret_cast<const __nv_bfloat16*>(hs.data_ptr());
  dp.output = reinterpret_cast<__nv_bfloat16*>(out_decode.data_ptr());
  dp.topk_ids = topk_ids_dev.data_ptr<int32_t>();
  dp.topk_weights = topk_weights_dev.data_ptr<float>();
  dp.w1 = pw.w1.GetPtr<void>();
  dp.w2 = pw.w2.GetPtr<void>();
  dp.w1_scales = pw.w1_scales.GetPtr<void>();
  dp.w2_scales = pw.w2_scales.GetPtr<void>();
  dp.w1_global_scale = pw.w1_global_scale.GetPtr<float>();
  dp.w2_global_scale = pw.w2_global_scale.GetPtr<float>();
  dp.total_tokens = m;
  dp.hidden_size = static_cast<int32_t>(K);
  dp.inter_size = static_cast<int32_t>(N);
  dp.num_experts = static_cast<int32_t>(E);
  dp.topk = static_cast<int32_t>(topk);
  dp.sm_count = context->device->ext->GetSmCount();
  dp.swiglu_limit = swiglu_limit;
  dp.scratch_base = scratch.data_ptr();
  dp.scratch_bytes = scratch_bytes;
  dp.fp8_activation = fp8_act.data_ptr();
  dp.fp8_scales = fp8_scale.data_ptr<float>();

  LaunchHummingWfp4Afp8DecodeMoe<__nv_bfloat16>(dp, stream);

  // Reference via GPU dequantized W4A8 reference with explicit routing
  if (expect_all_zero) {
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_TRUE(out_decode.eq(0).all().item<bool>());
    return;
  }

  auto w1_f32 = DequantFp4WeightGpu(base.w1, base.w1_scales, E, 2 * N, K);
  auto w2_f32 = DequantFp4WeightGpu(base.w2, base.w2_scales, E, K, N);

  // Exact per-token reference using explicit host_topk_ids & host_topk_weights
  auto out_ref = torch::zeros({m, static_cast<int64_t>(K)}, f32);
  auto hs_f32 = hs.to(torch::kFloat32);
  for (int32_t tok = 0; tok < m; ++tok) {
    auto acc = torch::zeros({static_cast<int64_t>(K)}, f32);
    for (size_t k = 0; k < topk; ++k) {
      int32_t eid = host_topk_ids[tok * topk + k];
      if (eid < 0 || eid >= static_cast<int32_t>(E)) continue;
      float wt = host_topk_weights[tok * topk + k];
      auto g_u = torch::matmul(hs_f32[tok], w1_f32[eid].t());
      auto gate = g_u.slice(0, 0, N);
      auto up = g_u.slice(0, N, 2 * N);
      if (swiglu_limit > 0.0f) {
        gate = torch::clamp_max(gate, swiglu_limit);
        up = torch::clamp(up, -swiglu_limit, swiglu_limit);
      }
      auto mid = (gate * torch::sigmoid(gate)) * up;
      auto d = torch::matmul(mid, w2_f32[eid].t());
      acc = acc + wt * d;
    }
    out_ref[tok] = acc;
  }

  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  auto out_f32 = out_decode.to(torch::kFloat32);
  EXPECT_TRUE(out_f32.isfinite().all().item<bool>());

  // Verify any row where all topk_ids < 0 is strictly 0.0
  for (int32_t tok = 0; tok < m; ++tok) {
    bool any_hit = false;
    for (size_t k = 0; k < topk; ++k) {
      int32_t eid = host_topk_ids[tok * topk + k];
      if (eid >= 0 && eid < static_cast<int32_t>(E)) any_hit = true;
    }
    if (!any_hit) {
      EXPECT_TRUE(out_f32[tok].eq(0).all().item<bool>()) << "zero-hit row tok=" << tok;
    }
  }

  float cos_sim = ComputeCosineSimF32(out_f32, out_ref);
  EXPECT_GT(cos_sim, 0.99f) << "cfg=" << cfg.name << " M=" << m << " cos_sim=" << cos_sim;
}

TEST_F(LayerTest, DirectDecodeKernelUniformPartialZeroHitAndHotspot) {
  if (context_->device->ext->GetComputeCapacity() < 89) GTEST_SKIP() << "Requires SM89+";

  // 1. V4Flash_TP4 skewed & partial-tile lengths (M=7, 17, 33) + swiglu_limit=10
  for (int32_t m : {1, 7, 17, 33}) {
    const size_t E = ComputeExpertsPerRank(kV4FlashTP4);
    const size_t topk = kV4FlashTP4.topk();
    std::vector<int32_t> ids(m * topk);
    std::vector<float> wts(m * topk, 1.0f / topk);
    for (int i = 0; i < m * static_cast<int32_t>(topk); ++i) {
      // Skew 60% of tokens to expert 0 to force multiple tiles per expert (t > 16 / 32)
      ids[i] = (i % 5 < 3) ? 0 : ((i * 17 + 3) % static_cast<int>(E));
    }
    RunDirectKernelComparison(context_, runtime_config, kV4FlashTP4, m, ids, wts, 10.0f, false);
  }

  // 2. Single-expert hotspot (all tokens hit expert 0 across M=64, topk=6 -> 384 rows in expert 0)
  {
    const int32_t m = 64;
    const size_t topk = kV4FlashTP4.topk();
    std::vector<int32_t> ids(m * topk, 0);
    std::vector<float> wts(m * topk, 0.25f);
    RunDirectKernelComparison(context_, runtime_config, kV4FlashTP4, m, ids, wts, 10.0f, false);
  }

  // 3. EP mixed -1, zero-hit row (tok 0 & tok 3), and last local expert (E_local - 1)
  {
    const int32_t m = 8;
    const size_t E = ComputeExpertsPerRank(kV41EP4);
    const size_t topk = kV41EP4.topk();
    std::vector<int32_t> ids(m * topk, -1);
    std::vector<float> wts(m * topk, 0.5f);
    for (int tok = 0; tok < m; ++tok) {
      if (tok == 0 || tok == 3) continue;  // all -1
      ids[tok * topk + 0] = 0;
      ids[tok * topk + 1] = static_cast<int32_t>(E - 1);
      ids[tok * topk + 2] = (tok * 7) % static_cast<int>(E);
    }
    RunDirectKernelComparison(context_, runtime_config, kV41EP4, m, ids, wts, 10.0f, false);
  }

  // 4. All pairs dropped (-1) across all rows -> num_active_pairs == 0 -> all output == 0
  {
    const int32_t m = 5;
    std::vector<int32_t> ids(m * kV41EP4.topk(), -1);
    std::vector<float> wts(m * kV41EP4.topk(), 1.0f);
    RunDirectKernelComparison(context_, runtime_config, kV41EP4, m, ids, wts, 10.0f, true);
  }

  // 5. DSpark (topk=3) + unlimited SwiGLU (swiglu_limit == 0)
  {
    const int32_t m = 12;
    const size_t E = ComputeExpertsPerRank(kDsparkCfg);
    const size_t topk = kDsparkCfg.topk();
    std::vector<int32_t> ids(m * topk);
    std::vector<float> wts(m * topk, 1.0f / 3.0f);
    for (int i = 0; i < m * static_cast<int32_t>(topk); ++i) {
      ids[i] = (i * 13) % static_cast<int>(E);
    }
    RunDirectKernelComparison(context_, runtime_config, kDsparkCfg, m, ids, wts, 0.0f, false);
  }

  // 6. V41_TP4 and V41_Dspark_TP4 (inter_size=576, K2%64==0, K2%128!=0) on SM90
  if (context_->device->ext->GetComputeCapacity() == 90) {
    for (const auto& cfg : {kV41TP4, kV41DsparkTP4}) {
      const size_t E = ComputeExpertsPerRank(cfg);
      const size_t topk = cfg.topk();
      for (int32_t m : {1, 7, 16, 42}) {
        std::vector<int32_t> ids(m * topk);
        std::vector<float> wts(m * topk, 1.0f / topk);
        for (int i = 0; i < m * static_cast<int32_t>(topk); ++i) {
          ids[i] = (i % 5 < 3) ? 0 : ((i * 17 + 3) % static_cast<int>(E));
        }
        RunDirectKernelComparison(context_, runtime_config, cfg, m, ids, wts, 10.0f, false);
      }
    }
  }
}

TEST_F(LayerTest, LayerDecodeVsBaselineAndCrossoverBoundary) {
  if (context_->device->ext->GetComputeCapacity() < 89) GTEST_SKIP() << "Requires SM89+";

  setenv("FP4_COMPILE_EXTEND", "0", 0);
  setenv("QUANT_PROFILE", "6", 0);

  std::vector<Fp4MoeTestConfig> cfgs = {kV4FlashTP4, kV41EP4};
  if (context_->device->ext->GetComputeCapacity() == 90) {
    cfgs.push_back(kV41TP4);
    cfgs.push_back(kV41DsparkTP4);
  }

  for (const auto& cfg : cfgs) {
    SCOPED_TRACE(cfg.name);
    constexpr size_t kMaxTok = 260;
    auto params = BuildMoeParams(cfg, kMaxTok);

    // Verify default RuntimeConfig (decode_fast_moe=off) disables fast decode path cleanly.
    {
      RuntimeConfig rc_default = runtime_config;
      rc_default.inter_data_type = TYPE_BF16;
      rc_default.parallel_basic_config.expert_parallel_size = cfg.expert_para_size;
      rc_default.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
      auto default_base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc_default, context_, 0);
      auto* default_layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(default_base.get());
      EXPECT_EQ(default_layer->decode_max_m_, 0);
    }

    RuntimeConfig rc = runtime_config;
    rc.inter_data_type = TYPE_BF16;
    rc.parallel_basic_config.expert_parallel_size = cfg.expert_para_size;
    rc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
    rc.decode_fast_moe_max_tokens = -1;

    auto layer_base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc, context_, 0);
    auto* layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(layer_base.get());

    // Verify auto-calibration ran cleanly
    int32_t cal_max_m = layer->decode_max_m_;
    EXPECT_GE(cal_max_m, 0);
    EXPECT_LE(cal_max_m, kDecodeMoeMaxTokens);
    KLLM_LOG_INFO << fmt::format("Test {} auto-calibrated decode_max_m={}", cfg.name, cal_max_m);

    cudaStream_t stream = GetStream(context_);
    torch::manual_seed(777);
    torch::cuda::manual_seed(777);
    auto base = GenerateBaseWeights(cfg, 119, 123);
    auto pw = ProcessWeightsHummingW4A8(base, cfg, stream);
    auto inputs = SetupPersistentInputs(pw, Fp4Backend::kHummingW4A8, stream);

    const size_t K = cfg.hidden_size();
    const size_t E = cfg.num_experts();
    auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
    auto f32 = bf16.dtype(torch::kFloat32);
    torch::Tensor hs = torch::randn({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(K)}, bf16);
    torch::Tensor gate = torch::randn({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(E)}, bf16);
    torch::Tensor e_bias;
    Tensor e_bias_t;
    if (cfg.use_e_score_correction_bias()) {
      e_bias = torch::randn({static_cast<int64_t>(E)}, f32);
      e_bias_t = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {E}, e_bias.data_ptr());
    }

    std::vector<size_t> test_ms = {0, 1, 7, 16, 17, 64, 128};
    if (cal_max_m > 1 && cal_max_m < 256) {
      test_ms.push_back(static_cast<size_t>(cal_max_m - 1));
      test_ms.push_back(static_cast<size_t>(cal_max_m));
      test_ms.push_back(static_cast<size_t>(cal_max_m + 1));
    }

    for (size_t m : test_ms) {
      SCOPED_TRACE(fmt::format("M={}", m));
      Tensor h_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K}, hs.data_ptr());
      Tensor g_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, E}, gate.data_ptr());
      Tensor out_dec(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K});
      Tensor out_hum(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K});
      Tensor eplb, ws;

      // Force Decode for <= 256 vs Humming Baseline (0)
      layer->decode_max_m_ = 256;
      layer->decode_max_m_overridden_ = true;
      ASSERT_TRUE(layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &out_dec, &ws,
                                 e_bias.defined() ? &e_bias_t : nullptr)
                      .OK());

      layer->decode_max_m_ = 0;
      layer->decode_max_m_overridden_ = true;
      ASSERT_TRUE(layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &out_hum, &ws,
                                 e_bias.defined() ? &e_bias_t : nullptr)
                      .OK());

      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      if (m == 0) {
        EXPECT_EQ(out_dec.shape[0], 0u);
        continue;
      }

      auto dec_f32 = torch::from_blob(out_dec.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(K)}, bf16)
                         .to(torch::kFloat32);
      auto hum_f32 = torch::from_blob(out_hum.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(K)}, bf16)
                         .to(torch::kFloat32);
      float cos_vs_baseline = ComputeCosineSimF32(dec_f32, hum_f32);
      EXPECT_GT(cos_vs_baseline, 0.995f) << cfg.name << " M=" << m << " cos_vs_baseline=" << cos_vs_baseline;
    }

    // Verify M=1 hits Decode path (last_gemm1_meta == nullptr) when decode_max_m > 0
    if (cal_max_m >= 1) {
      layer->decode_max_m_ = cal_max_m;
      layer->decode_max_m_overridden_ = true;
      MoePerfStats stats;
      layer->SetPerfStats(&stats);
      Tensor h1(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, K}, hs.data_ptr());
      Tensor g1(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, E}, gate.data_ptr());
      Tensor out1(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, K});
      Tensor eplb, ws;
      ASSERT_TRUE(layer->Forward(&h1, &g1, &inputs[2], &inputs[3], &eplb, &out1, &ws,
                                 e_bias.defined() ? &e_bias_t : nullptr)
                      .OK());
      EXPECT_EQ(stats.last_gemm1_meta, nullptr);
      EXPECT_EQ(stats.last_gemm2_meta, nullptr);
      layer->SetPerfStats(nullptr);
    }
  }
}

TEST_F(LayerTest, FusedGateLargeTokenRangeAndMulSumResidualFusion) {
  if (context_->device->ext->GetComputeCapacity() != 90) GTEST_SKIP() << "Requires SM90 for MulSum fusion";

  setenv("FP4_COMPILE_EXTEND", "0", 0);
  setenv("QUANT_PROFILE", "6", 0);

  const Fp4MoeTestConfig& cfg = kV41TP4;
  constexpr size_t kMaxTok = 160;
  auto params = BuildMoeParams(cfg, kMaxTok);

  RuntimeConfig rc = runtime_config;
  rc.inter_data_type = TYPE_BF16;
  rc.parallel_basic_config.expert_parallel_size = 1;
  rc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
  rc.decode_fast_moe_max_tokens = kDecodeMoeMaxTokens;
  rc.enable_decode_moe_residual_fusion = true;

  auto layer_base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc, context_, 0);
  auto* layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(layer_base.get());
  layer->decode_max_m_ = kDecodeMoeMaxTokens;
  layer->decode_max_m_overridden_ = true;

  cudaStream_t stream = GetStream(context_);
  torch::manual_seed(909);
  torch::cuda::manual_seed(909);
  auto base = GenerateBaseWeights(cfg, 119, 123);
  auto pw = ProcessWeightsHummingW4A8(base, cfg, stream);
  auto inputs = SetupPersistentInputs(pw, Fp4Backend::kHummingW4A8, stream);

  const size_t K = cfg.hidden_size();
  const size_t E = cfg.num_experts();
  auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto f32 = bf16.dtype(torch::kFloat32);

  torch::Tensor hs = torch::randn({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(K)}, bf16);
  torch::Tensor gate_bf16 = torch::randn({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(E)}, bf16);
  torch::Tensor gate_fp32 = gate_bf16.to(torch::kFloat32);
  torch::Tensor e_bias = torch::randn({static_cast<int64_t>(E)}, f32) * 0.04f;
  Tensor e_bias_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {E}, e_bias.data_ptr());
  torch::Tensor shared_res = torch::randn({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(K)}, bf16);

  // 1. Layer::Forward residual fusion (both out-of-place and in-place target == residual_input) across M > 64.
  for (size_t m : {6, 24, 72, 128}) {
    SCOPED_TRACE(fmt::format("LayerResidualFusion M={}", m));
    Tensor h_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K}, hs.data_ptr());
    Tensor g_t_bf16(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, E}, gate_bf16.data_ptr());
    Tensor g_t_fp32(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {m, E}, gate_fp32.data_ptr());
    Tensor res_src(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K}, shared_res.data_ptr());
    Tensor out_moe(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K});
    Tensor out_fused_oop(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K});
    torch::Tensor inplace_buf = shared_res.slice(0, 0, static_cast<int64_t>(m)).clone();
    Tensor out_fused_inp(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K}, inplace_buf.data_ptr());
    Tensor eplb, ws;

    // Pure decode MoE (with M=72/128 exercising expanded fused gate >64 & FP32 gating logits)
    Tensor& g_t = (m == 72) ? g_t_fp32 : g_t_bf16;
    ASSERT_TRUE(layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &out_moe, &ws, &e_bias_t).OK());
    Tensor dummy_out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K});

    // Verify residual fusion remains disabled when enable_decode_moe_residual_fusion is false.
    if (m == 6) {
      RuntimeConfig rc_res_off = rc;
      rc_res_off.enable_decode_moe_residual_fusion = false;
      auto res_off_base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc_res_off, context_, 0);
      auto* res_off_layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(res_off_base.get());
      bool fused_off = true;
      LayerExecContext ctx_off;
      ctx_off.residual_input = &res_src;
      ctx_off.fused_output_target = &out_fused_oop;
      ctx_off.residual_fused_out = &fused_off;
      ASSERT_TRUE(
          res_off_layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &dummy_out, &ws, &e_bias_t, nullptr,
                                 ctx_off)
              .OK());
      EXPECT_FALSE(fused_off);
    }

    // Out-of-place residual fusion
    bool fused_oop = false;
    LayerExecContext ctx_oop;
    ctx_oop.residual_input = &res_src;
    ctx_oop.fused_output_target = &out_fused_oop;
    ctx_oop.residual_fused_out = &fused_oop;
    ASSERT_TRUE(
        layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &dummy_out, &ws, &e_bias_t, nullptr, ctx_oop).OK());
    EXPECT_TRUE(fused_oop);

    // In-place residual fusion (fused_output_target == residual_input)
    bool fused_inp = false;
    LayerExecContext ctx_inp;
    ctx_inp.residual_input = &out_fused_inp;
    ctx_inp.fused_output_target = &out_fused_inp;
    ctx_inp.residual_fused_out = &fused_inp;
    ASSERT_TRUE(
        layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &dummy_out, &ws, &e_bias_t, nullptr, ctx_inp).OK());
    EXPECT_TRUE(fused_inp);

    // In-place residual fusion with LOCATION_DEVICE_IPC (e.g. custom AllReduce multicast/IPC output buffer)
    bool fused_ipc = false;
    torch::Tensor ipc_buf = shared_res.slice(0, 0, static_cast<int64_t>(m)).clone();
    Tensor out_fused_ipc(MemoryLocation::LOCATION_DEVICE_IPC, TYPE_BF16, {m, K}, ipc_buf.data_ptr());
    LayerExecContext ctx_ipc;
    ctx_ipc.residual_input = &out_fused_ipc;
    ctx_ipc.fused_output_target = &out_fused_ipc;
    ctx_ipc.residual_fused_out = &fused_ipc;
    ASSERT_TRUE(
        layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &dummy_out, &ws, &e_bias_t, nullptr, ctx_ipc).OK());
    EXPECT_TRUE(fused_ipc);

    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    auto moe_f32 =
        torch::from_blob(out_moe.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(K)}, bf16).to(f32);
    auto res_f32 = shared_res.slice(0, 0, static_cast<int64_t>(m)).to(f32);
    auto expected_f32 = (moe_f32 + res_f32).to(bf16).to(f32);
    auto oop_f32 =
        torch::from_blob(out_fused_oop.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(K)}, bf16)
            .to(f32);
    auto inp_f32 = inplace_buf.to(f32);
    auto ipc_f32 = ipc_buf.to(f32);

    EXPECT_GT(ComputeCosineSimF32(oop_f32, expected_f32), 0.9999f);
    EXPECT_GT(ComputeCosineSimF32(inp_f32, expected_f32), 0.9999f);
    EXPECT_GT(ComputeCosineSimF32(ipc_f32, expected_f32), 0.9999f);
  }

  // 2. Direct launcher: all -1 (zero routed hits) with residual preserves residual unchanged.
  {
    const int32_t m = 8;
    const size_t N = ComputeInterPerRank(cfg);
    const size_t topk = cfg.topk();
    auto i32 = bf16.dtype(torch::kInt32);
    auto u8 = bf16.dtype(torch::kUInt8);
    torch::Tensor ids = torch::full({static_cast<int64_t>(m * topk)}, -1, i32);
    torch::Tensor wts = torch::ones({static_cast<int64_t>(m * topk)}, f32);
    torch::Tensor out_inp = shared_res.slice(0, 0, m).clone();
    const size_t scratch_bytes = std::max<size_t>(GetDecodeMoeMinScratchBytes(N, topk), 64ULL * 1024 * 1024);
    torch::Tensor scratch = torch::empty({static_cast<int64_t>(scratch_bytes)}, u8);
    torch::Tensor fp8_act = torch::empty({static_cast<int64_t>(m * topk * std::max(K, N))}, u8);
    torch::Tensor fp8_scale = torch::empty({static_cast<int64_t>(m * topk)}, f32);

    DecodeMoeLaunchParams<__nv_bfloat16> dp;
    dp.hidden_states = reinterpret_cast<const __nv_bfloat16*>(hs.data_ptr());
    dp.output = reinterpret_cast<__nv_bfloat16*>(out_inp.data_ptr());
    dp.residual = reinterpret_cast<const __nv_bfloat16*>(out_inp.data_ptr());
    dp.topk_ids = ids.data_ptr<int32_t>();
    dp.topk_weights = wts.data_ptr<float>();
    dp.w1 = pw.w1.GetPtr<void>();
    dp.w2 = pw.w2.GetPtr<void>();
    dp.w1_scales = pw.w1_scales.GetPtr<void>();
    dp.w2_scales = pw.w2_scales.GetPtr<void>();
    dp.w1_global_scale = pw.w1_global_scale.GetPtr<float>();
    dp.w2_global_scale = pw.w2_global_scale.GetPtr<float>();
    dp.total_tokens = m;
    dp.hidden_size = static_cast<int32_t>(K);
    dp.inter_size = static_cast<int32_t>(N);
    dp.num_experts = static_cast<int32_t>(E);
    dp.topk = static_cast<int32_t>(topk);
    dp.sm_count = context_->device->ext->GetSmCount();
    dp.swiglu_limit = cfg.spec().swiglu_limit;
    dp.scratch_base = scratch.data_ptr();
    dp.scratch_bytes = scratch_bytes;
    dp.fp8_activation = fp8_act.data_ptr();
    dp.fp8_scales = fp8_scale.data_ptr<float>();

    ASSERT_TRUE(CanDecodeMoeFuseResidual(dp));
    LaunchHummingWfp4Afp8DecodeMoe<__nv_bfloat16>(dp, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_TRUE(out_inp.equal(shared_res.slice(0, 0, m)));
  }

  // 3. Gating logits aliased with output buffer when !gemm2_use_mulsum (e.g. DSpark M=1, topk=3)
  // must match non-aliased reference output with no Prep/Zero vs Gate data race.
  {
    const Fp4MoeTestConfig dspark_tp4 = {"v41_dspark_tp4", ModelType::kV41Dspark, 4, 1};
    RuntimeConfig drc = runtime_config;
    drc.inter_data_type = TYPE_BF16;
    drc.parallel_basic_config.expert_parallel_size = 1;
    drc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;

    auto dparams = BuildMoeParams(dspark_tp4, 32);
    auto dlayer_base = CreateLayer(Fp4Backend::kHummingW4A8, dparams, drc, context_, 0);
    auto* dlayer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(dlayer_base.get());
    dlayer->decode_max_m_ = kDecodeMoeMaxTokens;
    dlayer->decode_max_m_overridden_ = true;

    torch::manual_seed(777);
    torch::cuda::manual_seed(777);
    auto dbase = GenerateBaseWeights(dspark_tp4, 119, 123);
    auto dpw = ProcessWeightsHummingW4A8(dbase, dspark_tp4, stream);
    auto dinputs = SetupPersistentInputs(dpw, Fp4Backend::kHummingW4A8, stream);

    const size_t dE = ComputeExpertsPerRank(dspark_tp4);
    const size_t dK = dspark_tp4.hidden_size();
    torch::Tensor dbias = torch::randn({static_cast<int64_t>(dE)}, f32) * 0.04f;
    Tensor dbias_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {dE}, dbias.data_ptr());

    for (size_t m : {1ul, 4ul, 8ul, 24ul}) {
      SCOPED_TRACE(fmt::format("DSparkAlias M={}", m));
      torch::Tensor d_hs = torch::randn({static_cast<int64_t>(m), static_cast<int64_t>(dK)}, bf16);
      torch::Tensor d_gate = torch::randn({static_cast<int64_t>(m), static_cast<int64_t>(dE)}, bf16);
      torch::Tensor d_shared_buf = torch::empty({static_cast<int64_t>(m), static_cast<int64_t>(dK)}, bf16);
      d_shared_buf.reshape({-1})
          .slice(0, 0, static_cast<int64_t>(m * dE))
          .view({static_cast<int64_t>(m), static_cast<int64_t>(dE)})
          .copy_(d_gate);

      Tensor h_dt(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, dK}, d_hs.data_ptr());
      Tensor g_ref_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, dE}, d_gate.data_ptr());
      Tensor g_alias_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, dE}, d_shared_buf.data_ptr());
      Tensor out_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, dK});
      Tensor out_ref2(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, dK});
      Tensor out_alias(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, dK}, d_shared_buf.data_ptr());
      Tensor eplb, ws;

      ASSERT_TRUE(dlayer->Forward(&h_dt, &g_ref_t, &dinputs[2], &dinputs[3], &eplb, &out_ref, &ws, &dbias_t).OK());
      ASSERT_TRUE(dlayer->Forward(&h_dt, &g_ref_t, &dinputs[2], &dinputs[3], &eplb, &out_ref2, &ws, &dbias_t).OK());
      ASSERT_TRUE(dlayer->Forward(&h_dt, &g_alias_t, &dinputs[2], &dinputs[3], &eplb, &out_alias, &ws, &dbias_t).OK());
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

      auto ref_f32 =
          torch::from_blob(out_ref.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(dK)}, bf16).to(f32);
      auto ref2_f32 =
          torch::from_blob(out_ref2.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(dK)}, bf16).to(f32);
      auto alias_f32 = d_shared_buf.to(f32);
      EXPECT_TRUE(alias_f32.isfinite().all().item<bool>());
      float ref_vs_ref2 = ComputeCosineSimF32(ref_f32, ref2_f32);
      float alias_vs_ref = ComputeCosineSimF32(alias_f32, ref_f32);
      EXPECT_GT(ref_vs_ref2, 0.999f) << "M=" << m;
      // Split-K RedGlobalAddU32 in !gemm2_use_mulsum (M=1) introduces ~3e-4 BF16 non-associative variance;
      // broken aliasing drops cos_sim to ~0.04-0.30.
      EXPECT_GT(alias_vs_ref, 0.999f) << "M=" << m << " ref_vs_ref2=" << ref_vs_ref2;
    }
  }
}

TEST_F(LayerTest, DISABLED_DecodeVsHummingPhaseBreakdown) {
  if (context_->device->ext->GetComputeCapacity() != 90) GTEST_SKIP() << "Requires SM90";

  setenv("FP4_COMPILE_EXTEND", "0", 0);
  setenv("QUANT_PROFILE", "6", 0);

  cudaStream_t stream = GetStream(context_);
  auto u8 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
  torch::Tensor l2_flush = torch::empty({128LL * 1024 * 1024}, u8);

  const std::vector<size_t> test_ms = {6, 12, 24, 42, 64, 96, 128, 162, 180, 256};
  for (const auto& cfg : {kV41TP4, kV41DsparkTP4}) {
    constexpr size_t kMaxTok = 260;
    RuntimeConfig rc = runtime_config;
    rc.inter_data_type = TYPE_BF16;
    rc.parallel_basic_config.expert_parallel_size = 1;
    rc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
    rc.decode_fast_moe_max_tokens = -1;

    auto params = BuildMoeParams(cfg, kMaxTok);
    auto layer_base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc, context_, 0);
    auto* layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(layer_base.get());

    torch::manual_seed(777);
    torch::cuda::manual_seed(777);
    auto base = GenerateBaseWeights(cfg, 119, 123);
    auto pw = ProcessWeightsHummingW4A8(base, cfg, stream);
    auto inputs = SetupPersistentInputs(pw, Fp4Backend::kHummingW4A8, stream);

    const size_t K = cfg.hidden_size();
    const size_t E = cfg.num_experts();
    auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
    auto f32 = bf16.dtype(torch::kFloat32);
    torch::Tensor hs = torch::randn({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(K)}, bf16);
    torch::Tensor gate = torch::randn({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(E)}, bf16) * 0.04f;
    torch::Tensor e_bias = torch::randn({static_cast<int64_t>(E)}, f32) * 0.04f;
    Tensor e_bias_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {E}, e_bias.data_ptr());

    printf("\n=== Phase Breakdown %s (E=%zu, N_inter=%zu, K=%zu, topk=%zu, std=0.04, L2-cold 128MB flush) ===\n",
           cfg.name.c_str(), E, ComputeInterPerRank(cfg), K, cfg.topk());
    printf("%4s | %6s | %6s | %6s | %6s | %6s | %6s | %6s | %6s | %7s || %6s | %6s | %6s | %6s | %6s | %7s | %s\n",
           "M", "H_Tot", "H_Gate", "H_Algn", "H_Qnt", "H_G1", "H_SiLU", "H_G2", "H_MulS", "H_Key",
           "D_Tot", "D_Prep", "D_G1", "D_SiLU", "D_G2", "SpdUp", "D_tm1/2");

    for (size_t m : test_ms) {
      Tensor h_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K}, hs.data_ptr());
      Tensor g_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, E}, gate.data_ptr());
      Tensor out_buf(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K});
      Tensor eplb, ws;

      auto measure_mode = [&](int32_t max_m) {
        layer->decode_max_m_ = max_m;
        layer->decode_max_m_overridden_ = true;
        MoePerfStats stats;
        layer->SetPerfStats(&stats);
        layer->defer_perf_flush_ = false;
        constexpr int kWarm = 5;
        constexpr int kIters = 20;
        for (int i = 0; i < kWarm; ++i) {
          cudaMemsetAsync(l2_flush.data_ptr(), i, 128ULL * 1024 * 1024, stream);
          layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &out_buf, &ws, &e_bias_t);
        }
        cudaStreamSynchronize(stream);
        stats.Reset();
        for (int i = 0; i < kIters; ++i) {
          cudaMemsetAsync(l2_flush.data_ptr(), i + 1, 128ULL * 1024 * 1024, stream);
          layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &out_buf, &ws, &e_bias_t);
        }
        cudaStreamSynchronize(stream);
        layer->SetPerfStats(nullptr);
        return std::make_pair(stats, static_cast<double>(kIters));
      };

      auto [hs_stats, hiters] = measure_mode(0);
      auto [ds_stats, diters] = measure_mode(512);

      double h_gate = hs_stats.gating_time_ms * 1000.0 / hiters;
      double h_algn = hs_stats.align_time_ms * 1000.0 / hiters;
      double h_qnt = hs_stats.quant_time_ms * 1000.0 / hiters;
      double h_g1 = hs_stats.gemm1_time_ms * 1000.0 / hiters;
      double h_silu = hs_stats.silu_time_ms * 1000.0 / hiters;
      double h_g2 = hs_stats.gemm2_time_ms * 1000.0 / hiters;
      double h_mul = hs_stats.mulsum_time_ms * 1000.0 / hiters;
      double h_tot = h_gate + h_algn + h_qnt + h_g1 + h_silu + h_g2 + h_mul;

      double d_prep = (ds_stats.gating_time_ms + ds_stats.quant_time_ms) * 1000.0 / diters;
      double d_g1 = ds_stats.gemm1_time_ms * 1000.0 / diters;
      double d_silu = ds_stats.silu_time_ms * 1000.0 / diters;
      double d_g2 = ds_stats.gemm2_time_ms * 1000.0 / diters;
      double d_tot = d_prep + d_g1 + d_silu + d_g2;

      std::string k1 = hs_stats.last_gemm1_meta ? hs_stats.last_gemm1_meta->source_cache_key : "null";
      std::string k2 = hs_stats.last_gemm2_meta ? hs_stats.last_gemm2_meta->source_cache_key : "null";
      auto trim_key = [](const std::string& s) {
        auto pos = s.find("_bm");
        return pos != std::string::npos ? s.substr(pos + 1, 24) : s;
      };
      printf(
          "%4zu | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %-20s || %6.1f | %6.1f | "
          "%6.1f | %6.1f | %6.1f | %6.3fx | %d/%d\n",
             m, h_tot, h_gate, h_algn, h_qnt, h_g1, h_silu, h_g2, h_mul,
             (trim_key(k1) + "|" + trim_key(k2)).c_str(),
             d_tot, d_prep, d_g1, d_silu, d_g2, h_tot / d_tot,
             ds_stats.last_moe_block_size_1, ds_stats.last_moe_block_size_2);
    }
    fflush(stdout);
  }
}

TEST_F(LayerTest, DISABLED_DecodeOpt3Ablation) {
  if (context_->device->ext->GetComputeCapacity() != 90) GTEST_SKIP() << "Requires SM90";
  setenv("FP4_COMPILE_EXTEND", "0", 0);
  setenv("QUANT_PROFILE", "6", 0);
  cudaStream_t stream = GetStream(context_);
  auto u8 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
  torch::Tensor l2_flush = torch::empty({128LL * 1024 * 1024}, u8);

  cudaEvent_t ev[10];
  for (int i = 0; i < 10; ++i) cudaEventCreate(&ev[i]);

  auto run_ablation = [&](const Fp4MoeTestConfig& cfg, float gate_std, float bias_std, const char* label) {
    constexpr size_t kMaxTok = 400;
    RuntimeConfig rc = runtime_config;
    rc.inter_data_type = TYPE_BF16;
    rc.parallel_basic_config.expert_parallel_size = 1;
    rc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
    rc.decode_fast_moe_max_tokens = -1;

    auto params = BuildMoeParams(cfg, kMaxTok);
    auto layer_base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc, context_, 0);
    auto* layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(layer_base.get());

    torch::manual_seed(777);
    torch::cuda::manual_seed(777);
    auto base = GenerateBaseWeights(cfg, 119, 123);
    auto pw = ProcessWeightsHummingW4A8(base, cfg, stream);
    auto inputs = SetupPersistentInputs(pw, Fp4Backend::kHummingW4A8, stream);

    const size_t K = cfg.hidden_size();
    const size_t N = ComputeInterPerRank(cfg);
    const size_t E = cfg.num_experts();
    const size_t topk = cfg.topk();
    auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
    auto f32 = bf16.dtype(torch::kFloat32);
    torch::Tensor hs = torch::randn({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(K)}, bf16);
    torch::Tensor gate = torch::randn({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(E)}, bf16) * gate_std;
    torch::Tensor e_bias = torch::randn({static_cast<int64_t>(E)}, f32) * bias_std;
    Tensor e_bias_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {E}, e_bias.data_ptr());

    const size_t scratch_bytes = std::max<size_t>(GetDecodeMoeMinScratchBytes(N, topk), 64ULL * 1024 * 1024);
    torch::Tensor scratch = torch::empty({static_cast<int64_t>(scratch_bytes)}, u8);
    torch::Tensor fp8_act = torch::empty({static_cast<int64_t>(kMaxTok * topk * std::max(K, N))}, u8);
    torch::Tensor fp8_scale = torch::empty({static_cast<int64_t>(kMaxTok * topk)}, f32);
    torch::Tensor out_dec = torch::empty({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(K)}, bf16);

    const void* w1_ptr = pw.w1.GetPtr<void>();
    const void* w2_ptr = pw.w2.GetPtr<void>();
    const void* w1s_ptr = pw.w1_scales.GetPtr<void>();
    const void* w2s_ptr = pw.w2_scales.GetPtr<void>();
    const float* w1g_ptr = pw.w1_global_scale.GetPtr<float>();
    const float* w2g_ptr = pw.w2_global_scale.GetPtr<float>();

    printf("\n=== Opt3 Ablation %s [%s] (E=%zu, N=%zu, K=%zu, topk=%zu) ===\n",
           cfg.name.c_str(), label, E, N, K, topk);

    struct Cand {
      const char* name;
      int32_t tm1, tm2, k1, k2, sk1, sk2, spm;
    };
    const std::vector<Cand> cands = {
        {"tm8_128S4C4_512S4C3_spm96",      8,  8,  0, 12, 5, 3, 96},
        {"tm8_128S4C4_512S3C3_spm96",      8,  8,  0, 13, 5, 3, 96},
        {"tm8_128S3C6_512S3C3_spm96",      8,  8, 15, 13, 5, 3, 96},
        {"tm8_384S3C2_512S4C3_spm96",      8,  8, 16, 12, 5, 3, 96},
        {"tm8_384S3C2_512S3C3_spm96",      8,  8, 16, 13, 5, 3, 96},
        {"tm8_384S3C2_512S3C3_spm16",      8,  8, 16, 13, 5, 3, 16},
        {"tm8_384S3C2_512S3C3_spm24",      8,  8, 16, 13, 5, 3, 24},
        {"tm8_384S3C2_512S3C3_sk1_3_s16",  8,  8, 16, 13, 3, 3, 16},
        {"tm8_384S3C2_512S3C3_sk1_1_s16",  8,  8, 16, 13, 1, 3, 16},
        {"tm8_384S3C2_512S3C3_sk2_5_s16",  8,  8, 16, 13, 5, 5, 16},
    };

    const char* env_cand = std::getenv("ABLATION_CAND");
    const int only_cand = env_cand ? std::atoi(env_cand) : -1;
    const char* env_m = std::getenv("ABLATION_M");
    const int only_m = env_m ? std::atoi(env_m) : -1;
    const char* env_iters = std::getenv("ABLATION_ITERS");
    const int kItersAbl = env_iters ? std::max(1, std::atoi(env_iters)) : 16;

    for (size_t m : {6ul, 12ul, 18ul, 24ul, 32ul, 36ul, 42ul, 48ul, 64ul, 96ul, 128ul, 192ul, 256ul}) {
      if (only_m > 0 && static_cast<int>(m) != only_m) continue;
      Tensor h_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K}, hs.data_ptr());
      Tensor g_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, E}, gate.data_ptr());
      Tensor out_hum(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K});
      Tensor eplb, ws;

      layer->decode_max_m_ = 0;
      layer->decode_max_m_overridden_ = true;
      MoePerfStats hstats;
      layer->SetPerfStats(&hstats);
      layer->defer_perf_flush_ = false;
      for (int i = 0; i < 4; ++i) {
        cudaMemsetAsync(l2_flush.data_ptr(), i, 128ULL * 1024 * 1024, stream);
        layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &out_hum, &ws, &e_bias_t);
      }
      cudaStreamSynchronize(stream);
      hstats.Reset();
      for (int i = 0; i < 16; ++i) {
        cudaMemsetAsync(l2_flush.data_ptr(), i + 1, 128ULL * 1024 * 1024, stream);
        layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &out_hum, &ws, &e_bias_t);
      }
      cudaStreamSynchronize(stream);
      layer->SetPerfStats(nullptr);
      double h_prep = (hstats.gating_time_ms + hstats.align_time_ms + hstats.quant_time_ms) * 1000.0 / 16.0;
      double h_g1 = hstats.gemm1_time_ms * 1000.0 / 16.0;
      double h_silu = hstats.silu_time_ms * 1000.0 / 16.0;
      double h_g2 = hstats.gemm2_time_ms * 1000.0 / 16.0;
      double h_muls = hstats.mulsum_time_ms * 1000.0 / 16.0;
      double h_tot = h_prep + h_g1 + h_silu + h_g2 + h_muls;
      printf("M=%3zu | Humming Total=%6.1f | Prep=%5.1f G1=%6.1f SiLU=%4.1f G2=%6.1f MulS=%4.1f\n",
             m, h_tot, h_prep, h_g1, h_silu, h_g2, h_muls);
      auto ref_f32 =
          torch::from_blob(out_hum.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(K)}, bf16).to(f32);

      for (size_t ci = 0; ci < cands.size(); ++ci) {
        if (only_cand >= 0 && static_cast<int>(ci) != only_cand) continue;
        const auto& c = cands[ci];
        DecodeMoeLaunchParams<__nv_bfloat16> dp;
        dp.hidden_states = reinterpret_cast<const __nv_bfloat16*>(hs.data_ptr());
        dp.output = reinterpret_cast<__nv_bfloat16*>(out_dec.data_ptr());
        dp.gating_output = gate.data_ptr();
        dp.gating_is_fp32 = false;
        dp.e_score_bias = e_bias.data_ptr<float>();
        dp.renormalize = true;
        dp.routed_scaling_factor = cfg.spec().routed_scaling_factor;
        dp.w1 = w1_ptr;
        dp.w2 = w2_ptr;
        dp.w1_scales = w1s_ptr;
        dp.w2_scales = w2s_ptr;
        dp.w1_global_scale = w1g_ptr;
        dp.w2_global_scale = w2g_ptr;
        dp.total_tokens = static_cast<int32_t>(m);
        dp.hidden_size = static_cast<int32_t>(K);
        dp.inter_size = static_cast<int32_t>(N);
        dp.num_experts = static_cast<int32_t>(E);
        dp.topk = static_cast<int32_t>(topk);
        dp.sm_count = context_->device->ext->GetSmCount();
        dp.has_expert_bias = true;
        dp.swiglu_limit = cfg.spec().swiglu_limit;
        dp.scratch_base = scratch.data_ptr();
        dp.scratch_bytes = scratch_bytes;
        dp.fp8_activation = fp8_act.data_ptr();
        dp.fp8_scales = fp8_scale.data_ptr<float>();
        dp.evt_prep_start = ev[0]; dp.evt_prep_end = ev[1];
        dp.evt_gemm1_start = ev[2]; dp.evt_gemm1_end = ev[3];
        dp.evt_silu_start = ev[4]; dp.evt_silu_end = ev[5];
        dp.evt_gemm2_start = ev[6]; dp.evt_gemm2_end = ev[7];
        dp.evt_mulsum_start = ev[8]; dp.evt_mulsum_end = ev[9];
        dp.force_tile_m = c.tm1; dp.force_tile_m2 = c.tm2;
        dp.force_kind1 = c.k1; dp.force_kind2 = c.k2;
        dp.force_sk_mode1 = c.sk1; dp.force_sk_mode2 = c.sk2;
        dp.force_single_prep_max_m = c.spm;

        for (int i = 0; i < 4; ++i) {
          cudaMemsetAsync(l2_flush.data_ptr(), i, 128ULL * 1024 * 1024, stream);
          LaunchHummingWfp4Afp8DecodeMoe<__nv_bfloat16>(dp, stream);
        }
        cudaStreamSynchronize(stream);
        float cos = ComputeCosineSimF32(out_dec.slice(0, 0, static_cast<int64_t>(m)).to(f32), ref_f32);
        EXPECT_GT(cos, 0.995f) << c.name << " M=" << m;

        double sp = 0, s1 = 0, ss = 0, s2 = 0, sm = 0;
        const int kI = kItersAbl;
        for (int i = 0; i < kI; ++i) {
          cudaMemsetAsync(l2_flush.data_ptr(), i + 1, 128ULL * 1024 * 1024, stream);
          LaunchHummingWfp4Afp8DecodeMoe<__nv_bfloat16>(dp, stream);
          cudaStreamSynchronize(stream);
          float ms = 0;
          cudaEventElapsedTime(&ms, ev[0], ev[1]); sp += ms * 1000.0;
          cudaEventElapsedTime(&ms, ev[2], ev[3]); s1 += ms * 1000.0;
          cudaEventElapsedTime(&ms, ev[4], ev[5]); ss += ms * 1000.0;
          cudaEventElapsedTime(&ms, ev[6], ev[8]); s2 += ms * 1000.0;
          cudaEventElapsedTime(&ms, ev[8], ev[9]); sm += ms * 1000.0;
        }
        double tot = (sp + s1 + ss + s2 + sm) / kI;
        printf("  %-30s | Tot=%6.1f (%5.3fx) | Prep=%5.1f G1=%6.1f SiLU=%4.1f G2=%6.1f MulS=%4.1f | cos=%.5f\n",
               c.name, tot, h_tot / tot, sp / kI, s1 / kI, ss / kI, s2 / kI, sm / kI, cos);
      }
      fflush(stdout);
    }
  };

  const char* env_cfg = std::getenv("ABLATION_CFG");
  const int only_cfg = env_cfg ? std::atoi(env_cfg) : -1;
  if (only_cfg < 0 || only_cfg == 0) run_ablation(kV41TP4, 1.0f, 0.04f, "gate=1.0 bias=0.04");
  if (only_cfg < 0 || only_cfg == 1) run_ablation(kV41TP4, 0.4f, 0.04f, "gate=0.4 bias=0.04");
  if (only_cfg < 0 || only_cfg == 2) run_ablation(kV41TP4, 0.04f, 0.04f, "gate=0.04 bias=0.04");
  const Fp4MoeTestConfig dspark_tp4 = {"v41_dspark_tp4", ModelType::kV41Dspark, 4, 1};
  if (only_cfg < 0 || only_cfg == 3) run_ablation(dspark_tp4, 1.0f, 0.04f, "gate=1.0 bias=0.04");
  for (int i = 0; i < 10; ++i) cudaEventDestroy(ev[i]);
}

TEST_F(LayerTest, AbsorbSharedExpertQuantKernelLayerAndFallback) {
  if (context_->device->ext->GetComputeCapacity() != 90) GTEST_SKIP() << "Requires SM90";

  setenv("FP4_COMPILE_EXTEND", "0", 0);
  setenv("QUANT_PROFILE", "6", 0);

  cudaStream_t stream = GetStream(context_);
  const Fp4MoeTestConfig& cfg = kV41TP4;
  const size_t E = ComputeExpertsPerRank(cfg);  // 384
  const size_t N = ComputeInterPerRank(cfg);    // 576
  const size_t K = cfg.hidden_size();           // 5120
  const size_t topk = cfg.topk();               // 6
  const int64_t bn = 32;
  const int64_t bk = 32;

  torch::manual_seed(202611);
  torch::cuda::manual_seed(202611);
  auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto f32 = bf16.dtype(torch::kFloat32);
  auto u8 = bf16.dtype(torch::kUInt8);

  // Build synthetic FP8 blockwise shared expert weights: gate_up [2*N, K], down [K, N].
  auto make_fp8_blockwise = [&](int64_t rows, int64_t cols) {
    torch::Tensor w_f32 = torch::randn({rows, cols}, f32) * 0.5f;
    torch::Tensor w_blk = w_f32.view({rows / bn, bn, cols / bk, bk});
    torch::Tensor blk_max =
        std::get<0>(std::get<0>(w_blk.abs().max(1)).max(2)).clamp_min(1e-6f);  // [rows/bn, cols/bk]
    torch::Tensor s_fp32 = (blk_max / 448.0f).contiguous();
    torch::Tensor w_scaled = (w_blk / s_fp32.unsqueeze(1).unsqueeze(3)).reshape({rows, cols});
    torch::Tensor w_fp8 = w_scaled.to(torch::kFloat8_e4m3fn).contiguous();
    torch::Tensor w_deq =
        (w_fp8.to(torch::kFloat32).view({rows / bn, bn, cols / bk, bk}) * s_fp32.unsqueeze(1).unsqueeze(3))
            .reshape({rows, cols})
            .contiguous();
    return std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>{w_fp8, s_fp32, w_deq};
  };

  auto [sh_gate_fp8, sh_gate_s, sh_gate_deq] = make_fp8_blockwise(static_cast<int64_t>(N), static_cast<int64_t>(K));
  auto [sh_up_fp8, sh_up_s, sh_up_deq] = make_fp8_blockwise(static_cast<int64_t>(N), static_cast<int64_t>(K));
  auto [sh_dn_fp8, sh_dn_s, sh_dn_deq] = make_fp8_blockwise(static_cast<int64_t>(K), static_cast<int64_t>(N));

  // Quantize FP8 -> MXFP4 via LaunchQuantizeFp8BlockwiseToMxfp4.
  Tensor q_gu_w(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {1, N * 2, K / 2});
  Tensor q_gu_s(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {1, N * 2, K / 32});
  Tensor q_dn_w(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {1, K, N / 2});
  Tensor q_dn_s(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {1, K, N / 32});

  const size_t gu_half_w_bytes = N * (K / 2);
  const size_t gu_half_s_bytes = N * (K / 32);
  ASSERT_EQ(LaunchQuantizeFp8BlockwiseToMxfp4(stream, sh_gate_fp8.data_ptr(), sh_gate_s.data_ptr<float>(),
                                              q_gu_w.GetPtr<uint8_t>(), q_gu_s.GetPtr<uint8_t>(),
                                              static_cast<int64_t>(N), static_cast<int64_t>(K), bn, bk),
            cudaSuccess);
  ASSERT_EQ(LaunchQuantizeFp8BlockwiseToMxfp4(stream, sh_up_fp8.data_ptr(), sh_up_s.data_ptr<float>(),
                                              q_gu_w.GetPtr<uint8_t>() + gu_half_w_bytes,
                                              q_gu_s.GetPtr<uint8_t>() + gu_half_s_bytes,
                                              static_cast<int64_t>(N), static_cast<int64_t>(K), bn, bk),
            cudaSuccess);
  ASSERT_EQ(LaunchQuantizeFp8BlockwiseToMxfp4(stream, sh_dn_fp8.data_ptr(), sh_dn_s.data_ptr<float>(),
                                              q_dn_w.GetPtr<uint8_t>(), q_dn_s.GetPtr<uint8_t>(),
                                              static_cast<int64_t>(K), static_cast<int64_t>(N), bn, bk),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  // Verify quantized MXFP4 weight similarity vs FP8 source weights.
  auto q_gu_deq = DequantFp4WeightGpu(q_gu_w, q_gu_s, 1, N * 2, K).squeeze(0);
  auto q_dn_deq = DequantFp4WeightGpu(q_dn_w, q_dn_s, 1, K, N).squeeze(0);
  EXPECT_GT(ComputeCosineSimF32(q_gu_deq.slice(0, 0, N), sh_gate_deq), 0.99f);
  EXPECT_GT(ComputeCosineSimF32(q_gu_deq.slice(0, N, N * 2), sh_up_deq), 0.99f);
  EXPECT_GT(ComputeCosineSimF32(q_dn_deq, sh_dn_deq), 0.99f);

  // Build base routed weights (E experts) and expanded weights (E + 1 experts with slot E = shared).
  auto base_routed = GenerateBaseWeights(cfg, 119, 123);
  const size_t E_abs = E + 1;
  Tensor abs_w1_raw(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {E_abs, N * 2, K / 2});
  Tensor abs_s1_raw(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {E_abs, N * 2, K / 32});
  Tensor abs_w2_raw(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {E_abs, K, N / 2});
  Tensor abs_s2_raw(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {E_abs, K, N / 32});

  ASSERT_EQ(cudaMemcpyAsync(abs_w1_raw.GetPtr<uint8_t>(), base_routed.w1.GetPtr<uint8_t>(),
                            base_routed.w1.GetTotalBytes(),
                            cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(abs_w1_raw.GetPtr<uint8_t>() + base_routed.w1.GetTotalBytes(), q_gu_w.GetPtr<uint8_t>(),
                            q_gu_w.GetTotalBytes(), cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(abs_s1_raw.GetPtr<uint8_t>(), base_routed.w1_scales.GetPtr<uint8_t>(),
                            base_routed.w1_scales.GetTotalBytes(), cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(abs_s1_raw.GetPtr<uint8_t>() + base_routed.w1_scales.GetTotalBytes(),
                            q_gu_s.GetPtr<uint8_t>(), q_gu_s.GetTotalBytes(), cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);

  ASSERT_EQ(cudaMemcpyAsync(abs_w2_raw.GetPtr<uint8_t>(), base_routed.w2.GetPtr<uint8_t>(),
                            base_routed.w2.GetTotalBytes(),
                            cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(abs_w2_raw.GetPtr<uint8_t>() + base_routed.w2.GetTotalBytes(), q_dn_w.GetPtr<uint8_t>(),
                            q_dn_w.GetTotalBytes(), cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(abs_s2_raw.GetPtr<uint8_t>(), base_routed.w2_scales.GetPtr<uint8_t>(),
                            base_routed.w2_scales.GetTotalBytes(), cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(abs_s2_raw.GetPtr<uint8_t>() + base_routed.w2_scales.GetTotalBytes(),
                            q_dn_s.GetPtr<uint8_t>(), q_dn_s.GetTotalBytes(), cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);

  auto process_w4a8 = [&](const Tensor& w1_in, const Tensor& s1_in, const Tensor& w2_in, const Tensor& s2_in,
                          size_t num_exp) {
    using llm_kernels::nvidia::humming::ComputeDtype;
    using llm_kernels::nvidia::humming::process_mxfp4_w4a8_weight;
    using llm_kernels::nvidia::humming::process_scales;
    using llm_kernels::nvidia::humming::repack_weight_wgmma;
    ProcessedWeights out;
    Tensor w1_tmp(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {num_exp, N * 2, K / 2});
    Tensor s1_tmp(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {num_exp, N * 2, K / 32});
    cudaMemcpyAsync(w1_tmp.GetPtr<void>(), w1_in.GetPtr<void>(), w1_tmp.GetTotalBytes(), cudaMemcpyDeviceToDevice,
                    stream);
    cudaMemcpyAsync(s1_tmp.GetPtr<void>(), s1_in.GetPtr<void>(), s1_tmp.GetTotalBytes(), cudaMemcpyDeviceToDevice,
                    stream);
    out.w1_global_scale = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {num_exp});
    process_mxfp4_w4a8_weight(stream, w1_tmp.GetPtr<void>(), s1_tmp.GetPtr<void>(), out.w1_global_scale.GetPtr<float>(),
                              static_cast<int64_t>(num_exp), static_cast<int64_t>(N * 2), static_cast<int64_t>(K), 32);
    out.w1 = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP4_E2M1FN_x2, {num_exp, N * 2, K / 2});
    repack_weight_wgmma(stream, w1_tmp.GetPtr<void>(), out.w1.GetPtr<void>(), static_cast<int64_t>(num_exp),
                        static_cast<int64_t>(N * 2), static_cast<int64_t>(K), ComputeDtype::FP8);
    out.w1_scales = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {num_exp, K / 32, N * 2});
    process_scales(stream, s1_tmp.GetPtr<void>(), out.w1_scales.GetPtr<void>(), static_cast<int64_t>(num_exp),
                   static_cast<int64_t>(N * 2), static_cast<int64_t>(K), 32, ComputeDtype::FP8);
    out.w1.weight_scales = &out.w1_scales;
    out.w1.weight_global_scale = &out.w1_global_scale;

    Tensor w2_tmp(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {num_exp, K, N / 2});
    Tensor s2_tmp(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {num_exp, K, N / 32});
    cudaMemcpyAsync(w2_tmp.GetPtr<void>(), w2_in.GetPtr<void>(), w2_tmp.GetTotalBytes(), cudaMemcpyDeviceToDevice,
                    stream);
    cudaMemcpyAsync(s2_tmp.GetPtr<void>(), s2_in.GetPtr<void>(), s2_tmp.GetTotalBytes(), cudaMemcpyDeviceToDevice,
                    stream);
    out.w2_global_scale = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {num_exp});
    process_mxfp4_w4a8_weight(stream, w2_tmp.GetPtr<void>(), s2_tmp.GetPtr<void>(), out.w2_global_scale.GetPtr<float>(),
                              static_cast<int64_t>(num_exp), static_cast<int64_t>(K), static_cast<int64_t>(N), 32);
    out.w2 = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP4_E2M1FN_x2, {num_exp, K, N / 2});
    repack_weight_wgmma(stream, w2_tmp.GetPtr<void>(), out.w2.GetPtr<void>(), static_cast<int64_t>(num_exp),
                        static_cast<int64_t>(K), static_cast<int64_t>(N), ComputeDtype::FP8);
    out.w2_scales = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {num_exp, N / 32, K});
    process_scales(stream, s2_tmp.GetPtr<void>(), out.w2_scales.GetPtr<void>(), static_cast<int64_t>(num_exp),
                   static_cast<int64_t>(K), static_cast<int64_t>(N), 32, ComputeDtype::FP8);
    out.w2.weight_scales = &out.w2_scales;
    out.w2.weight_global_scale = &out.w2_global_scale;
    return out;
  };

  ProcessedWeights pw_routed =
      process_w4a8(base_routed.w1, base_routed.w1_scales, base_routed.w2, base_routed.w2_scales, E);
  ProcessedWeights pw_abs = process_w4a8(abs_w1_raw, abs_s1_raw, abs_w2_raw, abs_s2_raw, E_abs);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  constexpr size_t kMaxTok = 200;
  RuntimeConfig rc = runtime_config;
  rc.inter_data_type = TYPE_BF16;
  rc.parallel_basic_config.expert_parallel_size = 1;
  rc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
  rc.decode_fast_moe_max_tokens = 128;
  rc.enable_decode_shared_expert_absorption = true;

  auto params = BuildMoeParams(cfg, kMaxTok);
  auto layer_base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc, context_, 0);
  auto* layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(layer_base.get());
  layer->decode_max_m_ = 128;
  layer->decode_max_m_overridden_ = true;

  torch::Tensor hs = torch::randn({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(K)}, bf16);
  torch::Tensor gate = torch::randn({static_cast<int64_t>(kMaxTok), static_cast<int64_t>(E)}, bf16);
  torch::Tensor e_bias = torch::randn({static_cast<int64_t>(E)}, f32) * 0.04f;
  Tensor e_bias_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {E}, e_bias.data_ptr());

  // 1. SupportsAbsorbSharedExpert checks: true for E+1 ("swiglu" or "silu") within decode_max_m,
  // false for E, M > decode_max_m, "situ", or "gelu".
  {
    Tensor h_dec(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {16, K}, hs.data_ptr());
    Tensor h_pre(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {140, K}, hs.data_ptr());
    EXPECT_TRUE(layer->SupportsAbsorbSharedExpert(&h_dec, &pw_abs.w1, &pw_abs.w2));
    EXPECT_FALSE(layer->SupportsAbsorbSharedExpert(&h_pre, &pw_abs.w1, &pw_abs.w2));
    EXPECT_FALSE(layer->SupportsAbsorbSharedExpert(&h_dec, &pw_routed.w1, &pw_routed.w2));

    auto silu_params = BuildMoeParams(cfg, kMaxTok);
    {
      auto mp = std::any_cast<MoeLayerParameters>(silu_params[0]);
      mp.activation_function = "silu";
      silu_params[0] = mp;
    }
    auto silu_base = CreateLayer(Fp4Backend::kHummingW4A8, silu_params, rc, context_, 0);
    auto* silu_layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(silu_base.get());
    silu_layer->decode_max_m_ = 128;
    silu_layer->decode_max_m_overridden_ = true;
    EXPECT_TRUE(silu_layer->SupportsAbsorbSharedExpert(&h_dec, &pw_abs.w1, &pw_abs.w2));

    auto situ_params = BuildMoeParams(cfg, kMaxTok);
    {
      auto mp = std::any_cast<MoeLayerParameters>(situ_params[0]);
      mp.activation_function = "situ";
      situ_params[0] = mp;
    }
    auto situ_base = CreateLayer(Fp4Backend::kHummingW4A8, situ_params, rc, context_, 0);
    auto* situ_layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(situ_base.get());
    situ_layer->decode_max_m_ = 128;
    situ_layer->decode_max_m_overridden_ = true;
    EXPECT_FALSE(situ_layer->SupportsAbsorbSharedExpert(&h_dec, &pw_abs.w1, &pw_abs.w2));

    // Also verify kDecodeAbsorbSharedMaxTokens (= 192) crossover cap even when decode_max_m_ = 512.
    Tensor h_cap_ok(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {192, K}, hs.data_ptr());
    Tensor h_cap_over(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {193, K}, hs.data_ptr());
    layer->decode_max_m_ = 512;
    layer->decode_max_m_overridden_ = true;
    EXPECT_TRUE(layer->SupportsAbsorbSharedExpert(&h_cap_ok, &pw_abs.w1, &pw_abs.w2));
    EXPECT_FALSE(layer->SupportsAbsorbSharedExpert(&h_cap_over, &pw_abs.w1, &pw_abs.w2));
    layer->decode_max_m_ = 128;
    layer->decode_max_m_overridden_ = true;
  }

  // Compute both exact FP8 reference and quantized MXFP4 weight reference (verifying DecodeMoE execution vs FP4 ref).
  auto eval_shared_mlp_f32 = [&](const torch::Tensor& g_w, const torch::Tensor& u_w, const torch::Tensor& d_w,
                                 int64_t m) {
    auto x = hs.slice(0, 0, m).to(torch::kFloat32);
    auto g = torch::matmul(x, g_w.t());
    auto u = torch::matmul(x, u_w.t());
    const float lim = cfg.spec().swiglu_limit;
    if (lim > 0.0f) {
      g = torch::clamp_max(g, lim);
      u = torch::clamp(u, -lim, lim);
    }
    auto act = (g * torch::sigmoid(g)) * u;
    return torch::matmul(act, d_w.t());
  };
  auto shared_fp8_ref_f32 = [&](int64_t m) { return eval_shared_mlp_f32(sh_gate_deq, sh_up_deq, sh_dn_deq, m); };
  auto q_g_deq = q_gu_deq.slice(0, 0, N);
  auto q_u_deq = q_gu_deq.slice(0, N, N * 2);
  auto shared_fp4_ref_f32 = [&](int64_t m) { return eval_shared_mlp_f32(q_g_deq, q_u_deq, q_dn_deq, m); };

  // 2. End-to-end HummingFusedWfp4Afp8MoeLayer::Forward with absorb_shared_expert = true across M = 1, 6, 32, 96, 128.
  for (size_t m : {1ul, 6ul, 32ul, 96ul, 128ul}) {
    SCOPED_TRACE(fmt::format("LayerAbsorbShared M={}", m));
    Tensor h_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K}, hs.data_ptr());
    Tensor g_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, E}, gate.data_ptr());
    Tensor out_routed(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K});
    Tensor out_abs(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K});
    Tensor eplb, ws;

    ASSERT_TRUE(
        layer->Forward(&h_t, &g_t, &pw_routed.w1, &pw_routed.w2, &eplb, &out_routed, &ws, &e_bias_t).OK());

    LayerExecContext ctx_abs;
    ctx_abs.absorb_shared_expert = true;
    ASSERT_TRUE(
        layer->Forward(&h_t, &g_t, &pw_abs.w1, &pw_abs.w2, &eplb, &out_abs, &ws, &e_bias_t, nullptr, ctx_abs).OK());
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    auto routed_f32 =
        torch::from_blob(out_routed.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(K)}, bf16).to(f32);
    auto abs_f32 =
        torch::from_blob(out_abs.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(K)}, bf16).to(f32);
    float cos_sim_fp4 = ComputeCosineSimF32(abs_f32, routed_f32 + shared_fp4_ref_f32(static_cast<int64_t>(m)));
    float cos_sim_fp8 = ComputeCosineSimF32(abs_f32, routed_f32 + shared_fp8_ref_f32(static_cast<int64_t>(m)));
    EXPECT_GT(cos_sim_fp4, 0.99f) << "LayerAbsorbShared M=" << m << " cos_sim_fp4=" << cos_sim_fp4;
    EXPECT_GT(cos_sim_fp8, 0.94f) << "LayerAbsorbShared M=" << m << " cos_sim_fp8=" << cos_sim_fp8;
  }

  // 3. Direct Decode launcher with absorb_shared_expert = true and !can_gate at M=16, 48.
  for (int32_t m : {16, 48}) {
    SCOPED_TRACE(fmt::format("DirectAbsorbNoGate M={}", m));
    auto i32 = bf16.dtype(torch::kInt32);
    torch::Tensor ids = torch::zeros({static_cast<int64_t>(m * topk)}, i32);
    torch::Tensor wts = torch::full({static_cast<int64_t>(m * topk)}, 1.0f / static_cast<float>(topk), f32);
    for (int32_t tok = 0; tok < m; ++tok) {
      for (size_t k = 0; k < topk; ++k) {
        ids[tok * topk + k] = static_cast<int32_t>((tok * 13 + k * 29) % E);
      }
    }
    const size_t scratch_bytes =
        std::max<size_t>(GetDecodeMoeMinScratchBytes(N, topk + 1), 64ULL * 1024 * 1024);
    torch::Tensor scratch = torch::empty({static_cast<int64_t>(scratch_bytes)}, u8);
    torch::Tensor fp8_act = torch::empty({static_cast<int64_t>(m * (topk + 1) * std::max(K, N))}, u8);
    torch::Tensor fp8_scale = torch::empty({static_cast<int64_t>(m * (topk + 1))}, f32);
    torch::Tensor out_r = torch::empty({m, static_cast<int64_t>(K)}, bf16);
    torch::Tensor out_a = torch::empty({m, static_cast<int64_t>(K)}, bf16);

    DecodeMoeLaunchParams<__nv_bfloat16> dp;
    dp.hidden_states = reinterpret_cast<const __nv_bfloat16*>(hs.data_ptr());
    dp.output = reinterpret_cast<__nv_bfloat16*>(out_r.data_ptr());
    dp.topk_ids = ids.data_ptr<int32_t>();
    dp.topk_weights = wts.data_ptr<float>();
    dp.w1 = pw_routed.w1.GetPtr<void>();
    dp.w2 = pw_routed.w2.GetPtr<void>();
    dp.w1_scales = pw_routed.w1_scales.GetPtr<void>();
    dp.w2_scales = pw_routed.w2_scales.GetPtr<void>();
    dp.w1_global_scale = pw_routed.w1_global_scale.GetPtr<float>();
    dp.w2_global_scale = pw_routed.w2_global_scale.GetPtr<float>();
    dp.total_tokens = m;
    dp.hidden_size = static_cast<int32_t>(K);
    dp.inter_size = static_cast<int32_t>(N);
    dp.num_experts = static_cast<int32_t>(E);
    dp.topk = static_cast<int32_t>(topk);
    dp.sm_count = context_->device->ext->GetSmCount();
    dp.swiglu_limit = cfg.spec().swiglu_limit;
    dp.scratch_base = scratch.data_ptr();
    dp.scratch_bytes = scratch_bytes;
    dp.fp8_activation = fp8_act.data_ptr();
    dp.fp8_scales = fp8_scale.data_ptr<float>();
    dp.absorb_shared_expert = false;
    LaunchHummingWfp4Afp8DecodeMoe<__nv_bfloat16>(dp, stream);

    dp.output = reinterpret_cast<__nv_bfloat16*>(out_a.data_ptr());
    dp.w1 = pw_abs.w1.GetPtr<void>();
    dp.w2 = pw_abs.w2.GetPtr<void>();
    dp.w1_scales = pw_abs.w1_scales.GetPtr<void>();
    dp.w2_scales = pw_abs.w2_scales.GetPtr<void>();
    dp.w1_global_scale = pw_abs.w1_global_scale.GetPtr<float>();
    dp.w2_global_scale = pw_abs.w2_global_scale.GetPtr<float>();
    dp.absorb_shared_expert = true;
    LaunchHummingWfp4Afp8DecodeMoe<__nv_bfloat16>(dp, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    float cos_sim_fp4 = ComputeCosineSimF32(out_a.to(f32), out_r.to(f32) + shared_fp4_ref_f32(m));
    float cos_sim_fp8 = ComputeCosineSimF32(out_a.to(f32), out_r.to(f32) + shared_fp8_ref_f32(m));
    EXPECT_GT(cos_sim_fp4, 0.99f) << "DirectAbsorbNoGate M=" << m << " cos_sim_fp4=" << cos_sim_fp4;
    EXPECT_GT(cos_sim_fp8, 0.94f) << "DirectAbsorbNoGate M=" << m << " cos_sim_fp8=" << cos_sim_fp8;
  }

  // 4. Config / env switch disables decode shared-expert absorption cleanly while preserving routed fallback.
  {
    struct ScopedEnvRestore {
      const char* name;
      bool had = false;
      std::string old;
      explicit ScopedEnvRestore(const char* n) : name(n) {
        if (const char* v = std::getenv(n); v != nullptr) {
          had = true;
          old = v;
        }
      }
      ~ScopedEnvRestore() {
        if (had) {
          setenv(name, old.c_str(), 1);
        } else {
          unsetenv(name);
        }
      }
    } env_guard("KSANA_ENABLE_DECODE_SHARED_ABSORPTION");
    unsetenv("KSANA_ENABLE_DECODE_SHARED_ABSORPTION");

    Tensor h_dec(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {16, K}, hs.data_ptr());
    Tensor g_dec(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {16, E}, gate.data_ptr());
    Tensor out_dec(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {16, K});
    Tensor eplb, ws;

    // 4a. Disabled via RuntimeConfig::enable_decode_shared_expert_absorption = false.
    RuntimeConfig rc_off = rc;
    rc_off.enable_decode_shared_expert_absorption = false;
    auto off_base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc_off, context_, 0);
    auto* off_layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(off_base.get());
    off_layer->decode_max_m_ = 128;
    off_layer->decode_max_m_overridden_ = true;
    EXPECT_FALSE(off_layer->SupportsAbsorbSharedExpert(&h_dec, &pw_abs.w1, &pw_abs.w2));
    LayerExecContext ctx_abs;
    ctx_abs.absorb_shared_expert = true;
    EXPECT_FALSE(
        off_layer->Forward(&h_dec, &g_dec, &pw_abs.w1, &pw_abs.w2, &eplb, &out_dec, &ws, &e_bias_t, nullptr, ctx_abs)
            .OK());
    EXPECT_TRUE(
        off_layer->Forward(&h_dec, &g_dec, &pw_routed.w1, &pw_routed.w2, &eplb, &out_dec, &ws, &e_bias_t).OK());

    // 4b. Disabled via env KSANA_ENABLE_DECODE_SHARED_ABSORPTION=0 even when RuntimeConfig is true.
    setenv("KSANA_ENABLE_DECODE_SHARED_ABSORPTION", "0", 1);
    auto env_off_base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc, context_, 0);
    auto* env_off_layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(env_off_base.get());
    env_off_layer->decode_max_m_ = 128;
    env_off_layer->decode_max_m_overridden_ = true;
    EXPECT_FALSE(env_off_layer->SupportsAbsorbSharedExpert(&h_dec, &pw_abs.w1, &pw_abs.w2));
  }
}

TEST_F(LayerTest, FusedGateFloatInputQuantizeRow224) {
  if (context_->device->ext->GetComputeCapacity() < 89) {
    GTEST_SKIP() << "Requires SM89+ FP8 tensor cores";
  }
  const Fp4MoeTestConfig& cfg = kV41TP4;
  cudaStream_t stream = GetStream(context_);
  torch::manual_seed(202612);
  torch::cuda::manual_seed(202612);

  auto base = GenerateBaseWeights(cfg, 119, 123);
  ProcessedWeights pw = ProcessWeightsHummingW4A8(base, cfg, stream);
  const size_t E = ComputeExpertsPerRank(cfg);
  const size_t N = ComputeInterPerRank(cfg);
  const size_t K = cfg.hidden_size();
  const size_t topk = cfg.topk();
  constexpr int32_t m = 32;  // > 16 triggers DecodeFastGateQuantZeroKernel -> QuantizeTokenRow224<float>.

  auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto f32 = bf16.dtype(torch::kFloat32);
  auto u8 = bf16.dtype(torch::kUInt8);

  torch::Tensor hs_bf16 = torch::randn({m, static_cast<int64_t>(K)}, bf16);
  torch::Tensor hs_f32 = hs_bf16.to(torch::kFloat32).contiguous();
  torch::Tensor gate_f32 = torch::randn({m, static_cast<int64_t>(E)}, f32);
  torch::Tensor e_bias = torch::randn({static_cast<int64_t>(E)}, f32) * 0.04f;
  torch::Tensor res_bf16 = torch::randn({m, static_cast<int64_t>(K)}, bf16);
  torch::Tensor res_f32 = res_bf16.to(torch::kFloat32).contiguous();

  const size_t scratch_bytes = std::max<size_t>(GetDecodeMoeMinScratchBytes(N, topk), 32ULL * 1024 * 1024);
  torch::Tensor scratch = torch::empty({static_cast<int64_t>(scratch_bytes)}, u8);
  torch::Tensor fp8_act = torch::empty({std::max<int64_t>(m * K, m * topk * N)}, u8);
  torch::Tensor fp8_scale = torch::empty({static_cast<int64_t>(m * topk)}, f32);

  torch::Tensor out_bf16 = torch::full({m, static_cast<int64_t>(K)}, -77.0f, bf16);
  DecodeMoeLaunchParams<__nv_bfloat16> dp_bf16;
  dp_bf16.hidden_states = reinterpret_cast<const __nv_bfloat16*>(hs_bf16.data_ptr());
  dp_bf16.output = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());
  dp_bf16.gating_output = gate_f32.data_ptr();
  dp_bf16.gating_is_fp32 = true;
  dp_bf16.e_score_bias = e_bias.data_ptr<float>();
  dp_bf16.renormalize = true;
  dp_bf16.routed_scaling_factor = cfg.spec().routed_scaling_factor;
  dp_bf16.w1 = pw.w1.GetPtr<void>();
  dp_bf16.w2 = pw.w2.GetPtr<void>();
  dp_bf16.w1_scales = pw.w1_scales.GetPtr<void>();
  dp_bf16.w2_scales = pw.w2_scales.GetPtr<void>();
  dp_bf16.w1_global_scale = pw.w1_global_scale.GetPtr<float>();
  dp_bf16.w2_global_scale = pw.w2_global_scale.GetPtr<float>();
  dp_bf16.total_tokens = m;
  dp_bf16.hidden_size = static_cast<int32_t>(K);
  dp_bf16.inter_size = static_cast<int32_t>(N);
  dp_bf16.num_experts = static_cast<int32_t>(E);
  dp_bf16.topk = static_cast<int32_t>(topk);
  dp_bf16.sm_count = context_->device->ext->GetSmCount();
  dp_bf16.swiglu_limit = cfg.spec().swiglu_limit;
  dp_bf16.scratch_base = scratch.data_ptr();
  dp_bf16.scratch_bytes = scratch_bytes;
  dp_bf16.fp8_activation = fp8_act.data_ptr();
  dp_bf16.fp8_scales = fp8_scale.data_ptr<float>();
  LaunchHummingWfp4Afp8DecodeMoe<__nv_bfloat16>(dp_bf16, stream);

  // Without residual: verifies QuantizeTokenRow224<float> zero-init + FP8 quantize.
  torch::Tensor out_f32 = torch::full({m, static_cast<int64_t>(K)}, -77.0f, f32);
  DecodeMoeLaunchParams<float> dp_f32;
  dp_f32.hidden_states = hs_f32.data_ptr<float>();
  dp_f32.output = out_f32.data_ptr<float>();
  dp_f32.gating_output = gate_f32.data_ptr();
  dp_f32.gating_is_fp32 = true;
  dp_f32.e_score_bias = e_bias.data_ptr<float>();
  dp_f32.renormalize = true;
  dp_f32.routed_scaling_factor = cfg.spec().routed_scaling_factor;
  dp_f32.w1 = pw.w1.GetPtr<void>();
  dp_f32.w2 = pw.w2.GetPtr<void>();
  dp_f32.w1_scales = pw.w1_scales.GetPtr<void>();
  dp_f32.w2_scales = pw.w2_scales.GetPtr<void>();
  dp_f32.w1_global_scale = pw.w1_global_scale.GetPtr<float>();
  dp_f32.w2_global_scale = pw.w2_global_scale.GetPtr<float>();
  dp_f32.total_tokens = m;
  dp_f32.hidden_size = static_cast<int32_t>(K);
  dp_f32.inter_size = static_cast<int32_t>(N);
  dp_f32.num_experts = static_cast<int32_t>(E);
  dp_f32.topk = static_cast<int32_t>(topk);
  dp_f32.sm_count = context_->device->ext->GetSmCount();
  dp_f32.swiglu_limit = cfg.spec().swiglu_limit;
  dp_f32.scratch_base = scratch.data_ptr();
  dp_f32.scratch_bytes = scratch_bytes;
  dp_f32.fp8_activation = fp8_act.data_ptr();
  dp_f32.fp8_scales = fp8_scale.data_ptr<float>();
  LaunchHummingWfp4Afp8DecodeMoe<float>(dp_f32, stream);

  // With residual: verifies QuantizeTokenRow224<float> residual pre-copy path.
  torch::Tensor out_f32_res = torch::full({m, static_cast<int64_t>(K)}, -77.0f, f32);
  dp_f32.output = out_f32_res.data_ptr<float>();
  dp_f32.residual = res_f32.data_ptr<float>();
  LaunchHummingWfp4Afp8DecodeMoe<float>(dp_f32, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  EXPECT_GT(out_f32.abs().max().item<float>(), 1e-4f);
  EXPECT_GT(ComputeCosineSimF32(out_f32, out_bf16.to(torch::kFloat32)), 0.99f);
  EXPECT_GT(ComputeCosineSimF32(out_f32_res, out_bf16.to(torch::kFloat32) + res_f32), 0.99f);
}

TEST_F(LayerTest, DecodeScratchBoundsAndEplbGuardTest) {
  // 1. GetDecodeMoeMinScratchBytes must expand above 32 MiB when inter_size > 2048 at 4096 pairs.
  const size_t min_2048 = GetDecodeMoeMinScratchBytes(2048, 8, sizeof(__nv_bfloat16));
  const size_t min_4096 = GetDecodeMoeMinScratchBytes(4096, 8, sizeof(__nv_bfloat16));
  EXPECT_GT(min_4096, min_2048);
  EXPECT_GT(min_4096, 64ULL * 1024 * 1024);

  const size_t min_fp32 = GetDecodeMoeMinScratchBytes(2048, 8, sizeof(float));
  EXPECT_GT(min_fp32, min_2048);

  if (context_->device->ext->GetComputeCapacity() < 89) {
    GTEST_SKIP() << "Requires SM89+ FP8 tensor cores";
  }
  cudaStream_t stream = GetStream(context_);

  // 2. Launching with insufficient scratch_bytes must abort before touching output (sentinel remains intact).
  {
    const Fp4MoeTestConfig& cfg = kV41TP4;
    auto base = GenerateBaseWeights(cfg, 101, 102);
    ProcessedWeights pw = ProcessWeightsHummingW4A8(base, cfg, stream);
    const size_t E = ComputeExpertsPerRank(cfg);
    const size_t N = ComputeInterPerRank(cfg);
    const size_t K = cfg.hidden_size();
    const size_t topk = cfg.topk();
    const int32_t m = 16;

    auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
    auto f32 = bf16.dtype(torch::kFloat32);
    auto i32 = bf16.dtype(torch::kInt32);
    auto u8 = bf16.dtype(torch::kUInt8);

    torch::Tensor hs = torch::randn({m, static_cast<int64_t>(K)}, bf16);
    torch::Tensor out_sentinel = torch::full({m, static_cast<int64_t>(K)}, -77.0f, bf16);
    torch::Tensor ids = torch::zeros({m * static_cast<int64_t>(topk)}, i32);
    torch::Tensor wts = torch::full({m * static_cast<int64_t>(topk)}, 1.0f / topk, f32);
    torch::Tensor tiny_scratch = torch::empty({4096}, u8);
    torch::Tensor fp8_act = torch::empty({m * static_cast<int64_t>(topk * K)}, u8);
    torch::Tensor fp8_scale = torch::empty({m * static_cast<int64_t>(topk)}, f32);

    DecodeMoeLaunchParams<__nv_bfloat16> dp;
    dp.hidden_states = reinterpret_cast<const __nv_bfloat16*>(hs.data_ptr());
    dp.output = reinterpret_cast<__nv_bfloat16*>(out_sentinel.data_ptr());
    dp.topk_ids = ids.data_ptr<int32_t>();
    dp.topk_weights = wts.data_ptr<float>();
    dp.w1 = pw.w1.GetPtr<void>();
    dp.w2 = pw.w2.GetPtr<void>();
    dp.w1_scales = pw.w1_scales.GetPtr<void>();
    dp.w2_scales = pw.w2_scales.GetPtr<void>();
    dp.w1_global_scale = pw.w1_global_scale.GetPtr<float>();
    dp.w2_global_scale = pw.w2_global_scale.GetPtr<float>();
    dp.total_tokens = m;
    dp.hidden_size = static_cast<int32_t>(K);
    dp.inter_size = static_cast<int32_t>(N);
    dp.num_experts = static_cast<int32_t>(E);
    dp.topk = static_cast<int32_t>(topk);
    dp.sm_count = context_->device->ext->GetSmCount();
    dp.scratch_base = tiny_scratch.data_ptr();
    dp.scratch_bytes = 4096;
    dp.fp8_activation = fp8_act.data_ptr();
    dp.fp8_scales = fp8_scale.data_ptr<float>();

    EXPECT_FALSE(LaunchHummingWfp4Afp8DecodeMoe<__nv_bfloat16>(dp, stream));
    dp.scratch_base = nullptr;
    EXPECT_FALSE(LaunchHummingWfp4Afp8DecodeMoe<__nv_bfloat16>(dp, stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_TRUE(out_sentinel.eq(-77.0f).all().item<bool>());
  }

  // 2b. Quantize kernel validation (returns cudaErrorInvalidValue instead of aborting) & E2M1 ties-to-even rounding.
  {
    std::string q_err;
    auto u8_opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
    auto f32_opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
    torch::Tensor dummy = torch::empty({64}, u8_opts);
    torch::Tensor dummy_s = torch::ones({4}, f32_opts);
    EXPECT_EQ(LaunchQuantizeFp8BlockwiseToMxfp4(stream, dummy.data_ptr(), dummy_s.data_ptr<float>(), dummy.data_ptr(),
                                                dummy.data_ptr<uint8_t>(), 1, 32, 32, 0, -1, -1, &q_err),
              cudaErrorInvalidValue);
    EXPECT_FALSE(q_err.empty());
    q_err.clear();
    EXPECT_EQ(LaunchQuantizeFp8BlockwiseToMxfp4(stream, nullptr, dummy_s.data_ptr<float>(), dummy.data_ptr(),
                                                dummy.data_ptr<uint8_t>(), 1, 32, 32, 32, -1, -1, &q_err),
              cudaErrorInvalidValue);
    EXPECT_FALSE(q_err.empty());
    q_err.clear();
    EXPECT_EQ(LaunchQuantizeFp8BlockwiseToMxfp4(stream, dummy.data_ptr(), dummy_s.data_ptr<float>(), dummy.data_ptr(),
                                                dummy.data_ptr<uint8_t>(), 1, 48, 32, 32, -1, -1, &q_err),
              cudaErrorInvalidValue);
    EXPECT_FALSE(q_err.empty());

    // Ties-to-even verification: with amax=6.0 in a 32-element group, scale exp=127 (scale=1.0).
    // All 7 exact midpoints are exactly representable in FP8 E4M3 and must round to even E2M1 codes.
    std::vector<float> vals(32, 6.0f);
    vals[0] = 0.25f;   // tie 0.0 / 0.5 -> 0 (0.0)
    vals[1] = 0.75f;   // tie 0.5 / 1.0 -> 2 (1.0)
    vals[2] = 1.25f;   // tie 1.0 / 1.5 -> 2 (1.0)
    vals[3] = 1.75f;   // tie 1.5 / 2.0 -> 4 (2.0)
    vals[4] = 2.5f;    // tie 2.0 / 3.0 -> 4 (2.0)
    vals[5] = 3.5f;    // tie 3.0 / 4.0 -> 6 (4.0)
    vals[6] = 5.0f;    // tie 4.0 / 6.0 -> 6 (4.0)
    vals[7] = -1.25f;  // negative tie -> -1.0 (sign=1, code=2 -> 0xA)
    torch::Tensor fp8_tie = torch::tensor(vals, f32_opts).to(torch::kFloat8_e4m3fn).reshape({1, 32});
    torch::Tensor scale_one = torch::ones({1, 1}, f32_opts);
    torch::Tensor out_w = torch::empty({1, 16}, u8_opts);
    torch::Tensor out_s = torch::empty({1, 1}, u8_opts);
    ASSERT_EQ(LaunchQuantizeFp8BlockwiseToMxfp4(stream, fp8_tie.data_ptr(), scale_one.data_ptr<float>(),
                                                out_w.data_ptr(), out_s.data_ptr<uint8_t>(), 1, 32, 32, 32, -1, -1,
                                                &q_err),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    torch::Tensor out_w_cpu = out_w.cpu();
    torch::Tensor out_s_cpu = out_s.cpu();
    EXPECT_EQ(out_s_cpu.data_ptr<uint8_t>()[0], 127);
    const uint8_t* p_nib = out_w_cpu.data_ptr<uint8_t>();
    EXPECT_EQ(p_nib[0] & 0xF, 0);
    EXPECT_EQ((p_nib[0] >> 4) & 0xF, 2);
    EXPECT_EQ(p_nib[1] & 0xF, 2);
    EXPECT_EQ((p_nib[1] >> 4) & 0xF, 4);
    EXPECT_EQ(p_nib[2] & 0xF, 4);
    EXPECT_EQ((p_nib[2] >> 4) & 0xF, 6);
    EXPECT_EQ(p_nib[3] & 0xF, 6);
    EXPECT_EQ((p_nib[3] >> 4) & 0xF, 0xA);
  }

  // 3. CanUseDecodePath must reject enable_load_eplb_config=true (EP+EPLB fallback safety).
  {
    const Fp4MoeTestConfig& cfg = kV41EP4;
    const size_t K = cfg.hidden_size();
    RuntimeConfig rc_no_eplb = runtime_config;
    rc_no_eplb.inter_data_type = TYPE_BF16;
    rc_no_eplb.parallel_basic_config.expert_parallel_size = static_cast<int>(cfg.expert_para_size);
    rc_no_eplb.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
    rc_no_eplb.decode_fast_moe_max_tokens = 128;
    rc_no_eplb.enable_load_eplb_config = false;

    auto params = BuildMoeParams(cfg, 64);
    auto base_no_eplb = CreateLayer(Fp4Backend::kHummingW4A8, params, rc_no_eplb, context_, 0);
    auto* layer_no_eplb = static_cast<HummingFusedWfp4Afp8MoeLayer*>(base_no_eplb.get());
    layer_no_eplb->decode_max_m_ = 128;
    layer_no_eplb->decode_max_m_overridden_ = true;
    auto ws_mgr = std::make_shared<LayerWorkspaceManager>(0);
    layer_no_eplb->SetWorkspaceBuffer(ws_mgr->GetWorkspace(layer_no_eplb->GetWorkspaceSize()));
    EXPECT_TRUE(layer_no_eplb->CanUseDecodePath(8, K, /*absorb_shared_expert=*/false,
                                                /*check_global_scales=*/false));

    RuntimeConfig rc_eplb = rc_no_eplb;
    rc_eplb.enable_load_eplb_config = true;
    auto base_eplb = CreateLayer(Fp4Backend::kHummingW4A8, params, rc_eplb, context_, 0);
    auto* layer_eplb = static_cast<HummingFusedWfp4Afp8MoeLayer*>(base_eplb.get());
    layer_eplb->decode_max_m_ = 128;
    layer_eplb->decode_max_m_overridden_ = true;
    layer_eplb->SetWorkspaceBuffer(ws_mgr->GetWorkspace(layer_eplb->GetWorkspaceSize()));
    EXPECT_FALSE(layer_eplb->CanUseDecodePath(8, K, /*absorb_shared_expert=*/false,
                                              /*check_global_scales=*/false));
  }
}

TEST_F(LayerTest, DirectDecodeKernelEpNonZeroLocalExpertStart) {
  if (context_->device->ext->GetComputeCapacity() < 89) {
    GTEST_SKIP() << "Requires SM89+ FP8 tensor cores";
  }
  cudaStream_t stream = GetStream(context_);
  const Fp4MoeTestConfig& cfg = kV41EP4;
  auto base = GenerateBaseWeights(cfg, 119, 123);
  ProcessedWeights pw = ProcessWeightsHummingW4A8(base, cfg, stream);
  const size_t E = ComputeExpertsPerRank(cfg);
  const size_t N = ComputeInterPerRank(cfg);
  const size_t K = cfg.hidden_size();
  const size_t topk = cfg.topk();
  const int32_t m = 8;
  const int32_t local_start = static_cast<int32_t>(E);  // rank 1 window [E, 2*E)

  auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto f32 = bf16.dtype(torch::kFloat32);
  auto i32 = bf16.dtype(torch::kInt32);
  auto u8 = bf16.dtype(torch::kUInt8);

  torch::manual_seed(2027);
  torch::Tensor hs = torch::randn({m, static_cast<int64_t>(K)}, bf16);
  std::vector<int32_t> host_global_ids(static_cast<size_t>(m) * topk, 0);
  std::vector<float> host_weights(static_cast<size_t>(m) * topk, 1.0f / static_cast<float>(topk));
  for (int32_t tok = 0; tok < m; ++tok) {
    for (size_t k = 0; k < topk; ++k) {
      if (tok == 2) {
        // Out-of-window experts only (< local_start and >= local_start + E) -> must output 0.
        host_global_ids[tok * topk + k] = (k % 2 == 0) ? 0 : (local_start + static_cast<int32_t>(E) + 1);
      } else if (k % 2 == 0) {
        host_global_ids[tok * topk + k] = local_start + static_cast<int32_t>((tok * 7 + k) % E);
      } else {
        host_global_ids[tok * topk + k] = static_cast<int32_t>((tok + k) % E);  // other rank
      }
    }
  }

  torch::Tensor ids_dev =
      torch::from_blob(host_global_ids.data(), {static_cast<int64_t>(host_global_ids.size())},
                       torch::TensorOptions().dtype(torch::kInt32))
          .to(i32);
  torch::Tensor wts_dev =
      torch::from_blob(host_weights.data(), {static_cast<int64_t>(host_weights.size())},
                       torch::TensorOptions().dtype(torch::kFloat32))
          .to(f32);

  torch::Tensor out_decode = torch::full({m, static_cast<int64_t>(K)}, -77.0f, bf16);
  const size_t scratch_bytes = std::max<size_t>(GetDecodeMoeMinScratchBytes(N, topk), 32ULL * 1024 * 1024);
  torch::Tensor scratch = torch::empty({static_cast<int64_t>(scratch_bytes)}, u8);
  torch::Tensor fp8_act = torch::empty({std::max<int64_t>(m * K, m * topk * N)}, u8);
  torch::Tensor fp8_scale = torch::empty({static_cast<int64_t>(m * topk)}, f32);

  DecodeMoeLaunchParams<__nv_bfloat16> dp;
  dp.hidden_states = reinterpret_cast<const __nv_bfloat16*>(hs.data_ptr());
  dp.output = reinterpret_cast<__nv_bfloat16*>(out_decode.data_ptr());
  dp.topk_ids = ids_dev.data_ptr<int32_t>();
  dp.topk_weights = wts_dev.data_ptr<float>();
  dp.w1 = pw.w1.GetPtr<void>();
  dp.w2 = pw.w2.GetPtr<void>();
  dp.w1_scales = pw.w1_scales.GetPtr<void>();
  dp.w2_scales = pw.w2_scales.GetPtr<void>();
  dp.w1_global_scale = pw.w1_global_scale.GetPtr<float>();
  dp.w2_global_scale = pw.w2_global_scale.GetPtr<float>();
  dp.total_tokens = m;
  dp.hidden_size = static_cast<int32_t>(K);
  dp.inter_size = static_cast<int32_t>(N);
  dp.num_experts = static_cast<int32_t>(E);
  dp.topk = static_cast<int32_t>(topk);
  dp.sm_count = context_->device->ext->GetSmCount();
  dp.ep_size = static_cast<int32_t>(cfg.expert_para_size);
  dp.local_expert_start = local_start;
  dp.swiglu_limit = cfg.swiglu_limit();
  dp.scratch_base = scratch.data_ptr();
  dp.scratch_bytes = scratch_bytes;
  dp.fp8_activation = fp8_act.data_ptr();
  dp.fp8_scales = fp8_scale.data_ptr<float>();

  LaunchHummingWfp4Afp8DecodeMoe<__nv_bfloat16>(dp, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  auto w1_f32 = DequantFp4WeightGpu(base.w1, base.w1_scales, E, 2 * N, K);
  auto w2_f32 = DequantFp4WeightGpu(base.w2, base.w2_scales, E, K, N);
  auto out_ref = torch::zeros({m, static_cast<int64_t>(K)}, f32);
  auto hs_f32 = hs.to(torch::kFloat32);
  for (int32_t tok = 0; tok < m; ++tok) {
    auto acc = torch::zeros({static_cast<int64_t>(K)}, f32);
    for (size_t k = 0; k < topk; ++k) {
      int32_t local_eid = host_global_ids[tok * topk + k] - local_start;
      if (local_eid < 0 || local_eid >= static_cast<int32_t>(E)) continue;
      float wt = host_weights[tok * topk + k];
      auto g_u = torch::matmul(hs_f32[tok], w1_f32[local_eid].t());
      auto gate = torch::clamp_max(g_u.slice(0, 0, N), cfg.swiglu_limit());
      auto up = torch::clamp(g_u.slice(0, N, 2 * N), -cfg.swiglu_limit(), cfg.swiglu_limit());
      auto mid = (gate * torch::sigmoid(gate)) * up;
      acc = acc + wt * torch::matmul(mid, w2_f32[local_eid].t());
    }
    out_ref[tok] = acc;
  }

  auto out_f32 = out_decode.to(torch::kFloat32);
  EXPECT_TRUE(out_f32[2].eq(0).all().item<bool>());
  EXPECT_GT(ComputeCosineSimF32(out_f32, out_ref), 0.99f);
}

TEST_F(LayerTest, DecodeCrossoverCalibrationAndGuardEdges) {
  if (context_->device->ext->GetComputeCapacity() < 89) {
    GTEST_SKIP() << "Requires SM89+";
  }

  struct EnvGuard {
    const char* name;
    bool had = false;
    std::string old;
    explicit EnvGuard(const char* n) : name(n) {
      if (const char* v = std::getenv(n); v != nullptr) {
        had = true;
        old = v;
      }
    }
    ~EnvGuard() {
      if (had) {
        setenv(name, old.c_str(), 1);
      } else {
        unsetenv(name);
      }
    }
  };

  EnvGuard kernel_path_guard("KSANA_HUMMING_KERNEL_PATH");
  EnvGuard regen_guard("HUMMING_SEARCH_REGENERATE");
  EnvGuard quant_profile_guard("QUANT_PROFILE");
  EnvGuard compile_extend_guard("FP4_COMPILE_EXTEND");
  setenv("FP4_COMPILE_EXTEND", "0", 1);
  setenv("QUANT_PROFILE", "3", 1);

  const std::filesystem::path tmp_cache =
      std::filesystem::temp_directory_path() /
      fmt::format("kllm_decode_calib_test_{}", static_cast<int64_t>(getpid()));
  std::error_code ec;
  std::filesystem::remove_all(tmp_cache, ec);
  std::filesystem::create_directories(tmp_cache, ec);
  struct TmpCleanup {
    std::filesystem::path dir;
    ~TmpCleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_cache};
  setenv("KSANA_HUMMING_KERNEL_PATH", tmp_cache.c_str(), 1);

  // 1. Force full CalibrateDecodeMaxMT execution (bias=true, fused gate, BF16) + s_mem_cache hit.
  if (context_->device->ext->GetComputeCapacity() == 90) {
    auto params = BuildMoeParams(kV41TP4, 64);
    RuntimeConfig rc = runtime_config;
    rc.inter_data_type = TYPE_BF16;
    rc.parallel_basic_config.expert_parallel_size = 1;
    rc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
    rc.decode_fast_moe_max_tokens = 128;

    auto base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc, context_, 0);
    auto* layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(base.get());

    setenv("HUMMING_SEARCH_REGENERATE", "1", 1);
    const int32_t calibrated_bf16 = layer->CalibrateDecodeMaxM();
    EXPECT_GE(calibrated_bf16, 0);
    EXPECT_LE(calibrated_bf16, kDecodeMoeMaxTokens);

    unsetenv("HUMMING_SEARCH_REGENERATE");
    const int32_t cached_mem = layer->CalibrateDecodeMaxM();
    EXPECT_EQ(cached_mem, calibrated_bf16);

    // Null workspace guard + PreprocessWeights global-scale binding + incompatible residual location guard.
    auto saved_ws = std::make_shared<LayerWorkspaceManager>(0)->GetWorkspace(layer->GetWorkspaceSize());
    ASSERT_TRUE(layer->SetWorkspaceBuffer(nullptr).OK());
    EXPECT_FALSE(layer->CanUseDecodePath(1, kV41TP4.hidden_size(), false, false));
    ASSERT_TRUE(layer->SetWorkspaceBuffer(saved_ws).OK());

    cudaStream_t stream = GetStream(context_);
    auto base_w = GenerateBaseWeights(kV41TP4, 119, 123);
    auto pw = ProcessWeightsHummingW4A8(base_w, kV41TP4, stream);
    auto inputs = SetupPersistentInputs(pw, Fp4Backend::kHummingW4A8, stream);
    ASSERT_TRUE(layer->PreprocessWeights(&inputs[2], &inputs[3]).OK());
    EXPECT_TRUE(layer->CanUseDecodePath(1, kV41TP4.hidden_size(), false, true));

    // Host residual tensor triggers !is_compatible_location (residual_fused must stay false).
    auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
    auto f32 = bf16.dtype(torch::kFloat32);
    torch::Tensor hs = torch::randn({1, static_cast<int64_t>(kV41TP4.hidden_size())}, bf16);
    torch::Tensor gate = torch::randn({1, static_cast<int64_t>(kV41TP4.num_experts())}, bf16);
    torch::Tensor e_bias = torch::randn({static_cast<int64_t>(kV41TP4.num_experts())}, f32);
    Tensor h_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kV41TP4.hidden_size()}, hs.data_ptr());
    Tensor g_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kV41TP4.num_experts()}, gate.data_ptr());
    Tensor e_bias_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kV41TP4.num_experts()}, e_bias.data_ptr());
    Tensor out_t(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kV41TP4.hidden_size()});
    Tensor host_res(MemoryLocation::LOCATION_HOST, TYPE_BF16, {1, kV41TP4.hidden_size()});
    Tensor eplb, ws;
    bool fused = true;
    LayerExecContext ctx;
    ctx.residual_input = &host_res;
    ctx.residual_fused_out = &fused;
    layer->decode_max_m_ = 128;
    layer->decode_max_m_overridden_ = true;
    ASSERT_TRUE(layer->Forward(&h_t, &g_t, &inputs[2], &inputs[3], &eplb, &out_t, &ws, &e_bias_t, nullptr, ctx).OK());
    EXPECT_FALSE(fused);
  }

  // 2. CalibrateDecodeMaxMT with EP>1 (use_ep=true, !can_use_fused_gate, InvokeHummingFusedSiluAndMulFp8QuantEp).
  {
    unsetenv("HUMMING_SEARCH_REGENERATE");
    auto params = BuildMoeParams(kV41EP4, 64);
    RuntimeConfig rc = runtime_config;
    rc.inter_data_type = TYPE_BF16;
    rc.parallel_basic_config.expert_parallel_size = static_cast<int>(kV41EP4.expert_para_size);
    rc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
    rc.decode_fast_moe_max_tokens = 128;

    auto base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc, context_, 0);
    auto* layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(base.get());
    setenv("HUMMING_SEARCH_REGENERATE", "1", 1);
    const int32_t calibrated_ep = layer->CalibrateDecodeMaxM();
    EXPECT_GE(calibrated_ep, 0);
    EXPECT_LE(calibrated_ep, kDecodeMoeMaxTokens);
  }

  // 3. CalibrateDecodeMaxMT with use_bias_calib=false (MakeDummyTopkIds branch).
  {
    unsetenv("HUMMING_SEARCH_REGENERATE");
    auto params = BuildMoeParams(kV4FlashTP4, 64);
    RuntimeConfig rc = runtime_config;
    rc.inter_data_type = TYPE_BF16;
    rc.parallel_basic_config.expert_parallel_size = 1;
    rc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
    rc.decode_fast_moe_max_tokens = 128;

    auto base = CreateLayer(Fp4Backend::kHummingW4A8, params, rc, context_, 0);
    auto* layer = static_cast<HummingFusedWfp4Afp8MoeLayer*>(base.get());
    setenv("HUMMING_SEARCH_REGENERATE", "1", 1);
    const int32_t calibrated_no_bias = layer->CalibrateDecodeMaxM();
    EXPECT_GE(calibrated_no_bias, 0);
    EXPECT_LE(calibrated_no_bias, kDecodeMoeMaxTokens);
  }
}

}  // namespace
}  // namespace ksana_llm

#endif  // ENABLE_CUDA
