/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "layers/layer_test_base.h"

#ifdef ENABLE_CUDA

#  include "configure/schedule_config_parser.h"
#  include "csrc/kernels/nvidia/moe/humming_fp4_moe_ops/humming_fp4_moe_ops.h"
#  include "csrc/kernels/nvidia/moe_utils/moe_utils.h"
#  include "csrc/kernels/nvidia/others/humming/preprocess/humming_preprocess.h"
#  include "csrc/kernels/nvidia/others/sglang/main/marlin_moe_wna16/marlin_moe_wna16_preprocess.h"
#  include "csrc/utils/nvidia/workspace.h"
#  include "device/nvidia/cuda_utils.h"
#  include "kernels/nvidia/triton_wrapper.h"
#  include "layers/base_moe_layer.h"
#  include "layers/humming_fused_wfp4a16_moe_layer.h"
#  include "layers/humming_fused_wfp4a4_moe_layer.h"
#  include "layers/humming_fused_wfp4afp8_moe_layer.h"
#  include "layers/humming_grouped_wfp4a4_moe_layer.h"
#  include "layers/marlin_fused_wfp4a16_moe_layer.h"
#  include "layers/moe_layer.h"
#  include "layers/moe_layer_factory.h"
#  include "layers/moe_perf_stats.h"
#  include "layers/nvidia/humming_jit_cache.h"
#  include "utils/tensor.h"

#  include "wfp4_moe_layer_test_common.h"
#  include "wfp4_moe_layer_test_config.h"
#  include "wfp4_moe_layer_test_perf.h"
#  include "wfp4_moe_layer_test_print.h"
#  include "wfp4_moe_layer_test_ref.h"
#  include "moe_tp_ep_test.h"

namespace ksana_llm {
#if (defined(HAS_SM120) || defined(HAS_SM120A))

using llm_kernels::nvidia::moe::InvokeHummingMoeFp4Quant;
using llm_kernels::nvidia::moe::InvokeHummingFp4MoeMulSum;
#endif

TEST_F(LayerTest, HummingSearchUsesExistingCommunicationGroup) {
  NvidiaDeviceContextExtension<DEVICE_TYPE_NVIDIA> uninitialized(nullptr);
  EXPECT_TRUE(uninitialized.GetNCCLGroupKey().empty());

  const auto uid = context_->device->ext->GetNCCLUniqueID();
  const auto group_key = context_->device->ext->GetNCCLGroupKey();
  ASSERT_EQ(group_key.size(), sizeof(uid.internal));
  EXPECT_EQ(group_key, std::string(uid.internal, sizeof(uid.internal)));

  auto peer = std::make_shared<DeviceContext>(1);
  peer->ext->InitNcclParam(uid);
  EXPECT_EQ(peer->ext->GetNCCLGroupKey(), group_key);
  auto other = std::make_shared<DeviceContext>(1);
  other->ext->InitNcclParam(GenerateNCCLUniqueID());
  EXPECT_NE(other->ext->GetNCCLGroupKey(), group_key);
}

// ===========================================================================
// Full benchmark + accuracy driver for one config.
//
// Serialized design: base weights + max-size input data are generated once,
// then each backend is tested independently and its resources freed before
// the next backend starts.  After perf measurement, dequantized FP32 weights
// are computed for accuracy reference (TP configs only).
//
// Uses accuracy-friendly data (constrained E8M0 scales [119,123), swiglu_limit=10)
// so that GPU reference comparison can run alongside performance measurement.
// Accuracy verification is skipped for EP configs (expert_map remapping not
// modeled in the GPU reference).
// ===========================================================================
void RunBenchmarkForConfig(const Fp4MoeTestConfig& cfg, std::shared_ptr<Context> context,
                           RuntimeConfig& base_runtime_config) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  const int compute_capacity = context->device->ext->GetComputeCapacity();
  if (compute_capacity != 90 && compute_capacity != 120) {
    GTEST_SKIP() << "Requires SM90 or SM120, got " << compute_capacity;
#else
  if (context->device->ext->GetComputeCapacity() != 90) {
    GTEST_SKIP() << "Requires SM90+";
#endif
  }

  // FP4_COMPILE_EXTEND controls whether the humming JIT compiler compiles
  // extend/variant kernel configs (beyond the always-compiled heuristic set).
  // If the user has set it externally, respect their choice.  Otherwise default
  // to 0 (extend configs skipped) so the test exercises the profiling path
  // (QUANT_PROFILE defaults to 15 inside the layer) without paying the
  // multi-minute JIT compilation cost of extend/variant cubins.
  // This keeps CI/CD fast while still covering Preprocess/ProfileAllBuckets.
  if (std::getenv("FP4_COMPILE_EXTEND") == nullptr) {
    setenv("FP4_COMPILE_EXTEND", "0", 1);
  }

  std::vector<BackendSpec> selected_backends = ParseRequestedBackends();
  KLLM_LOG_INFO << fmt::format("FP4_BACKENDS: running {} backends", selected_backends.size());

  constexpr int kDeviceRank = 0;
  cudaStream_t stream = GetStream(context);
  size_t K = cfg.hidden_size();
  size_t E = cfg.num_experts();
  size_t max_ntok = GetTokenSizes().back();
  const bool is_ep = (cfg.expert_para_size > 1);

  // Accuracy constants (applied to all configs; EP skips comparison)
  // Backend cosine-sim thresholds now live in MasterBackendSpecs() (BackendSpec::cos_threshold).
  // Activation params (swiglu_limit) come from cfg (ModelSpec).
  constexpr int kScaleLo = 119;
  constexpr int kScaleHi = 123;

  // Configure EP so layers properly simulate expert parallelism:
  // sets global_expert_para_size_ = ep_size * expert_world_size, triggers EP
  // routing (ExpertMap + InvokeMoeAlignBlockSize with EP flag) in Forward.
  base_runtime_config.parallel_basic_config.expert_parallel_size = cfg.expert_para_size;

  // =========================================================================
  // 1. Generate base weights once (seed 777, constrained scales for accuracy)
  // =========================================================================
  torch::manual_seed(777);
  torch::cuda::manual_seed(777);
  ProcessedWeights base = GenerateBaseWeights(cfg, kScaleLo, kScaleHi);

  // =========================================================================
  // 2. Pre-generate max-size input data (seed 888).
  //    All backends slice from these, guaranteeing identical inputs per M.
  // =========================================================================
  torch::manual_seed(888);
  torch::cuda::manual_seed(888);
  auto bf16_opt = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kBFloat16);
  torch::Tensor hs_full = torch::randn({static_cast<int64_t>(max_ntok), static_cast<int64_t>(K)}, bf16_opt);
  torch::Tensor gate_full = torch::randn({static_cast<int64_t>(max_ntok), static_cast<int64_t>(E)}, bf16_opt);

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // V4.1 has correction bias; V4 routes directly from the raw scores.
  torch::Tensor e_score_bias;
  if (cfg.use_e_score_correction_bias()) {
    torch::manual_seed(999);
    torch::cuda::manual_seed(999);
    auto f32_opt = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kFloat32);
    e_score_bias = torch::randn({static_cast<int64_t>(E)}, f32_opt);
  }
#else
  // e_score_correction_bias: 1-D float32 [num_experts], generated with a distinct
  // seed (999) so it is independent of gate_full (seed 888). All models use
  // e_score_correction_bias (noaux_tc routing), so always generate it.
  torch::manual_seed(999);
  torch::cuda::manual_seed(999);
  auto f32_opt = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kFloat32);
  torch::Tensor e_score_bias = torch::randn({static_cast<int64_t>(E)}, f32_opt);
#endif

  const void* hs_ptr = hs_full.data_ptr();
  const void* gate_ptr = gate_full.data_ptr();

  // =========================================================================
  // 3. Shared params (swiglu_limit for accuracy; perf unaffected)
  // =========================================================================
  auto params = BuildMoeParams(cfg, max_ntok);

  // Pre-compute expert routing stats for all token sizes (shared across backends).
  // Uses the same gate_full tensor that all backends slice from.
  std::vector<RoutingStats> routing_stats;
  routing_stats.reserve(GetTokenSizes().size());
  for (size_t num_tokens : GetTokenSizes()) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    routing_stats.push_back(ComputeRoutingStats(cfg, num_tokens, gate_full, e_score_bias));
#else
    routing_stats.push_back(ComputeRoutingStats(cfg, num_tokens, gate_full));
#endif
  }

  std::vector<std::vector<BenchResult>> all_results;
  std::vector<std::vector<torch::Tensor>> all_outputs;  // [backend][token_size]

  // =========================================================================
  // 4-6. Run each backend (serialized)
  // =========================================================================
  auto run_backend = [&](Fp4Backend backend) {
    ProcessedWeights pw;
    switch (backend) {
      case Fp4Backend::kMarlin:
        pw = ProcessWeightsMarlin(base, cfg, stream);
        break;
      case Fp4Backend::kHummingW4A16:
        pw = ProcessWeightsHummingW4A16(base, cfg, stream);
        break;
      case Fp4Backend::kHummingW4A8:
        pw = ProcessWeightsHummingW4A8(base, cfg, stream);
#if (defined(HAS_SM120) || defined(HAS_SM120A))
        break;
      case Fp4Backend::kHummingFusedW4A4:
      case Fp4Backend::kHummingW4A4:
        pw = ProcessWeightsHummingW4A4(base, cfg, stream);
#endif
        break;
      default:
        KLLM_THROW(fmt::format("Unsupported backend: {}", static_cast<int>(backend)));
    }
    StreamSynchronize(context->device->GetPrimaryComputeStream());

    RuntimeConfig rc = base_runtime_config;
    rc.inter_data_type = TYPE_BF16;
    auto layer = CreateLayer(backend, params, rc, context, kDeviceRank);

    auto inputs = SetupPersistentInputs(pw, backend, stream);
    cudaStreamSynchronize(stream);

    if (backend == Fp4Backend::kMarlin) {
      auto [results, outputs] = RunBenchmark(static_cast<MarlinFusedWfp4A16MoeLayer*>(layer.get()), inputs, cfg, stream,
                                             hs_ptr, gate_ptr, routing_stats, backend, e_score_bias);
      all_results.push_back(std::move(results));
      all_outputs.push_back(std::move(outputs));
    } else if (backend == Fp4Backend::kHummingW4A16) {
      auto [results, outputs] = RunBenchmark(static_cast<HummingFusedWfp4A16MoeLayer*>(layer.get()), inputs, cfg,
                                             stream, hs_ptr, gate_ptr, routing_stats, backend, e_score_bias);
      all_results.push_back(std::move(results));
      all_outputs.push_back(std::move(outputs));
    } else if (backend == Fp4Backend::kHummingW4A8) {
      auto [results, outputs] = RunBenchmark(static_cast<HummingFusedWfp4Afp8MoeLayer*>(layer.get()), inputs, cfg,
#if (defined(HAS_SM120) || defined(HAS_SM120A))
                                              stream, hs_ptr, gate_ptr, routing_stats, backend, e_score_bias);
      all_results.push_back(std::move(results));
      all_outputs.push_back(std::move(outputs));
    } else if (backend == Fp4Backend::kHummingW4A4 || backend == Fp4Backend::kHummingFusedW4A4) {
      auto [results, outputs] = RunBenchmark(static_cast<HummingGroupedWfp4A4MoeLayer*>(layer.get()), inputs, cfg,
#endif
                                             stream, hs_ptr, gate_ptr, routing_stats, backend, e_score_bias);
      all_results.push_back(std::move(results));
      all_outputs.push_back(std::move(outputs));
    }
  };

  for (const auto& spec : selected_backends) {
    run_backend(spec.backend);
  }

  // =========================================================================
  // 7. Print performance results
  // =========================================================================
  PrintLatencyTable(cfg.name, all_results, selected_backends);
  PrintExpertRoutingSummary(cfg.name, cfg, all_results, selected_backends);
  PrintEffectiveTFLOPS(cfg.name, all_results, selected_backends);
  PrintRealTFLOPS(cfg.name, all_results, selected_backends);
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  PrintCostModelSanityChecks(cfg.name, all_results, selected_backends);
#endif
  PrintEffectiveBandwidth(cfg.name, all_results, selected_backends);
  PrintRealBandwidth(cfg.name, all_results, selected_backends);

  // Humming-only detailed analysis (printed for all configs, TP and EP)
  PrintJitKernelTable(cfg.name, cfg);
  PrintSelectedKernels(cfg.name, all_results, selected_backends);
  PrintHummingNonGemmBreakdown(cfg.name, all_results, selected_backends);

  // Write CSV files if FP4_PERF_CSV=1 (terminal printing is unaffected).
  WritePerfCsv(cfg.name, cfg, all_results, selected_backends);

  // =========================================================================
  // 8. Accuracy verification (TP configs only)
  //    Each selected backend independently compared against GPU torch reference.
  // =========================================================================
  if (is_ep) {
    return;
  }

  auto accuracy_results = VerifyAccuracy(base, cfg, all_outputs, selected_backends, hs_full, gate_full, e_score_bias);
  for (const auto& r : accuracy_results) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
    KLLM_LOG_INFO << fmt::format("{} accuracy: {} M={} cos_sim={:.4f} (threshold {:.2f}, {})", cfg.name, r.spec->name,
                                 r.num_tokens, r.cos_sim, r.threshold, r.passed ? "PASS" : "FAIL");
  }
  for (const auto& r : accuracy_results) {
#endif
    EXPECT_TRUE(r.passed) << cfg.name << " " << r.spec->name << " M=" << r.num_tokens << " cos_sim=" << r.cos_sim
                          << " (threshold " << r.threshold << ")";
  }
}

// Coverage-only test (no Forward): create each FP4 layer under DeepEP-normal config
// and query workspace sizing. Exercises the DeepEP worst-recv-tokens sizing branch in
// GetWorkspaceSizeT / dispatch-recv-capacity bookkeeping that the default BF16 TP runs
// never reach. Forward dispatch itself needs a real multi-rank DeepEP environment, so
// the test stops right after workspace setup. Humming profiling is skipped
// (QUANT_PROFILE=0) since it is unrelated to workspace sizing and exercised elsewhere.
TEST_F(LayerTest, DeepEPNormalWorkspaceSize) {
  const Fp4MoeTestConfig& cfg = kV4FlashEP4;
  RuntimeConfig rc = runtime_config;
  rc.parallel_basic_config.expert_parallel_size = cfg.expert_para_size;
  rc.moe_all_to_all_mode = MoeAllToAllMode::DEEPEP_NORMAL;
  rc.inter_data_type = TYPE_BF16;
  setenv("QUANT_PROFILE", "0", 1);
  auto params = BuildMoeParams(cfg, GetTokenSizes().back());
  for (Fp4Backend backend : {Fp4Backend::kMarlin, Fp4Backend::kHummingW4A16, Fp4Backend::kHummingW4A8}) {
    auto layer = CreateLayer(backend, params, rc, context_, 0);
    EXPECT_GT(layer->GetWorkspaceSize(), 0u);
  }
}

#if (defined(HAS_SM120) || defined(HAS_SM120A))
// Exercise the full FP4 data plane at V4.1 dimensions, including rank-0
// EP drops, the last local expert, align-4 padding and workspace reuse.
// A per-row text/VL bias in the independent reference also checks the
// execution-context wiring rather than just calling the gate in isolation.
void CheckW4A4V41EP8Accuracy(std::shared_ptr<Context> context, RuntimeConfig rc, bool use_vl, bool indexed = false) {
  if (context->device->ext->GetComputeCapacity() != 120) GTEST_SKIP() << "Requires SM120 MXFP4";
  const auto& cfg = kV41EP8;
  const char* profile_env = std::getenv("QUANT_PROFILE");
  const bool had_profile = profile_env != nullptr;
  const std::string saved_profile = had_profile ? profile_env : "";
  setenv("QUANT_PROFILE", "0", 1);
  rc.inter_data_type = TYPE_BF16;
  rc.parallel_basic_config.expert_parallel_size = 8;
  rc.parallel_basic_config.expert_world_size = 1;
  rc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
  MoeLayerFactory factory(rc, 0, context);
  auto layer = factory.CreateLayer(TYPE_FP4_E2M1FN_x2, TYPE_BF16, TYPE_BF16, BuildMoeParams(cfg, 65), MOE_QUANT_GPTQ,
                                   indexed ? HUMMING_FUSED_W4A4_MOE_BACKEND : HUMMING_W4A4_MOE_BACKEND);
  if (had_profile) {
    setenv("QUANT_PROFILE", saved_profile.c_str(), 1);
  } else {
    unsetenv("QUANT_PROFILE");
  }
  ASSERT_NE(dynamic_cast<HummingGroupedWfp4A4MoeLayer*>(layer.get()), nullptr);
  if (use_vl) {
    EXPECT_TRUE(layer->SupportsVlRouting());
  }
  auto workspace_mgr = std::make_shared<LayerWorkspaceManager>(0);
  layer->SetWorkspaceBuffer(workspace_mgr->GetWorkspace(layer->GetWorkspaceSize()));

  cudaStream_t stream = GetStream(context);
  torch::manual_seed(1741);
  torch::cuda::manual_seed(1741);
  auto base = GenerateBaseWeights(cfg, 119, 123);
  ProcessedWeights pw;
  pw = ProcessWeightsHummingW4A4(base, cfg, stream);
  auto backend = indexed ? Fp4Backend::kHummingFusedW4A4 : Fp4Backend::kHummingW4A4;
  auto inputs = SetupPersistentInputs(pw, backend, stream);
  ASSERT_EQ(inputs[2].weight_scales, &pw.w1_scales);
  ASSERT_EQ(inputs[3].weight_scales, &pw.w2_scales);
  const size_t E = ComputeExpertsPerRank(cfg), N = cfg.inter_size(), K = cfg.hidden_size();
  auto w1 = DequantFp4WeightGpu(base.w1, base.w1_scales, E, 2 * N, K);
  auto w2 = DequantFp4WeightGpu(base.w2, base.w2_scales, E, K, N);
  auto f32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
  auto bf16 = f32.dtype(torch::kBFloat16);
  auto hs = torch::randn({65, static_cast<int64_t>(K)}, bf16);
  auto gates = (torch::randn({65, 384}, f32) * 0.1f).to(torch::kBFloat16);
  auto text_bias = torch::zeros({384}, f32);
  auto vl_bias = torch::zeros({384}, f32);
  for (int e : {0, 2, 47, 48, 100, 383}) text_bias[e] = 5.f;
  for (int e : {1, 46, 49, 101, 200, 383}) vl_bias[e] = 5.f;
  // This row has no rank-local expert and must reduce to zero.
  gates[0].fill_(-100.f);
  gates[0].slice(0, 60, 66).fill_(100.f);
  auto ids = torch::arange(65, f32.dtype(torch::kInt32)).remainder(2);
  Tensor text_bias_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {384}, text_bias.data_ptr());
  Tensor vl_bias_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {384}, vl_bias.data_ptr());
  LayerExecContext exec_ctx;
  if (use_vl) {
    exec_ctx.vl_correction_bias = &vl_bias_t;
    exec_ctx.image_token_id = 1;
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (size_t m : {7, 33, 1, 65, 4}) {
    SCOPED_TRACE(fmt::format("M={} VL={}", m, use_vl));
    Tensor hidden(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K}, hs.data_ptr());
    Tensor gate(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, 384}, gates.data_ptr());
    Tensor input_ids(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {m}, ids.data_ptr());
    Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, K});
    Tensor eplb_map, workspace;
    ASSERT_TRUE(layer->Forward(&hidden, &gate, &inputs[2], &inputs[3], &eplb_map, &output, &workspace,
                               &text_bias_t, use_vl ? &input_ids : nullptr, exec_ctx).OK());
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    auto actual = torch::from_blob(output.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(K)}, bf16)
                      .to(torch::kFloat32);
    auto row_bias = use_vl ? torch::where(ids.slice(0, 0, m).eq(1).unsqueeze(1), vl_bias, text_bias) : text_bias;
    auto ref = GpuRefFp4MoeForward(w1, w2, cfg, hs.slice(0, 0, m), gates.slice(0, 0, m), backend, row_bias)
                   .to(torch::kBFloat16)
                   .to(torch::kFloat32);
    EXPECT_TRUE(actual.isfinite().all().item<bool>());
    EXPECT_TRUE(actual[0].eq(0).all().item<bool>());
    if (m > 1) {
      float cosine = CosineSim(actual, ref);
      KLLM_LOG_INFO << fmt::format("W4A4 V41 EP8 M={} VL={} reference cosine={:.7f}", m, use_vl, cosine);
      EXPECT_GT(cosine, 0.999f);
      EXPECT_LT((actual - ref).norm().item<float>() / ref.norm().item<float>(), 0.03f);
    }
  }
}

TEST_F(LayerTest, W4A4V41EP8Accuracy) { CheckW4A4V41EP8Accuracy(context_, runtime_config, false); }
TEST_F(LayerTest, W4A4V41EP8VlRouting) { CheckW4A4V41EP8Accuracy(context_, runtime_config, true); }

TEST_F(LayerTest, W4A4IndexedV41EP8Accuracy) { CheckW4A4V41EP8Accuracy(context_, runtime_config, false, true); }
TEST_F(LayerTest, W4A4IndexedV41EP8VlRouting) { CheckW4A4V41EP8Accuracy(context_, runtime_config, true, true); }

TEST_F(LayerTest, W4A4IndexedSparseQuantLayout) {
  using namespace llm_kernels::nvidia;
  using namespace llm_kernels::nvidia::moe;
  cudaStream_t stream = GetStream(context_);
  auto opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
  for (int rows : {1, 33, 257}) {
    auto ids = torch::randint(-1, 8, {rows}, opts);
    if (rows == 33) ids.fill_(-1);
    int capacity = rows + 8 * 127;
    auto sorted = torch::empty({capacity}, opts), experts = torch::empty({capacity / 128 + 1}, opts);
    auto total = torch::empty({1}, opts), cumsum = torch::empty({9}, opts);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    InvokeSglMoeAlignBlockSize<int32_t, true>(ids.data_ptr<int32_t>(), sorted.data_ptr<int32_t>(),
                                              experts.data_ptr<int32_t>(), total.data_ptr<int32_t>(), capacity, 8, 128,
                                              rows, cumsum.data_ptr<int32_t>(), stream);
    for (int width : {512, 2304, 5120}) {
      auto input = torch::randn({rows, 2 * width}, opts.dtype(torch::kBFloat16));
      auto packed = torch::full({rows, width / 2}, 0x5a, opts.dtype(torch::kUInt8));
      auto sf = torch::full({rows, width / 32}, 0x5a, opts.dtype(torch::kUInt8));
      auto ref = torch::empty_like(packed), ref_sf = torch::empty({width / 128, (rows + 3) / 4 * 4, 4}, sf.options());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      InvokeHummingMoeFp4Quant(reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()), ref.data_ptr(),
                               ref_sf.data_ptr(), width, rows, true, 10.f, nullptr, ids.data_ptr<int32_t>(), stream);
      InvokeHummingMoeFp4SiluQuantIndexed(reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()), packed.data_ptr(),
                                          sf.data_ptr(), width, rows, 10.f, sorted.data_ptr<int32_t>(),
                                          total.data_ptr<int32_t>(), capacity, stream);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      auto valid = ids.ge(0);
      auto sf_rows = ref_sf.permute({1, 0, 2}).reshape({(rows + 3) / 4 * 4, width / 32}).slice(0, 0, rows);
      EXPECT_TRUE(packed.index({valid}).equal(ref.index({valid})));
      EXPECT_TRUE(sf.index({valid}).equal(sf_rows.index({valid})));
      EXPECT_TRUE(packed.index({~valid}).eq(0x5a).all().item<bool>());
      EXPECT_TRUE(sf.index({~valid}).eq(0x5a).all().item<bool>());
    }
  }
}

TEST_F(LayerTest, W4A4GroupedQuantLayout) {
  using namespace llm_kernels::nvidia::moe;
  if (context_->device->ext->GetComputeCapacity() != 120) GTEST_SKIP() << "Requires SM120";
  cudaStream_t stream = GetStream(context_);
  auto i32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
  auto u8 = i32.dtype(torch::kUInt8);
  for (int tokens : {1, 7, 33, 257}) {
    constexpr int experts = 8, topk = 6, tail = 128;
    const int pairs = tokens * topk, rows = (pairs + 3 * std::min(experts, pairs) + 3) / 4 * 4;
    auto ids = torch::randint(-1, experts, {pairs}, i32);
    if (tokens == 33) ids.fill_(-1);  // all EP pairs dropped
    auto layout = torch::empty({experts + 1}, i32), ranks = torch::empty({experts}, i32);
    auto src_pair = torch::full({rows}, 123456, i32), inverse = torch::empty({pairs}, i32);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    InvokeHummingMoeBuildLayout(ids.data_ptr<int32_t>(), layout.data_ptr<int32_t>(), ranks.data_ptr<int32_t>(),
                                src_pair.data_ptr<int32_t>(), pairs, experts, rows, tail, stream);
    InvokeHummingMoeAssignPairs(ids.data_ptr<int32_t>(), ranks.data_ptr<int32_t>(), src_pair.data_ptr<int32_t>(),
                                inverse.data_ptr<int32_t>(), pairs, experts, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    int total = layout[experts].item<int>(), initialized = std::min(rows, total + tail);
    EXPECT_EQ(total % 4, 0);
    if (initialized < rows) {
      EXPECT_TRUE(src_pair.slice(0, initialized).eq(123456).all().item<bool>());
    }
    for (int width : {512, 2304, 5120}) {
      for (bool silu : {false, true}) {
        SCOPED_TRACE(fmt::format("tokens={} width={} silu={}", tokens, width, silu));
        auto input = torch::randn({silu ? rows : tokens, width * (silu ? 2 : 1)}, u8.dtype(torch::kBFloat16));
        auto actual = torch::full({rows, width / 2}, 0x5a, u8);
        auto actual_sf = torch::full({width / 128, rows, 4}, 0x5a, u8);
        auto ref = torch::zeros_like(actual), ref_sf = torch::full_like(actual_sf, 127);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        if (silu) {
          InvokeHummingMoeFp4Quant(reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()), ref.data_ptr(),
              ref_sf.data_ptr(), width, rows, true, 10.f, layout.data_ptr<int32_t>() + experts,
              src_pair.data_ptr<int32_t>(), stream);
        } else {
          auto raw = torch::empty({tokens, width / 2}, u8);
          auto raw_sf = torch::empty({width / 128, (tokens + 3) / 4 * 4, 4}, u8);
          InvokeHummingMoeFp4Quant(reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()), raw.data_ptr(),
                                   raw_sf.data_ptr(), width, tokens, false, 0.f, nullptr, nullptr, stream);
          InvokeHummingMoeGatherFp4Padded(raw.data_ptr(), ref.data_ptr(), raw_sf.data_ptr(), ref_sf.data_ptr(),
              src_pair.data_ptr<int32_t>(), layout.data_ptr<int32_t>() + experts, topk, width,
              (tokens + 3) / 4 * 4, rows, tail, stream);
          ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);  // raw buffers' lifetime
        }
        InvokeHummingMoeFp4QuantContiguous(reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()), actual.data_ptr(),
            actual_sf.data_ptr(), width, rows, silu, 10.f, layout.data_ptr<int32_t>() + experts,
            src_pair.data_ptr<int32_t>(), topk, tail, stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_TRUE(actual.slice(0, 0, initialized).equal(ref.slice(0, 0, initialized)));
        EXPECT_TRUE(actual_sf.slice(1, 0, initialized).equal(ref_sf.slice(1, 0, initialized)));
        if (initialized < rows) {
          EXPECT_TRUE(actual.slice(0, initialized).eq(0x5a).all().item<bool>());
          EXPECT_TRUE(actual_sf.slice(1, initialized).eq(0x5a).all().item<bool>());
        }
      }
    }
  }
}

TEST_F(LayerTest, W4A4DeepEPNormalWorkspaceSize) {
  RuntimeConfig rc = runtime_config;
  rc.parallel_basic_config.expert_parallel_size = 4;
  rc.parallel_basic_config.expert_world_size = 1;
  rc.parallel_basic_config.attn_data_parallel_size = 1;
  rc.inter_data_type = TYPE_BF16;
  const char* profile = std::getenv("QUANT_PROFILE");
  const std::string saved_profile = profile ? profile : "";
  const bool had_profile = profile != nullptr;
  setenv("QUANT_PROFILE", "0", 1);
  auto params = BuildMoeParams(kV4FlashEP4, 32);
  rc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
  auto local = CreateLayer(Fp4Backend::kHummingW4A4, params, rc, context_, 0);
  const size_t local_size = local->GetWorkspaceSize();
  rc.moe_all_to_all_mode = MoeAllToAllMode::DEEPEP_NORMAL;
  auto dispatched = CreateLayer(Fp4Backend::kHummingW4A4, params, rc, context_, 0);
  EXPECT_GT(dispatched->GetWorkspaceSize(), local_size);
  if (had_profile) {
    setenv("QUANT_PROFILE", saved_profile.c_str(), 1);
  } else {
    unsetenv("QUANT_PROFILE");
  }
}

// Compare the optimized quantizer to the original AOT implementation, including
// non-multiple-of-four row counts and quantization across multiple CTA tiles.
TEST_F(LayerTest, W4A4QuantCompatibility) {
  if (context_->device->ext->GetComputeCapacity() != 120) GTEST_SKIP();
  torch::manual_seed(314);
  auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto u8 = bf16.dtype(torch::kUInt8);
  auto stream = GetStream(context_);
  for (int width : {512, 4096}) {
    for (int rows : {1, 3, 33, 257}) {
      for (bool silu : {false, true}) {
        SCOPED_TRACE(fmt::format("width={} rows={} silu={}", width, rows, silu));
        auto input = torch::randn({rows, width * (silu ? 2 : 1)}, bf16) * 8;
        auto packed = torch::empty({rows, width / 2}, u8);
        auto expected = torch::empty_like(packed);
        auto scales = torch::zeros({width / 128, (rows + 3) / 4 * 4, 4}, u8);
        auto expected_scales = torch::zeros_like(scales);
        cudaDeviceSynchronize();
        auto* x = reinterpret_cast<const __nv_bfloat16*>(input.data_ptr());
        if (silu) {
          Singleton<TritonWrapper>::GetInstance()->InvokeHummingFusedSiluAndMulFp4QuantEp<__nv_bfloat16>(
              x, expected_scales.data_ptr(), expected.data_ptr(), width, rows, 16, false, stream);
        } else {
          Singleton<TritonWrapper>::GetInstance()->InvokeHummingFp4Quant<__nv_bfloat16>(
              x, expected_scales.data_ptr(), expected.data_ptr(), width, rows, stream);
        }
        InvokeHummingMoeFp4Quant(x, packed.data_ptr(), scales.data_ptr(), width, rows,
                                silu, 10.f, nullptr, nullptr, stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_TRUE(torch::equal(scales, expected_scales));
        EXPECT_TRUE(torch::equal(packed, expected));
      }
    }
  }
}

TEST_F(LayerTest, W4A4QuantPadding) {
  if (context_->device->ext->GetComputeCapacity() != 120) GTEST_SKIP();
  constexpr int rows = 7, width = 512;
  auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto u8 = bf16.dtype(torch::kUInt8);
  auto i32 = bf16.dtype(torch::kInt32);
  auto input = torch::randn({rows, width * 2}, bf16);
  auto reference_input = input.clone();
  for (int row : {0, 3, 6}) {
    input[row].fill_(std::numeric_limits<float>::quiet_NaN());
    reference_input[row].zero_();
  }
  auto src_pair = torch::tensor({-1, 0, 1, -1, 2, 3, -1}, i32);
  auto valid_rows = torch::full({1}, 6, i32);
  auto packed = torch::empty({rows, width / 2}, u8);
  auto expected = torch::empty_like(packed);
  auto scales = torch::zeros({width / 128, 8, 4}, u8);
  auto expected_scales = torch::zeros_like(scales);
  auto stream = GetStream(context_);
  cudaDeviceSynchronize();
  Singleton<TritonWrapper>::GetInstance()->InvokeHummingFusedSiluAndMulFp4QuantEp<__nv_bfloat16>(
      reinterpret_cast<const __nv_bfloat16*>(reference_input.data_ptr()), expected_scales.data_ptr(),
      expected.data_ptr(), width, rows, 16, false, stream);
  InvokeHummingMoeFp4Quant(reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()), packed.data_ptr(),
                          scales.data_ptr(), width, rows, true, 10.f, valid_rows.data_ptr<int32_t>(),
                          src_pair.data_ptr<int32_t>(), stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  for (int row : {0, 3, 6}) expected_scales.select(1, row).fill_(127);
  EXPECT_TRUE(torch::equal(packed, expected));
  EXPECT_TRUE(torch::equal(scales, expected_scales));
}

// The inverse map must preserve pair order, omit non-local experts and write
// zeros when a token has no local experts. Poisoned unused rows catch accidental
// reads of align-4 padding (including NaN multiplied by a zero weight).
TEST_F(LayerTest, W4A4ContiguousReduction) {
  if (context_->device->ext->GetComputeCapacity() != 120) GTEST_SKIP();
  torch::manual_seed(315);
  constexpr int tokens = 7, topk = 6, pairs = tokens * topk;
  auto bf16 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto stream = GetStream(context_);
  for (int hidden : {4096, 7168}) {
    auto rows = torch::randn({pairs + 4, hidden}, bf16);
    rows.slice(0, pairs).fill_(std::numeric_limits<float>::quiet_NaN());
    auto map = torch::randperm(pairs, bf16.dtype(torch::kInt64));
    map.slice(0, 0, topk).fill_(-1);  // token with no local experts
    map.index_put_({topk + 2}, -1);   // partially local token
    auto weights = torch::rand({tokens, topk}, bf16.dtype(torch::kFloat32));
    auto dense = rows.index_select(0, torch::clamp_min(map, 0));
    auto ids = map.to(torch::kInt32).contiguous();
    auto output = torch::empty({tokens, hidden}, bf16);
    auto expected = torch::empty_like(output);
    cudaDeviceSynchronize();
    Singleton<TritonWrapper>::GetInstance()->InvokeHummingMoeFusedMulSum<__nv_bfloat16>(
        dense.data_ptr(), weights.data_ptr<float>(), ids.data_ptr(), expected.data_ptr(),
        tokens, topk, hidden, true, stream);
    InvokeHummingFp4MoeMulSum(reinterpret_cast<const __nv_bfloat16*>(rows.data_ptr()), weights.data_ptr<float>(),
                             ids.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
                             tokens, topk, hidden, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_TRUE(torch::equal(output, expected));
  }
}
#endif

// Benchmark model coverage: V4 TP4/EP4 and V4.1 EP8.
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
TEST_F(LayerTest, HummingW4A8AlignmentWorkspaceCapacity) {
  if (context_->device->ext->GetComputeCapacity() != 120) GTEST_SKIP();
  const char* profile = std::getenv("QUANT_PROFILE");
  const std::string saved_profile = profile ? profile : "";
  const bool had_profile = profile != nullptr;
  setenv("QUANT_PROFILE", "0", 1);
  RuntimeConfig rc = runtime_config;
  rc.parallel_basic_config.expert_parallel_size = kV41EP8.expert_para_size;
  rc.inter_data_type = TYPE_BF16;
  constexpr size_t tokens = 32768;
  auto layer = CreateLayer(Fp4Backend::kHummingW4A8, BuildMoeParams(kV41EP8, tokens), rc, context_, 0);
  layer->GetWorkspaceSize();
  if (had_profile) {
    setenv("QUANT_PROFILE", saved_profile.c_str(), 1);
  } else {
    unsetenv("QUANT_PROFILE");
  }
  auto* humming = static_cast<HummingFusedWfp4Afp8MoeLayer*>(layer.get());
  const size_t pairs = tokens * kV41EP8.topk();
  const size_t experts = ComputeExpertsPerRank(kV41EP8);
  // Independent lower bounds for the two arrays, including the formerly
  // overflowing BM16 case. Test targets allow access to private workspace data.
  for (size_t bm : {8, 16, 32, 128}) {
    SCOPED_TRACE(bm);
    const size_t padded = pairs + experts * (bm - 1);
    const size_t blocks = (padded + bm - 1) / bm;
    const size_t required = (padded + blocks) * sizeof(int32_t);
    EXPECT_GE(humming->ws_.align_gemm1.total_size, required);
    EXPECT_GE(humming->ws_.align_gemm2.total_size, required);
  }
}

#  endif
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
TEST_F(LayerTest, Fp4CanonicalBackendAliases) {
  const char* previous = std::getenv("FP4_BACKENDS");
  struct RestoreEnv {
    bool had;
    std::string value;
    ~RestoreEnv() {
      if (had)
        setenv("FP4_BACKENDS", value.c_str(), 1);
      else
        unsetenv("FP4_BACKENDS");
    }
  } restore{previous != nullptr, previous ? previous : ""};
  setenv("FP4_BACKENDS", "humming_group_w4a4,humming_w4a4,w4a4,humming_fused_w4a4", 1);
  auto selected = ParseRequestedBackends();
  ASSERT_EQ(selected.size(), 2U);
  EXPECT_EQ(selected[0].backend, Fp4Backend::kHummingW4A4);
  EXPECT_STREQ(selected[0].env_name, "humming_group_w4a4");
  EXPECT_EQ(selected[1].backend, Fp4Backend::kHummingFusedW4A4);
}

TEST_F(LayerTest, HummingMixedExpertKernelSelection) {
  using namespace llm_kernels::nvidia::humming;
  auto& shared = GetHummingFp4JitCompiler();
  auto saved = shared;
  struct RestoreCompiler {
    std::shared_ptr<HummingJitCompiler>& shared;
    std::shared_ptr<HummingJitCompiler> saved;
    ~RestoreCompiler() { shared = saved; }
  } restore{shared, saved};
  shared = std::make_shared<HummingJitCompiler>();
  // DSv4.1 and its MTP share N/K, but have 48 and 16 local experts respectively.
  // Loading both used to mix their compiled schedulers and overrun the MTP layout.
  for (auto type : {GemmType::GROUPED_CONTIGUOUS, GemmType::INDEXED}) {
    for (int64_t experts : {48, 16}) {
      shared->CompileKernels(4608, 5120, experts, ComputeDtype::FP4, type, false);
    }
    for (int64_t experts : {48, 16}) {
      auto candidates = GetHummingKernelCandidates(4608, 5120, ComputeDtype::FP4, type, experts);
      ASSERT_FALSE(candidates.empty());
      for (const auto* meta : candidates) {
        EXPECT_EQ(meta->num_experts, experts);
        EXPECT_FALSE(meta->source_cache_key.empty());
        // Heuristic ranges differ by expert count. Exercise each compiled range;
        // an arbitrary token count can legitimately require the block-M fallback.
        auto selected =
            shared->SelectKernel(std::max<int64_t>(1, meta->min_shape_m), 4608, 5120, type, ComputeDtype::FP4, experts);
        ASSERT_NE(selected, nullptr);
        EXPECT_EQ(selected->num_experts, experts);
      }
    }
    EXPECT_EQ(shared->SelectKernel(32, 4608, 5120, type, ComputeDtype::FP4, 8), nullptr);
  }
}

#  endif
#  if defined(HAS_SM120) || defined(HAS_SM120A)
struct HummingW4A16WorkspaceTestPeer {
  static size_t Bytes(size_t pairs, size_t experts, size_t block) {
    return HummingFusedWfp4A16MoeLayer::AlignWorkspaceBytes(pairs, experts, block);
  }
};

TEST_F(LayerTest, W4A16CompleteAlignLayoutAndBlockSwitchCanary) {
  using namespace llm_kernels::nvidia;
  constexpr size_t pairs = 98304, experts = 8;
  EXPECT_EQ(HummingW4A16WorkspaceTestPeer::Bytes(pairs, experts, 32), 406784u);
  EXPECT_EQ(HummingW4A16WorkspaceTestPeer::Bytes(pairs, experts, 128), 400640u);
  EXPECT_EQ(HummingW4A16WorkspaceTestPeer::Bytes(pairs, experts, 256), 403200u);
  const size_t reserved = 406784;
  Tensor buffer(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {reserved + 256});
  Tensor ids(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {pairs});
  std::vector<int32_t> routing(pairs, 0);
  for (size_t i = 1; i < experts; ++i) routing[i] = i;
  ASSERT_EQ(cudaMemcpy(ids.GetPtr<void>(), routing.data(), ids.GetTotalBytes(), cudaMemcpyHostToDevice), cudaSuccess);
  const auto stream = GetStream(context_);
  for (int block : {128, 32, 256, 32}) {
    ASSERT_EQ(cudaMemsetAsync(buffer.GetPtr<void>(), 0xCD, buffer.GetTotalBytes(), stream), cudaSuccess);
    const size_t padded = pairs + experts * (block - 1);
    auto* sorted = buffer.GetPtr<int32_t>() + SGL_MOE_ALIGN_BLOCK_VEC_SIZE;
    auto* expert_ids = sorted + padded;
    auto* total = expert_ids + (padded + block - 1) / block;
    auto* cumsum = total + 1;
    InvokeSglMoeAlignBlockSize<int32_t>(ids.GetPtr<int32_t>(), sorted, expert_ids, total, padded, experts, block, pairs,
                                        cumsum, stream);
    std::array<uint8_t, 256> guard;
    ASSERT_EQ(cudaMemcpyAsync(guard.data(), buffer.GetPtr<uint8_t>() + reserved, guard.size(), cudaMemcpyDeviceToHost,
                              stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (auto value : guard) EXPECT_EQ(value, 0xCD) << "block=" << block;
  }
}
#  endif
TEST_F(LayerTest, V4Flash_TP4) { RunBenchmarkForConfig(kV4FlashTP4, context_, runtime_config); }
TEST_F(LayerTest, V4Flash_EP4) { RunBenchmarkForConfig(kV4FlashEP4, context_, runtime_config); }
TEST_F(LayerTest, V41_EP8) { RunBenchmarkForConfig(kV41EP8, context_, runtime_config); }

}  // namespace ksana_llm

#endif  // ENABLE_CUDA
