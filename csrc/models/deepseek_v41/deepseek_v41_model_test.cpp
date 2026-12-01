/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_model.h"
#ifdef ENABLE_CUDA
#  include "device/nvidia/cuda_utils.h"
#  include "layers/topk_softplus_sqrt_layer.h"
#endif
#include "models/deepseek_v41/deepseek_v41_config.h"

#include <memory>
#include <vector>

#include "configure/environment.h"
#include "models/base/model_input.h"
#ifdef ENABLE_CUDA
#  include "models/deepseek_v41/deepseek_v41_test_base.h"
#endif
#include "models/deepseek_v41/deepseek_v41_config_parser.h"
#include "modules/engram/engram_hash.h"
#include "nlohmann/json.hpp"
#include "runtime/forward_request.h"
#include "tests/test.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

nlohmann::json BuildV41ModelConfigJson() {
  return {
      {"model_type", "deepseek_v41"},
      {"vocab_size", 129280},
      {"hidden_size", 5120},
      {"intermediate_size", 2304},
      {"num_hidden_layers", 40},
      {"num_attention_heads", 64},
      {"num_key_value_heads", 1},
      {"head_dim", 512},
      {"qk_rope_head_dim", 64},
      {"q_lora_rank", 1280},
      {"o_lora_rank", 1024},
      {"o_groups", 8},
      {"hidden_act", "silu"},
      {"rms_norm_eps", 1e-6},
      {"max_position_embeddings", 1048576},
      {"rope_theta", 10000.0},
      {"rope_scaling",
       {{"rope_type", "yarn"},
        {"factor", 16.0},
        {"beta_fast", 32.0},
        {"beta_slow", 1.0},
        {"original_max_position_embeddings", 65536}}},
      {"n_routed_experts", 384},
      {"n_shared_experts", 1},
      {"num_experts_per_tok", 6},
      {"moe_intermediate_size", 2304},
      {"scoring_func", "sqrtsoftplus"},
      {"topk_method", "noaux_tc"},
      {"norm_topk_prob", true},
      {"routed_scaling_factor", 1.5},
      {"sliding_window", 128},
      {"compress_ratios", std::vector<int>{0, 2, 1}},
      {"compress_rope_theta", 160000.0},
      {"index_n_heads", 32},
      {"index_head_dim", 128},
      {"index_topk", 512},
      {"hc_mult", 2},
      {"hc_sinkhorn_iters", 20},
      {"hc_eps", 1e-6},
      {"engram_layer_ids", std::vector<int>{1, 14}},
      {"engram_num_embeddings", std::vector<size_t>{384006168, 384005265}},
      {"engram_max_ngram_size", 4},
      {"engram_vocab_size", 100000},
      {"engram_n_heads", 8},
      {"engram_head_dim", 256},
      {"engram_pad_token_id", 2},
      {"engram_compressed_vocab_size", 99092},
      {"num_nextn_predict_layers", 1},
      {"dspark_block_size", 0},
      {"dspark_noise_token_id", 0},
      {"num_hash_layers", 3},
      {"bos_token_id", 0},
      {"eos_token_id", 1},
      {"pad_token_id", 2},
  };
}

class DeepSeekV41ModelTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto cfg_json = BuildV41ModelConfigJson();

    DeepSeekV41ConfigParser parser;
    ParallelismBasicConfig parallel_config;
    parallel_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> parsed_config;
    Status parse_status = parser.ParseModelConfig(cfg_json, parallel_config, "", parsed_config);
    ASSERT_TRUE(parse_status.OK()) << parse_status.GetMessage();
    v41_config_ = std::dynamic_pointer_cast<DeepSeekV41Config>(parsed_config);
    ASSERT_NE(v41_config_, nullptr);
  }

  std::shared_ptr<DeepSeekV41Config> v41_config_;
};

TEST_F(DeepSeekV41ModelTest, ConfigHasEngramFields) {
  const auto& e = v41_config_->engram_config;
  EXPECT_EQ(e.engram_layer_ids.size(), 2u);
  EXPECT_EQ(e.engram_layer_ids[0], 1);
  EXPECT_EQ(e.engram_layer_ids[1], 14);
  EXPECT_EQ(e.engram_num_embeddings.size(), 2u);
  EXPECT_EQ(e.engram_max_ngram_size, 4u);
  EXPECT_EQ(e.engram_vocab_size, 100000u);
  EXPECT_EQ(e.engram_n_heads, 8u);
  EXPECT_EQ(e.engram_head_dim, 256u);
  EXPECT_EQ(e.engram_pad_token_id, 2u);
  EXPECT_EQ(e.engram_compressed_vocab_size, 99092u);
}

TEST_F(DeepSeekV41ModelTest, EngramConfigEnabled) { EXPECT_TRUE(v41_config_->engram_config.Enabled()); }

TEST_F(DeepSeekV41ModelTest, EngramConfigNumHashCols) {
  // engram_max_ngram_size=4, n_heads=8 => (4-1)*8 = 24
  EXPECT_EQ(v41_config_->engram_config.NumHashCols(), 24u);
}

TEST_F(DeepSeekV41ModelTest, EngramConfigHasLayer) {
  EXPECT_TRUE(v41_config_->engram_config.HasLayer(1));
  EXPECT_TRUE(v41_config_->engram_config.HasLayer(14));
  EXPECT_FALSE(v41_config_->engram_config.HasLayer(0));
}

TEST_F(DeepSeekV41ModelTest, ModelTypeIsDeepSeekV41) { EXPECT_EQ(v41_config_->type, "deepseek_v41"); }

TEST_F(DeepSeekV41ModelTest, ForwardRequestFieldsForEngram) {
  ForwardRequest req;
  req.req_id = 42;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(std::vector<int>{1, 2, 3, 4, 5});
  req.kv_cached_token_num = 10;

  ASSERT_NE(req.forwarding_tokens, nullptr);
  EXPECT_EQ(req.forwarding_tokens->size(), 5u);
  EXPECT_EQ(req.forwarding_tokens->data()[0], 1);
  EXPECT_EQ(req.forwarding_tokens->data()[4], 5);
  EXPECT_EQ(req.kv_cached_token_num, 10);
}

TEST_F(DeepSeekV41ModelTest, EmptyForwardingTokensHasZeroLength) {
  ForwardRequest req;
  req.req_id = 1;

  EXPECT_EQ(req.forwarding_tokens, nullptr);
  EXPECT_EQ(req.GetInputIdsLength(), 0u);
  EXPECT_EQ(req.GetSkipTokenNum(), 0u);
}

// BuildEngramRequests is a free function so it can be tested without constructing the full
// DeepSeekV41Model.  The config fixture provides engram_max_ngram_size = 4.
static constexpr int kTestMaxNgram = 4;

static std::shared_ptr<std::vector<int>> MakeTokens(std::vector<int> ids) {
  return std::make_shared<std::vector<int>>(std::move(ids));
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsForPrefill) {
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 100;
  reqs[0].forwarding_tokens = MakeTokens({10, 20, 30, 40, 50});
  reqs[0].kv_cached_token_num = 0;  // Prefill: no prefix.

  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  ASSERT_EQ(results.size(), 1u);
  EXPECT_EQ(results[0].token_num, 5u);
  EXPECT_EQ(results[0].token_ids[0], 10);
  EXPECT_EQ(results[0].token_ids[4], 50);
  EXPECT_EQ(results[0].history, nullptr);
  EXPECT_EQ(results[0].history_size, 0u);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsForDecode) {
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 200;
  // forwarding_tokens: [prefix(0..4), new(5,6)], kv_cached=5.
  reqs[0].forwarding_tokens = MakeTokens({1, 2, 3, 4, 5, 6, 7});
  reqs[0].kv_cached_token_num = 5;

  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  ASSERT_EQ(results.size(), 1u);

  // history = tail of prefix, up to max_ngram-1.
  EXPECT_EQ(results[0].history_size, 3u);
  EXPECT_EQ(results[0].history[0], 3);
  EXPECT_EQ(results[0].history[1], 4);
  EXPECT_EQ(results[0].history[2], 5);

  // token_ids = new tokens only.
  EXPECT_EQ(results[0].token_num, 2u);
  EXPECT_EQ(results[0].token_ids[0], 6);
  EXPECT_EQ(results[0].token_ids[1], 7);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsSkipsAllCached) {
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 300;
  reqs[0].forwarding_tokens = MakeTokens({1, 2, 3});
  reqs[0].kv_cached_token_num = 3;  // All tokens cached, none new.

  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  EXPECT_EQ(results.size(), 0u);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsNoTokens) {
  std::vector<ForwardRequest> reqs(2);
  reqs[0].req_id = 400;
  reqs[0].forwarding_tokens = MakeTokens({1, 2});
  reqs[0].kv_cached_token_num = 1;  // 1 new token.

  reqs[1].req_id = 401;
  // reqs[1].forwarding_tokens is nullptr, skipped.

  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  ASSERT_EQ(results.size(), 1u);
  EXPECT_EQ(results[0].token_num, 1u);  // 2 total - 1 cached = 1 new.
  EXPECT_EQ(results[0].token_ids[0], 2);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsEmptyVector) {
  std::vector<ForwardRequest> reqs;
  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  EXPECT_EQ(results.size(), 0u);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsMarksImageTokensDead) {
  constexpr int kImageTokenId = 129264;
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 450;
  reqs[0].forwarding_tokens = MakeTokens({10, kImageTokenId, kImageTokenId, 20});
  std::vector<std::vector<int32_t>> tag_storage;

  auto results = BuildEngramRequests(reqs, kTestMaxNgram, kImageTokenId, &tag_storage);
  ASSERT_EQ(results.size(), 1u);
  ASSERT_NE(results[0].token_tags, nullptr);
  EXPECT_EQ(results[0].token_tags[0], 0);
  EXPECT_EQ(results[0].token_tags[1], EngramHashMap::kDeadToken);
  EXPECT_EQ(results[0].token_tags[2], EngramHashMap::kDeadToken);
  EXPECT_EQ(results[0].token_tags[3], 0);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsMarksPrefixPadsDead) {
  constexpr int kImageTokenId = 129264;
  constexpr int kPad = kMmPrefixPadShift + 11;
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 452;
  reqs[0].forwarding_tokens = MakeTokens({10, kPad, kPad, 20});
  reqs[0].kv_cached_token_num = 3;
  std::vector<std::vector<int32_t>> tag_storage;

  auto results = BuildEngramRequests(reqs, kTestMaxNgram, kImageTokenId, &tag_storage);
  ASSERT_EQ(results.size(), 1u);
  ASSERT_NE(results[0].history_tags, nullptr);
  EXPECT_EQ(results[0].history_tags[1], EngramHashMap::kDeadToken);
  EXPECT_EQ(results[0].history_tags[2], EngramHashMap::kDeadToken);
  // 新 token 20 不是图像占位。tag 指针只在这段里真有 dead token 时挂上，
  // 空指针表示新 token 全部按 live 处理。
  EXPECT_EQ(results[0].token_tags, nullptr);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsMarksCachedImageHistoryDead) {
  constexpr int kImageTokenId = 129264;
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 451;
  reqs[0].forwarding_tokens = MakeTokens({10, kImageTokenId, kImageTokenId, 20});
  reqs[0].kv_cached_token_num = 3;
  std::vector<std::vector<int32_t>> tag_storage;

  auto results = BuildEngramRequests(reqs, kTestMaxNgram, kImageTokenId, &tag_storage);
  ASSERT_EQ(results.size(), 1u);
  ASSERT_NE(results[0].history_tags, nullptr);
  EXPECT_EQ(results[0].history_tags[0], 0);
  EXPECT_EQ(results[0].history_tags[1], EngramHashMap::kDeadToken);
  EXPECT_EQ(results[0].history_tags[2], EngramHashMap::kDeadToken);
}

TEST_F(DeepSeekV41ModelTest, BuildEngramRequestsHistorySizeClamping) {
  // history_size is capped at max_ngram-1 even when kv_cached is larger.
  std::vector<ForwardRequest> reqs(1);
  reqs[0].req_id = 500;
  std::vector<int> tokens(101);
  for (int i = 0; i < 101; ++i) tokens[i] = i;
  reqs[0].forwarding_tokens = MakeTokens(std::move(tokens));
  reqs[0].kv_cached_token_num = 100;  // 100 prefix + 1 new token.

  auto results = BuildEngramRequests(reqs, kTestMaxNgram);
  ASSERT_EQ(results.size(), 1u);
  // max_ngram=4 => history capped at 3.
  EXPECT_EQ(results[0].history_size, 3u);
  EXPECT_EQ(results[0].history[0], 97);
  EXPECT_EQ(results[0].history[1], 98);
  EXPECT_EQ(results[0].history[2], 99);
  EXPECT_EQ(results[0].token_num, 1u);
  EXPECT_EQ(results[0].token_ids[0], 100);
}

#ifdef ENABLE_CUDA
class DeepSeekV41Test : public DeepSeekV41TestBase {};

TEST_F(DeepSeekV41Test, ForwardFP8Test) { RunForward(); }
#endif

TEST_F(DeepSeekV41ModelTest, LayerExecContextResidualAndVlBiasDefaults) {
  LayerExecContext ctx;
  EXPECT_FALSE(ctx.skip_vl_correction_bias);
  EXPECT_FALSE(ctx.preserve_shared_expert_input);
  EXPECT_EQ(ctx.vl_correction_bias, nullptr);
  EXPECT_EQ(ctx.residual_input, nullptr);
  EXPECT_EQ(ctx.fused_output_target, nullptr);
  EXPECT_EQ(ctx.residual_fused_out, nullptr);
}

#ifdef ENABLE_CUDA
TEST_F(DeepSeekV41ModelTest, VlTextOnlyRoutingParityAndCaptureGuard) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
    GTEST_SKIP() << "Requires a visible CUDA device";
  }
  SetDevice(0);
  auto context = std::make_shared<Context>();
  const auto& env = Singleton<Environment>::GetInstance();
  context->global.reset(new GlobalContext(1, 1, 1, env));
  context->global->InitDistributedConfig();
  context->device = std::make_shared<DeviceContext>(1);
  RuntimeConfig runtime_config;

  // Verify text-only tokens produce bitwise-identical TopKSoftplusSqrt routing with skip_vl_correction_bias
  // enabled vs disabled (where vl_correction_bias is bound).
  constexpr size_t kNumTokens = 8;
  constexpr size_t kNumExperts = 384;
  constexpr size_t kTopk = 6;
  constexpr int64_t kImageTokenId = 129264;

  TopKSoftplusSqrtLayerParameters tp;
  tp.topk = kTopk;
  tp.num_experts = kNumExperts;
  tp.max_token_num = kNumTokens;
  tp.renormalize = true;
  tp.routed_scaling_factor = 1.5f;
  tp.use_hash = false;
  tp.use_correction_bias = true;
  tp.topk_ids_dtype = TYPE_INT32;

  TopKSoftplusSqrtLayer layer;
  ASSERT_TRUE(layer.Init({tp}, runtime_config, context, 0).OK());
  const size_t ws_bytes = layer.GetWorkspaceSize();
  Tensor ws(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {std::max<size_t>(ws_bytes, 256)});
  layer.SetWorkspaceBuffer(std::make_shared<Tensor>(ws));

  auto f32_opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
  auto i32_opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
  torch::manual_seed(42);
  torch::Tensor logits_gpu =
      torch::randn({static_cast<int64_t>(kNumTokens), static_cast<int64_t>(kNumExperts)}, f32_opts);
  torch::Tensor text_bias_gpu = torch::randn({static_cast<int64_t>(kNumExperts)}, f32_opts) * 0.05f;
  torch::Tensor vl_bias_gpu = torch::randn({static_cast<int64_t>(kNumExperts)}, f32_opts) * 0.5f;
  torch::Tensor text_ids_gpu = torch::tensor({10, 20, 30, 40, 50, 60, 70, 80}, i32_opts);

  Tensor logits_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kNumTokens, kNumExperts}, logits_gpu.data_ptr());
  Tensor text_bias_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kNumExperts}, text_bias_gpu.data_ptr());
  Tensor vl_bias_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kNumExperts}, vl_bias_gpu.data_ptr());
  Tensor text_ids_t(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kNumTokens}, text_ids_gpu.data_ptr());

  torch::Tensor w_ref = torch::empty({static_cast<int64_t>(kNumTokens), static_cast<int64_t>(kTopk)}, f32_opts);
  torch::Tensor id_ref = torch::empty({static_cast<int64_t>(kNumTokens), static_cast<int64_t>(kTopk)}, i32_opts);
  torch::Tensor w_skip = torch::empty_like(w_ref);
  torch::Tensor id_skip = torch::empty_like(id_ref);

  Tensor w_ref_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kNumTokens, kTopk}, w_ref.data_ptr());
  Tensor id_ref_t(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kNumTokens, kTopk}, id_ref.data_ptr());
  Tensor w_skip_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kNumTokens, kTopk}, w_skip.data_ptr());
  Tensor id_skip_t(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kNumTokens, kTopk}, id_skip.data_ptr());

  LayerExecContext ctx_with_vl;
  ctx_with_vl.vl_correction_bias = &vl_bias_t;
  ctx_with_vl.image_token_id = kImageTokenId;
  ASSERT_TRUE(layer.Forward(&logits_t, &w_ref_t, &id_ref_t, &text_bias_t, &text_ids_t, ctx_with_vl).OK());

  LayerExecContext ctx_skip_vl;
  ctx_skip_vl.skip_vl_correction_bias = true;
  ASSERT_TRUE(layer.Forward(&logits_t, &w_skip_t, &id_skip_t, &text_bias_t, nullptr, ctx_skip_vl).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  EXPECT_TRUE(torch::equal(id_ref, id_skip));
  EXPECT_TRUE(torch::equal(w_ref, w_skip));

  // Verify ForwardingContext capture state + real CUDA Graph capture/replay parity for TopK routing.
  ForwardingContext fwd_ctx;
  EXPECT_FALSE(fwd_ctx.IsGraphCapturing());
  fwd_ctx.SetGraphCapturing(true);
  EXPECT_TRUE(fwd_ctx.IsGraphCapturing());
  const bool skip_when_capturing = !fwd_ctx.IsGraphCapturing();
  EXPECT_FALSE(skip_when_capturing);
  fwd_ctx.SetGraphCapturing(false);
  EXPECT_FALSE(fwd_ctx.IsGraphCapturing());

  torch::Tensor w_cap = torch::empty_like(w_ref);
  torch::Tensor id_cap = torch::empty_like(id_ref);
  Tensor w_cap_t(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kNumTokens, kTopk}, w_cap.data_ptr());
  Tensor id_cap_t(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kNumTokens, kTopk}, id_cap.data_ptr());
  cudaStream_t cap_stream = context->device->GetPrimaryComputeStream().Get();
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
  ASSERT_TRUE(layer.Forward(&logits_t, &w_cap_t, &id_cap_t, &text_bias_t, &text_ids_t, ctx_with_vl).OK());
  ASSERT_EQ(cudaStreamEndCapture(cap_stream, &graph), cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(graph_exec, cap_stream), cudaSuccess);
  StreamSynchronize(context->device->GetPrimaryComputeStream());
  cudaGraphExecDestroy(graph_exec);
  cudaGraphDestroy(graph);

  EXPECT_TRUE(torch::equal(id_ref, id_cap));
  EXPECT_TRUE(torch::equal(w_ref, w_cap));
}
#endif

}  // namespace
}  // namespace ksana_llm
