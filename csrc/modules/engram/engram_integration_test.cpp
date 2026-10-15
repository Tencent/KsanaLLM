/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_module.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <vector>

#include "configure/environment.h"
#include "device/device_context.h"
#include "device/device_utils.h"
#include "device/nvidia/nccl_utils.h"
#include "models/base/buffer_manager.h"
#include "models/base/fake_weight_for_test.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "models/deepseek_v41/deepseek_v41_config_parser.h"
#include "nlohmann/json.hpp"
#include "tests/test.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

constexpr int kHcMult = 2;
constexpr size_t kHidden = 64;
constexpr size_t kHeadDim = 8;
constexpr int kHeads = 8;
constexpr int kMaxNgram = 4;
constexpr int64_t kEngramVocab = 100000;
constexpr size_t kMaxTokens = 8192;
constexpr size_t kStepTokens = 4096;

// Same as EngramTestWeight in engram_prefetch_test.cpp.
class EngramIntegrationTestWeight : public BaseWeight {
 public:
  using BaseWeight::weights_map_;
  EngramIntegrationTestWeight(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context)
      : BaseWeight(runtime_config, rank, context) {}
  Tensor GetModelWeights(const std::string& weight_name) override {
    if (weights_map_.count(weight_name)) return weights_map_[weight_name];
    return Tensor();
  }
};

// Build a V4.1-Flash config JSON (text_config already expanded by PytorchConfigParser).
nlohmann::json BuildV41ConfigJson() {
  return {
      {"model_type", "deepseek_v41"},
      {"vocab_size", 129280},
      {"hidden_size", kHidden},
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
      {"swiglu_limit", 10.0},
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
      {"compress_ratios", {0, 2, 1}},
      {"compress_rope_theta", 160000.0},
      {"index_n_heads", 32},
      {"index_head_dim", 128},
      {"index_topk", 512},
      {"hc_mult", kHcMult},
      {"hc_sinkhorn_iters", 20},
      {"hc_eps", 1e-6},
      {"engram_layer_ids", std::vector<int>{1}},
      {"engram_num_embeddings", std::vector<size_t>{0}},  // will be set in SetUp
      {"engram_max_ngram_size", kMaxNgram},
      {"engram_vocab_size", kEngramVocab},
      {"engram_n_heads", kHeads},
      {"engram_head_dim", kHeadDim},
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

Tensor MakeRandomTensor(DataType dtype, const std::vector<size_t>& shape, unsigned* seed) {
  Tensor tensor(MemoryLocation::LOCATION_HOST, dtype, shape);
  std::mt19937 engine((*seed)++);
  std::uniform_int_distribution<int> bytes(1, 255);
  auto* raw = tensor.GetPtr<uint8_t>();
  for (size_t i = 0; i < tensor.GetTotalBytes(); ++i) {
    raw[i] = static_cast<uint8_t>(bytes(engine));
  }
  return tensor;
}

size_t ComputeTableRows() {
  // Compute the prime-based table size matching engram_prefetch_test.cpp.
  int64_t current = kEngramVocab - 1;
  int64_t total = 0;
  const int num_constants = (kMaxNgram - 1) * kHeads;
  for (int i = 0; i < num_constants; ++i) {
    do {
      ++current;
    } while (current % 2 == 0 || [](int64_t v) {
      for (int64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
      return v >= 2;
    }(current) == false);
    total += current;
  }
  return static_cast<size_t>(total);
}

class EngramIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int device_count = 0;
    GetDeviceCount(&device_count);
    if (device_count <= 0) {
      GTEST_SKIP() << "no CUDA device available";
    }
    SetDevice(0);

    const char* source = std::getenv("KSANA_ENGRAM_TEST_MODEL_DIR");
    const std::string model_root = source != nullptr ? source : "/model/DeepSeek-V4.1-Flash";
    if (!std::filesystem::exists(model_root + "/tokenizer.json")) {
      GTEST_SKIP() << "no tokenizer at " << model_root;
    }
    root_ = std::filesystem::temp_directory_path() / ("engram_integration_" + std::to_string(::getpid()));
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_ / "model");
    std::filesystem::copy(model_root + "/tokenizer.json", root_ / "model" / "tokenizer.json");

    // Compute table rows matching the prime algorithm used by gen_engram_meta.py.
    rows_ = ComputeTableRows();

    // Build config JSON and set engram_num_embeddings to the computed row count.
    auto cfg_json = BuildV41ConfigJson();
    cfg_json["engram_num_embeddings"] = std::vector<size_t>{rows_};

    // Write config.json for the python meta generator.
    {
      std::ofstream out(root_ / "model" / "config.json");
      out << cfg_json.dump();
      out.close();
    }

    // Step 1: Use DeepSeekV41ConfigParser to parse the config.
    DeepSeekV41ConfigParser parser;
    ParallelismBasicConfig parallel_config;
    parallel_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> parsed_config;
    Status parse_status = parser.ParseModelConfig(cfg_json, parallel_config, "", parsed_config);
    ASSERT_TRUE(parse_status.OK()) << parse_status.GetMessage();
    v41_config_ = std::dynamic_pointer_cast<DeepSeekV41Config>(parsed_config);
    ASSERT_NE(v41_config_, nullptr);

    // Step 2: Push config into Environment.
    const auto& env = Singleton<Environment>::GetInstance();
    env->SetBaseModelConfig(v41_config_);

    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = kMaxTokens;
    env->schedule_config_parser_.runtime_config_ = runtime_config_;

    // Step 3: Construct Context + DeviceContext.
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
    buffer_manager_.SetRank(0);

    // Step 4: Construct weight registry + LayerCreationContext.
    weight_ = std::make_shared<EngramIntegrationTestWeight>(runtime_config_, 0, context_);
    PipelineConfig pipeline_config;
    creation_context_.Init(weight_, context_, 0, pipeline_config, runtime_config_, &buffer_manager_);

    // Step 5: Build EngramModuleConfig from parsed V4.1 config.
    EngramMetaSpec spec;
    spec.model_dir = (root_ / "model").string();
    spec.vocab_size = static_cast<int>(v41_config_->vocab_size);
    {
      const auto& e = v41_config_->engram_config;
      spec.layer_ids = e.engram_layer_ids;
      std::vector<int64_t> num_embeddings(e.engram_num_embeddings.begin(), e.engram_num_embeddings.end());
      spec.num_embeddings = std::move(num_embeddings);
    }
    {
      const auto& e = v41_config_->engram_config;
      spec.max_ngram_size = static_cast<int>(e.engram_max_ngram_size);
      spec.engram_vocab_size = static_cast<int>(e.engram_vocab_size);
      spec.n_heads = static_cast<int>(e.engram_n_heads);
      spec.head_dim = static_cast<int>(e.engram_head_dim);
      spec.pad_token_id = static_cast<int>(e.engram_pad_token_id);
      spec.compressed_vocab_size = static_cast<int>(e.engram_compressed_vocab_size);
    }

    EngramModuleConfig module_config;
    module_config.meta_spec = spec;
    module_config.embed_on_device = false;
    module_config.gather_thread_num = 4;
    module_config.max_token_num = kMaxTokens;

    // Step 6: Init module + register layer.
    module_.SetSkipComputeForTest(true);
    const Status init_status = module_.Init(module_config, creation_context_);
    ASSERT_TRUE(init_status.OK()) << init_status.GetMessage();

    embed_weight_ = MakeRandomTensor(TYPE_FP8_E4M3, {rows_, kHeadDim}, &seed_);
    embed_scale_ = MakeRandomTensor(TYPE_FP8_E8M0, {rows_, 1}, &seed_);

    EngramLayerWeights weights;
    weights.embed_weight = embed_weight_;
    weights.embed_scale = embed_scale_;
    weights.q_weight = MakeRandomTensor(TYPE_BF16, {static_cast<size_t>(kHcMult), kHidden}, &seed_);
    weights.k_weight = MakeRandomTensor(TYPE_BF16, {static_cast<size_t>(kHcMult), kHidden}, &seed_);
    const Status add_status = module_.AddLayer(1, weights);
    ASSERT_TRUE(add_status.OK()) << add_status.GetMessage();

    // Build token requests.
    tokens_.resize(kStepTokens);
    std::mt19937 engine(11);
    std::uniform_int_distribution<int> ids(0, 129279);
    for (size_t i = 0; i < tokens_.size(); ++i) {
      tokens_[i] = ids(engine);
    }
    for (size_t begin = 0; begin < kStepTokens; begin += 1024) {
      EngramStepRequest request;
      request.token_ids = tokens_.data() + begin;
      request.token_num = 1024;
      requests_.push_back(request);
    }

    residual_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kStepTokens, static_cast<size_t>(kHcMult) * kHidden});

    // ApplyLayer borrows hidden_buffer_1 for its step scratch: kStepTokens * n_cols *
    // head_dim bf16 elements (tp == 1 allocates no slice).
    scratch_ = buffer_manager_.CreateBufferTensor(
        "hidden_buffer_1_scratch", {kStepTokens * static_cast<size_t>((kMaxNgram - 1) * kHeads) * kHeadDim}, TYPE_BF16,
        MemoryLocation::LOCATION_DEVICE, &context_->device->GetMemoryManageStream());
    fwd_buffers_.hidden_buffer_1 = scratch_;
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }

  std::filesystem::path root_;
  size_t rows_ = 0;
  unsigned seed_ = 1;
  std::shared_ptr<Context> context_;
  std::shared_ptr<DeepSeekV41Config> v41_config_;
  std::shared_ptr<EngramIntegrationTestWeight> weight_;
  BufferManager buffer_manager_;
  ForwardingBuffers fwd_buffers_;
  TensorBuffer* scratch_ = nullptr;
  RuntimeConfig runtime_config_;
  LayerCreationContext creation_context_;
  EngramModule module_;
  Tensor embed_weight_;
  Tensor embed_scale_;
  Tensor residual_;
  std::vector<int32_t> tokens_;
  std::vector<EngramStepRequest> requests_;
};

// Verify that the module initializes successfully from parsed V4.1 config.
TEST_F(EngramIntegrationTest, InitSucceeds) { EXPECT_TRUE(module_.IsInitialized()); }

// Verify that the engram layer is registered.
TEST_F(EngramIntegrationTest, HasLayer) {
  EXPECT_TRUE(module_.HasLayer(1));
  EXPECT_FALSE(module_.HasLayer(14));
  EXPECT_EQ(module_.num_layers(), 1u);
}

// Verify n_hash_cols matches the expected formula.
TEST_F(EngramIntegrationTest, NHashCols) {
  EXPECT_EQ(module_.n_hash_cols(), static_cast<size_t>((kMaxNgram - 1) * kHeads));
}

// Verify embed_on_device default is false.
TEST_F(EngramIntegrationTest, EmbedOnDeviceDefault) { EXPECT_FALSE(module_.embed_on_device()); }

// Smoke-test the full step pipeline: SubmitStep → ApplyLayer → EndStep.
TEST_F(EngramIntegrationTest, SubmitAndApply) {
  ForwardingContext forwarding_context;
  forwarding_context.SetContext(context_);
  forwarding_context.buffers_ = &fwd_buffers_;
  std::vector<Tensor> residual{residual_};

  ASSERT_TRUE(module_.SubmitStep(requests_, forwarding_context).OK());
  ASSERT_TRUE(module_.ApplyLayer(1, residual, forwarding_context).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module_.EndStep().OK());
}

// EndStep is idempotent — calling it again should not fail.
TEST_F(EngramIntegrationTest, EndStepIdempotent) {
  ForwardingContext forwarding_context;
  forwarding_context.SetContext(context_);
  forwarding_context.buffers_ = &fwd_buffers_;
  std::vector<Tensor> residual{residual_};

  ASSERT_TRUE(module_.SubmitStep(requests_, forwarding_context).OK());
  ASSERT_TRUE(module_.ApplyLayer(1, residual, forwarding_context).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module_.EndStep().OK());
  ASSERT_TRUE(module_.EndStep().OK());
}

// Two consecutive full steps should succeed (step isolation).
TEST_F(EngramIntegrationTest, TwoConsecutiveSteps) {
  ForwardingContext forwarding_context;
  forwarding_context.SetContext(context_);
  forwarding_context.buffers_ = &fwd_buffers_;
  std::vector<Tensor> residual{residual_};

  // Step 1
  ASSERT_TRUE(module_.SubmitStep(requests_, forwarding_context).OK());
  ASSERT_TRUE(module_.ApplyLayer(1, residual, forwarding_context).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module_.EndStep().OK());

  // Step 2 — should not fail with "previous step not closed" error.
  ASSERT_TRUE(module_.SubmitStep(requests_, forwarding_context).OK());
  ASSERT_TRUE(module_.ApplyLayer(1, residual, forwarding_context).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module_.EndStep().OK());
}

}  // namespace
}  // namespace ksana_llm