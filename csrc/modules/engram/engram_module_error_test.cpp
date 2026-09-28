/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_module.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

#include "configure/environment.h"
#include "device/device_context.h"
#include "device/device_utils.h"
#include "device/nvidia/nccl_utils.h"
#include "models/base/buffer_manager.h"
#include "models/base/fake_weight_for_test.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "tests/test.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

// ---------------------------------------------------------------------------
// Shared constants and helpers
// ---------------------------------------------------------------------------

constexpr int64_t kEngramVocab = 100000;
constexpr int kMaxNgram = 4;
constexpr int kHeads = 8;
constexpr size_t kHeadDim = 8;
constexpr int kHcMult = 2;
constexpr size_t kHidden = 64;
constexpr size_t kMaxTokens = 8192;
constexpr size_t kStepTokens = 64;

bool IsPrime(int64_t value) {
  if (value < 2) return false;
  if (value % 2 == 0) return value == 2;
  for (int64_t d = 3; d * d <= value; d += 2)
    if (value % d == 0) return false;
  return true;
}

int64_t SumOfPrimes(int64_t vocab_size, int max_ngram, int heads) {
  int64_t current = vocab_size - 1;
  int64_t total = 0;
  for (int i = 0; i < (max_ngram - 1) * heads; ++i) {
    do {
      ++current;
    } while (!IsPrime(current));
    total += current;
  }
  return total;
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

void WriteModelConfig(const std::filesystem::path& dir, size_t rows) {
  nlohmann::json model;
  model["architectures"] = std::vector<std::string>{"DeepseekV41ForCausalLM"};
  model["model_type"] = "deepseek_v4";
  model["torch_dtype"] = "bfloat16";
  model["vocab_size"] = 129280;
  model["hidden_size"] = kHidden;
  model["num_hidden_layers"] = 4;
  model["num_attention_heads"] = 4;
  model["num_key_value_heads"] = 1;
  model["max_position_embeddings"] = 4096;
  model["rms_norm_eps"] = 1e-6;
  model["head_dim"] = 16;
  model["hc_mult"] = kHcMult;
  model["hc_sinkhorn_iters"] = 20;
  model["hc_eps"] = 1e-6;
  model["compress_ratios"] = std::vector<uint32_t>{8, 4, 2};
  model["quantization_config"] = {{"quant_method", "fp8"},
                                  {"activation_scheme", "dynamic"},
                                  {"weight_block_size", std::vector<int>{32, 32}}};
  model["engram_layer_ids"] = std::vector<int>{1};
  model["engram_num_embeddings"] = std::vector<int64_t>{static_cast<int64_t>(rows)};
  model["engram_max_ngram_size"] = kMaxNgram;
  model["engram_vocab_size"] = kEngramVocab;
  model["engram_n_heads"] = kHeads;
  model["engram_head_dim"] = kHeadDim;
  model["engram_pad_token_id"] = 2;
  model["engram_compressed_vocab_size"] = 99092;
  std::ofstream out(dir / "model" / "config.json");
  out << model.dump();
  out.close();
}

class EngramTestWeight : public BaseWeight {
 public:
  using BaseWeight::weights_map_;
  EngramTestWeight(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context)
      : BaseWeight(runtime_config, rank, context) {}
  Tensor GetModelWeights(const std::string& weight_name) override {
    if (weights_map_.count(weight_name)) return weights_map_[weight_name];
    return Tensor();
  }
};

// ---------------------------------------------------------------------------
// EngramErrorTest — runs every test in its own fresh fixture instance so that
//                   each test gets a clean device context and worker pool.
//                   Shared construction cost is amortised by the test runner.
// ---------------------------------------------------------------------------

class EngramErrorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int device_count = 0;
    GetDeviceCount(&device_count);
    if (device_count <= 0) {
      GTEST_SKIP() << "no CUDA device available";
    }
    SetDevice(0);

    const char* source = std::getenv("KSANA_ENGRAM_TEST_MODEL_DIR");
    const std::string model_root = source != nullptr ? source : "/home/yancyliu/models/DeepSeek-V4.1-Flash";
    if (!std::filesystem::exists(model_root + "/tokenizer.json")) {
      GTEST_SKIP() << "no tokenizer at " << model_root;
    }

    root_ = std::filesystem::temp_directory_path() / ("engram_error_" + std::to_string(::getpid()));
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_ / "model");
    std::filesystem::copy(model_root + "/tokenizer.json", root_ / "model" / "tokenizer.json");

    rows_ = static_cast<size_t>(SumOfPrimes(kEngramVocab, kMaxNgram, kHeads));
    WriteModelConfig(root_, rows_);

    config_ = std::make_shared<DeepSeekV4Config>();
    config_->hidden_units = kHidden;
    config_->layernorm_eps = 1e-6f;
    config_->weight_data_type = TYPE_FP8_E4M3;
    config_->mhc = &config_->mhc_config;
    config_->mhc_config.hc_mult = kHcMult;
    config_->quant = &config_->quant_config;
    config_->quant_config.method = QUANT_BLOCK_FP8_E4M3;
    config_->quant_config.weight_block_size = {32, 32};

    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = kMaxTokens;

    const auto& env = Singleton<Environment>::GetInstance();
    env->SetBaseModelConfig(config_);
    env->schedule_config_parser_.runtime_config_ = runtime_config_;

    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
    buffer_manager_.SetRank(0);
    weight_ = std::make_shared<EngramTestWeight>(runtime_config_, 0, context_);

    PipelineConfig pipe_cfg;
    creation_context_.Init(weight_, context_, 0, pipe_cfg, runtime_config_, &buffer_manager_);
    creation_context_.weight_type = TYPE_FP8_E4M3;
    creation_context_.input_type = TYPE_BF16;
    creation_context_.output_type = TYPE_BF16;
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }

  EngramModuleConfig ValidModuleConfig() const {
    EngramModuleConfig cfg;
    cfg.meta_spec.model_dir = (root_ / "model").string();
    cfg.meta_spec.vocab_size = 129280;
    cfg.meta_spec.layer_ids = {1};
    cfg.meta_spec.num_embeddings = {static_cast<int64_t>(rows_)};
    cfg.meta_spec.max_ngram_size = kMaxNgram;
    cfg.meta_spec.engram_vocab_size = kEngramVocab;
    cfg.meta_spec.n_heads = kHeads;
    cfg.meta_spec.head_dim = kHeadDim;
    cfg.meta_spec.pad_token_id = 2;
    cfg.meta_spec.compressed_vocab_size = 99092;
    cfg.embed_on_device = false;
    cfg.gather_thread_num = 4;
    cfg.max_token_num = kMaxTokens;
    return cfg;
  }

  EngramLayerWeights ValidLayerWeights() {
    static unsigned seed = 42;
    EngramLayerWeights w;
    w.embed_weight = MakeRandomTensor(TYPE_FP8_E4M3, {rows_, kHeadDim}, &seed);
    w.embed_scale = MakeRandomTensor(TYPE_FP8_E8M0, {rows_, 1}, &seed);
    w.q_weight = MakeRandomTensor(TYPE_BF16, {static_cast<size_t>(kHcMult), kHidden}, &seed);
    w.k_weight = MakeRandomTensor(TYPE_BF16, {static_cast<size_t>(kHcMult), kHidden}, &seed);
    return w;
  }

  void InitAndAddLayer(EngramModule* module) {
    module->SetSkipComputeForTest(true);
    ASSERT_TRUE(module->Init(ValidModuleConfig(), creation_context_).OK());
    ASSERT_TRUE(module->AddLayer(1, ValidLayerWeights()).OK());
  }

  std::vector<EngramStepRequest> SimpleRequests(size_t req_count = 1) {
    tokens_.resize(kStepTokens * req_count);
    std::mt19937 engine(11);
    std::uniform_int_distribution<int> ids(0, 129279);
    for (size_t i = 0; i < tokens_.size(); ++i) tokens_[i] = ids(engine);

    std::vector<EngramStepRequest> out;
    for (size_t r = 0; r < req_count; ++r) {
      out.push_back({static_cast<int64_t>(r), tokens_.data() + r * kStepTokens, kStepTokens, 0, nullptr, 0, nullptr});
    }
    return out;
  }

  Tensor Residual() {
    return Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {kStepTokens, static_cast<size_t>(kHcMult) * kHidden});
  }

  std::filesystem::path root_;
  size_t rows_ = 0;
  std::shared_ptr<DeepSeekV4Config> config_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<EngramTestWeight> weight_;
  BufferManager buffer_manager_;
  RuntimeConfig runtime_config_;
  LayerCreationContext creation_context_;
  std::vector<int32_t> tokens_;
};

// ===================================================================
//  Init error paths — all independent of device / worker threads
// ===================================================================

TEST_F(EngramErrorTest, InitRejectsZeroMaxTokenNum) {
  EngramModule module;
  auto cfg = ValidModuleConfig();
  cfg.max_token_num = 0;
  EXPECT_FALSE(module.Init(cfg, creation_context_).OK());
}

TEST_F(EngramErrorTest, InitRejectsEmptyLayerIds) {
  EngramModule module;
  auto cfg = ValidModuleConfig();
  cfg.meta_spec.layer_ids.clear();
  cfg.meta_spec.num_embeddings.clear();
  // LoadOrGenerate rejects the empty spec.
  EXPECT_FALSE(module.Init(cfg, creation_context_).OK());
}

TEST_F(EngramErrorTest, InitRejectsZeroHcMult) {
  auto zero_cfg = std::make_shared<DeepSeekV4Config>();
  zero_cfg->hidden_units = kHidden;
  zero_cfg->mhc = &zero_cfg->mhc_config;
  zero_cfg->mhc_config.hc_mult = 0;

  LayerCreationContext lcc = creation_context_;
  lcc.base_cfg = zero_cfg.get();

  EngramModule module;
  EXPECT_FALSE(module.Init(ValidModuleConfig(), lcc).OK());
}

// ===================================================================
//  AddLayer error paths — checked before any worker thread is started
// ===================================================================

TEST_F(EngramErrorTest, AddLayerBeforeInit) {
  EngramModule module;
  EXPECT_FALSE(module.AddLayer(1, ValidLayerWeights()).OK());
}

TEST_F(EngramErrorTest, AddLayerDuplicate) {
  EngramModule module;
  InitAndAddLayer(&module);
  EXPECT_FALSE(module.AddLayer(1, ValidLayerWeights()).OK());
}

TEST_F(EngramErrorTest, AddLayerNotEnramLayer) {
  EngramModule module;
  module.SetSkipComputeForTest(true);
  ASSERT_TRUE(module.Init(ValidModuleConfig(), creation_context_).OK());
  EXPECT_FALSE(module.AddLayer(14, ValidLayerWeights()).OK()) << "layer 14 is not an engram layer";
}

TEST_F(EngramErrorTest, AddLayerWrongEmbedRows) {
  EngramModule module;
  module.SetSkipComputeForTest(true);
  ASSERT_TRUE(module.Init(ValidModuleConfig(), creation_context_).OK());

  unsigned seed = 43;
  auto bad = ValidLayerWeights();
  bad.embed_weight = MakeRandomTensor(TYPE_FP8_E4M3, {rows_ + 1, kHeadDim}, &seed);
  EXPECT_FALSE(module.AddLayer(1, bad).OK());
}

TEST_F(EngramErrorTest, AddLayerWrongEmbedWidth) {
  EngramModule module;
  module.SetSkipComputeForTest(true);
  ASSERT_TRUE(module.Init(ValidModuleConfig(), creation_context_).OK());

  unsigned seed = 44;
  auto bad = ValidLayerWeights();
  bad.embed_weight = MakeRandomTensor(TYPE_FP8_E4M3, {rows_, kHeadDim + 1}, &seed);
  EXPECT_FALSE(module.AddLayer(1, bad).OK());
}

TEST_F(EngramErrorTest, AddLayerWrongScaleRows) {
  EngramModule module;
  module.SetSkipComputeForTest(true);
  ASSERT_TRUE(module.Init(ValidModuleConfig(), creation_context_).OK());

  unsigned seed = 45;
  auto bad = ValidLayerWeights();
  bad.embed_scale = MakeRandomTensor(TYPE_FP8_E8M0, {static_cast<size_t>(rows_ + 1), 1}, &seed);
  EXPECT_FALSE(module.AddLayer(1, bad).OK());
}

TEST_F(EngramErrorTest, AddLayerWrongQWeightShape) {
  EngramModule module;
  module.SetSkipComputeForTest(true);
  ASSERT_TRUE(module.Init(ValidModuleConfig(), creation_context_).OK());

  unsigned seed = 46;
  auto bad = ValidLayerWeights();
  bad.q_weight = MakeRandomTensor(TYPE_BF16, {static_cast<size_t>(kHcMult + 1), kHidden}, &seed);
  EXPECT_FALSE(module.AddLayer(1, bad).OK());
}

// ===================================================================
//  SubmitStep error paths — detected before the prefetch worker starts
// ===================================================================

TEST_F(EngramErrorTest, SubmitStepBeforeInit) {
  EngramModule module;
  ForwardingContext fwd_ctx;
  EXPECT_FALSE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
}

TEST_F(EngramErrorTest, SubmitStepWithoutLayers) {
  EngramModule module;
  module.SetSkipComputeForTest(true);
  ASSERT_TRUE(module.Init(ValidModuleConfig(), creation_context_).OK());
  ForwardingContext fwd_ctx;
  EXPECT_FALSE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
}

TEST_F(EngramErrorTest, SubmitStepDuringGraphCapture) {
  EngramModule module;
  InitAndAddLayer(&module);
  ForwardingContext fwd_ctx;
  fwd_ctx.SetGraphCapturing(true);
  EXPECT_FALSE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
}

TEST_F(EngramErrorTest, SubmitStepNullTokenBuffer) {
  EngramModule module;
  InitAndAddLayer(&module);
  ForwardingContext fwd_ctx;
  std::vector<EngramStepRequest> bad = {{0, nullptr, 1, 0, nullptr, 0, nullptr}};
  EXPECT_FALSE(module.SubmitStep(bad, fwd_ctx).OK());
}

TEST_F(EngramErrorTest, SubmitStepTooManyTokens) {
  EngramModule module;
  InitAndAddLayer(&module);
  ForwardingContext fwd_ctx;
  auto many = SimpleRequests((kMaxTokens / kStepTokens) + 2);
  EXPECT_FALSE(module.SubmitStep(many, fwd_ctx).OK());
}

// ===================================================================
//  ApplyLayer error paths — all return before touching prefetch_done
// ===================================================================

TEST_F(EngramErrorTest, ApplyLayerWithoutStep) {
  EngramModule module;
  InitAndAddLayer(&module);
  ForwardingContext fwd_ctx;
  std::vector<Tensor> residual{Residual()};
  EXPECT_FALSE(module.ApplyLayer(1, residual, fwd_ctx).OK());
}

// ===================================================================
//  Query helpers — safe to call at any point
// ===================================================================

TEST_F(EngramErrorTest, HasLayerAndNumLayers) {
  EngramModule module;
  InitAndAddLayer(&module);
  EXPECT_TRUE(module.HasLayer(1));
  EXPECT_FALSE(module.HasLayer(2));
  EXPECT_EQ(module.num_layers(), 1u);
}

TEST_F(EngramErrorTest, ModuleDefaultsReportZeroBeforeInit) {
  EngramModule module;
  EXPECT_FALSE(module.IsInitialized());
  EXPECT_FALSE(module.HasLayer(1));
  EXPECT_EQ(module.num_layers(), 0u);
  EXPECT_EQ(module.n_hash_cols(), 0u);
  EXPECT_FALSE(module.embed_on_device());
}

TEST_F(EngramErrorTest, NhashColsFormula) {
  EngramModule module;
  InitAndAddLayer(&module);
  // (max_ngram_size - 1) * n_heads = 3 * 8 = 24
  EXPECT_EQ(module.n_hash_cols(), static_cast<size_t>((kMaxNgram - 1) * kHeads));
}

}  // namespace
}  // namespace ksana_llm