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
  model["quantization_config"] = {
      {"quant_method", "fp8"}, {"activation_scheme", "dynamic"}, {"weight_block_size", std::vector<int>{32, 32}}};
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
    const std::string model_root = source != nullptr ? source : "/model/DeepSeek-V4.1-Flash";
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

  // InitAndAddLayer, but the layer weights stay alive in `held_weights_`: in host mode
  // the table keeps a raw pointer into the caller's buffer, so the temporaries that
  // InitAndAddLayer hands in dangle once the first gather runs.
  void InitAndAddLayerHeldWeights(EngramModule* module) {
    module->SetSkipComputeForTest(true);
    ASSERT_TRUE(module->Init(ValidModuleConfig(), creation_context_).OK());
    held_weights_ = ValidLayerWeights();
    ASSERT_TRUE(module->AddLayer(1, held_weights_).OK());
  }

  std::vector<EngramStepRequest> SimpleRequests(size_t req_count = 1) {
    tokens_.resize(kStepTokens * req_count);
    std::mt19937 engine(11);
    std::uniform_int_distribution<int> ids(0, 129279);
    for (size_t i = 0; i < tokens_.size(); ++i) tokens_[i] = ids(engine);

    std::vector<EngramStepRequest> out;
    for (size_t r = 0; r < req_count; ++r) {
      out.push_back({tokens_.data() + r * kStepTokens, kStepTokens, nullptr, 0, nullptr});
    }
    return out;
  }

  Tensor Residual() {
    return Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kStepTokens, static_cast<size_t>(kHcMult) * kHidden});
  }

  // A BufferManager-owned TensorBuffer standing in for hidden_buffer_1.
  TensorBuffer* MakeScratchBuffer(size_t elements, DataType dtype) {
    return buffer_manager_.CreateBufferTensor(fmt::format("hidden_buffer_1_scratch_{}", elements), {elements}, dtype,
                                              MemoryLocation::LOCATION_DEVICE,
                                              &context_->device->GetMemoryManageStream());
  }

  // Wire a ForwardingContext whose forwarding buffers expose `scratch` as hidden_buffer_1.
  // Tests build with -fno-access-control, so buffers_ is directly writable.
  void WireScratchContext(TensorBuffer* scratch, ForwardingBuffers& buffers, ForwardingContext& fwd_ctx) {
    buffers.hidden_buffer_1 = scratch;
    fwd_ctx.SetContext(context_);
    fwd_ctx.buffers_ = &buffers;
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
  EngramLayerWeights held_weights_;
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
  std::vector<EngramStepRequest> bad = {{nullptr, 1, nullptr, 0, nullptr}};
  EXPECT_FALSE(module.SubmitStep(bad, fwd_ctx).OK());
}

TEST_F(EngramErrorTest, SubmitStepTooManyTokens) {
  EngramModule module;
  InitAndAddLayer(&module);
  ForwardingContext fwd_ctx;
  auto many = SimpleRequests((kMaxTokens / kStepTokens) + 2);
  EXPECT_FALSE(module.SubmitStep(many, fwd_ctx).OK());
}

// A second SubmitStep would overwrite the staging the prefetch worker is still reading, so it
// must be rejected until EndStep closes the step.
TEST_F(EngramErrorTest, SubmitStepRejectsUnclosedPreviousStep) {
  EngramModule module;
  InitAndAddLayerHeldWeights(&module);
  ForwardingContext fwd_ctx;
  fwd_ctx.SetContext(context_);
  ASSERT_TRUE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
  EXPECT_FALSE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module.EndStep().OK());
  EXPECT_TRUE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK()) << "EndStep must close the step";
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module.EndStep().OK());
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

// A residual that does not describe exactly the staged tokens is silent corruption (see the
// header's "Token ordering"), so ApplyLayer has to fail loudly.
TEST_F(EngramErrorTest, ApplyLayerRejectsResidualTokenCountMismatch) {
  EngramModule module;
  InitAndAddLayerHeldWeights(&module);
  ForwardingContext fwd_ctx;
  fwd_ctx.SetContext(context_);
  std::vector<Tensor> residual{
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kStepTokens + 1, static_cast<size_t>(kHcMult) * kHidden})};
  ASSERT_TRUE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
  const Status status = module.ApplyLayer(1, residual, fwd_ctx);
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.GetMessage().find("staged"), std::string::npos) << status.GetMessage();
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module.EndStep().OK());
}

TEST_F(EngramErrorTest, ApplyLayerRejectsResidualWidthMismatch) {
  EngramModule module;
  InitAndAddLayerHeldWeights(&module);
  ForwardingContext fwd_ctx;
  fwd_ctx.SetContext(context_);
  std::vector<Tensor> residual{
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kStepTokens, static_cast<size_t>(kHcMult) * kHidden + 1})};
  ASSERT_TRUE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
  EXPECT_FALSE(module.ApplyLayer(1, residual, fwd_ctx).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module.EndStep().OK());
}

TEST_F(EngramErrorTest, ApplyLayerRejectsLayerNotOwnedByThisRank) {
  EngramModule module;
  InitAndAddLayerHeldWeights(&module);
  ForwardingContext fwd_ctx;
  fwd_ctx.SetContext(context_);
  std::vector<Tensor> residual{Residual()};
  ASSERT_TRUE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
  EXPECT_FALSE(module.ApplyLayer(2, residual, fwd_ctx).OK()) << "layer 2 was never added";
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module.EndStep().OK());
}

// ===================================================================
//  ApplyLayer step scratch — hidden_buffer_1 borrowing
// ===================================================================

// Per token the borrowed scratch must hold n_cols * head_dim = 24 * 8 bf16 elements
// (tp == 1 allocates no slice).
constexpr size_t kScratchElementsPerToken = static_cast<size_t>((kMaxNgram - 1) * kHeads) * kHeadDim;

// Without forwarding buffers the module has no scratch to borrow: ApplyLayer must
// fail loudly (production contexts are always wired through ForwardingContext::Init).
TEST_F(EngramErrorTest, ApplyLayerFailsWithoutForwardingBuffers) {
  EngramModule module;
  InitAndAddLayerHeldWeights(&module);
  ForwardingContext fwd_ctx;
  fwd_ctx.SetContext(context_);
  std::vector<Tensor> residual{Residual()};

  ASSERT_TRUE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
  const Status status = module.ApplyLayer(1, residual, fwd_ctx);
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.GetMessage().find("hidden_buffer_1"), std::string::npos) << status.GetMessage();

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module.EndStep().OK());
}

// With forwarding buffers wired, a successful ApplyLayer must borrow hidden_buffer_1
// for the step scratch and release the host-side in_use flag when it returns.
TEST_F(EngramErrorTest, ApplyLayerBorrowsAndReleasesHiddenBuffer1) {
  EngramModule module;
  InitAndAddLayerHeldWeights(&module);
  TensorBuffer* scratch = MakeScratchBuffer(kStepTokens * kScratchElementsPerToken, TYPE_BF16);
  ForwardingBuffers fwd_buffers;
  ForwardingContext fwd_ctx;
  WireScratchContext(scratch, fwd_buffers, fwd_ctx);
  std::vector<Tensor> residual{Residual()};

  ASSERT_TRUE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
  EXPECT_FALSE(scratch->IsInUse());
  EXPECT_TRUE(module.ApplyLayer(1, residual, fwd_ctx).OK());
  EXPECT_FALSE(scratch->IsInUse()) << "the hidden_buffer_1 borrow must be released when ApplyLayer returns";
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module.EndStep().OK());
}

// A hidden_buffer_1 held by another consumer must fail the borrow loudly instead of
// silently writing into memory someone else owns -- same exception the decoder layers'
// CREATE_BUFFER_SCOPE throws.
TEST_F(EngramErrorTest, ApplyLayerFailsWhenHiddenBuffer1InUse) {
  EngramModule module;
  InitAndAddLayerHeldWeights(&module);
  TensorBuffer* scratch = MakeScratchBuffer(kStepTokens * kScratchElementsPerToken, TYPE_BF16);
  ForwardingBuffers fwd_buffers;
  ForwardingContext fwd_ctx;
  WireScratchContext(scratch, fwd_buffers, fwd_ctx);
  std::vector<Tensor> residual{Residual()};

  ASSERT_TRUE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
  auto& held = scratch->GetTensors();  // occupy the buffer, never freed below
  (void)held;
  EXPECT_THROW({ module.ApplyLayer(1, residual, fwd_ctx); }, std::runtime_error);
  scratch->FreeTensors();

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module.EndStep().OK());
}

// The engram kernels are hard-coded bf16; a hidden_buffer_1 of another dtype must be
// rejected rather than reinterpreted.
TEST_F(EngramErrorTest, ApplyLayerRejectsNonBf16HiddenBuffer1) {
  EngramModule module;
  InitAndAddLayerHeldWeights(&module);
  TensorBuffer* scratch = MakeScratchBuffer(kStepTokens * kScratchElementsPerToken * 2, TYPE_FP32);
  ForwardingBuffers fwd_buffers;
  ForwardingContext fwd_ctx;
  WireScratchContext(scratch, fwd_buffers, fwd_ctx);
  std::vector<Tensor> residual{Residual()};

  ASSERT_TRUE(module.SubmitStep(SimpleRequests(), fwd_ctx).OK());
  const Status status = module.ApplyLayer(1, residual, fwd_ctx);
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.GetMessage().find("bf16"), std::string::npos) << status.GetMessage();

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module.EndStep().OK());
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