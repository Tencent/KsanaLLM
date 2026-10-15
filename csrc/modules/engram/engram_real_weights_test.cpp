/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_module.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "configure/environment.h"
#include "device/device_context.h"
#include "device/device_utils.h"
#include "device/nvidia/nccl_utils.h"
#include "model_loader/config_parser/pytorch_config_parser.h"
#include "models/base/buffer_manager.h"
#include "models/base/fake_weight_for_test.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "models/deepseek_v41/deepseek_v41_config_parser.h"
#include "nlohmann/json.hpp"
#include "tests/test.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/safetensor_mmap.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

constexpr size_t kMaxTokens = 8192;
constexpr size_t kStepTokens = 4096;

// Same as EngramTestWeight in engram_prefetch_test.cpp.
class RealWeightsTestWeight : public BaseWeight {
 public:
  using BaseWeight::weights_map_;
  RealWeightsTestWeight(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context)
      : BaseWeight(runtime_config, rank, context) {}
  Tensor GetModelWeights(const std::string& weight_name) override {
    if (weights_map_.count(weight_name)) return weights_map_[weight_name];
    return Tensor();
  }
};

class EngramRealWeightsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int device_count = 0;
    GetDeviceCount(&device_count);
    if (device_count <= 0) {
      GTEST_SKIP() << "no CUDA device available";
    }
    SetDevice(0);

    model_dir_ = "/model/DeepSeek-V4.1-Flash";
    if (!std::filesystem::exists(model_dir_ + "/config.json")) {
      GTEST_SKIP() << "model not found at " << model_dir_;
    }
    if (!std::filesystem::exists(model_dir_ + "/tokenizer.json")) {
      GTEST_SKIP() << "no tokenizer at " << model_dir_;
    }

    const std::string safetensor_file = model_dir_ + "/model-00047-of-00048.safetensors";
    if (!std::filesystem::exists(safetensor_file)) {
      GTEST_SKIP() << "engram safetensors not found: " << safetensor_file;
    }

    KLLM_LOG_INFO << "Loading engram weights from " << safetensor_file;

    // Step 1: Parse config.json (with text_config expansion via PytorchConfigParser).
    nlohmann::json config_json;
    ModelArchitecture model_arch;
    PytorchConfigParser pytorch_parser;
    Status parse_status = pytorch_parser.GetJsonConfig(model_dir_, config_json, model_arch);
    ASSERT_TRUE(parse_status.OK()) << parse_status.GetMessage();
    ASSERT_EQ(model_arch, ModelArchitecture::ARCH_DEEPSEEK_V41);

    // Step 2: Parse DeepSeekV41Config.
    DeepSeekV41ConfigParser parser;
    ParallelismBasicConfig parallel_config;
    parallel_config.tensor_parallel_size = 1;
    std::shared_ptr<BaseModelConfig> parsed_config;
    parse_status = parser.ParseModelConfig(config_json, parallel_config, model_dir_, parsed_config);
    ASSERT_TRUE(parse_status.OK()) << parse_status.GetMessage();
    v41_config_ = std::dynamic_pointer_cast<DeepSeekV41Config>(parsed_config);
    ASSERT_NE(v41_config_, nullptr);

    // Verify engram fields from real config.
    const auto& e = v41_config_->engram_config;
    ASSERT_EQ(e.engram_layer_ids.size(), 2u);
    ASSERT_EQ(e.engram_layer_ids[0], 1);
    ASSERT_EQ(e.engram_layer_ids[1], 14);
    ASSERT_EQ(e.engram_num_embeddings.size(), 2u);
    ASSERT_EQ(e.engram_head_dim, 256u);
    ASSERT_EQ(e.engram_n_heads, 8u);

    // Step 3: Push config into Environment.
    const auto& env = Singleton<Environment>::GetInstance();
    env->SetBaseModelConfig(v41_config_);

    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = kMaxTokens;
    env->schedule_config_parser_.runtime_config_ = runtime_config_;

    // Step 4: Context + DeviceContext.
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
    buffer_manager_.SetRank(0);

    // Step 5: Weight registry + LayerCreationContext.
    weight_ = std::make_shared<RealWeightsTestWeight>(runtime_config_, 0, context_);
    PipelineConfig pipeline_config;
    creation_context_.Init(weight_, context_, 0, pipeline_config, runtime_config_, &buffer_manager_);

    // Step 6: Build EngramModuleConfig from parsed V4.1 config.
    EngramMetaSpec spec;
    spec.model_dir = model_dir_;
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

    // Step 7: Init module.
    module_.SetSkipComputeForTest(true);
    const Status init_status = module_.Init(module_config, creation_context_);
    ASSERT_TRUE(init_status.OK()) << init_status.GetMessage();

    // Step 8: Mmap the safetensors file and extract engram tensors.
    mmap_ = std::make_unique<SafetensorMmap>(safetensor_file);
    ASSERT_TRUE(mmap_->IsValid()) << "failed to mmap " << safetensor_file;
    ASSERT_TRUE(mmap_->ParseHeader()) << "failed to parse safetensors header";

    // Create tensor views for embed.weight and embed.scale (zero-copy).
    Tensor embed_weight = mmap_->CreateTensorView("layers.1.engram.embed.weight");
    ASSERT_TRUE(!embed_weight.shape.empty()) << "failed to find embed.weight tensor";
    ASSERT_EQ(embed_weight.dtype, TYPE_FP8_E4M3);

    Tensor embed_scale = mmap_->CreateTensorView("layers.1.engram.embed.scale");
    ASSERT_TRUE(!embed_scale.shape.empty()) << "failed to find embed.scale tensor";
    ASSERT_EQ(embed_scale.dtype, TYPE_FP8_E8M0);

    KLLM_LOG_INFO << fmt::format("embed.weight: shape=[{}, {}], embed.scale: shape=[{}, {}]", embed_weight.shape[0],
                                 embed_weight.shape[1], embed_scale.shape[0], embed_scale.shape[1]);

    // Create random gate weights (q_weight, k_weight are much smaller ~40KB and fine to fake).
    EngramLayerWeights weights;
    weights.embed_weight = embed_weight;
    weights.embed_scale = embed_scale;
    weights.q_weight =
        MakeRandomTensor(TYPE_BF16, {static_cast<size_t>(v41_config_->mhc_config.hc_mult), v41_config_->hidden_units});
    weights.k_weight =
        MakeRandomTensor(TYPE_BF16, {static_cast<size_t>(v41_config_->mhc_config.hc_mult), v41_config_->hidden_units});

    const Status add_status = module_.AddLayer(1, weights);
    ASSERT_TRUE(add_status.OK()) << add_status.GetMessage();

    // Build random token requests.
    tokens_.resize(kStepTokens);
    std::mt19937 engine(11);
    std::uniform_int_distribution<int> ids(0, static_cast<int>(v41_config_->vocab_size) - 1);
    for (size_t i = 0; i < tokens_.size(); ++i) {
      tokens_[i] = ids(engine);
    }
    for (size_t begin = 0; begin < kStepTokens; begin += 1024) {
      EngramStepRequest request;
      request.token_ids = tokens_.data() + begin;
      request.token_num = 1024;
      requests_.push_back(request);
    }

    residual_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {kStepTokens, static_cast<size_t>(v41_config_->mhc_config.hc_mult) * v41_config_->hidden_units});

    // ApplyLayer borrows hidden_buffer_1 for its step scratch: kStepTokens * n_cols *
    // head_dim bf16 elements (real model: n_cols = 24, head_dim = 256).
    scratch_ = buffer_manager_.CreateBufferTensor(
        "hidden_buffer_1_scratch",
        {kStepTokens * static_cast<size_t>(v41_config_->engram_config.NumHashCols()) *
         v41_config_->engram_config.engram_head_dim},
        TYPE_BF16, MemoryLocation::LOCATION_DEVICE, &context_->device->GetMemoryManageStream());
    fwd_buffers_.hidden_buffer_1 = scratch_;
  }

  void TearDown() override {
    // SetUp 在模型缺失时 GTEST_SKIP，context_ 还没建。gtest 仍会调用 TearDown，
    // 这里直接解引用会在 Skip 路径上段错误。
    if (!context_ || !context_->device) {
      return;
    }
    // mmap 析构前等异步拷贝结束，避免视图还在被读时 munmap。
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }

  static Tensor MakeRandomTensor(DataType dtype, const std::vector<size_t>& shape) {
    static unsigned seed = 42;
    Tensor tensor(MemoryLocation::LOCATION_HOST, dtype, shape);
    std::mt19937 engine(seed++);
    std::uniform_int_distribution<int> bytes(1, 255);
    auto* raw = tensor.GetPtr<uint8_t>();
    for (size_t i = 0; i < tensor.GetTotalBytes(); ++i) {
      raw[i] = static_cast<uint8_t>(bytes(engine));
    }
    return tensor;
  }

  std::string model_dir_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<DeepSeekV41Config> v41_config_;
  std::shared_ptr<RealWeightsTestWeight> weight_;
  std::unique_ptr<SafetensorMmap> mmap_;
  BufferManager buffer_manager_;
  ForwardingBuffers fwd_buffers_;
  TensorBuffer* scratch_ = nullptr;
  RuntimeConfig runtime_config_;
  LayerCreationContext creation_context_;
  EngramModule module_;
  Tensor residual_;
  std::vector<int32_t> tokens_;
  std::vector<EngramStepRequest> requests_;
};

// Verify that Init + AddLayer succeeds with real mmap'd weights.
TEST_F(EngramRealWeightsTest, InitAndAddLayer) {
  EXPECT_TRUE(module_.IsInitialized());
  EXPECT_TRUE(module_.HasLayer(1));
  EXPECT_EQ(module_.num_layers(), 1u);
  // real model: max_ngram_size=4, n_heads=8 → (4-1)*8 = 24
  EXPECT_EQ(module_.n_hash_cols(), 24u);
  EXPECT_FALSE(module_.embed_on_device());
}

// Smoke-test: SubmitStep → ApplyLayer → EndStep with real weights.
TEST_F(EngramRealWeightsTest, SubmitAndApplyWithRealWeights) {
  ForwardingContext forwarding_context;
  forwarding_context.SetContext(context_);
  forwarding_context.buffers_ = &fwd_buffers_;
  std::vector<Tensor> residual{residual_};

  ASSERT_TRUE(module_.SubmitStep(requests_, forwarding_context).OK());
  ASSERT_TRUE(module_.ApplyLayer(1, residual, forwarding_context).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(module_.EndStep().OK());
}

// EndStep is idempotent.
TEST_F(EngramRealWeightsTest, EndStepIdempotent) {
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

}  // namespace
}  // namespace ksana_llm