/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_module.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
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

// Large enough that random row access actually misses cache: with a tiny table the gather is a
// few microseconds and nothing about the overlap can be measured.
constexpr int64_t kEngramVocab = 100000;
constexpr int kMaxNgram = 4;
constexpr int kHeads = 8;
constexpr size_t kHeadDim = 8;
constexpr int kHcMult = 2;
constexpr size_t kHidden = 64;
constexpr size_t kMaxTokens = 8192;
constexpr size_t kStepTokens = 4096;

bool IsPrime(int64_t value) {
  if (value < 2) return false;
  if (value % 2 == 0) return value == 2;
  for (int64_t divisor = 3; divisor * divisor <= value; divisor += 2) {
    if (value % divisor == 0) return false;
  }
  return true;
}

// Mirrors find_next_prime in tools/gen_engram_meta.py: primes are taken in ascending order and
// never reused, starting the search at engram_vocab_size - 1.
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

double MillisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// Same shape as BmmTestWeight in bmm_test.cpp: a BaseWeight whose map is reachable, so the
// fixture can wire up fp8 scales the way the quant weight loader does.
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

class EngramPrefetchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // The wkv projection is fp8 blockwise, and BlockwiseMatMulLayer::Preprocess does kernel
    // autotuning that needs a fully initialized model runtime. SetSkipComputeForTest(true) tells
    // the module to skip dequant/wkv/gate in ApplyLayer so the asynchronous submit/apply plumbing
    // (hash, gather, H2D copy, event fencing) can still be exercised without constructing a real
    // fp8 Linear. The two test cases below only verify the async flow, not numerical correctness.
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
    root_ = std::filesystem::temp_directory_path() / ("engram_prefetch_" + std::to_string(::getpid()));
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_ / "model");
    std::filesystem::copy(model_root + "/tokenizer.json", root_ / "model" / "tokenizer.json");
    rows_ = static_cast<size_t>(SumOfPrimes(kEngramVocab, kMaxNgram, kHeads));

    // The meta generator reads the engram_* fields out of config.json.
    WriteModelConfig();

    // RUNTIME CONSTRUCTION, following bmm_test.cpp: build the model/runtime config by hand and
    // push them into Environment, rather than parsing a config file. Three things are mandatory
    // and none of them are obvious:
    //   1. SetBaseModelConfig -- LayerCreationContext::Init dereferences it.
    //   2. schedule_config_parser_.runtime_config_ -- that is where the runtime config is read
    //      from; fetching a copy with GetRuntimeConfig and editing it changes nothing.
    //   3. BufferManager::SetRank -- without a rank the matmul layer has no device to work on.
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
    // DeviceContext::Destroy waits for the async nccl init, so prime it even though gathering
    // needs no collective -- otherwise teardown hangs with no error.
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
    buffer_manager_.SetRank(0);
    weight_ = std::make_shared<EngramTestWeight>(runtime_config_, 0, context_);

    PipelineConfig pipeline_config;
    creation_context_.Init(weight_, context_, 0, pipeline_config, runtime_config_, &buffer_manager_);

    // Skip the fp8 blockwise Linear so AddLayer and ApplyLayer don't need a fully initialized
    // model runtime. The async plumbing (hash, gather, H2D, event sync) still runs unchanged.
    module_.SetSkipComputeForTest(true);

    EngramMetaSpec spec;
    spec.model_dir = (root_ / "model").string();
    spec.vocab_size = 129280;
    spec.layer_ids = {1};
    spec.num_embeddings = {static_cast<int64_t>(rows_)};
    spec.max_ngram_size = kMaxNgram;
    spec.engram_vocab_size = kEngramVocab;
    spec.n_heads = kHeads;
    spec.head_dim = kHeadDim;
    spec.pad_token_id = 2;
    spec.compressed_vocab_size = 99092;

    EngramModuleConfig module_config;
    module_config.meta_spec = spec;
    module_config.embed_on_device = false;
    module_config.gather_thread_num = 4;
    module_config.max_token_num = kMaxTokens;
    const Status init_status = module_.Init(module_config, creation_context_);
    ASSERT_TRUE(init_status.OK()) << init_status.GetMessage();

    // Embed weight/scale must outlive SetUp(): EngramEmbeddingTable::Init stores raw pointers
    // into them for host-side gather. When they are local the worker threads dereference freed
    // memory as soon as SetUp returns, which crashes inside the prefetch task.
    embed_weight_ = MakeRandomTensor(TYPE_FP8_E4M3, {rows_, kHeadDim});
    embed_scale_ = MakeRandomTensor(TYPE_FP8_E8M0, {rows_, 1});  // one scale byte per row

    EngramLayerWeights weights;
    weights.embed_weight = embed_weight_;
    weights.embed_scale = embed_scale_;
    weights.q_weight = MakeRandomTensor(TYPE_BF16, {static_cast<size_t>(kHcMult), kHidden});
    weights.k_weight = MakeRandomTensor(TYPE_BF16, {static_cast<size_t>(kHcMult), kHidden});
    const Status add_status = module_.AddLayer(1, weights);
    ASSERT_TRUE(add_status.OK()) << add_status.GetMessage();

    residual_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kStepTokens, kHcMult * kHidden});

    // ApplyLayer borrows hidden_buffer_1 for its step scratch: kStepTokens * n_cols *
    // head_dim bf16 elements (tp == 1 allocates no slice).
    scratch_ = buffer_manager_.CreateBufferTensor(
        "hidden_buffer_1_scratch", {kStepTokens * static_cast<size_t>((kMaxNgram - 1) * kHeads) * kHeadDim}, TYPE_BF16,
        MemoryLocation::LOCATION_DEVICE, &context_->device->GetMemoryManageStream());
    fwd_buffers_.hidden_buffer_1 = scratch_;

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
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }

  // fp8 GEMMs read the scale through Tensor::weight_scales, not by appending ".scale" to the
  // weight name, so the two have to be linked explicitly (as quant_weight.cpp does at load time).
  void CreateWkvWeight(const std::string& name, const std::vector<size_t>& shape, DataType dtype,
                       const std::string& scale_name, const std::vector<size_t>& scale_shape, DataType scale_dtype) {
    Tensor weight(MemoryLocation::LOCATION_DEVICE, dtype, shape);
    Tensor scale(MemoryLocation::LOCATION_DEVICE, scale_dtype, scale_shape);
    std::mt19937 engine(seed_++);
    std::uniform_int_distribution<int> bytes(1, 255);
    for (auto* tensor : {&weight, &scale}) {
      auto* raw = tensor->GetPtr<uint8_t>();
      for (size_t i = 0; i < tensor->GetTotalBytes(); ++i) {
        raw[i] = static_cast<uint8_t>(bytes(engine));
      }
    }
    scale_storage_.push_back(scale);
    weight.weight_scales = &scale_storage_.back();
    weight_->weights_map_[name] = weight;
    weight_->weights_map_[scale_name] = scale;
  }

  // The meta generator reads the engram_* fields out of config.json, so it has to match the spec
  // used below exactly -- including the derived table size.
  void WriteModelConfig() {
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
    // The v4 parser dereferences this one, so it cannot be omitted.
    model["compress_ratios"] = std::vector<uint32_t>{8, 4, 2};
    model["quantization_config"] = {
        {"quant_method", "fp8"}, {"activation_scheme", "dynamic"}, {"weight_block_size", std::vector<int>{32, 32}}};
    model["engram_layer_ids"] = std::vector<int>{1};
    model["engram_num_embeddings"] = std::vector<int64_t>{static_cast<int64_t>(rows_)};
    model["engram_max_ngram_size"] = kMaxNgram;
    model["engram_vocab_size"] = kEngramVocab;
    model["engram_n_heads"] = kHeads;
    model["engram_head_dim"] = kHeadDim;
    model["engram_pad_token_id"] = 2;
    model["engram_compressed_vocab_size"] = 99092;
    std::ofstream out(root_ / "model" / "config.json");
    out << model.dump();
    out.close();  // the generator runs later in this scope, so do not wait for destruction
  }

  Tensor MakeRandomTensor(DataType dtype, const std::vector<size_t>& shape) {
    Tensor tensor(MemoryLocation::LOCATION_HOST, dtype, shape);
    std::mt19937 engine(seed_++);
    std::uniform_int_distribution<int> bytes(1, 255);
    auto* raw = tensor.GetPtr<uint8_t>();
    for (size_t i = 0; i < tensor.GetTotalBytes(); ++i) {
      raw[i] = static_cast<uint8_t>(bytes(engine));
    }
    return tensor;
  }

  std::vector<uint8_t> RunOnce(bool stall_between_submit_and_apply, double* submit_ms, double* apply_ms) {
    ForwardingContext forwarding_context;
    forwarding_context.SetContext(context_);
    forwarding_context.buffers_ = &fwd_buffers_;
    std::vector<Tensor> residual{residual_};

    auto start = std::chrono::steady_clock::now();
    EXPECT_TRUE(module_.SubmitStep(requests_, forwarding_context).OK());
    *submit_ms = MillisecondsSince(start);

    if (stall_between_submit_and_apply) {
      // Stands in for the decoder layers advancing on the GPU while the lookup runs.
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    start = std::chrono::steady_clock::now();
    EXPECT_TRUE(module_.ApplyLayer(1, residual, forwarding_context).OK());
    *apply_ms = MillisecondsSince(start);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    EXPECT_TRUE(module_.EndStep().OK());

    std::vector<uint8_t> bytes(residual_.GetTotalBytes());
    MemcpyAsync(bytes.data(), residual_.GetPtr<void>(), bytes.size(), MEMCPY_DEVICE_TO_HOST,
                context_->device->GetPrimaryComputeStream());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    return bytes;
  }

  std::filesystem::path root_;
  size_t rows_ = 0;
  unsigned seed_ = 1;
  std::shared_ptr<Context> context_;
  std::shared_ptr<DeepSeekV4Config> config_;
  std::shared_ptr<EngramTestWeight> weight_;
  std::vector<Tensor> scale_storage_;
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

TEST_F(EngramPrefetchTest, StallingBeforeApplyDoesNotChangeTheResult) {
  double submit_ms = 0, apply_ms = 0;
  const std::vector<uint8_t> immediate = RunOnce(false, &submit_ms, &apply_ms);

  double stalled_submit_ms = 0, stalled_apply_ms = 0;
  const std::vector<uint8_t> stalled = RunOnce(true, &stalled_submit_ms, &stalled_apply_ms);

  // The prefetch owns its own staging, so a long gap between the two calls must not change what
  // gets gathered. A regression here means the buffer was recycled or released too early.
  EXPECT_EQ(immediate, stalled) << "the gather read buffers that no longer held this step's data";
}

TEST_F(EngramPrefetchTest, GatherRunsWhileTheCallerIsAway) {
  double submit_ms = 0, apply_ms = 0;
  RunOnce(false, &submit_ms, &apply_ms);

  double stalled_submit_ms = 0, stalled_apply_ms = 0;
  RunOnce(true, &stalled_submit_ms, &stalled_apply_ms);

  KLLM_LOG_INFO << fmt::format(
      "engram overlap: submit {:.2f}ms apply {:.2f}ms | after 200ms stall submit {:.2f}ms "
      "apply {:.2f}ms",
      submit_ms, apply_ms, stalled_submit_ms, stalled_apply_ms);

  // With no stall, ApplyLayer has to wait for the gather. After a stall long enough to cover it,
  // ApplyLayer should find the work already done and return much sooner.
  EXPECT_LT(stalled_apply_ms, apply_ms) << "the gather did not overlap with the gap between the two calls";
}

}  // namespace
}  // namespace ksana_llm
