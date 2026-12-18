/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/eagle3/eagle3_draft_runtime.h"
#include "models/eagle3/eagle3_draft_config.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "configure/global_context.h"
#include "device/common_device.h"
#include "layers/copy_layer.h"
#include "models/base/buffer_manager.h"
#include "models/base/fake_weight_for_test.h"
#include "models/base/forwarding_context.h"
#include "models/base/gather_index_builder_interface.h"
#include "models/base/model_delegate.h"
#include "models/base/model_input.h"
#include "models/eagle3/eagle3_llama_decoder_layer.h"
#include "runtime/speculative/eagle3/eagle3_decoder.h"
#include "test.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#endif
#ifdef ENABLE_KUNLUN
#  include "device/kunlun/bkcl_utils.h"
#endif

namespace ksana_llm {
namespace {

TEST(Eagle3DraftRuntimeTest, AuxSlotLookupAndConsumesAuxToggleNeedNoModel) {
  Eagle3DraftRuntime runtime;
  runtime.eagle3_config_.aux_layer_inputs = {2, 5, 8};

  EXPECT_EQ(runtime.GetAuxSlot(2), 0);
  EXPECT_EQ(runtime.GetAuxSlot(5), 1);
  EXPECT_EQ(runtime.GetAuxSlot(8), 2);
  EXPECT_EQ(runtime.GetAuxSlot(7), -1);

  // SetConsumesAux replaces the old MarkAuxHiddenCaptured marker: it drives whether the next draft step runs
  // `fc` over the captured aux hidden, and the true edge resets the carried kDecode chain base for the sequence.
  EXPECT_FALSE(runtime.has_unconsumed_aux_hidden_);
  runtime.carried_dec_base_ = 7;
  runtime.SetConsumesAux(true);
  EXPECT_TRUE(runtime.has_unconsumed_aux_hidden_);
  EXPECT_EQ(runtime.carried_dec_base_, 0u);
  runtime.SetConsumesAux(false);
  EXPECT_FALSE(runtime.has_unconsumed_aux_hidden_);
}

TEST(Eagle3DraftRuntimeTest, InitRejectsMissingTargetEagleConfigBeforeUsingGpuResources) {
  Eagle3DraftRuntime runtime;
  LayerCreationContext creation_context;
  ModelCreationConfig creation_config;
  Tensor empty_compress_cos_sin;
  Eagle3DraftHead draft_head;

  EXPECT_THROW(runtime.Init(creation_context, creation_config, empty_compress_cos_sin, draft_head), std::runtime_error);

  BaseModelConfig target_config;
  creation_context.base_cfg = &target_config;
  EXPECT_THROW(runtime.Init(creation_context, creation_config, empty_compress_cos_sin, draft_head), std::runtime_error);

  Eagle3DraftConfig eagle3_config;
  eagle3_config.draft_model_path = "/synthetic/draft_model";
  eagle3_config.architecture = Eagle3Architecture::kEagle3DeepseekV2ForCausalLM;
  eagle3_config.rope_scaling_factor_config.type = "yarn";
  target_config.eagle3 = &eagle3_config;
  EXPECT_THROW(runtime.Init(creation_context, creation_config, empty_compress_cos_sin, draft_head), std::runtime_error);
}

// Aux capture for id k happens after layer k - 1, so that producing layer must run on this pipeline rank.
// Otherwise aux_storage_ keeps uninitialised columns while the draft FC still reads the full 3H width.
TEST(Eagle3DraftRuntimeTest, InitRejectsAuxLayersCapturedOutsideThisPipelineRank) {
  BaseModelConfig target_config;
  Eagle3DraftConfig eagle3_config;
  eagle3_config.draft_model_path = "/synthetic/draft_model";
  eagle3_config.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;
  eagle3_config.rope_scaling_factor_config.type = "default";
  eagle3_config.hidden_size = 128;
  eagle3_config.intermediate_size = 256;
  eagle3_config.head_num = 2;
  eagle3_config.kv_head_num = 1;
  eagle3_config.size_per_head = 64;
  eagle3_config.vocab_size = 32;
  eagle3_config.aux_layer_inputs = {2, 5, 8};
  target_config.eagle3 = &eagle3_config;

  LayerCreationContext creation_context;
  creation_context.base_cfg = &target_config;
  creation_context.pipeline_config.lower_layer_idx = 0;
  creation_context.pipeline_config.upper_layer_idx = 4;  // Aux 8 is captured after layer 7.
  ModelCreationConfig creation_config;
  Tensor empty_compress_cos_sin;
  Eagle3DraftHead draft_head;
  Eagle3DraftRuntime runtime;

  // The check fires before any buffer/device allocation, so an otherwise empty context is enough.
  EXPECT_THROW(runtime.Init(creation_context, creation_config, empty_compress_cos_sin, draft_head), std::runtime_error);
}

class SyntheticBlockCacheLayout : public BaseBlockCacheLayout {
 public:
  SyntheticBlockCacheLayout(size_t block_size, std::vector<KvCacheLayerOffsets> layer_offsets)
      : block_size_(block_size), layer_offsets_(std::move(layer_offsets)) {}

  size_t GetBlockCacheSize() override { return block_size_; }
  size_t GetLayerNumPerBlock() override { return layer_offsets_.size(); }
  KvCacheLayerOffsets GetKvCacheLayerOffsets(int32_t layer_index, const std::string& kv_cache_type) override {
    if (kv_cache_type != "attention" || layer_index < 0 || static_cast<size_t>(layer_index) >= layer_offsets_.size()) {
      throw std::runtime_error("invalid synthetic cache lookup");
    }
    return layer_offsets_[layer_index];
  }
  std::vector<std::string> GetActiveKvCacheTypes() override { return {"attention"}; }

 private:
  size_t block_size_;
  std::vector<KvCacheLayerOffsets> layer_offsets_;
};

class SyntheticEagle3ModelCacheLayout : public BaseModelCacheLayout {
 public:
  SyntheticEagle3ModelCacheLayout() {
    RegisterBlockCacheLayout("kv-cache", std::make_shared<SyntheticBlockCacheLayout>(
                                             4096, std::vector<KvCacheLayerOffsets>{{0, 64}, {128, 192}, {256, 320}}));
    RegisterBlockCacheLayout("draft-kv-cache", std::make_shared<SyntheticBlockCacheLayout>(
                                                   512, std::vector<KvCacheLayerOffsets>{{16, 272}}));
  }
};

class RecordingGatherIndexBuilder : public GatherIndexBuilderInterface {
 public:
  void UpdateMainForward(const std::vector<ForwardRequest>& forward_reqs) override {
    ++main_forward_calls;
    request_count = forward_reqs.size();
  }
  void BuildGatherIndices(const std::vector<ForwardRequest>& forward_reqs) override {
    ++draft_forward_calls;
    request_count = forward_reqs.size();
  }
  Tensor* GetGatherTensor() override { return nullptr; }

  size_t main_forward_calls = 0;
  size_t draft_forward_calls = 0;
  size_t request_count = 0;
};

class SyntheticModelDelegate : public ModelDelegate {
 public:
  explicit SyntheticModelDelegate(ForwardingContext* forwarding_context) : forwarding_context_(forwarding_context) {}

  ForwardingContext* GetForwardingContext() override { return forwarding_context_; }

 private:
  ForwardingContext* forwarding_context_;
};

class Eagle3DraftRuntimeCudaTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    SetDevice(0);
    env_ = Singleton<Environment>::GetInstance();
    previous_model_config_ = env_->GetBaseModelConfig();
    env_->GetRuntimeConfig(previous_runtime_config_);
    env_->GetBatchSchedulerConfig(previous_batch_scheduler_config_);
    env_->GetPipelineConfig(previous_pipeline_config_);

    target_config_ = std::make_shared<BaseModelConfig>();
    target_config_->type = "target";
    target_config_->weight_data_type = TYPE_BF16;
    target_config_->hidden_units = kHiddenSize;
    target_config_->inter_size = kIntermediateSize;
    target_config_->head_num = kHeadNum;
    target_config_->num_key_value_heads = kKvHeadNum;
    target_config_->size_per_head = kHeadDim;
    target_config_->num_layer = kDraftLayerIdx;
    target_config_->vocab_size = kVocabSize;
    target_config_->max_position_embeddings = 128;
    target_config_->rotary_embedding = kHeadDim;
    target_config_->rope_theta = 10000.0f;
    target_config_->layernorm_eps = 1e-6f;
    target_config_->quant = &quant_config_;
    target_config_->k_scales.assign(kDraftLayerIdx, 1.0f);
    target_config_->v_scales.assign(kDraftLayerIdx, 1.0f);

    eagle3_config_.draft_model_path = "/synthetic/draft_model";
    eagle3_config_.draft_layer_idx = kDraftLayerIdx;
    eagle3_config_.hidden_size = kHiddenSize;
    eagle3_config_.intermediate_size = kIntermediateSize;
    eagle3_config_.head_num = kHeadNum;
    eagle3_config_.kv_head_num = kKvHeadNum;
    eagle3_config_.size_per_head = kHeadDim;
    eagle3_config_.vocab_size = kVocabSize;
    eagle3_config_.max_position_embeddings = target_config_->max_position_embeddings;
    eagle3_config_.rms_norm_eps = target_config_->layernorm_eps;
    eagle3_config_.rope_theta = target_config_->rope_theta;
    eagle3_config_.rope_scaling_factor_config.type = "yarn";
    eagle3_config_.rope_scaling_factor_config.original_max_position_embeddings = 128;
    eagle3_config_.rope_scaling_factor_config.factor = 1.0f;
    eagle3_config_.aux_layer_inputs = {1, 2, 3};
    eagle3_config_.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;
    target_config_->eagle3 = &eagle3_config_;

    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.parallel_basic_config.attn_tensor_parallel_size = 1;
    runtime_config_.parallel_basic_config.attn_data_parallel_size = 1;
    runtime_config_.attn_backend_config.kv_cache_dtype = TYPE_BF16;
    runtime_config_.attn_backend_config.block_token_num = 16;
    runtime_config_.attn_backend_config.block_size = 4096;
    runtime_config_.max_batch_size = 2;
    runtime_config_.max_seq_len = 128;
    runtime_config_.max_step_token_num = 4;
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.eagle3_step_num = 2;

    batch_scheduler_config_.max_step_token_num = runtime_config_.max_step_token_num;
    batch_scheduler_config_.max_batch_size = runtime_config_.max_batch_size;
    batch_scheduler_config_.eagle3_step_num = runtime_config_.eagle3_step_num;
    env_->SetBaseModelConfig(target_config_);
    env_->schedule_config_parser_.runtime_config_ = runtime_config_;
    env_->SetBatchSchedulerConfig(batch_scheduler_config_);

    pipeline_config_.lower_layer_idx = 0;
    pipeline_config_.upper_layer_idx = kDraftLayerIdx - 1;
    buffer_manager_.SetRank(0);

    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, env_);
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_CUDA
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
#elif defined(ENABLE_KUNLUN)
    // Single-card test: InitBkcl no-ops the real bkcl_init_rank when world_size <= 1.
    context_->device->ext->InitBkcl(context_->device->GetDeviceId(), /*world_size=*/1);
#endif
  }

  void TearDown() override {
    DeviceSynchronize();
    context_.reset();
    env_->SetBaseModelConfig(previous_model_config_);
    env_->schedule_config_parser_.runtime_config_ = previous_runtime_config_;
    env_->SetBatchSchedulerConfig(previous_batch_scheduler_config_);
    env_->SetPipelineConfig(previous_pipeline_config_);
  }

  std::shared_ptr<FakeWeight> MakeWeights() {
    auto weights = std::make_shared<FakeWeight>(0);
    const std::string prefix = "eagle3.model.layers.0.";
    weights->CreateWeight("eagle3.fc.weight", {3 * kHiddenSize, kHiddenSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight("eagle3.norm.weight", {kHiddenSize}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight("eagle3.lm_head.weight", {kHiddenSize, kVocabSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "input_layernorm.weight", {kHiddenSize}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "hidden_norm.weight", {kHiddenSize}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "self_attn.query_key_value.weight", {2 * kHiddenSize, 2 * kHiddenSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "self_attn.o_proj.weight", {kHiddenSize, kHiddenSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "mlp.gate_up_proj.weight", {kHiddenSize, 2 * kIntermediateSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "mlp.down_proj.weight", {kIntermediateSize, kHiddenSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "post_attention_layernorm.weight", {kHiddenSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    return weights;
  }

  static constexpr int kDraftLayerIdx = 3;
  static constexpr size_t kHiddenSize = 128;
  static constexpr size_t kIntermediateSize = 256;
  static constexpr size_t kHeadNum = 2;
  static constexpr size_t kKvHeadNum = 1;
  static constexpr size_t kHeadDim = 64;
  static constexpr size_t kVocabSize = 32;

  std::shared_ptr<Environment> env_;
  std::shared_ptr<BaseModelConfig> previous_model_config_;
  RuntimeConfig previous_runtime_config_{};
  BatchSchedulerConfig previous_batch_scheduler_config_;
  PipelineConfig previous_pipeline_config_{};
  std::shared_ptr<BaseModelConfig> target_config_;
  QuantConfig quant_config_;
  Eagle3DraftConfig eagle3_config_;
  RuntimeConfig runtime_config_{};
  BatchSchedulerConfig batch_scheduler_config_;
  PipelineConfig pipeline_config_{};
  BufferManager buffer_manager_;
  std::shared_ptr<Context> context_;
};

TEST_F(Eagle3DraftRuntimeCudaTest, InitBuildsDraftModulesAndRightSizedStorageWithoutCheckpoint) {
  auto weights = MakeWeights();
  // Target layer 0 owns the same local names with the same shapes; the draft must not bind them.
  weights->CreateWeight("model.layers.0.input_layernorm.weight", {kHiddenSize}, TYPE_BF16,
                        MemoryLocation::LOCATION_DEVICE);
  weights->CreateWeight("model.layers.0.self_attn.o_proj.weight", {kHiddenSize, kHiddenSize}, TYPE_BF16,
                        MemoryLocation::LOCATION_DEVICE);
  weights->CreateWeight("model.layers.0.mlp.gate_up_proj.weight", {kHiddenSize, 2 * kIntermediateSize}, TYPE_BF16,
                        MemoryLocation::LOCATION_DEVICE);
  LayerCreationContext target_creation_context;
  target_creation_context.Init(weights, context_, 0, pipeline_config_, *target_config_, runtime_config_,
                               &buffer_manager_);

  Tensor empty_compress_cos_sin_cache;
  ModelCreationConfig target_creation_config;
  Eagle3DraftHead draft_head;
  Eagle3DraftRuntime runtime;

  ASSERT_TRUE(
      runtime.Init(target_creation_context, target_creation_config, empty_compress_cos_sin_cache, draft_head).OK());

  EXPECT_EQ(runtime.eagle3_config_.draft_layer_idx, kDraftLayerIdx);
  ASSERT_NE(runtime.draft_cfg_, nullptr);
  EXPECT_EQ(runtime.draft_cfg_->hidden_units, kHiddenSize);
  EXPECT_EQ(runtime.draft_cfg_->num_layer, 1u);
  ASSERT_EQ(runtime.draft_cfg_->k_scales.size(), 1u);
  ASSERT_EQ(runtime.draft_cfg_->v_scales.size(), 1u);
  EXPECT_NE(runtime.layer_, nullptr);
  EXPECT_NE(runtime.gather_layer_, nullptr);
  EXPECT_NE(draft_head.norm, nullptr);
  EXPECT_NE(draft_head.lm_head, nullptr);
  auto draft_layer = std::dynamic_pointer_cast<Eagle3LlamaDecoderLayer>(runtime.layer_);
  ASSERT_NE(draft_layer, nullptr);
  EXPECT_EQ(draft_layer->input_layernorm_->weight_.GetPtr<void>(),
            weights->GetModelWeights("eagle3.model.layers.0.input_layernorm.weight").GetPtr<void>());
  EXPECT_EQ(draft_layer->mha_->attentions_->attn_o_projs_->weight_.GetPtr<void>(),
            weights->GetModelWeights("eagle3.model.layers.0.self_attn.o_proj.weight").GetPtr<void>());
  EXPECT_EQ(draft_layer->mlp_->mlp_gate_up_projs_->weight_.GetPtr<void>(),
            weights->GetModelWeights("eagle3.model.layers.0.mlp.gate_up_proj.weight").GetPtr<void>());
  EXPECT_EQ(runtime.aux_storage_.shape, (std::vector<size_t>{runtime_config_.max_step_token_num, 3 * kHiddenSize}));
  EXPECT_EQ(runtime.gathered_storage_.shape,
            (std::vector<size_t>{runtime_config_.max_step_token_num, 3 * kHiddenSize}));
  EXPECT_EQ(runtime.cos_sin_cache_.shape, (std::vector<size_t>{kHeadDim, 128}));
  EXPECT_EQ(runtime.cos_sin_cache_.dtype, runtime_config_.inter_data_type);
}

TEST_F(Eagle3DraftRuntimeCudaTest, CaptureAuxHiddenCopiesRowsIntoRequestedSlot) {
  constexpr size_t kTokenNum = 2;
  constexpr size_t kHiddenSize = 4;
  constexpr size_t kAuxSlotNum = 3;
  Eagle3DraftRuntime runtime;
  runtime.eagle3_config_.aux_layer_inputs = {2, 5, 8};
  runtime.aux_storage_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokenNum, kAuxSlotNum * kHiddenSize});
  // This test drives CaptureAuxHidden without Init(), so wire the copy layer up the
  // same way Init does; CaptureAuxHidden copies through it.
  runtime.copy_layer_ = std::make_unique<CopyLayer>();
  runtime.copy_layer_->Init({}, runtime_config_, context_, /*rank=*/0);

  std::vector<float> initial(kTokenNum * kAuxSlotNum * kHiddenSize, -1.0f);
  Memcpy(runtime.aux_storage_.GetPtr<void>(), initial.data(), runtime.aux_storage_.GetTotalBytes(),
         MEMCPY_HOST_TO_DEVICE);

  const std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  Tensor residual(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokenNum, kHiddenSize});
  Memcpy(residual.GetPtr<void>(), input.data(), residual.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  std::vector<Tensor> residual_buffer = {residual};

  ASSERT_TRUE(runtime.CaptureAuxHidden(/*slot=*/1, residual_buffer).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> output(initial.size());
  Memcpy(output.data(), runtime.aux_storage_.GetPtr<void>(), runtime.aux_storage_.GetTotalBytes(),
         MEMCPY_DEVICE_TO_HOST);
  for (size_t token = 0; token < kTokenNum; ++token) {
    for (size_t column = 0; column < kAuxSlotNum * kHiddenSize; ++column) {
      const float expected =
          column >= kHiddenSize && column < 2 * kHiddenSize ? input[token * kHiddenSize + column - kHiddenSize] : -1.0f;
      EXPECT_FLOAT_EQ(output[token * kAuxSlotNum * kHiddenSize + column], expected);
    }
  }
}

TEST_F(Eagle3DraftRuntimeCudaTest, InitAllocatesDraftRotaryCacheFromDraftYarnGeometry) {
  target_config_->rotary_embedding = 32;
  eagle3_config_.rope_scaling_factor_config.original_max_position_embeddings = 64;
  eagle3_config_.rope_scaling_factor_config.factor = 2.0f;

  auto weights = MakeWeights();
  LayerCreationContext target_creation_context;
  target_creation_context.Init(weights, context_, 0, pipeline_config_, *target_config_, runtime_config_,
                               &buffer_manager_);
  Tensor empty_compress_cos_sin_cache;
  ModelCreationConfig target_creation_config;
  Eagle3DraftHead draft_head;
  Eagle3DraftRuntime runtime;
  ASSERT_TRUE(
      runtime.Init(target_creation_context, target_creation_config, empty_compress_cos_sin_cache, draft_head).OK());

  EXPECT_EQ(runtime.cos_sin_cache_.shape, (std::vector<size_t>{kHeadDim, 128}));
  EXPECT_EQ(runtime.cos_sin_cache_.dtype, runtime_config_.inter_data_type);
}

// Default rope (rope_scaling null, e.g. the kunlun custom draft): the cache is sized by the draft's
// own max_position_embeddings. original_max_position_embeddings stays at its struct default (it is
// only populated from a rope_scaling object), so the yarn formula would under-allocate.
TEST_F(Eagle3DraftRuntimeCudaTest, InitAllocatesDraftRotaryCacheFromDraftDefaultGeometry) {
  target_config_->rotary_embedding = 32;
  eagle3_config_.rope_scaling_factor_config.type = "default";
  // Distinctly smaller than max_position_embeddings so a wrong (yarn-formula) allocation fails the
  // shape assertion rather than passing by coincidence.
  eagle3_config_.rope_scaling_factor_config.original_max_position_embeddings = 64;
  eagle3_config_.rope_scaling_factor_config.factor = 2.0f;
  // Draft max_position_embeddings drives the default (non-yarn) cache size. Make it distinctly larger
  // than the yarn formula result (original 64 * factor 2 = 128) so a wrong yarn allocation is caught.
  eagle3_config_.max_position_embeddings = 256;
  ASSERT_GT(eagle3_config_.max_position_embeddings, 128u);

  auto weights = MakeWeights();
  LayerCreationContext target_creation_context;
  target_creation_context.Init(weights, context_, 0, pipeline_config_, *target_config_, runtime_config_,
                               &buffer_manager_);
  Tensor empty_compress_cos_sin_cache;
  ModelCreationConfig target_creation_config;
  Eagle3DraftHead draft_head;
  Eagle3DraftRuntime runtime;
  ASSERT_TRUE(
      runtime.Init(target_creation_context, target_creation_config, empty_compress_cos_sin_cache, draft_head).OK());

  EXPECT_EQ(runtime.cos_sin_cache_.shape,
            (std::vector<size_t>{kHeadDim, static_cast<size_t>(eagle3_config_.max_position_embeddings)}));
  EXPECT_EQ(runtime.cos_sin_cache_.dtype, runtime_config_.inter_data_type);
}

// A Qwen3-VL draft inherits the target's M-RoPE layout. Init must stage the already prefix-summed section
// on the device for the rotary kernel, sized from the section itself rather than a hard-coded 3.
TEST_F(Eagle3DraftRuntimeCudaTest, InitStagesPrefixSummedMropeSectionForTheDraftRotaryKernel) {
  eagle3_config_.rope_scaling_factor_config.type = "mrope";
  eagle3_config_.rope_scaling_factor_config.mrope_section = {24, 44, 64};
  eagle3_config_.rope_scaling_factor_config.mrope_interleaved = true;

  auto weights = MakeWeights();
  LayerCreationContext target_creation_context;
  target_creation_context.Init(weights, context_, 0, pipeline_config_, *target_config_, runtime_config_,
                               &buffer_manager_);
  Tensor empty_compress_cos_sin_cache;
  ModelCreationConfig target_creation_config;
  Eagle3DraftHead draft_head;
  Eagle3DraftRuntime runtime;
  ASSERT_TRUE(
      runtime.Init(target_creation_context, target_creation_config, empty_compress_cos_sin_cache, draft_head).OK());

  ASSERT_EQ(runtime.mrotary_section_tensor_.shape, (std::vector<size_t>{3}));
  EXPECT_EQ(runtime.mrotary_section_tensor_.dtype, TYPE_INT32);
  StreamSynchronize(context_->device->GetMemoryManageStream());
  std::vector<int32_t> staged(3, 0);
  Memcpy(staged.data(), runtime.mrotary_section_tensor_.GetPtr<void>(), staged.size() * sizeof(int32_t),
         MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(staged, (std::vector<int32_t>{24, 44, 64}));
}

// This test drives the full ModelInput::ParseFromRequests path. On KUNLUN/ACL that path enters the ATB
// KV-cache branch (PrepareATBKVCache / PrepareATBDraftKVCache, see model_input.cpp), which requires a
// block_allocator_manager and the rest of the ATB tensor infrastructure (see the ATBKVCacheTest fixture
// in model_input_test.cpp). Standing that harness up here would be disproportionate to what this test
// verifies (the gather-builder call counts), so the ParseFromRequests portion stays CUDA-only.
#ifdef ENABLE_CUDA
TEST_F(Eagle3DraftRuntimeCudaTest, ModelInputPropagatesAndResetsIndependentDraftCacheGeometry) {
  PipelineConfig eagle3_pipeline_config = pipeline_config_;
  eagle3_pipeline_config.lower_nextn_layer_idx = kDraftLayerIdx;
  eagle3_pipeline_config.upper_nextn_layer_idx = kDraftLayerIdx;
  env_->SetPipelineConfig(eagle3_pipeline_config);

  auto cache_layout = std::make_shared<SyntheticEagle3ModelCacheLayout>();
  ModelInput model_input(runtime_config_, /*rank=*/0, context_, cache_layout);

  EXPECT_EQ(model_input.layer_num_on_node_, kDraftLayerIdx + 1);
  EXPECT_EQ(model_input.draft_block_size_, 512u);
  ASSERT_EQ(model_input.draft_kv_cache_layer_offsets_.size(), 1u);
  EXPECT_EQ(model_input.draft_kv_cache_layer_offsets_[0].k_offset, 16u);
  EXPECT_EQ(model_input.draft_kv_cache_layer_offsets_[0].v_offset, 272u);
  EXPECT_EQ(model_input.builder_config_->layer_num_per_block, kDraftLayerIdx);
  EXPECT_EQ(model_input.builder_config_->draft_block_size, 512u);
  ASSERT_EQ(model_input.builder_config_->draft_kv_cache_layer_offsets.size(), 1u);
  EXPECT_EQ(model_input.builder_config_->draft_kv_cache_layer_offsets[0].k_offset, 16u);
  EXPECT_EQ(model_input.builder_config_->draft_kv_cache_layer_offsets[0].v_offset, 272u);

  model_input.ReplaceAttentionMetaCreator(std::make_unique<AttentionMetaCreator>(model_input.GetCreatorConfig()));
  EXPECT_EQ(model_input.builder_config_->layer_num_per_block, kDraftLayerIdx);
  EXPECT_EQ(model_input.builder_config_->draft_block_size, 512u);
  ASSERT_EQ(model_input.builder_config_->draft_kv_cache_layer_offsets.size(), 1u);

  auto& shared_meta = static_cast<StandardSharedAttentionMeta&>(*model_input.shared_attention_meta);
  ASSERT_FALSE(shared_meta.eagle3_draft_kv_list.shape.empty());
  ASSERT_FALSE(shared_meta.eagle3_draft_block_table.shape.empty());
  shared_meta.eagle3_draft_kv_list.shape = {1};
  shared_meta.eagle3_draft_block_table.shape = {1};
  model_input.PrepareInputInfo({});
  EXPECT_EQ(shared_meta.eagle3_draft_kv_list.shape, (std::vector<size_t>{0}));
  EXPECT_EQ(shared_meta.eagle3_draft_block_table.shape, (std::vector<size_t>{0}));

  RecordingGatherIndexBuilder gather_builder;
  model_input.SetExternalGatherIdxBuilder(&gather_builder);
  SamplingConfig sampling_config;
  sampling_config.max_new_tokens = 1;
  EmbeddingSlice input_refit;
  ForwardRequest request{};
  request.req_id = 7;
  request.forwarding_tokens = std::make_shared<std::vector<int>>(std::initializer_list<int>{11});
  request.sampling_config = &sampling_config;
  request.input_refit_embedding = &input_refit;

  model_input.ParseFromRequests({request}, RunMode::kNextN);
  EXPECT_EQ(gather_builder.main_forward_calls, 0u);
  EXPECT_EQ(gather_builder.draft_forward_calls, 1u);
  EXPECT_EQ(gather_builder.request_count, 1u);

  model_input.ParseFromRequests({request}, RunMode::kMain);
  EXPECT_EQ(gather_builder.main_forward_calls, 1u);
  EXPECT_EQ(gather_builder.draft_forward_calls, 1u);
  DeviceSynchronize();
}
#endif  // ENABLE_CUDA

TEST_F(Eagle3DraftRuntimeCudaTest, DecoderInstallsAndClearsGatherBuilderWithoutRunningModel) {
  auto cache_layout = std::make_shared<SyntheticEagle3ModelCacheLayout>();
  auto model_input = std::make_shared<ModelInput>(runtime_config_, /*rank=*/0, context_, cache_layout);

  ForwardingBuffers forwarding_buffers{};
  forwarding_buffers.runtime_config = runtime_config_;
  ForwardingContext forwarding_context{};
  forwarding_context.buffers_ = &forwarding_buffers;
  forwarding_context.context_ = context_;
  forwarding_context.rank_ = 0;
  forwarding_context.model_inputs_[0] = model_input;

  SyntheticModelDelegate delegate(&forwarding_context);
  std::mutex infer_req_mutex;
  Eagle3Decoder decoder(/*step_num=*/0, /*serialize_main_draft=*/false, &delegate, &infer_req_mutex);

  EXPECT_EQ(model_input->GetExternalGatherIdxBuilder(), nullptr);
  decoder.PrepareForMainForward(forwarding_context);
  EXPECT_NE(model_input->GetExternalGatherIdxBuilder(), nullptr);

  std::vector<std::shared_ptr<ExecutorInferRequest>> no_reqs;
  EXPECT_TRUE(decoder.ExecuteForward(no_reqs, nullptr, nullptr, nullptr, nullptr, nullptr).OK());
  EXPECT_EQ(model_input->GetExternalGatherIdxBuilder(), nullptr);
}

}  // namespace
}  // namespace ksana_llm
