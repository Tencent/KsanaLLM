/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/glm5_next_model.h"

#include <cmath>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

#include "device/nvidia/cuda_utils.h"
#include "executor/inflight_resource.h"
#include "executor/model_builder.h"
#include "executor/model_executor.h"
#include "executor/model_sampler.h"
#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"
#include "kernels/nvidia/flash_attn_cpp_wrapper.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "models/base/fake_weight_for_test.h"
#include "models/base/model_delegate.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/glm5_next/attention_meta/glm5_next_attention_meta.h"
#include "models/glm5_next/glm5_next_config.h"
#include "models/glm5_next/glm5_next_mtp_draft_model.h"
#include "models/kimi_k3/attention_meta/kimi_k3_compressor_slot_resource.h"
#include "runtime/speculative/mtp/mtp_decoder.h"
#include "test.h"
#include "utils/attention_backend/attention_backend_manager.h"
#include "utils/memory_allocator.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

std::vector<float> Download(const Tensor& tensor) {
  KLLM_CHECK_WITH_INFO(tensor.dtype == TYPE_BF16, "Bridge output must remain BF16");
  std::vector<bfloat16> values(tensor.GetElementNumber());
  Memcpy(values.data(), tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  std::vector<float> result(values.size());
  for (size_t i = 0; i < values.size(); ++i) result[i] = static_cast<float>(values[i]);
  return result;
}

}  // namespace

TEST(Glm5NextMtpDraftModelTest, ReferencesParentLayersAndReportsMissingLayer) {
  std::unordered_map<int, std::shared_ptr<Glm5NextMtpLayer>> layers;
  Glm5NextMtpDraftModel draft(&layers, nullptr, 7, 7);
  ForwardingContext forwarding;
  std::vector<Tensor> hidden;
  EXPECT_EQ(draft.GetLayerCount(), 0u);
  EXPECT_EQ(draft.ForwardLayer(hidden, forwarding).GetCode(), RET_INVALID_ARGUMENT);
  layers.emplace(8, nullptr);
  EXPECT_EQ(draft.GetLayerCount(), 1u);
  EXPECT_EQ(draft.ForwardLayer(hidden, forwarding).GetCode(), RET_INVALID_ARGUMENT);
  layers.clear();
  EXPECT_EQ(draft.GetLayerCount(), 0u);
}

class Glm5NextMtpModelTest : public testing::Test {
 protected:
  void SetUp() override {
    SetDevice(0);
    AttentionBackendManager::GetInstance()->Initialize();
    env_ = Singleton<Environment>::GetInstance();
    const auto examples = std::filesystem::path(__FILE__).parent_path() / "../../../examples";
    STATUS_CHECK_FAILURE(
        env_->ParseConfig((examples / "ksana_llm_deepseekv2.yaml").string(), (examples / "deepseekv2").string()));
    config_ = std::make_shared<Glm5NextConfig>();
    CopyDeepSeekV3ConfigFields(*std::static_pointer_cast<DeepSeekV3Config>(env_->GetBaseModelConfig()), *config_);
    config_->type = "glm5_next";
    config_->num_layer = 1;
    config_->num_nextn_predict_layers = 1;
    config_->hidden_units = 256;
    config_->head_num = 2;
    config_->num_key_value_heads = 2;
    config_->size_per_head = 128;
    config_->vocab_size = 512;
    config_->inter_size = 128;
    config_->weight_data_type = TYPE_BF16;
    config_->max_position_embeddings = 128;
    config_->rotary_embedding = 0;
    config_->layernorm_eps = 1e-5;
    config_->quant = nullptr;
    config_->mla = &config_->mla_config;
    config_->mla_config.q_lora_rank = 1536;
    config_->mla_config.kv_lora_rank = 512;
    config_->mla_config.qk_nope_head_dim = 128;
    config_->mla_config.qk_rope_head_dim = 0;
    config_->mla_config.v_head_dim = 128;
    config_->mla_config.mla_use_nope = true;
    config_->dsa = &config_->dsa_config;
    config_->dsa_config.index_head_dim = 128;
    config_->dsa_config.index_n_heads = 32;
    config_->dsa_config.index_topk = 2048;
    config_->dsa_config.index_kpool = 4;
    config_->moe = &config_->moe_config;
    config_->moe_config.num_experts = 2;
    config_->moe_config.experts_topk = 1;
    config_->moe_config.moe_inter_size = 128;
    config_->moe_config.shared_expert_inter_size = 128;
    config_->moe_config.first_k_dense_replace = 0;
    config_->moe_config.use_e_score_correction_bias = false;
    config_->moe_config.use_vllm_moe = false;
    config_->mhc = &config_->mhc_config;
    config_->mhc_config.hc_mult = 4;
    config_->kimi_linear = &config_->kimi_linear_config;
    config_->use_linear_attn = true;
    config_->kimi_linear_config.head_dim = 128;
    config_->kimi_linear_config.short_conv_kernel_size = 4;
    config_->kimi_linear_config.kda_layers = {1};
    env_->SetBaseModelConfig(config_);
    env_->GetRuntimeConfig(runtime_);
    runtime_.parallel_basic_config = ParallelismBasicConfig{};
    runtime_.inter_data_type = TYPE_BF16;
    runtime_.max_batch_size = 4;
    runtime_.max_step_token_num = 128;
    runtime_.max_seq_len = 128;
    runtime_.embed_tokens_use_cpu = false;
    runtime_.enable_cuda_graph = false;
    runtime_.enable_prefix_caching = false;
    runtime_.enable_flexible_caching = false;
    runtime_.enable_speculative_decoding = false;
    runtime_.speculative_method.clear();
    runtime_.mtp_step_num = 5;
    runtime_.attn_backend_config.block_token_num = 64;
    runtime_.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
    env_->schedule_config_parser_.runtime_config_ = runtime_;
    env_->schedule_config_parser_.cache_manager_config_.enable_prefix_caching = false;
    auto& scheduler = env_->schedule_config_parser_.batch_scheduler_config_;
    scheduler.mtp_step_num = runtime_.mtp_step_num;
    scheduler.max_decode_tokens_per_req = runtime_.mtp_step_num + 1;
    PipelineConfig pipeline;
    pipeline.lower_layer_idx = 0;
    pipeline.upper_layer_idx = 0;
    if (runtime_.mtp_step_num > 0) {
      pipeline.lower_nextn_layer_idx = 1;
      pipeline.upper_nextn_layer_idx = 1;
    }
    env_->SetPipelineConfig(pipeline);
    layout_ = GetTestModelCacheLayout(env_);
    STATUS_CHECK_FAILURE(env_->InitializeBlockManagerConfig(layout_));
    env_->GetRuntimeConfig(runtime_);
    context_ = std::make_shared<Context>();
    context_->global = std::make_unique<GlobalContext>(1, 1, 1, env_);
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
    // The ordinary NextN MoE has the same loaded weight layout as backbone MoE.
    config_->num_layer = 2;
    weights_ = std::make_shared<FakeBaseLayersWeight>(*config_, runtime_, 0);
    weights_->MergeWeight(std::make_shared<FakeMoeLayersWeight>(*config_, runtime_, 0, true));
    config_->num_layer = 1;
    for (const auto* suffix : {"enorm.weight", "hnorm.weight", "shared_head.norm.weight"})
      weights_->CreateWeight(std::string("model.layers.1.") + suffix, {256}, TYPE_BF16,
                             MemoryLocation::LOCATION_DEVICE);
    weights_->CreateWeight("model.layers.1.eh_proj.weight", {512, 256}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
  }

  std::shared_ptr<Glm5NextModel> MakeModel() {
    return std::make_shared<Glm5NextModel>(runtime_, 0, context_, weights_, layout_);
  }
  std::shared_ptr<Environment> env_;
  std::shared_ptr<Glm5NextConfig> config_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<FakeWeight> weights_;
  std::shared_ptr<BaseModelCacheLayout> layout_;
  RuntimeConfig runtime_;
};

TEST_F(Glm5NextMtpModelTest, RejectsMultipleNextNLayersBeforeLayerCreation) {
  runtime_.mtp_step_num = 1;
  config_->num_nextn_predict_layers = 2;
  try {
    MakeModel();
    FAIL() << "Expected GLM MTP to reject multiple NextN layers";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("exactly one NextN layer"), std::string::npos);
  }
}

TEST_F(Glm5NextMtpModelTest, RealModelExposesDraftAndNormedDWidthCapacity) {
  // Layer 0 is MLA, whose non-paged varlen path only FA3 (Hopper) and FA4 (SM120 fallback)
  // serve; FA2/vLLM cannot, so FlashMlaAttentionLayer::Init throws where neither is available.
  if (!IsMlaAttentionAvailable()) {
    GTEST_SKIP() << "MLA requires FlashAttention 3 (SM90) or 4 (SM120); unavailable on this device";
  }
  auto model = MakeModel();
  BaseModel* base = model.get();
  CommonModel* common = model.get();
  EXPECT_EQ(base->GetDraftModel(), common->GetDraftModel());
  auto& forwarding = *common->GetForwardingContext();
  auto* buffers = forwarding.GetForwardingBuffers();
  EXPECT_NE(base->GetDraftModel(), nullptr);
  EXPECT_TRUE(buffers->HasExternalNextStepHiddenBuffer());
  auto* draft = dynamic_cast<Glm5NextMtpDraftModel*>(base->GetDraftModel());
  ASSERT_NE(draft, nullptr);
  EXPECT_EQ(draft->GetLayerCount(), 1u);
  EXPECT_EQ(model->nextn_layers_.at(1)->decoder_layer_, model->layers_.at(1));
  EXPECT_FALSE(model->model_run_config_.return_hidden_states_before_norm);
  EXPECT_EQ(buffers->GetNextStepHiddenBuffer()[0].GetElementNumber(), 128 * 256);
  HiddenUnitDeviceBuffer hidden;
  hidden.tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {4, 256});
  std::vector<bfloat16> values(4 * 256, bfloat16(2.0f));
  Memcpy(hidden.tensor.GetPtr<void>(), values.data(), hidden.tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  model->SetHiddenUnitBufferTensors(&hidden);
  auto& external = buffers->GetNextStepHiddenBuffer()[0];
  Memset(external.GetPtr<void>(), 0, external.GetTotalBytes());
  ASSERT_TRUE(model->SaveHiddenState(forwarding, HiddenStateSaveStage::kBeforeHeadFold).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  external.shape = {4, 256};
  EXPECT_EQ(Download(external), std::vector<float>(4 * 256, 0.0f));
  ASSERT_TRUE(model->SaveHiddenState(forwarding, HiddenStateSaveStage::kAfterHeadNorm).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  EXPECT_EQ(external.shape, hidden.tensor.shape);
  EXPECT_EQ(Download(external), std::vector<float>(4 * 256, 2.0f));
}

TEST_F(Glm5NextMtpModelTest, NonSamplingNodeHasNoDraft) {
  context_->global->is_standalone_ = false;
  context_->global->is_distributed_last_worker_ = false;
  context_->global->is_distributed_master_ = true;
  auto non_sampling = MakeModel();
  BaseModel* base = non_sampling.get();
  EXPECT_EQ(base->GetDraftModel(), nullptr);
  EXPECT_FALSE(non_sampling->GetForwardingContext()->GetForwardingBuffers()->HasExternalNextStepHiddenBuffer());
}

TEST_F(Glm5NextMtpModelTest, DisabledMtpHasNoDraft) {
  if (!IsMlaAttentionAvailable()) {
    GTEST_SKIP() << "MLA requires FlashAttention 3 (SM90) or 4 (SM120); unavailable on this device";
  }
  runtime_.mtp_step_num = 0;
  auto model = MakeModel();
  BaseModel* base = model.get();
  EXPECT_EQ(base->GetDraftModel(), nullptr);
  EXPECT_FALSE(model->GetForwardingContext()->GetForwardingBuffers()->HasExternalNextStepHiddenBuffer());
}

class ObservedGlmDraft : public DraftModelInterface {
 public:
  explicit ObservedGlmDraft(DraftModelInterface* draft) : draft_(draft) {}

  Status ForwardLayer(std::vector<Tensor>& residual, ForwardingContext& context) override {
    EXPECT_EQ(residual[0].shape[1], 4096u);
    const auto& history = context.GetForwardingBuffers()->GetNextStepHiddenBuffer()[0];
    EXPECT_EQ(history.shape[1], 4096u);
    if (!previous_normed.empty()) {
      EXPECT_EQ(Download(history), previous_normed);
    }
    std::vector<size_t> lengths;
    for (const auto& meta : context.GetModelInput()->GetPagedMetas()) {
      lengths.push_back(meta->q_seq_len);
    }
    bucket_lengths.push_back(std::move(lengths));
    return draft_->ForwardLayer(residual, context);
  }

  Status ForwardMhcNormLmHead(std::vector<Tensor>& residual, std::shared_ptr<BaseWeight>& weight,
                              ForwardingContext& context) override {
    ++norm_calls;
    STATUS_CHECK_RETURN(draft_->ForwardMhcNormLmHead(residual, weight, context));
    StreamSynchronize(context.GetContext()->device->GetPrimaryComputeStream());
    previous_normed = Download(residual[0]);
    return Status();
  }

  void Reset() {
    previous_normed.clear();
    bucket_lengths.clear();
    norm_calls = 0;
  }

  size_t norm_calls = 0;
  std::vector<float> previous_normed;
  std::vector<std::vector<size_t>> bucket_lengths;

 private:
  DraftModelInterface* draft_;
};

class Glm5NextMtpFullDriverTest : public Glm5NextMtpModelTest {
 protected:
  void SetUp() override {
    Glm5NextMtpModelTest::SetUp();
    config_->hidden_units = 4096;
    config_->head_num = config_->num_key_value_heads = 16;
    config_->mhc_config.hc_eps = 1e-6;
    config_->mhc_config.hc_sinkhorn_iters = 20;
    config_->kimi_linear_config.use_full_rank_gate = false;
    config_->kimi_linear_config.gate_lower_bound.reset();
    runtime_.attn_backend_config.kv_cache_dtype = TYPE_FP8_E4M3;
    env_->schedule_config_parser_.runtime_config_ = runtime_;
    const std::string kda = Singleton<TritonWrapper>::GetInstance()->GetKernelsDir() +
                            "/kda/fused_recurrent_kda_packed_decode_kernel_H_16_BK_128_BV_32_LB_0_SSM_fp32.cubin";
    if (!std::filesystem::exists(kda)) {
      // KDA cubins are generated only on SM90+ (kda/CMakeLists.txt gates on HAS_SM90/HAS_SM90A),
      // so a missing artifact is expected on older architectures. Where it should exist, stay
      // strict rather than silently degrading this test.
      int device = 0;
      CUDA_CHECK(cudaGetDevice(&device));
      int major = 0;
      CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
      if (major < 9) {
        GTEST_SKIP() << "KDA AOT cubins target SM90; skipping on compute capability " << major;
      }
      FAIL() << "Required full-driver KDA artifact cannot skip: " << kda;
    }
    env_->SetBaseModelConfig(config_);
    layout_ = GetTestModelCacheLayout(env_);
    STATUS_CHECK_FAILURE(env_->InitializeBlockManagerConfig(layout_));
    env_->GetRuntimeConfig(runtime_);
    auto& scheduler = env_->schedule_config_parser_.batch_scheduler_config_;
    scheduler.max_batch_size = 4;
    scheduler.max_step_token_num = 128;
    scheduler.max_vocab_size = config_->vocab_size;
    scheduler.enable_xgrammar = false;
    config_->num_layer = 2;
    weights_ = std::make_shared<FakeBaseLayersWeight>(*config_, runtime_, 0, &initializer_);
    weights_->MergeWeight(std::make_shared<FakeMoeLayersWeight>(*config_, runtime_, 0, true, &initializer_));
    config_->num_layer = 1;
    for (const auto* name : {"model.norm.weight", "model.layers.1.enorm.weight", "model.layers.1.hnorm.weight",
                             "model.layers.1.shared_head.norm.weight"})
      AddWeight(name, {4096}, TYPE_BF16, 1);
    AddWeight("model.layers.1.eh_proj.weight", {8192, 4096}, TYPE_BF16);
    for (const auto* name : {"hc_attn", "hc_ffn"}) {
      const std::string prefix = std::string("model.layers.0.") + name;
      AddWeight(prefix + "_fn", {24, 16384}, TYPE_FP32, 0);
      AddWeight(prefix + "_scale", {3}, TYPE_FP32, 0);
      AddWeight(prefix + "_base", {24}, TYPE_FP32, 0);
    }
    constexpr size_t proj = 16 * 128;
    const std::string k = "model.layers.0.self_attn.";
    AddWeight(k + "fused_qkv_proj.weight", {4096, 3 * proj}, TYPE_BF16);
    for (const auto* branch : {"g", "f"}) {
      AddWeight(k + branch + "_a_proj.weight", {4096, 128}, TYPE_BF16);
      AddWeight(k + branch + "_b_proj.weight", {128, proj}, TYPE_BF16);
    }
    AddWeight(k + "b_proj.weight", {4096, 16}, TYPE_BF16);
    AddWeight(k + "o_proj.weight", {proj, 4096}, TYPE_BF16);
    AddWeight(k + "qkv_conv1d.weight", {3 * proj, 4}, TYPE_FP32, 0);
    auto& conv = weights_->weights_map_.at(k + "qkv_conv1d.weight");
    std::vector<float> identity(3 * proj * 4, 0);
    for (size_t i = 0; i < 3 * proj; ++i) identity[i * 4 + 3] = 1;
    Memcpy(conv.GetPtr<void>(), identity.data(), conv.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    AddWeight(k + "A_log", {16}, TYPE_FP32, 0);
    AddWeight(k + "dt_bias", {16, 128}, TYPE_FP32, 0);
    AddWeight(k + "o_norm.weight", {128}, TYPE_BF16, 1);
    const std::string a = "model.layers.1.self_attn.";
    AddWeight(a + "q_a_proj.weight", {4096, 1536}, TYPE_BF16);
    AddWeight(a + "kv_a_lora_proj.weight", {4096, 512}, TYPE_BF16);
    AddWeight(a + "q_b_nope_rope_proj.weight", {1536, proj}, TYPE_BF16);
    AddWeight(a + "kv_b_nope_proj.weight", {512, proj}, TYPE_BF16);
    AddWeight(a + "v_head_proj.weight", {512, proj}, TYPE_BF16);
    AddWeight(a + "q_a_layernorm.weight", {1536}, TYPE_BF16, 1);
    AddWeight(a + "kv_a_layernorm.weight", {512}, TYPE_BF16, 1);
    AddWeight(a + "o_proj.weight", {proj, 4096}, TYPE_BF16);
    AddWeight(a + "w_uk_t.weight", {16, 128, 512}, TYPE_BF16);
    AddWeight(a + "w_uv.weight", {16, 512, 128}, TYPE_BF16);
    AddWeight(a + "indexer.wq_b.weight", {1536, 32 * 128}, TYPE_BF16);
    AddWeight(a + "indexer.wk.weight", {4096, 128}, TYPE_BF16);
    AddWeight(a + "indexer.weights_proj.weight", {4096, 32}, TYPE_BF16);
    AddWeight(a + "indexer.index_kpool_compress_gate", {4096, 128}, TYPE_BF16);
    AddWeight(a + "indexer.k_norm.weight", {128}, TYPE_BF16, 1);
    AddWeight(a + "indexer.k_norm.bias", {128}, TYPE_BF16, 0);
    AddWeight(a + "indexer.index_kpool_compress_ape", {4, 128}, TYPE_FP32, 0);
    BlockManagerConfig blocks;
    env_->GetBlockManagerConfig(blocks);
    BlockAllocatorGroupConfig group;
    group.devices = {0};
    group.device_block_num = 16;
    group.host_block_num = 0;
    group.block_size = blocks.device_allocator_config.block_size;
    engine_allocator_ = std::make_shared<BlockAllocatorManager>(true, BlockAllocatorManagerConfig{{0, group}},
                                                                std::make_shared<MemoryAllocator>(), context_);
    allocator_ = std::make_shared<BlockAllocatorManager>(false, BlockAllocatorManagerConfig{{0, group}},
                                                         std::make_shared<MemoryAllocator>(), context_);
  }

  void AddWeight(const std::string& name, const std::vector<size_t>& shape, DataType dtype,
                 float fill = std::numeric_limits<float>::quiet_NaN()) {
    weights_->weights_map_.erase(name);
    weights_->CreateWeight(name, shape, dtype, MemoryLocation::LOCATION_DEVICE);
    if (std::isfinite(fill)) {
      auto& tensor = weights_->weights_map_.at(name);
      if (dtype == TYPE_FP32) {
        std::vector<float> values(tensor.GetElementNumber(), fill);
        Memcpy(tensor.GetPtr<void>(), values.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      } else {
        std::vector<bfloat16> values(tensor.GetElementNumber(), bfloat16(fill));
        Memcpy(tensor.GetPtr<void>(), values.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      }
    }
  }

  std::vector<uint8_t> Snapshot(const Tensor& tensor) {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<uint8_t> bytes(tensor.GetTotalBytes());
    Memcpy(bytes.data(), tensor.GetPtr<void>(), bytes.size(), MEMCPY_DEVICE_TO_HOST);
    return bytes;
  }

  DefaultWeightValueInitializer initializer_;
  std::shared_ptr<BlockAllocatorManager> engine_allocator_;
  std::shared_ptr<BlockAllocatorManager> allocator_;
};

TEST_F(Glm5NextMtpFullDriverTest, TargetDraftVerifyAndMixedAcceptanceKeepNormedHistoryAndKdaState) {
  ASSERT_GT(runtime_.mtp_step_num, 0u);
  // Same MLA prerequisite as RealModelExposesDraftAndNormedDWidthCapacity: the KDA gate above
  // only covers the artifact, so a KDA-capable box without FA3 still cannot build this model.
  if (!IsMlaAttentionAvailable()) {
    GTEST_SKIP() << "MLA requires FlashAttention 3 (SM90) or 4 (SM120); unavailable on this device";
  }
  auto model = MakeModel();
  auto resources = std::make_shared<InflightResourceManager>();
  auto mamba = std::make_shared<KimiK3CompressorSlotResource>();
  auto kpool = std::make_shared<CompressorSlotResource>();
  mamba->Init(runtime_);
  kpool->Init(runtime_);
  resources->RegisterResource("mamba_slot", mamba);
  resources->RegisterResource("kpool_slot", kpool);
  model->SetInflightResourceManager(resources.get());
  auto instance = std::make_shared<ModelInstance>(runtime_, context_, config_);
  instance->model_instance_ = model;
  instance->weight_ = weights_;
  ModelExecutor executor;
  executor.SetModelInstance(instance);
  executor.SetModelWeight(weights_);
  executor.SetBlockAllocatorManager(allocator_);
  ModelBuilder builder(context_);
  builder.SetModelInstance(instance);
  builder.SetBlockAllocatorManager(allocator_);
  ModelSampler sampler(env_, context_);
  ASSERT_EQ(sampler.sampler_->batch_schedule_config_.max_vocab_size, config_->vocab_size);
  ObservedGlmDraft observed(model->GetDraftModel());
  std::mutex mutex;
  MtpDecoder decoder(&observed, runtime_.mtp_step_num, false, model.get(), &mutex);
  HiddenUnitDeviceBuffer hidden;
  hidden.tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {128, 16384});
  auto schedule = std::make_shared<ScheduleOutput>();
  constexpr size_t prompt = 80;
  constexpr size_t batch = 3;
  for (size_t i = 0; i < batch; ++i) {
    auto req = std::make_shared<ExecutorInferRequest>();
    req->req_id = 700 + i;
    req->input_tokens.assign(prompt, 21 + i);
    req->forwarding_tokens = req->input_tokens;
    req->sampling_config.topk = 1;
    req->sampling_config.max_new_tokens = 32;
    req->sampling_config.ignore_eos = true;
    req->is_last_prefill_step = true;
    ASSERT_TRUE(engine_allocator_->GetBlockAllocatorGroup(0)
                    ->GetDeviceBlockAllocator(0)
                    ->AllocateBlocks(2, req->kv_cache_blocks)
                    .OK());
    mamba->Alloc(req->req_id);
    kpool->Alloc(req->req_id);
    schedule->executor_running_reqs.push_back(req);
  }
  auto run_main = [&]() {
    decoder.PrepareForMainForward(*model->GetForwardingContext());
    auto input = std::make_shared<NewModelInput>();
    STATUS_CHECK_FAILURE(builder.BuildModelInput(schedule, input));
    auto output = std::make_shared<NewModelOutput>();
    STATUS_CHECK_FAILURE(executor.Forward(input, &hidden, output));
    STATUS_CHECK_FAILURE(sampler.Sampling(output, std::make_shared<SamplingOutput>()));
  };
  // Keep the K=5 prefill within the step capacity while retaining same-batch verify/draft.
  auto all_reqs = schedule->executor_running_reqs;
  for (const auto& req : all_reqs) {
    schedule->executor_running_reqs = {req};
    run_main();
    ASSERT_EQ(req->kv_cached_token_num, 0u);
    ASSERT_EQ(req->prefix_cache_len, 0u);
    req->generated_tokens = req->sampling_result_tokens;
    auto* meta = dynamic_cast<Glm5NextSharedAttentionMeta*>(
        model->GetForwardingContext()->GetModelInput()->shared_attention_meta.get());
    ASSERT_NE(meta, nullptr);
    const auto kda_before = Snapshot(meta->mamba_state_buffer);
    observed.Reset();
    ASSERT_TRUE(
        decoder.ExecuteForward(schedule->executor_running_reqs, &hidden, schedule, &executor, &sampler, &builder).OK());
    EXPECT_EQ(kda_before, Snapshot(meta->mamba_state_buffer));
    EXPECT_EQ(observed.norm_calls, runtime_.mtp_step_num);
    EXPECT_EQ(Download(model->GetForwardingContext()->GetForwardingBuffers()->GetNextStepHiddenBuffer()[0]),
              observed.previous_normed);
    ASSERT_EQ(req->spec_state.draft_tokens.mtp.size(), runtime_.mtp_step_num);
    req->forwarding_tokens = req->input_tokens;
    req->forwarding_tokens.push_back(req->generated_tokens.back());
    req->forwarding_tokens.insert(req->forwarding_tokens.end(), req->spec_state.draft_tokens.mtp.begin(),
                                  req->spec_state.draft_tokens.mtp.end());
    req->kv_cached_token_num = req->prefix_cache_len = prompt;
    req->spec_state.forwarding_tokens_draft_num = runtime_.mtp_step_num;
    req->sampling_token_num = runtime_.mtp_step_num + 1;
  }
  schedule->executor_running_reqs = all_reqs;
  run_main();
  const std::vector<size_t> accepted{1, 3, 6};
  for (size_t i = 0; i < all_reqs.size(); ++i) {
    auto& req = all_reqs[i];
    ASSERT_GE(req->sampling_result_tokens.size(), accepted[i]);
    req->spec_state.accepted_tokens.assign(req->forwarding_tokens.begin() + prompt + 1,
                                           req->forwarding_tokens.begin() + prompt + accepted[i]);
    req->generated_tokens = {req->sampling_result_tokens[accepted[i] - 1]};
  }
  auto* meta = dynamic_cast<Glm5NextSharedAttentionMeta*>(
      model->GetForwardingContext()->GetModelInput()->shared_attention_meta.get());
  const auto kda_before = Snapshot(meta->mamba_state_buffer);
  observed.Reset();
  ASSERT_TRUE(
      decoder.ExecuteForward(schedule->executor_running_reqs, &hidden, schedule, &executor, &sampler, &builder).OK());
  EXPECT_EQ(kda_before, Snapshot(meta->mamba_state_buffer));
  EXPECT_EQ(observed.norm_calls, runtime_.mtp_step_num);
  ASSERT_EQ(observed.bucket_lengths.size(), runtime_.mtp_step_num);
  auto first = observed.bucket_lengths.front();
  std::sort(first.begin(), first.end());
  EXPECT_EQ(first, accepted);
  for (size_t step = 1; step < observed.bucket_lengths.size(); ++step)
    EXPECT_EQ(observed.bucket_lengths[step], (std::vector<size_t>{1}));
  for (const auto& req : all_reqs) {
    EXPECT_EQ(req->spec_state.draft_tokens.mtp.size(), runtime_.mtp_step_num);
    EXPECT_EQ(req->kv_cached_token_num, prompt);
    EXPECT_EQ(req->prefix_cache_len, prompt);
    // Last MTP step does not clear; GetSamplingRequest clears before the next sample.
    EXPECT_EQ(req->sampling_result_tokens.size(), 1u);
  }
}

}  // namespace ksana_llm
