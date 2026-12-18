/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "device/hygon/graph/dcu_graph_eligibility.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "device/device_context.h"
#include "gtest/gtest.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/gpt_moe/gpt_moe_config.h"
#include "models/qwen3_5_moe/qwen3_5_moe_config.h"

namespace ksana_llm {
namespace {
RuntimeConfig DenseRuntime() {
  RuntimeConfig config{};
  config.enable_cuda_graph = true;
  config.graph_execution.prefill_mode = GraphExecutionMode::PIECEWISE;
  config.attn_backend_config.prefill_attention_mode = PrefillAttentionMode::DENSE_VARLEN;
  return config;
}

TEST(DcuGraphEligibilityTest, CacheFreeStartupUsesTheSameGptContractAsTheModel) {
  GptMoeConfig model;
  model.model_arch = ModelArchitecture::ARCH_GPT_MOE;
  model.moe = &model.moe_config;
  auto runtime = DenseRuntime();
  ASSERT_TRUE(UsesCacheFreePrefillAttention(runtime));
  ASSERT_TRUE(ResolveDcuGraphEligibility(model, runtime, true).enabled);
  for (int feature = 0; feature < 11; ++feature) {
    auto changed = runtime;
    if (feature == 0) changed.enable_prefix_caching = true;
    if (feature == 1) changed.enable_flexible_caching = true;
    if (feature == 2) changed.separate_prefill_decode = true;
    if (feature == 3) changed.attn_backend_config.use_flashinfer_for_decode = true;
    if (feature == 4) changed.attn_backend_config.prefill_attention_mode = PrefillAttentionMode::PREFIX_VARLEN;
    if (feature == 5) changed.parallel_basic_config.tensor_parallel_size = 2;
    if (feature == 6) changed.parallel_basic_config.attn_data_parallel_size = 2;
    if (feature == 7) changed.parallel_basic_config.attn_cp_size = 2;
    if (feature == 8) changed.mtp_step_num = 1;
    if (feature == 9) changed.enable_speculative_decoding = true;
    if (feature == 10) changed.linear_attn_snapshot_enabled = true;
    const auto result = ResolveDcuGraphEligibility(model, changed, true);
    EXPECT_TRUE(result.requested) << feature;
    EXPECT_FALSE(result.enabled) << feature;
    EXPECT_FALSE(result.reason.empty()) << feature;
  }
  EXPECT_FALSE(ResolveDcuGraphEligibility(model, runtime, false).enabled);
}

TEST(DcuGraphEligibilityTest, ExistingQwenAndOtherModelsStayOnTheirEagerPath) {
  BaseModelConfig model;
  model.model_arch = ModelArchitecture::ARCH_QWEN;
  for (const char* type : {"qwen", "qwen2", "qwen3"}) {
    model.type = type;
    EXPECT_FALSE(ResolveDcuGraphEligibility(model, DenseRuntime(), true).enabled);
    EXPECT_EQ(model.type, type);
  }
}

TEST(DcuGraphEligibilityTest, TheExistingMasterSwitchAndPrefillModeOwnActivation) {
  GptMoeConfig model;
  model.model_arch = ModelArchitecture::ARCH_GPT_MOE;
  model.moe = &model.moe_config;
  auto runtime = DenseRuntime();
  runtime.enable_cuda_graph = false;
  EXPECT_FALSE(ResolveDcuGraphEligibility(model, runtime, true).requested);
  runtime.enable_cuda_graph = true;
  runtime.graph_execution.prefill_mode = GraphExecutionMode::DISABLED;
  EXPECT_FALSE(ResolveDcuGraphEligibility(model, runtime, true).requested);
}

TEST(DcuGraphEligibilityTest, GraphBatchSharingIsRejectedAtConcreteInitialization) {
  auto runtime = DenseRuntime();
  runtime.enable_batch_shared = true;
  EXPECT_EQ(ValidateDcuGraphConfig(runtime).GetCode(), RET_INVALID_ARGUMENT);
  runtime.enable_cuda_graph = false;
  EXPECT_TRUE(ValidateDcuGraphConfig(runtime).OK());
}

TEST(DcuGraphEligibilityTest, QwenFullDecodeRetainsTp2PrefixAndMtp) {
  Qwen35MoeConfig model;
  model.type = "qwen3_5_moe_text";
  model.gdn = &model.gdn_config;
  model.moe = &model.moe_config;
  RuntimeConfig runtime{};
  runtime.enable_cuda_graph = true;
  runtime.graph_execution.decode_mode = GraphExecutionMode::FULL;
  runtime.graph_execution.capture_policy = GraphCapturePolicy::LAZY;
  runtime.inter_data_type = TYPE_BF16;
  runtime.enable_prefix_caching = true;
  runtime.linear_attn_snapshot_enabled = true;
  runtime.mtp_step_num = 3;
  for (size_t tp : {1u, 2u}) {
    runtime.parallel_basic_config.tensor_parallel_size = tp;
    EXPECT_TRUE(ResolveDcuGraphEligibility(model, runtime, true).enabled);
  }
  runtime.parallel_basic_config.attn_cp_size = 2;
  EXPECT_FALSE(ResolveDcuGraphEligibility(model, runtime, true).enabled);
  runtime.parallel_basic_config.attn_cp_size = 1;
  runtime.inter_data_type = TYPE_FP16;
  EXPECT_FALSE(ResolveDcuGraphEligibility(model, runtime, true).enabled);
  runtime.inter_data_type = TYPE_BF16;
  runtime.enable_cuda_graph = false;
  EXPECT_FALSE(ResolveDcuGraphEligibility(model, runtime, true).requested);
}

void SetSupportedQwenConfig(Qwen35MoeConfig& model, RuntimeConfig& runtime) {
  model.type = "qwen3_5_moe_text";
  model.use_linear_attn = true;
  model.gdn = &model.gdn_config;
  model.gdn_config.num_key_heads = 16;
  model.gdn_config.num_value_heads = 32;
  model.moe = &model.moe_config;
  model.moe_config.num_experts = 256;
  model.moe_config.experts_topk = 8;
  model.moe_config.moe_inter_size = 512;
  model.hidden_units = 2048;
  model.head_num = 16;
  model.num_key_value_heads = 2;
  model.size_per_head = 256;
  runtime.parallel_basic_config.tensor_parallel_size = 2;
  runtime.inter_data_type = TYPE_BF16;
  runtime.mtp_step_num = 3;
  runtime.enable_prefix_caching = true;
  runtime.attn_backend_config.block_token_num = 64;
  runtime.attn_backend_config.kv_cache_dtype = TYPE_FP8_E5M2;
}

TEST(DcuGraphEligibilityTest, DecodeTablePaddingRequiresAnAdmittedFullGraph) {
  Qwen35MoeConfig model;
  RuntimeConfig runtime{};
  SetSupportedQwenConfig(model, runtime);
  runtime.graph_execution.decode_mode = GraphExecutionMode::FULL;
  runtime.graph_execution.capture_policy = GraphCapturePolicy::LAZY;
  auto env = std::make_shared<Environment>();
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(2, 1, 1, env);
  context->global->InitDistributedConfig();
  const std::vector<std::string> cache_types;
  const std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> cache_offsets;
  Event event{};
  AttentionBuilderConfig config{model,       runtime,       false, false, 0,       0,     0,
                                cache_types, cache_offsets, 0,     0,     context, event, event};
  for (size_t tp : {1u, 2u}) {
    runtime.parallel_basic_config.tensor_parallel_size = tp;
    runtime.enable_cuda_graph = true;
    ConfigureDcuAttentionBuilder(config);
    ASSERT_NE(config.decode_block_table_bucket, nullptr);
    EXPECT_EQ(config.decode_block_table_bucket(513), 1024u);
  }
  runtime.enable_cuda_graph = false;
  ConfigureDcuAttentionBuilder(config);
  EXPECT_EQ(config.decode_block_table_bucket, nullptr);
  runtime.enable_cuda_graph = true;
  runtime.graph_execution.decode_mode = GraphExecutionMode::DISABLED;
  ConfigureDcuAttentionBuilder(config);
  EXPECT_EQ(config.decode_block_table_bucket, nullptr);
  runtime.graph_execution.decode_mode = GraphExecutionMode::FULL;
  runtime.parallel_basic_config.attn_cp_size = 2;
  ConfigureDcuAttentionBuilder(config);
  EXPECT_EQ(config.decode_block_table_bucket, nullptr);
  runtime.parallel_basic_config.attn_cp_size = 1;
  PipelineConfig pipeline{};
  pipeline.world_size = 2;
  env->SetPipelineConfig(pipeline);
  context->global->InitDistributedConfig();
  ConfigureDcuAttentionBuilder(config);
  EXPECT_EQ(config.decode_block_table_bucket, nullptr);
}

class DcuDecodeBlockTableTest : public testing::Test {
 protected:
  void SetUp() override {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "No DCU device";
    SetDevice(0);
    SetSupportedQwenConfig(model_, runtime_);
    runtime_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_.enable_cuda_graph = true;
    runtime_.graph_execution.decode_mode = GraphExecutionMode::FULL;
    runtime_.graph_execution.capture_policy = GraphCapturePolicy::LAZY;
    runtime_.max_batch_size = 8;
    runtime_.max_seq_len = 600;
    runtime_.max_step_token_num = 64;
    runtime_.spec_extra_kv_tokens = 3;
    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, std::make_shared<Environment>());
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    EventCreateWithFlags(&event_, EVENT_DISABLE_TIMING);
  }

  void TearDown() override {
    if (!context_) return;
    StreamSynchronize(context_->device->GetH2DStream());
    EventDestroy(event_);
  }

  std::unique_ptr<SharedAttentionMeta> CreateSharedMeta() {
    const size_t pointer_budget = attention_meta_builder_detail::GetStandardBlockTableCapacity(model_, runtime_);
    AttentionMetaCreator creator({model_, runtime_, 1, pointer_budget, 64, 4, true, 0, 0, nullptr, context_});
    return creator.CreateSharedAttentionMeta();
  }

  AttentionBuilderConfig BuilderConfig() {
    AttentionBuilderConfig config{model_,       runtime_,       true, false, 0,        1,      64,
                                  cache_types_, cache_offsets_, 0,    0,     context_, event_, event_};
    ConfigureDcuAttentionBuilder(config);
    return config;
  }

  Qwen35MoeConfig model_;
  RuntimeConfig runtime_{};
  std::shared_ptr<Context> context_;
  Event event_{};
  std::vector<std::string> cache_types_;
  std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> cache_offsets_;
};

TEST_F(DcuDecodeBlockTableTest, StaticCapacityCoversFullDecodeBucketWithoutReallocation) {
  auto shared = CreateSharedMeta();
  auto& standard = *shared->GetStandard();
  auto config = BuilderConfig();
  ASSERT_NE(config.decode_block_table_bucket, nullptr);
  // 600 tokens need 10 real pages; FULL graph rounds to 1024 tokens / 16 columns.
  EXPECT_EQ(standard.block_table_capacity, 8u * 16u);
  const void* initial = standard.block_table.GetPtr<void>();
  standard.block_table.shape = {0};
  standard.layer_kv_cache_ptr_initialized = true;
  std::vector<ForwardRequest> requests(runtime_.max_batch_size);
  PagedAttentionMeta meta;
  for (auto& req : requests) {
    req.forwarding_tokens = std::make_shared<std::vector<int>>(600, 0);
    req.kv_cached_token_num = 596;
    req.kv_from_remote = true;
    req.atb_kv_cache_base_blk_ids.resize(10);
    std::iota(req.atb_kv_cache_base_blk_ids.begin(), req.atb_kv_cache_base_blk_ids.end(), 0);
    meta.dp_reqs.push_back(&req);
  }
  attention_meta_builder_detail::PrepareKVCacheBlockTable(meta, standard, config, 1, 1);
  StreamSynchronize(context_->device->GetH2DStream());
  EXPECT_EQ(standard.block_table.GetPtr<void>(), initial);
  EXPECT_EQ(meta.block_table.shape, (std::vector<size_t>{8, 16}));
  std::vector<int32_t> actual(8 * 16);
  Memcpy(actual.data(), meta.block_table.GetPtr<void>(), actual.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  for (size_t row = 0; row < 8; ++row) {
    for (size_t col = 0; col < 16; ++col) EXPECT_EQ(actual[row * 16 + col], std::min<size_t>(col, 9));
  }
  // Capacity remains linear in batch, and eager / PIECEWISE uses the upstream budget.
  runtime_.max_batch_size = 16;
  EXPECT_EQ(CreateSharedMeta()->GetStandard()->block_table_capacity, 16u * 16u);
  runtime_.graph_execution.decode_mode = GraphExecutionMode::PIECEWISE;
  EXPECT_EQ(CreateSharedMeta()->GetStandard()->block_table_capacity,
            attention_meta_builder_detail::GetStandardBlockTableCapacity(model_, runtime_));
}

TEST_F(DcuDecodeBlockTableTest, FullDecodeRejectsGrowthBetweenCaptures) {
  auto shared = CreateSharedMeta();
  auto& standard = *shared->GetStandard();
  auto config = BuilderConfig();
  ASSERT_NE(config.decode_block_table_bucket, nullptr);
  ASSERT_FALSE(config.graph_capturing);
  ASSERT_FALSE(config.xpu_graph_mode);
  const void* initial = standard.block_table.GetPtr<void>();
  const size_t capacity = standard.block_table_capacity;
  standard.block_table.shape = {0};
  // Metadata is rebuilt outside capture; cached FULL graphs still hold its device address.
  EXPECT_THROW(attention_meta_builder_detail::EnsureBlockTableCapacity(
                   standard.block_table, standard.block_table_capacity, standard.retired_block_tables, 0, capacity + 1,
                   config, "block_table"),
               std::runtime_error);
  EXPECT_EQ(standard.block_table.GetPtr<void>(), initial);
  EXPECT_EQ(standard.block_table_capacity, capacity);
  EXPECT_EQ(standard.block_table.shape, (std::vector<size_t>{0}));
}

TEST(DcuGraphEligibilityTest, ModelAdmissionPreservesBf16AndW8Tp1Tp2WithoutGraphs) {
  Qwen35MoeConfig model;
  RuntimeConfig runtime{};
  SetSupportedQwenConfig(model, runtime);
  for (size_t tp : {1u, 2u}) {
    runtime.parallel_basic_config.tensor_parallel_size = tp;
    for (auto method : {QUANT_NONE, QUANT_W8A8_DCU}) {
      model.quant_config.method = method;
      model.quant = &model.quant_config;
      EXPECT_TRUE(ValidateDcuModelConfig(model, runtime, true).OK());
    }
  }
}

TEST(DcuGraphEligibilityTest, ModelAdmissionRejectsUnsupportedEvenWithoutGraphs) {
  Qwen35MoeConfig model;
  RuntimeConfig runtime{};
  SetSupportedQwenConfig(model, runtime);
  runtime.mtp_step_num = 4;
  EXPECT_FALSE(ValidateDcuModelConfig(model, runtime, true).OK());
  runtime.mtp_step_num = 3;
  model.gdn_config.conv_kernel_dim = 3;
  EXPECT_FALSE(ValidateDcuModelConfig(model, runtime, true).OK());
  model.gdn_config.conv_kernel_dim = 4;
  runtime.attn_backend_config.block_token_num = 16;
  EXPECT_FALSE(ValidateDcuModelConfig(model, runtime, true).OK());
  runtime.attn_backend_config.block_token_num = 64;
  runtime.parallel_basic_config.attn_data_parallel_size = 2;
  EXPECT_FALSE(ValidateDcuModelConfig(model, runtime, true).OK());
  runtime.parallel_basic_config.attn_data_parallel_size = 1;
  EXPECT_FALSE(ValidateDcuModelConfig(model, runtime, false).OK());
}

}  // namespace
}  // namespace ksana_llm
