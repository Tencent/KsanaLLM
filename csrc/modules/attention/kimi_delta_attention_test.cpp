/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "cache_manager/prefix_cache_manager.h"
#include "configure/context.h"
#include "device/nvidia/cuda_utils.h"
#include "device/nvidia/nccl_utils.h"
#include "executor/inflight_resource.h"
#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "models/base/base_weight.h"
#include "models/common/common_model.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta_creator.h"
#include "models/kimi_linear/kimi_linear_config.h"
#include "modules/attention/kimi_delta_attention.h"
#include "tests/test.h"
#include "utils/attention_backend/attention_backend_manager.h"
#include "utils/memory_allocator.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

constexpr uint32_t kKdaHeadDim = 128;
constexpr uint32_t kKdaConvWidth = 4;
constexpr size_t kShortPrefillTokens = 2;
constexpr size_t kLongPrefillTokens = 80;
constexpr size_t kMtpStepNum = 2;
constexpr size_t kVerifyTokens = kMtpStepNum + 1;

bool HasKdaAotArtifacts(uint32_t num_heads) {
  const std::string kernels_dir = Singleton<TritonWrapper>::GetInstance()->GetKernelsDir();
  const std::string stem =
      "fused_recurrent_kda_packed_decode_kernel_H_" + std::to_string(num_heads) + "_BK_128_BV_32_LB_0_SSM_fp32";
  const std::string canary = kernels_dir + "/kda/" + stem;
  return std::filesystem::exists(canary + ".json") && std::filesystem::exists(canary + ".cubin");
}

void SkipIfKdaUnavailable(uint32_t num_heads) {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  int major = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  if (major < 9) {
    GTEST_SKIP() << "KDA AOT cubins target SM90";
  }
  if (!HasKdaAotArtifacts(num_heads)) {
    GTEST_SKIP() << "KDA AOT artifacts not found for H=" << num_heads;
  }
}

bfloat16 MakePseudoBf16(size_t index) {
  return static_cast<bfloat16>(1.0f / (index % 97 * 0.1f + 1.0f) * ((index % 7) % 2 ? -1.0f : 1.0f));
}

// Tolerance is atol + rtol*max|expected|. Two runs of the same kernel agree far below one bf16 step
// and need only atol, but comparing results produced by different kernels does not: at a hidden
// magnitude of 38 a single bf16 step is already 0.25, so such a comparison must pass an rtol.
void ExpectHiddenTokenClose(const std::vector<float>& actual, size_t actual_token, const std::vector<float>& expected,
                            size_t expected_token, size_t hidden, float atol, const char* label, float rtol = 0.0f) {
  ASSERT_GE(actual.size(), (actual_token + 1) * hidden) << label;
  ASSERT_GE(expected.size(), (expected_token + 1) * hidden) << label;
  float max_abs_err = 0.0f;
  float max_abs_expected = 0.0f;
  size_t worst_dim = 0;
  for (size_t i = 0; i < hidden; ++i) {
    const float reference = expected[expected_token * hidden + i];
    max_abs_expected = std::max(max_abs_expected, std::abs(reference));
    const float err = std::abs(actual[actual_token * hidden + i] - reference);
    if (err > max_abs_err) {
      max_abs_err = err;
      worst_dim = i;
    }
  }
  EXPECT_LE(max_abs_err, atol + rtol * max_abs_expected)
      << label << " worst dim=" << worst_dim << " err=" << max_abs_err << " max|expected|=" << max_abs_expected
      << " actual=" << actual[actual_token * hidden + worst_dim]
      << " expected=" << expected[expected_token * hidden + worst_dim];
}

}  // namespace

class KimiDeltaAttentionTestModel : public CommonModel {
 public:
  using CommonModel::base_model_config_;
  using CommonModel::context_;
  using CommonModel::forwarding_context_;

  std::unique_ptr<KimiDeltaAttention> kda_;

  KimiDeltaAttentionTestModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                              std::shared_ptr<BaseWeight> base_weight,
                              std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
      : CommonModel(runtime_config, rank, context) {
    ModelRunConfig model_run_config;
    model_run_config.position_encoding = PositionEncoding::NO_ROPE;
    CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
  }

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override {
    return std::make_unique<KimiK3AttentionMetaCreator>(config);
  }

  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override {
    kda_ = std::make_unique<KimiDeltaAttention>(/*layer_idx=*/0, creation_context, model_creation_config);
    return Status();
  }

  Status LayerForward(ForwardingContext& /*forwarding_context*/, const RunMode /*run_mode*/ = RunMode::kMain) override {
    return Status();
  }

  // Bucket shape of the last RunKda, so a test can assert which kernel path its requests took.
  struct KdaRouting {
    size_t flash_tokens = 0;
    std::vector<size_t> paged_q_seq_lens;
  };

  Status RunKda(const std::vector<ForwardRequest>& forward_reqs, std::vector<float>* hidden_out = nullptr) {
    forwarding_context_->GetModelInput()->ParseFromRequests(forward_reqs);
    last_routing_.flash_tokens = forwarding_context_->GetModelInput()->dp_context_tokens;
    last_routing_.paged_q_seq_lens.clear();
    for (const auto& page_meta : forwarding_context_->GetModelInput()->page_metas) {
      last_routing_.paged_q_seq_lens.push_back(page_meta->q_seq_len);
    }

    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context_->buffers_->hidden_buffer_0);
    const size_t hidden_units = base_model_config_->hidden_units;
    hidden_buffer_tensors_0[0].shape = {forwarding_context_->GetModelInput()->input_ids.shape[0], hidden_units};
    hidden_buffer_tensors_0[0].dtype = base_model_config_->weight_data_type;

    std::vector<bfloat16> input_bf16;
    input_bf16.reserve(hidden_buffer_tensors_0[0].GetElementNumber());
    size_t count = 0;
    for (const auto& req : forward_reqs) {
      count += static_cast<size_t>(req.prefix_cache_len) * hidden_units;
      for (size_t i = 0; i < req.GetInputIdsLength(); ++i) {
        for (size_t j = 0; j < hidden_units; ++j) {
          input_bf16.push_back(MakePseudoBf16(count));
          ++count;
        }
      }
    }
    Memcpy(hidden_buffer_tensors_0[0].GetPtr<void>(), input_bf16.data(), hidden_buffer_tensors_0[0].GetTotalBytes(),
           MEMCPY_HOST_TO_DEVICE);

    CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context_->buffers_->shared_buffer);
    const Status status = kda_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, *forwarding_context_);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    EXPECT_TRUE(status.OK()) << status.GetMessage();
    EXPECT_EQ(hidden_buffer_tensors_0[0].shape.size(), 2u);
    EXPECT_EQ(hidden_buffer_tensors_0[0].shape[0], forwarding_context_->GetModelInput()->input_ids.shape[0]);
    EXPECT_EQ(hidden_buffer_tensors_0[0].shape[1], hidden_units);

    std::vector<bfloat16> output_bf16(hidden_buffer_tensors_0[0].GetElementNumber());
    Memcpy(output_bf16.data(), hidden_buffer_tensors_0[0].GetPtr<void>(), hidden_buffer_tensors_0[0].GetTotalBytes(),
           MEMCPY_DEVICE_TO_HOST);
    for (size_t i = 0; i < output_bf16.size(); ++i) {
      EXPECT_TRUE(std::isfinite(static_cast<float>(output_bf16[i]))) << "non-finite at " << i;
    }
    if (hidden_out != nullptr) {
      hidden_out->resize(output_bf16.size());
      for (size_t i = 0; i < output_bf16.size(); ++i) {
        (*hidden_out)[i] = static_cast<float>(output_bf16[i]);
      }
    }
    return status;
  }

  const KdaRouting& GetLastRouting() const { return last_routing_; }

 private:
  KdaRouting last_routing_;
};

class KimiDeltaAttentionWeight : public BaseWeight {
 public:
  KimiDeltaAttentionWeight(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config, int rank,
                           std::shared_ptr<Context> context)
      : BaseWeight(runtime_config, rank, context), base_cfg_(&model_config) {}
  ~KimiDeltaAttentionWeight() override = default;

 private:
  const BaseModelConfig* base_cfg_ = nullptr;

  Tensor GetModelWeights(const std::string& weight_name) override {
    if (weights_map_.count(weight_name)) {
      return weights_map_[weight_name];
    }
    return Tensor();
  }

  void AddKdaWeights() {
    const size_t hidden = base_cfg_->hidden_units;
    const size_t heads = base_cfg_->head_num;
    const size_t head_dim = base_cfg_->kimi_linear->head_dim;
    const size_t proj = heads * head_dim;
    const bool use_full_rank_gate = base_cfg_->kimi_linear->use_full_rank_gate;
    const std::string prefix = "model.layers.0.self_attn";

    auto add_bf16 = [&](const std::string& name, const std::vector<size_t>& shape) {
      Tensor tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, shape);
      std::vector<bfloat16> host(tensor.GetElementNumber());
      for (size_t i = 0; i < host.size(); ++i) {
        host[i] = MakePseudoBf16(i);
      }
      Memcpy(tensor.GetPtr<void>(), host.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      weights_map_.emplace(name, tensor);
    };
    auto add_fp32 = [&](const std::string& name, const std::vector<size_t>& shape, bool identity_conv) {
      Tensor tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, shape);
      std::vector<float> host(tensor.GetElementNumber(), 0.0f);
      if (identity_conv) {
        const size_t width = shape.back();
        const size_t channels = tensor.GetElementNumber() / width;
        for (size_t channel = 0; channel < channels; ++channel) {
          host[channel * width + (width - 1)] = 1.0f;
        }
      }
      Memcpy(tensor.GetPtr<void>(), host.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      weights_map_.emplace(name, tensor);
    };
    auto add_ones_bf16 = [&](const std::string& name, const std::vector<size_t>& shape) {
      Tensor tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, shape);
      std::vector<bfloat16> host(tensor.GetElementNumber(), static_cast<bfloat16>(1.0f));
      Memcpy(tensor.GetPtr<void>(), host.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
      weights_map_.emplace(name, tensor);
    };

    if (use_full_rank_gate) {
      add_bf16(prefix + ".fused_qkvg_proj.weight", {hidden, 4 * proj});
    } else {
      add_bf16(prefix + ".fused_qkv_proj.weight", {hidden, 3 * proj});
      add_bf16(prefix + ".g_a_proj.weight", {hidden, head_dim});
      add_bf16(prefix + ".g_b_proj.weight", {head_dim, proj});
    }
    add_bf16(prefix + ".f_a_proj.weight", {hidden, head_dim});
    add_bf16(prefix + ".f_b_proj.weight", {head_dim, proj});
    add_bf16(prefix + ".b_proj.weight", {hidden, heads});
    add_bf16(prefix + ".o_proj.weight", {proj, hidden});
    add_fp32(prefix + ".qkv_conv1d.weight", {3 * proj, kKdaConvWidth}, /*identity_conv=*/true);
    add_fp32(prefix + ".A_log", {heads}, /*identity_conv=*/false);
    add_fp32(prefix + ".dt_bias", {heads, head_dim}, /*identity_conv=*/false);
    add_ones_bf16(prefix + ".o_norm.weight", {head_dim});
  }
};

class KimiDeltaAttentionTest : public testing::Test {
 protected:
  void SetUp() override {
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../examples/ksana_llm_deepseekv2.yaml";
    const std::string config_path = std::filesystem::absolute(config_path_relate).string();

    AttentionBackendManager::GetInstance()->Initialize();
    const auto& env = Singleton<Environment>::GetInstance();
    context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(1, 1, 1, env));
    context->global->InitDistributedConfig();

    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context->device = std::make_shared<DeviceContext>(1);
    context->device->ext->InitNcclParam(nccl_uid);

    env->ParseConfig(config_path, std::filesystem::absolute(config_path_relate.parent_path() / "deepseekv2").string());
    // deepseekv2 parses into a DeepSeekV3Config; rebuild as KimiLinearConfig so the
    // kimi_linear pointer is bound to its value member.
    model_config = std::make_shared<KimiLinearConfig>();
    CopyDeepSeekV3ConfigFields(*std::static_pointer_cast<DeepSeekV3Config>(env->GetBaseModelConfig()),
                               *static_cast<DeepSeekV3Config*>(model_config.get()));
    model_config->moe = &model_config->moe_config;
    model_config->mla = &model_config->mla_config;
    model_config->kimi_linear = &model_config->kimi_linear_config;
    model_config->quant = nullptr;
    InitPipelineConfigForTest(env, *model_config, /*enable_mtp=*/false);

    model_config->num_layer = 1;
    model_config->num_nextn_predict_layers = 0;
    model_config->use_linear_attn = true;
    model_config->weight_data_type = TYPE_BF16;
    model_config->kimi_linear_config.head_dim = kKdaHeadDim;
    model_config->kimi_linear_config.short_conv_kernel_size = kKdaConvWidth;
    model_config->kimi_linear_config.use_full_rank_gate = false;
    model_config->kimi_linear_config.gate_lower_bound.reset();
    model_config->kimi_linear_config.kda_layers = {1};

    env->SetBaseModelConfig(model_config);

    PipelineConfig forced_pipeline;
    env->GetPipelineConfig(forced_pipeline);
    forced_pipeline.lower_layer_idx = 0;
    forced_pipeline.upper_layer_idx = 0;
    env->SetPipelineConfig(forced_pipeline);

    SkipIfKdaUnavailable(static_cast<uint32_t>(model_config->head_num));

    env->GetRuntimeConfig(runtime_config);
    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.max_batch_size = 4;
    runtime_config.max_seq_len = 128;
    runtime_config.max_step_token_num = 128;
    runtime_config.enable_prefix_caching = true;
    runtime_config.mtp_step_num = kMtpStepNum;
    runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
    env->schedule_config_parser_.runtime_config_ = runtime_config;

    block_cache_layout_ = GetTestModelCacheLayout(env);
    env->InitializeBlockManagerConfig(block_cache_layout_);
    BlockManagerConfig block_manager_config;
    env->GetBlockManagerConfig(block_manager_config);
    block_manager_config.block_host_memory_factor = 0;
    block_manager_config.reserved_device_memory_ratio = 0.98;
    block_manager_config.host_allocator_config.blocks_num = 0;
    block_manager_config.device_allocator_config.blocks_num = 16;
    env->SetBlockManagerConfig(block_manager_config);

    env->GetRuntimeConfig(runtime_config);
    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.max_batch_size = 4;
    runtime_config.max_seq_len = 128;
    runtime_config.max_step_token_num = 128;
    runtime_config.enable_prefix_caching = true;
    runtime_config.mtp_step_num = kMtpStepNum;
    runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
    env->schedule_config_parser_.runtime_config_ = runtime_config;
    env->GetPipelineConfig(pipeline_config);

    BlockAllocatorGroupConfig group_0_config;
    group_0_config.devices = {0};
    group_0_config.device_block_num = block_manager_config.device_allocator_config.blocks_num;
    group_0_config.host_block_num = block_manager_config.host_allocator_config.blocks_num;
    group_0_config.block_size = block_manager_config.device_allocator_config.block_size;

    BlockAllocatorManagerConfig block_allocator_manager_config;
    block_allocator_manager_config[0] = group_0_config;
    auto memory_allocator = std::make_shared<MemoryAllocator>();
    engine_block_manager =
        std::make_shared<BlockAllocatorManager>(true, block_allocator_manager_config, memory_allocator, context);
    engine_block_group = engine_block_manager->GetBlockAllocatorGroup(0);
    executor_block_manager =
        std::make_shared<BlockAllocatorManager>(false, block_allocator_manager_config, memory_allocator, context);
    executor_block_group = executor_block_manager->GetBlockAllocatorGroup(0);
  }

  ForwardRequest MakeRequest(std::vector<int>& input_ids_storage, std::vector<FlexibleCachedCopyTask>& flex_tasks,
                             EmbeddingSlice& embedding_slice, int64_t req_id) {
    ForwardRequest forward;
    forward.req_id = req_id;
    forward.block_allocator_manager = executor_block_manager;
    forward.forwarding_tokens = std::make_shared<std::vector<int>>(input_ids_storage);
    forward.flexible_cached_copy_tasks = &flex_tasks;
    embedding_slice.pos = {};
    embedding_slice.embeddings = {};
    forward.input_refit_embedding = &embedding_slice;

    const size_t block_token_num = std::max<size_t>(runtime_config.attn_backend_config.block_token_num, 1);
    const size_t blocks_needed =
        std::max<size_t>(1, (input_ids_storage.size() + block_token_num - 1) / block_token_num);
    std::vector<int> block_ids;
    engine_block_group->GetDeviceBlockAllocator(0)->AllocateBlocks(blocks_needed, block_ids);
    executor_block_group->GetDeviceBlockAllocator(0)->GetBlockPtrs(block_ids, forward.kv_cache_ptrs);
    forward.atb_kv_cache_base_blk_ids.clear();
    BuildFlatKVCacheBlockIds(GetTotalLayerNum(*model_config, pipeline_config), block_ids,
                             forward.atb_kv_cache_base_blk_ids, executor_block_group->GetDeviceBlockAllocator(0));
    return forward;
  }

  void RunPrefillAndOptionalDecode(bool use_full_rank_gate, size_t prefill_tokens, bool run_decode) {
    SetDevice(0);
    model_config->kimi_linear_config.use_full_rank_gate = use_full_rank_gate;
    auto base_weight = std::make_shared<KimiDeltaAttentionWeight>(*model_config, runtime_config, 0, context);
    base_weight->AddKdaWeights();
    std::shared_ptr<BaseWeight> bs1 = base_weight;
    auto test_model =
        std::make_shared<KimiDeltaAttentionTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);

    auto inflight_mgr = std::make_shared<InflightResourceManager>();
    auto slot_res = std::make_shared<CompressorSlotResource>();
    slot_res->Init(runtime_config);
    inflight_mgr->RegisterResource("mamba_slot", slot_res);
    test_model->SetInflightResourceManager(inflight_mgr.get());

    std::vector<int> input_ids(prefill_tokens);
    for (size_t i = 0; i < prefill_tokens; ++i) {
      input_ids[i] = static_cast<int>(233 + i);
    }
    std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks;
    EmbeddingSlice embedding_slice;
    ForwardRequest forward = MakeRequest(input_ids, flexible_cached_copy_tasks, embedding_slice, /*req_id=*/1);
    slot_res->Alloc(forward.req_id);

    ASSERT_TRUE(test_model->RunKda({forward}).OK());
    if (!run_decode) {
      return;
    }
    forward.forwarding_tokens->push_back(321);
    forward.prefix_cache_len = 0;
    forward.kv_cached_token_num = static_cast<int>(prefill_tokens);
    ASSERT_TRUE(test_model->RunKda({forward}).OK());
  }

  std::shared_ptr<KimiLinearConfig> model_config;
  RuntimeConfig runtime_config;
  PipelineConfig pipeline_config;
  std::shared_ptr<BlockAllocatorManager> engine_block_manager;
  std::shared_ptr<BlockAllocatorManager> executor_block_manager;
  std::shared_ptr<BlockAllocatorGroupInterface> engine_block_group;
  std::shared_ptr<BlockAllocatorGroupInterface> executor_block_group;
  std::shared_ptr<Context> context;
  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_;
};

TEST_F(KimiDeltaAttentionTest, ForwardLowRankPrefillAndDecode) {
  RunPrefillAndOptionalDecode(/*use_full_rank_gate=*/false, kShortPrefillTokens, /*run_decode=*/true);
}

TEST_F(KimiDeltaAttentionTest, ForwardFullRankPrefill) {
  RunPrefillAndOptionalDecode(/*use_full_rank_gate=*/true, kShortPrefillTokens, /*run_decode=*/false);
}

TEST_F(KimiDeltaAttentionTest, ForwardLowRankChunkPrefill) {
  RunPrefillAndOptionalDecode(/*use_full_rank_gate=*/false, kLongPrefillTokens, /*run_decode=*/false);
}

TEST_F(KimiDeltaAttentionTest, VerifyThenSelectedDecodeMatchesSequentialOracle) {
  SetDevice(0);
  auto base_weight = std::make_shared<KimiDeltaAttentionWeight>(*model_config, runtime_config, 0, context);
  base_weight->AddKdaWeights();
  std::shared_ptr<BaseWeight> bs1 = base_weight;
  auto test_model = std::make_shared<KimiDeltaAttentionTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);
  auto inflight_mgr = std::make_shared<InflightResourceManager>();
  auto slot_res = std::make_shared<CompressorSlotResource>();
  slot_res->Init(runtime_config);
  inflight_mgr->RegisterResource("mamba_slot", slot_res);
  test_model->SetInflightResourceManager(inflight_mgr.get());

  const std::vector<int> prompt = {233, 234};
  const std::vector<int> decode_tokens = {301, 302, 303, 304};
  const size_t hidden = model_config->hidden_units;
  std::vector<int> oracle_storage = prompt;
  oracle_storage.resize(prompt.size() + decode_tokens.size(), 0);
  std::vector<FlexibleCachedCopyTask> oracle_flex;
  EmbeddingSlice oracle_embedding;
  ForwardRequest oracle_req = MakeRequest(oracle_storage, oracle_flex, oracle_embedding, /*req_id=*/1);
  oracle_req.forwarding_tokens->assign(prompt.begin(), prompt.end());
  slot_res->Alloc(oracle_req.req_id);

  std::vector<int> mtp_storage = prompt;
  mtp_storage.resize(prompt.size() + decode_tokens.size(), 0);
  std::vector<FlexibleCachedCopyTask> mtp_flex;
  EmbeddingSlice mtp_embedding;
  ForwardRequest mtp_req = MakeRequest(mtp_storage, mtp_flex, mtp_embedding, /*req_id=*/2);
  mtp_req.forwarding_tokens->assign(prompt.begin(), prompt.end());
  slot_res->Alloc(mtp_req.req_id);

  ASSERT_TRUE(test_model->RunKda({oracle_req}).OK());
  ASSERT_TRUE(test_model->RunKda({mtp_req}).OK());

  std::vector<std::vector<float>> sequential(decode_tokens.size());
  oracle_req.infer_stage = InferStage::kDecode;
  for (size_t step = 0; step < decode_tokens.size(); ++step) {
    oracle_req.forwarding_tokens->push_back(decode_tokens[step]);
    oracle_req.kv_cached_token_num = static_cast<int>(prompt.size() + step);
    oracle_req.prefix_cache_len = oracle_req.kv_cached_token_num;
    ASSERT_TRUE(test_model->RunKda({oracle_req}, &sequential[step]).OK());
    ASSERT_EQ(sequential[step].size(), hidden);
  }

  mtp_req.num_accepted_tokens = 1;
  mtp_req.infer_stage = InferStage::kDecode;
  for (size_t i = 0; i < kVerifyTokens; ++i) {
    mtp_req.forwarding_tokens->push_back(decode_tokens[i]);
  }
  mtp_req.kv_cached_token_num = static_cast<int>(prompt.size());
  mtp_req.prefix_cache_len = mtp_req.kv_cached_token_num;
  std::vector<float> verify_hidden;
  ASSERT_TRUE(test_model->RunKda({mtp_req}, &verify_hidden).OK());
  ASSERT_EQ(verify_hidden.size(), kVerifyTokens * hidden);
  for (size_t step = 0; step < kVerifyTokens; ++step) {
    ExpectHiddenTokenClose(verify_hidden, step, sequential[step], 0, hidden, 2e-2f, "verify vs sequential");
  }

  // All-reject rereads the source line that verify overwrote in place.
  mtp_req.forwarding_tokens->resize(prompt.size() + 2);
  mtp_req.kv_cached_token_num = static_cast<int>(prompt.size() + 1);
  mtp_req.prefix_cache_len = mtp_req.kv_cached_token_num;
  std::vector<float> reject_hidden;
  ASSERT_TRUE(test_model->RunKda({mtp_req}, &reject_hidden).OK());
  ASSERT_EQ(reject_hidden.size(), hidden);
  ExpectHiddenTokenClose(reject_hidden, 0, sequential[1], 0, hidden, 2e-2f,
                         "decode from overwritten source line vs sequential");
  ExpectHiddenTokenClose(reject_hidden, 0, verify_hidden, 1, hidden, 5e-3f,
                         "decode from overwritten source line vs prior verify step");

  constexpr int kAcceptedDrafts = 1;
  mtp_req.forwarding_tokens->push_back(decode_tokens[2]);
  mtp_req.num_accepted_tokens = 1 + kAcceptedDrafts;
  mtp_req.kv_cached_token_num = static_cast<int>(prompt.size() + kVerifyTokens - 1);
  mtp_req.prefix_cache_len = mtp_req.kv_cached_token_num;
  std::vector<float> selected_hidden;
  ASSERT_TRUE(test_model->RunKda({mtp_req}, &selected_hidden).OK());
  ASSERT_EQ(selected_hidden.size(), hidden);
  ExpectHiddenTokenClose(selected_hidden, 0, sequential[kAcceptedDrafts + 1], 0, hidden, 2e-2f,
                         "decode from committed line vs sequential");
  ExpectHiddenTokenClose(selected_hidden, 0, verify_hidden, kAcceptedDrafts + 1, hidden, 5e-3f,
                         "decode from committed line vs prior verify step");
}

// A split prefill whose tail is short enough to classify as a decode runs the chain in a paged
// bucket. Its tokens are all final, so the tail must leave the slot in the same state as a single
// flash prefill covering the whole prompt, which only holds if the chain's last checkpoint is
// committed to the group's canonical line.
TEST_F(KimiDeltaAttentionTest, PagedContextTailMatchesSingleFlashPrefill) {
  SetDevice(0);
  constexpr size_t kPromptTokens = 10;
  // One token runs packed decode, kVerifyTokens fills a whole state group, and the value between
  // them exercises a chain shorter than the group it checkpoints into.
  for (const size_t tail_tokens : {size_t{1}, size_t{2}, kVerifyTokens}) {
    SCOPED_TRACE("tail_tokens=" + std::to_string(tail_tokens));
    auto base_weight = std::make_shared<KimiDeltaAttentionWeight>(*model_config, runtime_config, 0, context);
    base_weight->AddKdaWeights();
    std::shared_ptr<BaseWeight> bs1 = base_weight;
    auto test_model =
        std::make_shared<KimiDeltaAttentionTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);
    auto inflight_mgr = std::make_shared<InflightResourceManager>();
    auto slot_res = std::make_shared<CompressorSlotResource>();
    slot_res->Init(runtime_config);
    inflight_mgr->RegisterResource("mamba_slot", slot_res);
    test_model->SetInflightResourceManager(inflight_mgr.get());

    const size_t hidden = model_config->hidden_units;
    std::vector<int> prompt(kPromptTokens);
    for (size_t i = 0; i < kPromptTokens; ++i) {
      prompt[i] = static_cast<int>(400 + i);
    }
    std::vector<int> storage = prompt;
    storage.push_back(555);

    std::vector<int> whole_storage = storage;
    std::vector<FlexibleCachedCopyTask> whole_flex;
    EmbeddingSlice whole_embedding;
    ForwardRequest whole = MakeRequest(whole_storage, whole_flex, whole_embedding, /*req_id=*/1);
    whole.forwarding_tokens->assign(prompt.begin(), prompt.end());
    slot_res->Alloc(whole.req_id);
    ASSERT_TRUE(test_model->RunKda({whole}).OK());

    std::vector<int> split_storage = storage;
    std::vector<FlexibleCachedCopyTask> split_flex;
    EmbeddingSlice split_embedding;
    ForwardRequest split = MakeRequest(split_storage, split_flex, split_embedding, /*req_id=*/2);
    split.forwarding_tokens->assign(prompt.begin(), prompt.end() - tail_tokens);
    slot_res->Alloc(split.req_id);
    ASSERT_TRUE(test_model->RunKda({split}).OK());
    split.forwarding_tokens->assign(prompt.begin(), prompt.end());
    split.kv_cached_token_num = static_cast<int>(kPromptTokens - tail_tokens);
    split.prefix_cache_len = split.kv_cached_token_num;
    ASSERT_TRUE(test_model->RunKda({split}).OK());
    // The point of the test: the tail must really take the paged path. If routing ever sends it back
    // to flash, the commit under test stops running and the comparison below would pass vacuously.
    EXPECT_EQ(test_model->GetLastRouting().flash_tokens, 0u);
    EXPECT_EQ(test_model->GetLastRouting().paged_q_seq_lens, (std::vector<size_t>{tail_tokens}));

    std::vector<float> whole_decode, split_decode;
    for (auto* req : {&whole, &split}) {
      req->infer_stage = InferStage::kDecode;
      req->forwarding_tokens->push_back(555);
      req->kv_cached_token_num = static_cast<int>(kPromptTokens);
      req->prefix_cache_len = req->kv_cached_token_num;
    }
    ASSERT_TRUE(test_model->RunKda({whole}, &whole_decode).OK());
    ASSERT_TRUE(test_model->RunKda({split}, &split_decode).OK());
    ASSERT_EQ(whole_decode.size(), hidden);
    ASSERT_EQ(split_decode.size(), hidden);
    // The two decodes run the same kernel, but the states they read were produced by different ones,
    // so this needs the relative term.
    ExpectHiddenTokenClose(split_decode, 0, whole_decode, 0, hidden, /*atol=*/2e-2f,
                           "decode after paged context tail vs after single flash prefill", /*rtol=*/2e-2f);
  }
}

}  // namespace ksana_llm
