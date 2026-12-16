/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>

#include "cache_manager/default_cache_manager.h"
#include "cache_manager/prefix_cache_manager.h"
#include "executor/inflight_resource.h"
#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"
#include "layers/gather_first_dim_layer.h"
#include "models/base/base_weight.h"
#include "models/common/common_model.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta_creator.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "modules/attention/dsv4_mqa.h"
#include "tests/test.h"
#include "utils/attention_backend/attention_backend_manager.h"
#include "utils/memory_allocator.h"
#include "utils/singleton.h"

namespace ksana_llm {

class Dsv4MqaTestModel : public CommonModel {
 public:
  using CommonModel::base_model_config_;
  using CommonModel::cast_layer_;
  using CommonModel::context_;
  using CommonModel::forwarding_context_;

  std::unique_ptr<Dsv4Mqa> mqa_;
  Dsv4AttnBuffer dsv4_attn_buffer_;

  Dsv4MqaTestModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                   std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
      : CommonModel(runtime_config, rank, context) {
    ModelRunConfig model_run_config;
    model_run_config.position_encoding = PositionEncoding::ROPE;
    CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
  }

  ~Dsv4MqaTestModel() = default;

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override {
    return std::make_unique<DeepSeekV4AttentionMetaCreator>(config);
  }

  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override {
    Dsv4Mqa::CreateBuffers(CommonModel::GetBufferManager(), model_creation_config.attn_config,
                           creation_context.runtime_config, dsv4_attn_buffer_);
    mqa_ = std::make_unique<Dsv4Mqa>(/*layer_idx*/ 0, /*is_neox=*/false, creation_context, model_creation_config,
                                     dsv4_attn_buffer_);
    return Status();
  }

  Status LayerForward(ForwardingContext& forwarding_context_, const RunMode run_mode = RunMode::kMain) override {
    return Status();
  }

  Status CommonAttention(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                         const bool is_multi_token_forward, const std::vector<ForwardRequest>& forward_reqs) {
    // Production resolves MQA SWA/tail base pointers eagerly at executor startup; tests do the
    // same explicitly here (InitSwaBasePointersIfNeeded now hard-fails when uninitialized).
    auto* mqa_shared = forwarding_context_->GetModelInput()->shared_attention_meta->GetMqa();
    if (mqa_shared != nullptr && !mqa_shared->layer_kv_cache_ptr_initialized) {
      for (const auto& req : forward_reqs) {
        if (req.swa_block_base_addr != nullptr) {
          EXPECT_TRUE(mqa_shared->ResolveSwaBasePointers(req.swa_block_base_addr, req.swa_pool_block_num).OK());
          break;
        }
      }
    }
    forwarding_context_->GetModelInput()->ParseFromRequests(forward_reqs);

    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context_->buffers_->hidden_buffer_0);

    // Prepare input
    const size_t hidden_units = base_model_config_->hidden_units;
    hidden_buffer_tensors_0[0].shape = {forwarding_context_->GetModelInput()->input_ids.shape[0], hidden_units};
    hidden_buffer_tensors_0[0].dtype = base_model_config_->weight_data_type;

    std::vector<bfloat16> input_bf16;
    input_bf16.reserve(hidden_buffer_tensors_0[0].GetElementNumber());
    size_t count = 0;
    for (const auto& req : forward_reqs) {
      count += req.prefix_cache_len * hidden_units;
      for (size_t i = 0; i < req.GetInputIdsLength(); i++) {
        for (size_t j = 0; j < hidden_units; j++) {
          input_bf16.push_back(
              static_cast<bfloat16>(1.0f / (count % 97 * 0.1f + 1.0f) * ((count % 7) % 2 ? -1.0f : 1.0f)));
          ++count;
        }
      }
    }
    Memcpy(hidden_buffer_tensors_0[0].GetPtr<void>(), input_bf16.data(), hidden_buffer_tensors_0[0].GetTotalBytes(),
           MEMCPY_HOST_TO_DEVICE);

    // Forward
    CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context_->buffers_->shared_buffer);
    Status status = mqa_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, *forwarding_context_);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    // Output shape sanity: [total_tokens, hidden_units]
    EXPECT_EQ(hidden_buffer_tensors_0[0].shape.size(), 2u);
    EXPECT_EQ(hidden_buffer_tensors_0[0].shape[0], forwarding_context_->GetModelInput()->input_ids.shape[0]);
    EXPECT_EQ(hidden_buffer_tensors_0[0].shape[1], hidden_units);

    // Verify output against reference values
    constexpr size_t kVerifyNum = 6;
    size_t num = std::min(kVerifyNum, hidden_buffer_tensors_0[0].GetElementNumber());
    std::vector<bfloat16> output_bf16(num);
    Memcpy(output_bf16.data(), hidden_buffer_tensors_0[0].GetPtr<void>(), num * sizeof(bfloat16),
           MEMCPY_DEVICE_TO_HOST);

    std::vector<float> expected;
    if (is_multi_token_forward) {
      if (forwarding_context_->GetModelInput()->dp_total_prefix_len == 0) {
        if (runtime_config_.attn_backend_config.kv_cache_dtype == TYPE_FP8_E4M3) {
          expected = {1144, -676, -1176, -1448, 438, -25.5};
        } else {  // TYPE_FP8_DS_MLA
          expected = {1144, -676, -1168, -1440, 442, -27.375};
        }
      } else {
        if (runtime_config_.attn_backend_config.kv_cache_dtype == TYPE_FP8_E4M3) {
          expected = {-47.75, -1160, -1368, -2544, -660, -1552};
        } else {  // TYPE_FP8_DS_MLA
          expected = {-38.5, -1144, -1384, -2544, -664, -1560};
        }
      }
    } else {
      if (runtime_config_.attn_backend_config.kv_cache_dtype == TYPE_FP8_E4M3) {
        expected = {704, -1224, -976, -3024, 286, -1256};
      } else {  // TYPE_FP8_DS_MLA
        expected = {708, -1232, -964, -3024, 292, -1264};
      }
    }

    for (size_t i = 0; i < expected.size(); i++) {
      const float actual = static_cast<float>(output_bf16[i]);
      const float diff = std::fabs((actual - expected[i]) / expected[i]);
      EXPECT_LT(diff, 0.05);
    }

    return status;
  }
};

class Dsv4MqaWeight : public BaseWeight {
  using BaseWeight::context_;
  using BaseWeight::weights_map_;

 public:
  Dsv4MqaWeight(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config, int rank,
                std::shared_ptr<Context> context)
      : BaseWeight(runtime_config, rank, context), model_config_(model_config) {}
  ~Dsv4MqaWeight() override = default;

  Tensor GetModelWeights(const std::string& weight_name) override {
    if (weights_map_.count(weight_name)) return weights_map_[weight_name];
    return Tensor();
  }

  void AddDsv4MqaWeight(int device_id = 0) {
    const auto& dsv4_attn_config = *model_config_.dsv4_attn;
    const size_t hidden_units = model_config_.hidden_units;
    const size_t q_lora_rank = dsv4_attn_config.q_lora_rank;
    const size_t o_lora_rank = dsv4_attn_config.o_lora_rank;
    const size_t head_dim = model_config_.size_per_head;
    const size_t o_groups = dsv4_attn_config.o_groups;
    const size_t n_local_heads = model_config_.head_num;
    const size_t o_local_groups = o_groups;
    const size_t d_per_group = n_local_heads * head_dim / o_local_groups;

    std::unordered_map<std::string, std::vector<size_t>> add_tensor_map;
    add_tensor_map["model.layers.0.self_attn.wqkv_a.weight"] = {hidden_units, q_lora_rank + head_dim};
    add_tensor_map["model.layers.0.self_attn.q_norm.weight"] = {q_lora_rank};
    add_tensor_map["model.layers.0.self_attn.kv_norm.weight"] = {head_dim};
    add_tensor_map["model.layers.0.self_attn.wq_b.weight"] = {q_lora_rank, n_local_heads * head_dim};
    add_tensor_map["model.layers.0.self_attn.wo_a.weight"] = {o_local_groups, o_lora_rank, d_per_group};
    add_tensor_map["model.layers.0.self_attn.wo_b.weight"] = {o_local_groups * o_lora_rank, hidden_units};
    add_tensor_map["model.layers.0.self_attn.attn_sink"] = {static_cast<size_t>(n_local_heads), head_dim};
    for (auto& [tensor_name, shape] : add_tensor_map) {
      Tensor tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_BF16, shape);
      weights_map_.emplace(tensor_name, tensor);
      std::vector<bfloat16> input_data(tensor.GetElementNumber());
      for (size_t i = 0; i < input_data.size(); i++) {
        input_data[i] = static_cast<bfloat16>(1.0f / (i % 97 * 0.1f + 1.0f) * ((i % 7) % 2 ? -1.0f : 1.0f));
      }
      Memcpy(tensor.GetPtr<void>(), input_data.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    }
  }

 private:
  const BaseModelConfig& model_config_;
};

class Dsv4MqaTest : public testing::Test {
 protected:
  void SetUp() override {
    const auto* test_info = ::testing::UnitTest::GetInstance()->current_test_info();
    test_name = test_info->name();

    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../examples/ksana_llm_deepseekv2.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();

    AttentionBackendManager::GetInstance()->Initialize();
    const auto& env = Singleton<Environment>::GetInstance();
    context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(1, 1, 1, env));
    context->global->InitDistributedConfig();

    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context->device = std::make_shared<DeviceContext>(1);
    context->device->ext->InitNcclParam(nccl_uid);

    env->ParseConfig(config_path, std::filesystem::absolute(config_path_relate.parent_path() / "deepseekv2").string());
    // deepseekv2 parses into a DeepSeekV3Config; rebuild as DeepSeekV4Config so the
    // dsv4_attn/mhc/dspark pointers are bound to their value members.
    model_config = std::make_shared<DeepSeekV4Config>();
    CopyDeepSeekV3ConfigFields(*std::static_pointer_cast<DeepSeekV3Config>(env->GetBaseModelConfig()),
                               *static_cast<DeepSeekV3Config*>(model_config.get()));
    model_config->moe = &model_config->moe_config;
    model_config->mla = &model_config->mla_config;
    model_config->dsa = &model_config->dsa_config;
    model_config->quant = &model_config->quant_config;
    model_config->dsv4_attn = &model_config->dsv4_attn_config;
    model_config->mhc = &model_config->mhc_config;
    model_config->dspark = &model_config->dspark_config;
    InitPipelineConfigForTest(env, *model_config);

    // Override config for dsv4 MQA
    model_config->dsa = &model_config->dsa_config;
    model_config->dsv4_attn_config.o_groups = 8;
    model_config->dsv4_attn_config.o_lora_rank = 1024;
    model_config->dsv4_attn_config.q_lora_rank = 1024;
    model_config->dsv4_attn_config.qk_rope_head_dim = 64;
    model_config->dsv4_attn_config.sliding_window = 128;
    model_config->dsv4_attn_config.compress_ratios.assign(model_config->num_layer, 0);
    model_config->size_per_head = 512;
    model_config->num_key_value_heads = 1;
    model_config->rope_theta = 10000.0f;
    model_config->rotary_embedding = model_config->dsv4_attn_config.qk_rope_head_dim;
    model_config->use_qk_norm = true;

    // Set kv_cache_dtype based on test name
    if (test_name.find("FP8DsMla") != std::string::npos) {
      env->schedule_config_parser_.runtime_config_.attn_backend_config.kv_cache_dtype = TYPE_FP8_DS_MLA;
    } else if (test_name.find("FP8E4M3") != std::string::npos) {
      env->schedule_config_parser_.runtime_config_.attn_backend_config.kv_cache_dtype = TYPE_FP8_E4M3;
    }

    // block_token_num must satisfy Dsv4MqaMeta (multiple of 128) and FlashDsv4 (page_bits in {1,6,8})
    env->schedule_config_parser_.runtime_config_.attn_backend_config.block_token_num = 256;

    env->SetBaseModelConfig(model_config);
    block_cache_layout_ = GetTestModelCacheLayout(env);
    env->InitializeBlockManagerConfig(block_cache_layout_);
    BlockManagerConfig block_manager_config;
    env->GetBlockManagerConfig(block_manager_config);
    block_manager_config.block_host_memory_factor = 0;
    block_manager_config.reserved_device_memory_ratio = 0.98;
    block_manager_config.host_allocator_config.blocks_num = 0;
    block_manager_config.device_allocator_config.blocks_num = 10;
    env->SetBlockManagerConfig(block_manager_config);

    env->GetRuntimeConfig(runtime_config);
    runtime_config.max_batch_size = 5;
    runtime_config.max_seq_len = 20;
    runtime_config.max_step_token_num = 40;
    runtime_config.enable_prefix_caching = true;
    env->schedule_config_parser_.runtime_config_ = runtime_config;

    env->GetPipelineConfig(pipeline_config);

    BlockAllocatorGroupConfig group_0_config;
    group_0_config.devices = {0};
    group_0_config.device_block_num = block_manager_config.device_allocator_config.blocks_num;
    group_0_config.host_block_num = block_manager_config.host_allocator_config.blocks_num;
    group_0_config.block_size = block_manager_config.device_allocator_config.block_size;

    BlockAllocatorManagerConfig block_allocator_manager_config;
    block_allocator_manager_config[0] = group_0_config;

    auto memory_allocator_ = std::make_shared<MemoryAllocator>();
    engine_block_manager =
        std::make_shared<BlockAllocatorManager>(true, block_allocator_manager_config, memory_allocator_, context);
    engine_block_group = engine_block_manager->GetBlockAllocatorGroup(0);
    executor_block_manager =
        std::make_shared<BlockAllocatorManager>(false, block_allocator_manager_config, memory_allocator_, context);
    executor_block_group = executor_block_manager->GetBlockAllocatorGroup(0);

    // Allocate dedicated SWA pool memory
    swa_block_size_ = block_cache_layout_->GetBlockCacheLayout("SWA-cache")->GetBlockCacheSize();
    swa_pool_block_num_ = 2;
    CUDA_CHECK(cudaMalloc(&swa_pool_base_, swa_block_size_ * swa_pool_block_num_));

    CacheManagerConfig cache_manager_config;
    cache_manager_config.block_token_num = block_manager_config.device_allocator_config.block_token_num;
    cache_manager_config.tensor_para_size = 1;
    cache_manager_config.enable_prefix_caching = true;
    cache_manager = std::make_shared<DefaultPrefixCacheManager>(cache_manager_config, engine_block_group);
  }

  void TearDown() override {
    if (swa_pool_base_) {
      CUDA_CHECK(cudaFree(swa_pool_base_));
      swa_pool_base_ = nullptr;
    }
  }

 protected:
  std::string test_name;
  std::shared_ptr<DeepSeekV4Config> model_config;
  RuntimeConfig runtime_config;
  PipelineConfig pipeline_config;

  std::shared_ptr<BlockAllocatorManager> engine_block_manager;
  std::shared_ptr<BlockAllocatorManager> executor_block_manager;
  std::shared_ptr<BlockAllocatorGroupInterface> engine_block_group;
  std::shared_ptr<BlockAllocatorGroupInterface> executor_block_group;
  std::shared_ptr<Context> context;
  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_;
  std::shared_ptr<PrefixCacheManager> cache_manager;

  // SWA pool
  void* swa_pool_base_ = nullptr;
  size_t swa_block_size_ = 0;
  int64_t swa_pool_block_num_ = 0;

  void SetupBf16Config() {
    model_config->weight_data_type = TYPE_BF16;
    model_config->quant_config.method = QUANT_NONE;
    runtime_config.inter_data_type = model_config->weight_data_type;
    const auto& env = Singleton<Environment>::GetInstance();
    env->schedule_config_parser_.runtime_config_.inter_data_type = model_config->weight_data_type;
  }

  // Build a forward request with a single block allocated and SWA pool wired up.
  ForwardRequest MakeRequest(std::vector<int>& input_ids_storage, std::vector<FlexibleCachedCopyTask>& flex_tasks,
                             EmbeddingSlice& embedding_slice) {
    ForwardRequest forward;
    forward.block_allocator_manager = executor_block_manager;
    forward.forwarding_tokens = std::make_shared<std::vector<int>>(input_ids_storage);
    forward.flexible_cached_copy_tasks = &flex_tasks;
    embedding_slice.pos = {};
    embedding_slice.embeddings = {};
    forward.input_refit_embedding = &embedding_slice;

    std::vector<int> block_ids;
    engine_block_group->GetDeviceBlockAllocator(0)->AllocateBlocks(1, block_ids);
    executor_block_group->GetDeviceBlockAllocator(0)->GetBlockPtrs(block_ids, forward.kv_cache_ptrs);
    forward.atb_kv_cache_base_blk_ids.clear();
    BuildFlatKVCacheBlockIds(GetTotalLayerNum(*model_config, pipeline_config), {block_ids},
                             forward.atb_kv_cache_base_blk_ids, executor_block_group->GetDeviceBlockAllocator(0));

    forward.swa_block_base_addr = swa_pool_base_;
    forward.swa_pool_block_num = swa_pool_block_num_;
    forward.swa_kv_cache_blocks = {0};
    forward.swa_kv_cache_block_idx_offsets = {0};
    return forward;
  }

  void TestMqaForward(int device_id = 0) {
    SetDevice(device_id);
    auto base_weight = std::make_shared<Dsv4MqaWeight>(*model_config, runtime_config, 0, context);
    base_weight->AddDsv4MqaWeight(device_id);

    std::shared_ptr<ksana_llm::BaseWeight> bs1 = base_weight;
    auto test_model = std::make_shared<Dsv4MqaTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);

    // Wire InflightResourceManager so PrepareCompressor can look up compressor slots.
    auto inflight_mgr = std::make_shared<InflightResourceManager>();
    auto slot_res = std::make_shared<CompressorSlotResource>();
    slot_res->Init(runtime_config);
    inflight_mgr->RegisterResource("compressor_slot", slot_res);
    test_model->SetInflightResourceManager(inflight_mgr.get());

    std::vector<int> input_ids = {233, 1681};
    std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks;
    EmbeddingSlice embedding_slice;
    ForwardRequest forward = MakeRequest(input_ids, flexible_cached_copy_tasks, embedding_slice);

    // Allocate a compressor slot for this request before any ParseFromRequests call.
    slot_res->Alloc(forward.req_id);

    // Prefill (context phase): two new tokens, no prefix cache.
    test_model->CommonAttention(0, bs1, true, {forward});

    // Prefill with prefix caching: append a token, mark first token as already cached.
    forward.forwarding_tokens->push_back(321);
    forward.prefix_cache_len = 1;
    forward.kv_cached_token_num = 1;
    test_model->CommonAttention(0, bs1, true, {forward});
    forward.forwarding_tokens->pop_back();

    // Decode phase: append a token, mark prior two as cached so q_seq_len==1.
    forward.forwarding_tokens->push_back(321);
    forward.prefix_cache_len = 0;
    forward.kv_cached_token_num = 2;
    test_model->CommonAttention(0, bs1, false, {forward});
  }
};

class Dsv4MqaSwaCapacityTest : public testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    GetDeviceCount(&count);
    if (count == 0) GTEST_SKIP() << "PCP scratch allocation needs a visible device";
    SetDevice(0);
    context = std::make_shared<Context>();
    context->global = std::make_shared<GlobalContext>(1, 1, 1, Singleton<Environment>::GetInstance());
    context->global->InitDistributedConfig();
    context->device = std::make_shared<DeviceContext>(1);
    base.hidden_units = 512;
    base.size_per_head = 512;
    base.weight_data_type = TYPE_BF16;
    base.dsv4_attn = &base.dsv4_attn_config;
    base.dsv4_attn_config.q_lora_rank = 128;
    base.dsa_config.index_n_heads = 32;
    base.dsa_config.index_head_dim = 128;
    base.dsa_config.index_topk = 512;
    attention.layer_info.base_cfg = &base;
    attention.layer_info.dsa = &base.dsa_config;
    attention.layer_info.head_num_per_tp = 8;
    runtime.max_step_token_num = 16;
    runtime.max_seq_len = 256;
    runtime.max_batch_size = 1;
    runtime.mtp_step_num = 5;
    runtime.inter_data_type = TYPE_BF16;
    manager.SetRank(0);
  }

  Status Allocate(size_t cp_size, size_t draft) {
    attention.layer_info.cp_size = cp_size;
    runtime.parallel_basic_config.attn_cp_size = cp_size;
    base.dspark = draft == 0 ? nullptr : &base.dspark_config;
    base.dspark_config.dspark_block_size = draft;
    return Dsv4Mqa::CreateBuffers(&manager, attention, runtime, buffers);
  }

  std::shared_ptr<Context> context;
  DeepSeekV4Config base;
  AttentionCreationConfig attention{};
  RuntimeConfig runtime{};
  BufferManager manager;
  Dsv4AttnBuffer buffers{};
};

TEST_F(Dsv4MqaSwaCapacityTest, DraftWidthsPreserveCapacityAndAliasOffsets) {
  for (size_t cp_size : {1u, 2u}) {
    for (const auto [draft, width] :
         {std::array<size_t, 2>{0, 128}, {1, 192}, {5, 192}, {63, 192}, {64, 192}, {65, 256}, {129, 320}}) {
      SCOPED_TRACE(::testing::Message() << "cp=" << cp_size << " draft=" << draft);
      ASSERT_TRUE(Allocate(cp_size, draft).OK());
      const Tensor& swa = buffers.cp_local_swa_block_indices_buffer->PeekTensor();
      const Tensor& c128 = buffers.cp_local_c128_block_indices_buffer->PeekTensor();
      const Tensor& c4 = buffers.cp_local_c4_topk_indices_buffer->PeekTensor();
      const Tensor& rotary = buffers.cp_local_rotary_pos_buffer->PeekTensor();
      const size_t rows = rotary.GetElementNumber();
      EXPECT_EQ(rows, cp_size == 1 ? 0u : 10u);
      EXPECT_EQ(swa.dtype, TYPE_INT32);
      EXPECT_EQ(swa.GetElementNumber(), rows * width);
      if (cp_size == 1) continue;
      const Tensor& backing = buffers.cp_full_expanded_q_buffer->PeekTensor();
      const auto* start = backing.GetPtr<uint8_t>();
      EXPECT_EQ(swa.GetPtr<uint8_t>(), start);
      EXPECT_EQ(c128.GetPtr<uint8_t>(), start + swa.GetTotalBytes());
      EXPECT_EQ(c4.GetPtr<uint8_t>(), start + swa.GetTotalBytes() + c128.GetTotalBytes());
      const size_t rotary_offset = swa.GetTotalBytes() + c128.GetTotalBytes() + c4.GetTotalBytes();
      EXPECT_EQ(rotary.GetPtr<uint8_t>(), start + rotary_offset);
      EXPECT_LE(rotary_offset + rotary.GetTotalBytes(), backing.GetTotalBytes());
    }
  }
}

TEST_F(Dsv4MqaSwaCapacityTest, DraftSwaGatherDoesNotOverwriteNeighboringAliases) {
  ASSERT_TRUE(Allocate(/*cp_size=*/2, /*draft=*/5).OK());
  const Tensor& swa = buffers.cp_local_swa_block_indices_buffer->PeekTensor();
  const size_t rows = buffers.cp_local_rotary_pos_buffer->PeekTensor().GetElementNumber();
  constexpr size_t kWidth = 192;
  ASSERT_EQ(swa.GetElementNumber(), rows * kWidth);
  ASSERT_GT(rows, 0u);
  const std::array<const Tensor*, 3> neighbors = {&buffers.cp_local_c128_block_indices_buffer->PeekTensor(),
                                                  &buffers.cp_local_c4_topk_indices_buffer->PeekTensor(),
                                                  &buffers.cp_local_rotary_pos_buffer->PeekTensor()};
  for (const Tensor* neighbor : neighbors) {
    ASSERT_GT(neighbor->GetTotalBytes(), 0u);
    ASSERT_EQ(cudaMemset(neighbor->GetPtr<void>(), 0x5A, neighbor->GetTotalBytes()), cudaSuccess);
  }
  Tensor full(LOCATION_DEVICE, TYPE_INT32, {2 * rows, kWidth});
  Tensor positions(LOCATION_DEVICE, TYPE_INT32, {rows});
  std::vector<int32_t> source(full.GetElementNumber()), selected(rows);
  for (size_t i = 0; i < source.size(); ++i) source[i] = static_cast<int32_t>(i + 17);
  for (size_t i = 0; i < rows; ++i) selected[i] = static_cast<int32_t>(2 * i + 1);
  ASSERT_EQ(cudaMemcpy(full.GetPtr<void>(), source.data(), full.GetTotalBytes(), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(positions.GetPtr<void>(), selected.data(), positions.GetTotalBytes(), cudaMemcpyHostToDevice),
            cudaSuccess);
  Tensor local = swa.GetView({rows, kWidth});
  // ScatterToLocal uses this gather for CP row selection; write every row of the draft-width alias.
  GatherFirstDimLayer gather;
  ASSERT_TRUE(gather.Init({}, runtime, context, 0).OK());
  ASSERT_TRUE(gather.Forward(&full, &positions, &local).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());
  std::vector<int32_t> actual(local.GetElementNumber());
  ASSERT_EQ(cudaMemcpy(actual.data(), local.GetPtr<void>(), local.GetTotalBytes(), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t col = 0; col < kWidth; ++col) {
      ASSERT_EQ(actual[row * kWidth + col], source[selected[row] * kWidth + col]);
    }
  }
  for (const Tensor* neighbor : neighbors) {
    std::vector<uint8_t> bytes(neighbor->GetTotalBytes());
    ASSERT_EQ(cudaMemcpy(bytes.data(), neighbor->GetPtr<void>(), bytes.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::all_of(bytes.begin(), bytes.end(), [](uint8_t value) { return value == 0x5A; }));
  }
}

TEST_F(Dsv4MqaTest, ForwardWithDsv4MqaKvFP8DsMlaTest) {
  SetupBf16Config();
  TestMqaForward();
}

TEST_F(Dsv4MqaTest, ForwardWithDsv4MqaKvFP8E4M3Test) {
  SetupBf16Config();
  TestMqaForward();
}

}  // namespace ksana_llm
