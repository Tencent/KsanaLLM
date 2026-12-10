/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include <cmath>
#include <cstdlib>
#include <filesystem>

#include "cache_manager/default_cache_manager.h"
#include "cache_manager/prefix_cache_manager.h"
#include "executor/inflight_resource.h"
#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"
#include "models/base/base_weight.h"
#include "models/common/common_model.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "modules/attention/compressor_v41.h"
#include "tests/test.h"
#include "utils/attention_backend/attention_backend_manager.h"
#include "utils/memory_allocator.h"
#include "utils/singleton.h"

namespace ksana_llm {

class CompressorV41TestModel : public CommonModel {
 public:
  using CommonModel::base_model_config_;
  using CommonModel::context_;
  using CommonModel::forwarding_context_;

  std::unique_ptr<CompressorV41> compressor_;
  // Workspace for compressor intermediates (projection + optional FP32 cast buffer).
  Tensor workspace_tensor_;
  // Output buffer [max_token_num, head_dim].
  Tensor kv_compressed_output_tensor_;

  CompressorV41TestModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                         std::shared_ptr<BaseWeight> base_weight,
                         std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
      : CommonModel(runtime_config, rank, context) {
    ModelRunConfig model_run_config;
    model_run_config.position_encoding = PositionEncoding::ROPE;
    CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
  }

  ~CompressorV41TestModel() = default;

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override {
    return std::make_unique<DeepSeekV41AttentionMetaCreator>(config);
  }

  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override {
    model_creation_config.attn_config.idx = 0;
    compressor_ = std::make_unique<CompressorV41>(/*layer_idx=*/0, creation_context, model_creation_config);

    // Allocate workspace & output buffers up-front, sized for max_step_token_num.
    const size_t head_dim = base_model_config_->size_per_head;
    const uint32_t compress_ratio = base_model_config_->dsv4_attn->compress_ratios[0];
    const size_t max_tokens = creation_context.runtime_config.max_step_token_num;

    // workspace holds the projection output [T, head_dim] (ratio 1) or kv_score [T, 2*head_dim] BF16
    // (ratio 2), plus an FP32 cast buffer when ratio 2 runs with state_dtype==FP32.
    const bool use_fp32 = creation_context.runtime_config.compressor_config.state_dtype == TYPE_FP32;
    const size_t bf16_per_token = compress_ratio == 1 ? head_dim : 2 * head_dim;
    const size_t workspace_elems = max_tokens * (bf16_per_token + (use_fp32 ? 2 * bf16_per_token : 0));
    workspace_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {workspace_elems});

    kv_compressed_output_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_tokens, head_dim});
    return Status();
  }

  Status LayerForward(ForwardingContext& forwarding_context_, const RunMode run_mode = RunMode::kMain) override {
    return Status();
  }

  // Feed deterministic per-request projections so mixed and sequential decoding see identical scores.
  std::vector<uint16_t> RunProjectedCompressor(const std::vector<ForwardRequest>& requests) {
    auto input = forwarding_context_->GetModelInput();
    input->ParseFromRequests(requests);
    StreamSynchronize(context_->device->GetH2DStream());
    const size_t head_dim = base_model_config_->size_per_head;
    size_t tokens = 0;
    std::vector<bfloat16> values;
    for (const auto& request : requests) {
      const size_t end = request.forwarding_tokens->size();
      const size_t begin = end - request.GetInputIdsLength();
      tokens += end - begin;
      for (size_t pos = begin; pos < end; ++pos) {
        for (size_t col = 0; col < 2 * head_dim; ++col) {
          values.push_back(
              static_cast<bfloat16>(std::sin(static_cast<float>(request.req_id * 17 + pos * 13 + col) * 0.031f)));
        }
      }
    }
    Tensor projected(LOCATION_DEVICE, TYPE_BF16, {tokens, 2 * head_dim});
    Memcpy(projected.GetPtr<void>(), values.data(), projected.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Tensor x = workspace_tensor_.GetView({tokens, 1});  // Forward only reads x's row count with projected_input.
    kv_compressed_output_tensor_.shape = {tokens, head_dim};
    Memset(kv_compressed_output_tensor_.GetPtr<void>(), 0xCD, kv_compressed_output_tensor_.GetTotalBytes());
    EXPECT_TRUE(
        compressor_->Forward(x, workspace_tensor_, kv_compressed_output_tensor_, *forwarding_context_, &projected)
            .OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<uint16_t> output(tokens * head_dim);
    Memcpy(output.data(), kv_compressed_output_tensor_.GetPtr<void>(), output.size() * sizeof(uint16_t),
           MEMCPY_DEVICE_TO_HOST);
    return output;
  }

  // Drive CompressorV41.Forward end-to-end on a batch of forward requests.
  Status RunCompressor(const std::vector<ForwardRequest>& forward_reqs) {
    forwarding_context_->GetModelInput()->ParseFromRequests(forward_reqs);
    // The attention meta builders upload tensors on the H2D stream.
    StreamSynchronize(context_->device->GetH2DStream());

    // Build hidden states input [T, hidden_units] in BF16 with deterministic pseudo values.
    const size_t hidden_units = base_model_config_->hidden_units;
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context_->buffers_->hidden_buffer_0);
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
    Status status = compressor_->Forward(hidden_buffer_tensors_0[0], workspace_tensor_, kv_compressed_output_tensor_,
                                         *forwarding_context_);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    // Check output shape
    EXPECT_EQ(kv_compressed_output_tensor_.shape.size(), 2ul);
    EXPECT_EQ(kv_compressed_output_tensor_.shape[0], hidden_buffer_tensors_0[0].shape[0]);
    EXPECT_EQ(kv_compressed_output_tensor_.shape[1], base_model_config_->size_per_head);

    // Verify the projection output (workspace head) against reference values.
    constexpr size_t kVerifyNum = 6;
    std::vector<bfloat16> workspace_bf16(kVerifyNum);
    Memcpy(workspace_bf16.data(), workspace_tensor_.GetPtr<void>(), kVerifyNum * sizeof(bfloat16),
           MEMCPY_DEVICE_TO_HOST);
    std::vector<float> expected;
    if (base_model_config_->dsv4_attn->compress_ratios[0] == 1) {
      expected = {141, -98.5, 58.5, -19.75, -18, 58};
    } else {
      expected = {-19.375, -21.375, 60, -19, -18.75, -18.75};
    }
    for (size_t i = 0; i < expected.size(); i++) {
      const float actual = static_cast<float>(workspace_bf16[i]);
      const float diff = std::fabs((actual - expected[i]) / expected[i]);
      EXPECT_LT(diff, 0.05);
    }

    // Verify the published pre-RoPE latent row: ratio 1 publishes every token's row, ratio 2 only
    // odd positions, so row 1 is the first written row. The latent is an RMSNorm output, hence
    // bounded; a non-zero magnitude proves the row was actually published.
    const size_t head_dim = base_model_config_->size_per_head;
    const size_t latent_row = base_model_config_->dsv4_attn->compress_ratios[0] == 1 ? 0 : 1;
    Tensor latent_view = kv_compressed_output_tensor_.GetView({head_dim}, latent_row * head_dim);
    std::vector<bfloat16> latent_bf16(head_dim);
    Memcpy(latent_bf16.data(), latent_view.GetPtr<void>(), latent_view.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    float max_abs = 0.0f;
    for (size_t i = 0; i < latent_bf16.size(); i++) {
      const float v = static_cast<float>(latent_bf16[i]);
      EXPECT_FALSE(std::isnan(v));
      if (std::fabs(v) > max_abs) max_abs = std::fabs(v);
    }
    EXPECT_LT(max_abs, 2.5f);
    EXPECT_GT(max_abs, 1e-2f);
    return status;
  }
};

class CompressorV41Weight : public BaseWeight {
  using BaseWeight::context_;
  using BaseWeight::weights_map_;

 public:
  CompressorV41Weight(const BaseModelConfig& model_config, const RuntimeConfig& runtime_config, int rank,
                      std::shared_ptr<Context> context)
      : BaseWeight(runtime_config, rank, context), model_config_(model_config) {}
  ~CompressorV41Weight() override = default;

  Tensor GetModelWeights(const std::string& weight_name) override {
    if (weights_map_.count(weight_name)) return weights_map_[weight_name];
    return Tensor();
  }

  void AddCompressorWeights() {
    const size_t hidden_units = model_config_.hidden_units;
    const size_t head_dim = model_config_.size_per_head;
    const uint32_t ratio = model_config_.dsv4_attn->compress_ratios[0];

    // Compressor weights: ratio 1 uses wkv [hidden, head_dim]; ratio 2 uses wkv_gate
    // [hidden, 2*head_dim] with row layout | kv | score |.
    if (ratio == 1) {
      AddBf16Tensor("model.layers.0.self_attn.compressor.wkv.weight", {hidden_units, head_dim});
    } else {
      AddBf16Tensor("model.layers.0.self_attn.compressor.wkv_gate.weight", {hidden_units, 2 * head_dim});
    }
    AddBf16Tensor("model.layers.0.self_attn.compressor.norm.weight", {head_dim});
  }

 private:
  void AddBf16Tensor(const std::string& name, const std::vector<size_t>& shape) {
    Tensor tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, shape);
    std::vector<bfloat16> data(tensor.GetElementNumber());
    for (size_t i = 0; i < data.size(); i++) {
      data[i] = static_cast<bfloat16>(1.0f / (i % 97 * 0.1f + 1.0f) * ((i % 7) % 2 ? -1.0f : 1.0f));
    }
    Memcpy(tensor.GetPtr<void>(), data.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    weights_map_.emplace(name, tensor);
  }

 private:
  const BaseModelConfig& model_config_;
};

class CompressorV41Test : public testing::Test {
 protected:
  // Initialise environment / block manager / cache for a specific compress_ratio (1 or 2).
  // Replaces the usual SetUp() since cache layout depends on compress_ratios.
  // GetDecodeTokenNumThreshold caches its first configuration for the process.
  // All fixtures must reserve the five-token decode geometry used by this suite.
  void InitWithRatio(uint32_t compress_ratio, DataType state_dtype = TYPE_BF16, size_t draft_tokens = 4) {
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
    // deepseekv2 parses into a DeepSeekV3Config; rebuild as DeepSeekV41Config so the
    // dsv41_attn/mhc/dspark pointers are bound to their value members.
    model_config = std::make_shared<DeepSeekV41Config>();
    CopyDeepSeekV3ConfigFields(*std::static_pointer_cast<DeepSeekV3Config>(env->GetBaseModelConfig()),
                               *static_cast<DeepSeekV3Config*>(model_config.get()));
    model_config->moe = &model_config->moe_config;
    model_config->mla = &model_config->mla_config;
    model_config->dsa = &model_config->dsa_config;
    model_config->quant = &model_config->quant_config;
    model_config->dsv4_attn = &model_config->dsv4_attn_config;
    model_config->dsv41_attn = &model_config->dsv41_attn_config;
    model_config->mhc = &model_config->mhc_config;
    model_config->dspark = &model_config->dspark_config;
    InitPipelineConfigForTest(env, *model_config);

    // Configure the DSV4.1 compressor on layer 0, the only kv-source layer.
    model_config->dsv4_attn_config.sliding_window = 128;
    model_config->dsv4_attn_config.compress_ratios.assign(model_config->num_layer, 0);
    model_config->dsv4_attn_config.compress_ratios[0] = compress_ratio;
    model_config->dsv41_attn_config.kv_source_layer_ids = {0};
    model_config->size_per_head = 512;
    model_config->num_key_value_heads = 1;
    model_config->dsv4_attn_config.compress_rope_theta = 160000.0f;
    model_config->dsv4_attn_config.qk_rope_head_dim = 64;
    model_config->rotary_embedding = model_config->dsv4_attn_config.qk_rope_head_dim;

    env->schedule_config_parser_.runtime_config_.attn_backend_config.kv_cache_dtype = TYPE_FP8_DS_MLA;
    // The fused store pages hold block_token_num / compress_ratio tokens; CompressorLayer requires
    // the resulting page_bits in {1, 6, 8}, so ratio 2 must use 128-token blocks.
    env->schedule_config_parser_.runtime_config_.attn_backend_config.block_token_num = compress_ratio == 1 ? 256 : 128;
    env->schedule_config_parser_.runtime_config_.compressor_config.state_dtype = state_dtype;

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
    if (draft_tokens > 0) {
      runtime_config.mtp_step_num = draft_tokens;
      runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
    }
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

    CacheManagerConfig cache_manager_config;
    cache_manager_config.block_token_num = block_manager_config.device_allocator_config.block_token_num;
    cache_manager_config.tensor_para_size = 1;
    cache_manager_config.enable_prefix_caching = true;
    cache_manager = std::make_shared<DefaultPrefixCacheManager>(cache_manager_config, engine_block_group);
  }

  void SetupBf16Config() {
    model_config->weight_data_type = TYPE_BF16;
    model_config->quant_config.method = QUANT_NONE;
    runtime_config.inter_data_type = model_config->weight_data_type;
    const auto& env = Singleton<Environment>::GetInstance();
    env->schedule_config_parser_.runtime_config_.inter_data_type = model_config->weight_data_type;
  }

  // Build a forward request with a single block allocated.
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
    return forward;
  }

  void TestCompressorForward(int device_id = 0) {
    SetDevice(device_id);
    auto base_weight = std::make_shared<CompressorV41Weight>(*model_config, runtime_config, 0, context);
    base_weight->AddCompressorWeights();

    std::shared_ptr<BaseWeight> bs1 = base_weight;
    auto test_model = std::make_shared<CompressorV41TestModel>(runtime_config, 0, context, bs1, block_cache_layout_);

    // Wire InflightResourceManager so the compressor metadata can look up slots.
    auto inflight_mgr = std::make_shared<InflightResourceManager>();
    auto slot_res = std::make_shared<CompressorSlotResource>();
    slot_res->Init(runtime_config);
    inflight_mgr->RegisterResource("compressor_slot", slot_res);
    test_model->SetInflightResourceManager(inflight_mgr.get());

    EXPECT_TRUE(ResolveMqaSwaBasePointers(test_model->forwarding_context_.get(), executor_block_manager).OK());

    std::vector<int> input_ids = {233, 1681};
    std::vector<FlexibleCachedCopyTask> flex_tasks;
    EmbeddingSlice slice;
    ForwardRequest forward = MakeRequest(input_ids, flex_tasks, slice);

    // Allocate a compressor slot for this request before any ParseFromRequests call.
    slot_res->Alloc(forward.req_id);

    // Prefill (context phase): two new tokens, no prefix.
    test_model->RunCompressor({forward});

    // Decode: append a token, mark prior two as cached.
    forward.forwarding_tokens->push_back(321);
    forward.prefix_cache_len = 0;
    forward.kv_cached_token_num = 2;
    test_model->RunCompressor({forward});
  }

  void TestDynamicDecode() {
    SetDevice(0);
    auto weight = std::make_shared<CompressorV41Weight>(*model_config, runtime_config, 0, context);
    weight->AddCompressorWeights();
    auto model = std::make_shared<CompressorV41TestModel>(runtime_config, 0, context, weight, block_cache_layout_);
    auto manager = std::make_shared<InflightResourceManager>();
    auto slots = std::make_shared<CompressorSlotResource>();
    slots->Init(runtime_config);
    manager->RegisterResource("compressor_slot", slots);
    model->SetInflightResourceManager(manager.get());
    ASSERT_TRUE(ResolveMqaSwaBasePointers(model->forwarding_context_.get(), executor_block_manager).OK());

    std::vector<int> ids{233, 1681, 321};
    std::vector<FlexibleCachedCopyTask> tasks;
    EmbeddingSlice slice;
    std::vector<ForwardRequest> initial;
    for (int64_t id : {71, 72, 73}) {
      auto request = MakeRequest(ids, tasks, slice);
      request.req_id = id;
      slots->Alloc(id);
      initial.push_back(request);
    }
    model->RunProjectedCompressor(initial);  // Park position 2 for the cross-step pairs.
    auto mixed = initial;
    const std::vector<size_t> widths{5, 3, 1};
    for (size_t i = 0; i < mixed.size(); ++i) {
      mixed[i].forwarding_tokens = std::make_shared<std::vector<int>>(3 + widths[i], 233);
      mixed[i].kv_cached_token_num = 3;
      mixed[i].kv_from_remote = true;
    }
    const auto actual = model->RunProjectedCompressor(mixed);
    auto& shared = static_cast<DeepSeekV41SharedAttentionMeta&>(
        model->forwarding_context_->GetModelInput()->GetSharedAttentionMeta());
    EXPECT_EQ(shared.shared_compressor_v41.prefill.token_num, 8u);
    EXPECT_EQ(shared.shared_compressor_v41.decode.token_num, 1u);

    const Tensor& ring = shared.shared_compressor_v41.state_ring_buffer_tensor;
    Memset(ring.GetPtr<void>(), 0, ring.GetTotalBytes());
    model->RunProjectedCompressor(initial);
    std::vector<uint16_t> expected;
    for (size_t i = 0; i < initial.size(); ++i) {
      for (size_t pos = 3; pos < 3 + widths[i]; ++pos) {
        auto request = initial[i];
        request.forwarding_tokens = std::make_shared<std::vector<int>>(pos + 1, 233);
        request.kv_cached_token_num = pos;
        request.kv_from_remote = true;
        const auto row = model->RunProjectedCompressor({request});
        expected.insert(expected.end(), row.begin(), row.end());
      }
    }
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(actual, expected) << "mixed widths 5/3/1 must match sequential single-token C2 decoding bit for bit";
  }

 protected:
  std::shared_ptr<DeepSeekV41Config> model_config;
  RuntimeConfig runtime_config;
  PipelineConfig pipeline_config;

  std::shared_ptr<BlockAllocatorManager> engine_block_manager;
  std::shared_ptr<BlockAllocatorManager> executor_block_manager;
  std::shared_ptr<BlockAllocatorGroupInterface> engine_block_group;
  std::shared_ptr<BlockAllocatorGroupInterface> executor_block_group;
  std::shared_ptr<Context> context;
  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_;
  std::shared_ptr<PrefixCacheManager> cache_manager;
};

TEST_F(CompressorV41Test, ForwardC1) {
  InitWithRatio(1);
  SetupBf16Config();
  TestCompressorForward();
}

TEST_F(CompressorV41Test, ForwardC2) {
  InitWithRatio(2);
  SetupBf16Config();
  TestCompressorForward();
}

TEST_F(CompressorV41Test, ForwardC2Fp32State) {
  InitWithRatio(2, TYPE_FP32);
  SetupBf16Config();
  TestCompressorForward();
}

TEST_F(CompressorV41Test, DynamicDecodeWidthsMatchSequentialBf16) {
  InitWithRatio(2, TYPE_BF16, 4);
  SetupBf16Config();
  TestDynamicDecode();
}

TEST_F(CompressorV41Test, DynamicDecodeWidthsMatchSequentialFp32) {
  InitWithRatio(2, TYPE_FP32, 4);
  SetupBf16Config();
  TestDynamicDecode();
}

// encoder replay 的核心不变量（I13）在真实 kernel 上验证：fa_cached 以下的 KV 行必须保持原内容，
// fa_cached 及以上的行照常写入。用哨兵字节填充 cache，再对比「过滤」与「不过滤」两次前向。
TEST_F(CompressorV41Test, EncoderReplaySkipsCachedStoreRows) {
  InitWithRatio(1);
  SetupBf16Config();
  SetDevice(0);

  auto base_weight = std::make_shared<CompressorV41Weight>(*model_config, runtime_config, 0, context);
  base_weight->AddCompressorWeights();
  std::shared_ptr<BaseWeight> bs1 = base_weight;
  auto test_model = std::make_shared<CompressorV41TestModel>(runtime_config, 0, context, bs1, block_cache_layout_);

  auto inflight_mgr = std::make_shared<InflightResourceManager>();
  auto slot_res = std::make_shared<CompressorSlotResource>();
  slot_res->Init(runtime_config);
  inflight_mgr->RegisterResource("compressor_slot", slot_res);
  test_model->SetInflightResourceManager(inflight_mgr.get());
  ASSERT_TRUE(ResolveMqaSwaBasePointers(test_model->forwarding_context_.get(), executor_block_manager).OK());

  // The fixture sizes its buffers from runtime_config.max_step_token_num (small), so keep the probe
  // sequence well inside one FA block.
  constexpr int kSeqLen = 32;
  constexpr int kFaCached = 16;
  // V4.1 MLA fp8 存储行 = head_dim(512) 字节；同一 block 内 slot 与 token 位置一一对应。
  const size_t row_bytes = model_config->size_per_head;
  const size_t probe_bytes = static_cast<size_t>(kSeqLen) * row_bytes;

  std::vector<int> input_ids(kSeqLen, 233);
  std::vector<FlexibleCachedCopyTask> flex_tasks;
  EmbeddingSlice slice;
  ForwardRequest forward = MakeRequest(input_ids, flex_tasks, slice);
  slot_res->Alloc(forward.req_id);
  forward.prefix_cache_len = 0;
  forward.kv_cached_token_num = 0;

  void* cache_ptr = forward.kv_cache_ptrs[0];
  ASSERT_NE(cache_ptr, nullptr);
  std::vector<uint8_t> sentinel(probe_bytes, 0xAB);
  std::vector<uint8_t> after(probe_bytes, 0);

  auto count_changed = [](const std::vector<uint8_t>& buf, size_t begin, size_t end) {
    size_t n = 0;
    for (size_t i = begin; i < end; ++i) {
      if (buf[i] != 0xAB) ++n;
    }
    return n;
  };

  // 过滤跑：fa_cached=kFaCached → [0,kFaCached) 不该被写，[kFaCached,kSeqLen) 照常写。
  Memcpy(cache_ptr, sentinel.data(), probe_bytes, MEMCPY_HOST_TO_DEVICE);
  forward.fa_cached_token_num = kFaCached;
  test_model->RunCompressor({forward});
  Memcpy(after.data(), cache_ptr, probe_bytes, MEMCPY_DEVICE_TO_HOST);

  const size_t cached_region_bytes = static_cast<size_t>(kFaCached) * row_bytes;
  EXPECT_EQ(count_changed(after, 0, cached_region_bytes), 0u)
      << "rows below fa_cached must keep their content under encoder replay";
  EXPECT_GT(count_changed(after, cached_region_bytes, probe_bytes), 0u)
      << "rows at/after fa_cached must still be written";

  // 对照跑：fa_cached=0 → [0,kFaCached) 也会被写，证明上面的“未变”来自过滤而不是没写。
  Memcpy(cache_ptr, sentinel.data(), probe_bytes, MEMCPY_HOST_TO_DEVICE);
  forward.fa_cached_token_num = 0;
  test_model->RunCompressor({forward});
  Memcpy(after.data(), cache_ptr, probe_bytes, MEMCPY_DEVICE_TO_HOST);
  EXPECT_GT(count_changed(after, 0, cached_region_bytes), 0u)
      << "control run without fa_cached must write the same rows";
}

}  // namespace ksana_llm
