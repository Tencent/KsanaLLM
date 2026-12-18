/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <stdlib.h>
#include <filesystem>

#include "cache_manager/default_cache_manager.h"
#include "cache_manager/prefix_cache_manager.h"
#include "configure/json_config_utils.h"
#include "configure/schedule_config_parser.h"
#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"
#include "model_loader/weight_loader/model_weight_loader.h"
#include "models/qwen/qwen_model.h"
#include "runtime/hidden_unit_buffer.h"
#include "samplers/sampler.h"
#include "test.h"
#include "tests/test_weight_loader_helper.h"
#include "utils/attention_backend/attention_backend_manager.h"
#include "utils/memory_allocator.h"
#include "utils/singleton.h"

using namespace ksana_llm;

class QwenTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    std::string model_path = "/model/qwen3-hf/Qwen3-0.6B-19141";
    std::string yaml_path = "../../../examples/llama7b/ksana_llm.yaml";

    const char *skip_env = std::getenv("SKIP_TEST_IF_MODEL_NOT_FOUND");
    if (skip_env != nullptr && std::string(skip_env) == "1" && !std::filesystem::exists(model_path)) {
      GTEST_SKIP() << "Model path " << model_path << " not found, skipping test.";
    }

    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / yaml_path;
    std::string config_path = std::filesystem::absolute(config_path_relate).string();

    AttentionBackendManager::GetInstance()->Initialize();
    const auto &env = Singleton<Environment>::GetInstance();
    context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(1, 1, 1, env));
    context->global->InitDistributedConfig();

    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context->device = std::make_shared<DeviceContext>(1);
    context->device->ext->InitNcclParam(nccl_uid);

    env->ParseConfig(config_path, model_path);
    env->UpdateModelConfig();
    model_config = env->GetBaseModelConfig();
    InitPipelineConfigForTest(env, *model_config);

    block_cache_layout_ = GetTestModelCacheLayout(env);
    env->InitializeBlockManagerConfig(block_cache_layout_);

    BlockManagerConfig block_manager_config;
    env->GetBlockManagerConfig(block_manager_config);
    KLLM_LOG_DEBUG << fmt::format("block_size {}", block_manager_config.device_allocator_config.block_size);

    block_manager_config.device_allocator_config.blocks_num = 10;  // This test just need a few blocks;
    block_manager_config.host_allocator_config.blocks_num = block_manager_config.device_allocator_config.blocks_num;

    env->GetRuntimeConfig(runtime_config);
    const std::string test_name = testing::UnitTest::GetInstance()->current_test_info()->name();
    if (test_name.find("ForwardBF16WithBatchSharedTest") != std::string::npos) {
      runtime_config.enable_batch_shared = true;
    }

    env->GetPipelineConfig(pipeline_config);

    BlockAllocatorGroupConfig group_0_config;
    group_0_config.devices = {0};
    group_0_config.device_block_num = block_manager_config.device_allocator_config.blocks_num;
    group_0_config.host_block_num = block_manager_config.host_allocator_config.blocks_num;
    group_0_config.block_size = block_manager_config.device_allocator_config.block_size;

    BlockAllocatorManagerConfig block_allocator_manager_config;
    block_allocator_manager_config[0] = group_0_config;

    std::shared_ptr<MemoryAllocatorInterface> memory_allocator_ = std::make_shared<MemoryAllocator>();
    engine_block_manager =
        std::make_shared<BlockAllocatorManager>(true, block_allocator_manager_config, memory_allocator_, context);
    engine_block_group = engine_block_manager->GetBlockAllocatorGroup(0);
    executor_block_manager =
        std::make_shared<BlockAllocatorManager>(false, block_allocator_manager_config, memory_allocator_, context);
    executor_block_group = executor_block_manager->GetBlockAllocatorGroup(0);

    cache_manager_config.block_token_num = block_manager_config.device_allocator_config.block_token_num;
    cache_manager_config.tensor_para_size = 1;
    cache_manager_config.enable_prefix_caching = false;
    cache_manager = std::make_shared<DefaultPrefixCacheManager>(cache_manager_config, engine_block_group);

    hidden_unit_buffer_helper = std::make_shared<HiddenUnitBufferHelper>(env);
    hidden_unit = hidden_unit_buffer_helper->CreateDeviceBuffer();
  }

  void TearDown() override {}

 protected:
  std::shared_ptr<BaseModelConfig> model_config;
  RuntimeConfig runtime_config;
  PipelineConfig pipeline_config;
  std::shared_ptr<BlockAllocatorManager> engine_block_manager;
  std::shared_ptr<BlockAllocatorManager> executor_block_manager;
  std::shared_ptr<BlockAllocatorGroupInterface> engine_block_group;
  std::shared_ptr<BlockAllocatorGroupInterface> executor_block_group;
  std::shared_ptr<Context> context{nullptr};
  std::shared_ptr<HiddenUnitBufferHelper> hidden_unit_buffer_helper = nullptr;
  HiddenUnitDeviceBuffer *hidden_unit = nullptr;

  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_ = nullptr;

  CacheManagerConfig cache_manager_config;
  std::shared_ptr<CacheManagerInterface> cache_manager = nullptr;

  void TestQwenForward() {
    int device_id = 0;
    SetDevice(device_id);
    std::filesystem::path model_path(model_config->path);
    if (!std::filesystem::exists(model_path)) {
      KLLM_LOG_ERROR << fmt::format("The given model path {} does not exist.", model_config->path);
      EXPECT_TRUE(std::filesystem::exists(model_path));
    }
    Event start;
    Event stop;
    float milliseconds = 0;
    int rounds = 10;
    EventCreate(&start);
    EventCreate(&stop);

    auto qwen_weight = LoadTestWeights(*model_config, runtime_config, context);
    std::shared_ptr<QwenModel> qwen =
        std::make_shared<QwenModel>(runtime_config, device_id, context, qwen_weight, block_cache_layout_);

    // ContextDecode
    auto forward = std::make_unique<ForwardRequest>();
    std::vector<int> input_ids = {233, 1203};
    forward->block_allocator_manager = executor_block_manager;
    forward->forwarding_tokens = std::make_shared<std::vector<int>>(input_ids);
    std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks;
    forward->flexible_cached_copy_tasks = &flexible_cached_copy_tasks;
    // forward->logits_offset = 0;
    std::vector<int> input_refit_pos;
    std::vector<std::vector<float>> input_refit_embedding;
    EmbeddingSlice embedding_slice;
    embedding_slice.pos = input_refit_pos;
    embedding_slice.embeddings = input_refit_embedding;
    forward->input_refit_embedding = &embedding_slice;

    std::vector<int> block_ids;
    int use_block_num = (input_ids.size() + runtime_config.attn_backend_config.block_token_num - 1) /
                        runtime_config.attn_backend_config.block_token_num;
    engine_block_group->GetDeviceBlockAllocator(0)->AllocateBlocks(use_block_num, block_ids);
    executor_block_group->GetDeviceBlockAllocator(0)->GetBlockPtrs(block_ids, forward->kv_cache_ptrs);

    forward->atb_kv_cache_base_blk_ids.clear();
    BuildFlatKVCacheBlockIds(GetTotalLayerNum(*model_config, pipeline_config), block_ids,
                             forward->atb_kv_cache_base_blk_ids, executor_block_group->GetDeviceBlockAllocator(0));
    // AppendFlatKVCacheBlkIds(model_config.num_layer, {block_ids}, forward->atb_kv_cache_base_blk_ids, cache_manager);
    for (int block_idx = 0; block_idx < use_block_num; block_idx++) {
      Memset(forward->kv_cache_ptrs[block_idx], 0, runtime_config.attn_backend_config.block_size);
      KLLM_LOG_DEBUG << fmt::format(
          "kv_cache_ptrs {} end {}", forward->kv_cache_ptrs[block_idx],
          forward->kv_cache_ptrs[block_idx] + (runtime_config.attn_backend_config.block_size));
    }

    auto decode_forward = std::make_unique<ForwardRequest>(*forward);
    std::vector<int> decode_ids = input_ids;
    decode_forward->block_allocator_manager = executor_block_manager;
    decode_forward->forwarding_tokens = std::make_shared<std::vector<int>>(decode_ids);
    decode_forward->infer_stage = InferStage::kDecode;
    decode_forward->kv_cached_token_num = decode_forward->forwarding_tokens->size() - 1;
    std::vector<ForwardRequest> forward_reqs = {*forward, *decode_forward};
    EXPECT_TRUE(qwen->Forward(qwen_weight, forward_reqs, hidden_unit, RunMode::kMain).OK());
    StreamSynchronize(context->device->GetPrimaryComputeStream());

    auto forward_1 = std::make_unique<ForwardRequest>(*forward);
    auto forward_2 = std::make_unique<ForwardRequest>(*forward);
    std::vector<ForwardRequest> multi_forward_reqs = {*forward_1, *forward_2};
    // warmup
    for (int i = 0; i < rounds; ++i) {
      qwen->Forward(qwen_weight, multi_forward_reqs, hidden_unit, RunMode::kMain);
      StreamSynchronize(context->device->GetPrimaryComputeStream());
    }
    // test performance
    EventRecord(start, context->device->GetPrimaryComputeStream());
    for (int i = 0; i < rounds; ++i) {
      qwen->Forward(qwen_weight, multi_forward_reqs, hidden_unit, RunMode::kMain);
      StreamSynchronize(context->device->GetPrimaryComputeStream());
    }
    EventRecord(stop, context->device->GetPrimaryComputeStream());
    EventSynchronize(stop);
    EventElapsedTime(&milliseconds, start, stop);
    std::cout << "ContextDecode milliseconds / " << rounds << " is: " << milliseconds / rounds << std::endl;

#ifdef ENABLE_CUDA
    EXPECT_TRUE((milliseconds / rounds) < 10);
#else
    // NOTE(karlluo): ACL inference is slower than CUDA
    EXPECT_TRUE((milliseconds / rounds) < 300) << "milliseconds / " << rounds << " is: " << milliseconds / rounds;
#endif

    // Sampling
    SamplingRequest sample_req;
    NgramDict ngram_dict;
    auto logprobs = std::make_shared<std::vector<std::vector<std::pair<int, float>>>>();
    std::vector<float> prompt_probs;
    std::vector<int> generated_tokens0, generated_tokens1;
    auto request_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    sample_req.input_tokens = std::make_shared<std::vector<int>>(input_ids);
    sample_req.sampling_token_num = 1;
    sample_req.logits_offset = forward_reqs[0].logits_offset;
    sample_req.sampling_result_tokens = &generated_tokens0;
    sample_req.logprobs = logprobs;
    sample_req.ngram_dict = &ngram_dict;
    sample_req.logits_buf = qwen->GetLogitsPtr();
    SamplingConfig sample_config;
    sample_config.num_beams = 1;
    sample_config.topk = 1;
    sample_config.topp = 0;
    sample_config.temperature = 0;
    sample_config.repetition_penalty = 1;
    sample_config.no_repeat_ngram_size = 0;
    sample_config.encoder_no_repeat_ngram_size = 0;
    sample_req.sampling_config = &sample_config;
    sample_req.request_target = request_target;

    SamplingRequest decode_sample_req = sample_req;
    decode_sample_req.sampling_result_tokens = &generated_tokens1;
    decode_sample_req.logits_offset = forward_reqs[1].logits_offset;
    decode_sample_req.logits_buf = qwen->GetLogitsPtr();

    BatchSchedulerConfig batch_scheduler_config;
    Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config);

    std::vector<SamplingRequest> sample_reqs = {sample_req, decode_sample_req};
    std::shared_ptr<Sampler> sampler = std::make_shared<Sampler>(batch_scheduler_config, device_id, context);
    sampler->Sampling(sample_reqs, context->device->GetPrimaryComputeStream());
    std::cout << fmt::format("generated_tokens0: {}, generated_tokens1: {}", generated_tokens0[0], generated_tokens1[0])
              << std::endl;
    EXPECT_EQ(198, generated_tokens0[0]);
    EXPECT_EQ(198, generated_tokens1[0]);

    // Decode
    (*forward_reqs[0].forwarding_tokens).emplace_back(generated_tokens0[0]);
    (*forward_reqs[1].forwarding_tokens).emplace_back(generated_tokens1[0]);
    generated_tokens0.clear();
    generated_tokens1.clear();
    for (auto &forward_req : forward_reqs) {
      forward_req.infer_stage = InferStage::kDecode;
      forward_req.kv_cached_token_num = forward_req.forwarding_tokens->size() - 1;
    }
    EXPECT_TRUE(qwen->Forward(qwen_weight, forward_reqs, hidden_unit, RunMode::kMain).OK());
    sampler->Sampling(sample_reqs, context->device->GetPrimaryComputeStream());
    std::cout << fmt::format("generated_tokens0: {}, generated_tokens1: {}", generated_tokens0[0], generated_tokens1[0])
              << std::endl;
    EXPECT_EQ(262, generated_tokens0[0]);
    EXPECT_EQ(262, generated_tokens1[0]);

    (*forward_reqs[0].forwarding_tokens).emplace_back(generated_tokens0[0]);
    (*forward_reqs[1].forwarding_tokens).emplace_back(generated_tokens1[0]);
    generated_tokens0.clear();
    generated_tokens1.clear();
    for (auto &forward_req : forward_reqs) {
      forward_req.kv_cached_token_num = forward_req.forwarding_tokens->size() - 1;
    }

#ifdef ENABLE_CUDA
    EXPECT_TRUE(qwen->Forward(qwen_weight, forward_reqs, hidden_unit, RunMode::kMain).OK());
    sampler->Sampling(sample_reqs, context->device->GetPrimaryComputeStream());
    std::cout << fmt::format("generated_tokens0: {}, generated_tokens1: {}", generated_tokens0[0], generated_tokens1[0])
              << std::endl;
    EXPECT_EQ(366, generated_tokens0[0]);
    EXPECT_EQ(366, generated_tokens1[0]);
    (*forward_reqs[0].forwarding_tokens).emplace_back(generated_tokens0[0]);
    (*forward_reqs[1].forwarding_tokens).emplace_back(generated_tokens1[0]);
    generated_tokens0.clear();
    generated_tokens1.clear();
#endif

    EventRecord(start, context->device->GetPrimaryComputeStream());
    for (auto &forward_req : multi_forward_reqs) {
      forward_req.infer_stage = InferStage::kDecode;
      forward_req.kv_cached_token_num = forward_req.forwarding_tokens->size() - 1;
    }
    for (int i = 0; i < rounds; ++i) {
      qwen->Forward(qwen_weight, multi_forward_reqs, hidden_unit, RunMode::kMain);
    }
    EventRecord(stop, context->device->GetPrimaryComputeStream());
    EventSynchronize(stop);
    EventElapsedTime(&milliseconds, start, stop);
    std::cout << "Decode milliseconds / " << rounds << " is: " << milliseconds / rounds << std::endl;

    qwen.reset();
    qwen_weight.reset();

    StreamSynchronize(context->device->GetMemoryManageStream());
    EventDestroy(stop);
    EventDestroy(start);
    DeviceSynchronize();
  }

  void TestQwenForwardWithBatchShared() {
    int device_id = 0;
    SetDevice(device_id);

    auto qwen_weight = LoadTestWeights(*model_config, runtime_config, context);
    std::shared_ptr<QwenModel> qwen =
        std::make_shared<QwenModel>(runtime_config, device_id, context, qwen_weight, block_cache_layout_);

    const std::vector<int> input_ids_0 = {233, 1203, 5};
    const std::vector<int> input_ids_1 = {233, 1203, 9};
    const std::vector<int64_t> empty_shared;
    const std::vector<int64_t> shared_with_req0 = {0, 0};

    SamplingConfig sample_config;
    sample_config.num_beams = 1;
    sample_config.topk = 1;
    sample_config.topp = 0;
    sample_config.temperature = 0;
    sample_config.repetition_penalty = 1;
    sample_config.no_repeat_ngram_size = 0;
    sample_config.encoder_no_repeat_ngram_size = 0;

    BatchSchedulerConfig batch_scheduler_config;
    Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config);
    std::shared_ptr<Sampler> sampler = std::make_shared<Sampler>(batch_scheduler_config, device_id, context);

    auto RunOnce = [&](bool with_shared) -> int {
      auto forward_0 = std::make_unique<ForwardRequest>();
      auto forward_1 = std::make_unique<ForwardRequest>();
      forward_0->req_id = 0;
      forward_1->req_id = 1;
      forward_0->infer_stage = InferStage::kContext;
      forward_1->infer_stage = InferStage::kContext;
      forward_0->block_allocator_manager = executor_block_manager;
      forward_1->block_allocator_manager = executor_block_manager;
      forward_0->forwarding_tokens = std::make_shared<std::vector<int>>(input_ids_0);
      forward_1->forwarding_tokens = std::make_shared<std::vector<int>>(input_ids_1);

      std::vector<FlexibleCachedCopyTask> flex_0, flex_1;
      forward_0->flexible_cached_copy_tasks = &flex_0;
      forward_1->flexible_cached_copy_tasks = &flex_1;

      std::vector<int> refit_pos_0, refit_pos_1;
      std::vector<std::vector<float>> refit_emb_0, refit_emb_1;
      EmbeddingSlice slice_0, slice_1;
      slice_0.pos = refit_pos_0;
      slice_0.embeddings = refit_emb_0;
      slice_1.pos = refit_pos_1;
      slice_1.embeddings = refit_emb_1;
      forward_0->input_refit_embedding = &slice_0;
      forward_1->input_refit_embedding = &slice_1;

      if (with_shared) {
        forward_0->shared_req_ids = &empty_shared;
        forward_1->shared_req_ids = &shared_with_req0;
      }

      auto Allocate = [&](ForwardRequest *req, const std::vector<int> &tokens) {
        std::vector<int> block_ids;
        int use_block_num = static_cast<int>((tokens.size() + runtime_config.attn_backend_config.block_token_num - 1) /
                                             runtime_config.attn_backend_config.block_token_num);
        if (use_block_num == 0) use_block_num = 1;
        engine_block_group->GetDeviceBlockAllocator(0)->AllocateBlocks(use_block_num, block_ids);
        executor_block_group->GetDeviceBlockAllocator(0)->GetBlockPtrs(block_ids, req->kv_cache_ptrs);
        req->atb_kv_cache_base_blk_ids.clear();
        BuildFlatKVCacheBlockIds(GetTotalLayerNum(*model_config, pipeline_config), block_ids,
                                 req->atb_kv_cache_base_blk_ids, executor_block_group->GetDeviceBlockAllocator(0));
        for (int block_idx = 0; block_idx < use_block_num; ++block_idx) {
          Memset(req->kv_cache_ptrs[block_idx], 0, runtime_config.attn_backend_config.block_size);
        }
      };
      Allocate(forward_0.get(), input_ids_0);
      Allocate(forward_1.get(), input_ids_1);

      std::vector<ForwardRequest> forward_reqs = {*forward_0, *forward_1};
      EXPECT_TRUE(qwen->Forward(qwen_weight, forward_reqs, hidden_unit, RunMode::kMain).OK());
      StreamSynchronize(context->device->GetPrimaryComputeStream());

      auto logprobs = std::make_shared<std::vector<std::vector<std::pair<int, float>>>>();
      auto request_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
      NgramDict ngram_dict;
      std::vector<int> generated_tokens;

      SamplingRequest sample_req;
      sample_req.input_tokens = std::make_shared<std::vector<int>>(input_ids_0);
      sample_req.sampling_token_num = 1;
      sample_req.logits_offset = forward_reqs[0].logits_offset;
      sample_req.sampling_result_tokens = &generated_tokens;
      sample_req.logprobs = logprobs;
      sample_req.ngram_dict = &ngram_dict;
      sample_req.logits_buf = qwen->GetLogitsPtr();
      sample_req.sampling_config = &sample_config;
      sample_req.request_target = request_target;

      std::vector<SamplingRequest> sample_reqs = {sample_req};
      sampler->Sampling(sample_reqs, context->device->GetPrimaryComputeStream());
      StreamSynchronize(context->device->GetPrimaryComputeStream());
      EXPECT_FALSE(generated_tokens.empty());
      return generated_tokens[0];
    };

    // gather/restore is an exact K/V copy, so req0's greedy token must match whether the
    // batch declares a shared prefix (on) or not (off). shared_req_ids is injected here
    // because model->Forward bypasses the scheduler that normally populates it.
    const int token_on = RunOnce(true);
    const int token_off = RunOnce(false);
    EXPECT_EQ(token_on, token_off);

    qwen.reset();
    qwen_weight.reset();
    StreamSynchronize(context->device->GetMemoryManageStream());
    DeviceSynchronize();
  }
};

TEST_F(QwenTest, QwenForwardTest) {
#ifdef ENABLE_CUDA
  TestQwenForward();
#endif
}

TEST_F(QwenTest, ForwardBF16WithBatchSharedTest) {
#ifdef ENABLE_CUDA
  model_config->quant = nullptr;
  model_config->weight_data_type = TYPE_BF16;
  runtime_config.inter_data_type = model_config->weight_data_type;
  std::cout << "Test BF16 weight_data_type forward with batch shared." << std::endl;
  TestQwenForwardWithBatchShared();
#endif
}

// Loud-failure guard: kNextN on a target without an EAGLE3 draft (Qwen has no native NextN/MTP layers)
// must fail before touching any model state.
TEST_F(QwenTest, LayerForwardRejectsDraftlessNextN) {
#ifdef ENABLE_CUDA
  SetDevice(0);
  ASSERT_EQ(runtime_config.eagle3_step_num, 0u);
  auto qwen_weight = LoadTestWeights(*model_config, runtime_config, context);
  auto qwen = std::make_shared<QwenModel>(runtime_config, /*rank=*/0, context, qwen_weight, block_cache_layout_);
  ASSERT_NE(qwen->forwarding_context_, nullptr);
  // ForwardingContext::Init always allocates the main ModelInput slot, so the forward may rely on it.
  ASSERT_NE(qwen->forwarding_context_->GetModelInput(), nullptr);

  const Status no_draft = qwen->LayerForward(*qwen->forwarding_context_, RunMode::kNextN);
  EXPECT_FALSE(no_draft.OK());
  EXPECT_EQ(no_draft.GetCode(), RET_INVALID_ARGUMENT);

  qwen.reset();
  qwen_weight.reset();
  StreamSynchronize(context->device->GetMemoryManageStream());
  DeviceSynchronize();
#endif
}
