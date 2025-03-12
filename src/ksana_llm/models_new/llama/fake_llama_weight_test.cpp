/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <stdlib.h>
#include <filesystem>

#include "ksana_llm/block_manager/block_manager.h"
#include "ksana_llm/models_new/llama/new_llama_model.h"
#include "ksana_llm/samplers/sampler.h"
#include "ksana_llm/utils/calc_intvec_hash.h"
#include "ksana_llm/utils/get_custom_weight_name.h"
#include "ksana_llm/utils/search_path.h"
#include "ksana_llm/utils/singleton.h"
#include "tests/test.h"

#include "ksana_llm/models/base/fake_weight_for_test.h"

using namespace ksana_llm;

class FakeLlamaWeightTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>(1, 1);
    // 解析 config.json,初始化 ModelConfig 以及 BlockManager
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../../examples/llama7b/ksana_llm.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();

    const auto &env = Singleton<Environment>::GetInstance();
    env->ParseConfig(config_path);
    env->GetModelConfig("", model_config);

    BlockManagerConfig block_manager_config;
    env->InitializeBlockManagerConfig();
    env->GetBlockManagerConfig(block_manager_config);
    KLLM_LOG_INFO << fmt::format("block_size {}", block_manager_config.device_allocator_config.block_size);
    block_manager_config.device_allocator_config.blocks_num = 10;  // This test just need a few blocks;
    block_manager_config.host_allocator_config.blocks_num = block_manager_config.device_allocator_config.blocks_num;
    block_manager = new BlockManager(block_manager_config, context_);
    block_manager->PreAllocateBlocks();
    SetBlockManager(block_manager);
    KLLM_LOG_INFO << "BlockManager Init finished";

    nlohmann::json config_json = nlohmann::json::parse("{}");
    PrepareCommonModelAttributes(config_json, model_config);
    model_config.tensor_para_size = 1;
  }

  void TearDown() override { delete block_manager; }

 protected:
  ModelConfig model_config;
  BlockManager *block_manager = nullptr;

  std::shared_ptr<Context> context_{nullptr};

  /*
   * This function tests forward funtion works with fake weight.
   * It can be a demo for performance test with fake weight.
   */
  template <typename weight_data_type>
  void TestNewLlamaForward() {
    int device_id = 0;
    SetDevice(device_id);
#ifdef ENABLE_FP8
    if (model_config.quant_config.method == QUANT_FP8_E4M3 && !context_->IsGemmFp8Supported()) {
      std::cout << "Cublas is insufficient to support FP8, skip test." << std::endl;
      return;
    }
#endif

    Event start;
    Event stop;
    float milliseconds = 0;
    int rounds = 10;
    EventCreate(&start);
    EventCreate(&stop);

    std::shared_ptr<BaseWeight> llama_weight = std::make_shared<FakeLlamaWeight>(model_config, context_, device_id);

    std::shared_ptr<NewLlamaModel<weight_data_type>> llama =
        std::make_shared<NewLlamaModel<weight_data_type>>(model_config, 0, context_, llama_weight);

    // Weight Name Check
    // right weight name
    std::string weight_name = "lm_head.weight";
    Tensor lm_head = llama_weight->GetModelWeights(weight_name);
    EXPECT_EQ(lm_head.device, MEMORY_DEVICE);
#ifdef ENABLE_CUDA
    // TODO(karlluo): GPU weight load implement without trans is inefficient, karl will enhance it someday.
    EXPECT_EQ(lm_head.shape, std::vector<size_t>({4096, 32000}));
#endif

    // wrong weight name
    weight_name = "wrong_name";
    Tensor wrong_tensor = llama_weight->GetModelWeights(weight_name);
    EXPECT_EQ(wrong_tensor.device, MEMORY_HOST);
    EXPECT_TRUE(wrong_tensor.shape.empty());

    SamplingConfig sampling_config;

    // ContextDecode
    ForwardRequest forward;
    std::vector<int> input_ids = {233, 1681};
    forward.forwarding_tokens = &input_ids;
    forward.sampling_config = &sampling_config;
    forward.draft_token_num = 0;
    std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks;
    forward.flexible_cached_copy_tasks = &flexible_cached_copy_tasks;
    forward.logits_buf.resize(1);
    forward.logits_buf[0] = llama->GetLogitsPtr();
    forward.logits_offset = 0;
    std::vector<int> input_refit_pos;
    std::vector<std::vector<float>> input_refit_embedding;
    EmbeddingSlice embedding_slice;
    embedding_slice.pos = input_refit_pos;
    embedding_slice.embeddings = input_refit_embedding;
    forward.input_refit_embedding = &embedding_slice;
    std::vector<int> block_ids;
    GetBlockManager()->AllocateBlocks(1, block_ids);
    forward.kv_cache_ptrs.resize(1);
    GetBlockManager()->GetBlockPtrs(block_ids, forward.kv_cache_ptrs[0]);
#if defined(ENABLE_ACL) || defined(ENABLE_FLASH_ATTN_WITH_CACHE)
    // for rank_0
    forward.atb_kv_cache_base_blk_ids.clear();
    forward.atb_kv_cache_base_blk_ids.resize(1);
    // prepare base block ids in rank_0
    int32_t origin_block_id =
        (uintptr_t(forward.kv_cache_ptrs[0][0]) - uintptr_t(GetBlockManager()->GetBlockBasePtr())) /
        (2 * model_config.num_layer * model_config.block_token_num * model_config.head_num *
         model_config.size_per_head) /
        GetTypeSize(block_manager->GetBlockManagerConfig().device_allocator_config.kv_cache_dtype);
    forward.atb_kv_cache_base_blk_ids[0].push_back(
        {static_cast<int32_t>(origin_block_id * 2 * model_config.num_layer)});
#endif
    Memset(forward.kv_cache_ptrs[0][0], 0, GetBlockManager()->GetBlockSize());
    KLLM_LOG_DEBUG << fmt::format("kv_cache_ptrs {} end {}", forward.kv_cache_ptrs[0][0],
                                  forward.kv_cache_ptrs[0][0] + (GetBlockManager()->GetBlockSize()));
    std::vector<ForwardRequest> forward_reqs = {forward};
    EXPECT_TRUE(llama->Forward(llama_weight, forward_reqs, false).OK());

    std::vector<ForwardRequest> multi_forward_reqs = {forward, forward};
    EventRecord(start, context_->GetComputeStreams()[device_id]);
    for (int i = 0; i < rounds; ++i) {
      llama->Forward(llama_weight, multi_forward_reqs, false);
    }
    EventRecord(stop, context_->GetComputeStreams()[device_id]);
    EventSynchronize(stop);
    EventElapsedTime(&milliseconds, start, stop);
    std::cout << "ContextDecode milliseconds / " << rounds << " is: " << milliseconds / rounds << std::endl;

#ifdef ENABLE_CUDA
    EXPECT_TRUE((milliseconds / rounds) < 35);
#else
    // NOTE(karlluo): ACL inference is slower than CUDA
    EXPECT_TRUE((milliseconds / rounds) < 300) << "milliseconds / " << rounds << " is: " << milliseconds / rounds;
#endif

    // Sampling
    SamplingRequest sample_req;
    NgramDict ngram_dict;
    std::vector<std::vector<std::pair<int, float>>> logprobs;
    std::vector<float> prompt_probs;
    std::vector<int> sampling_result_tokens;
    sample_req.input_tokens = &input_ids;
    sample_req.logits_offset = forward_reqs[0].logits_offset;
    sample_req.sampling_token_num = 1;
    sample_req.sampling_result_tokens = &sampling_result_tokens;
    sample_req.logprobs = &logprobs;
    sample_req.ngram_dict = &ngram_dict;
    sample_req.logits_buf = forward_reqs[0].logits_buf;
    sample_req.model_config = &model_config;
    sample_req.sampling_config = &sampling_config;
    BatchSchedulerConfig batch_scheduler_config;
    Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config);

    std::vector<SamplingRequest> sample_reqs = {sample_req};
    std::shared_ptr<Sampler> sampler = std::make_shared<Sampler>(batch_scheduler_config, device_id, context_);
    sampler->Sampling(sample_reqs, context_->GetComputeStreams()[device_id]);
    // Only test result is in range [0, vocab_size)
    EXPECT_LE(0, sampling_result_tokens[0]);
    EXPECT_GT(model_config.vocab_size, sampling_result_tokens[0]);
    (*forward_reqs[0].forwarding_tokens).push_back(sampling_result_tokens[0]);
    sampling_result_tokens.clear();
    for (auto &forward_req : forward_reqs) {
      forward_req.infer_stage = InferStage::STATE_DECODE;
      forward_req.kv_cached_token_num = forward_req.forwarding_tokens->size() - 1;
    }
    // Decode
    EXPECT_TRUE(llama->Forward(llama_weight, forward_reqs, false).OK());
    sampler->Sampling(sample_reqs, context_->GetComputeStreams()[device_id]);
    // Only test result is in range [0, vocab_size)
    EXPECT_LE(0, sampling_result_tokens[0]);
    EXPECT_GT(model_config.vocab_size, sampling_result_tokens[0]);
    (*forward_reqs[0].forwarding_tokens).push_back(sampling_result_tokens[0]);
    sampling_result_tokens.clear();
    for (auto &forward_req : forward_reqs) {
      forward_req.kv_cached_token_num = forward_req.forwarding_tokens->size() - 1;
    }

#ifdef ENABLE_CUDA
    EXPECT_TRUE(llama->Forward(llama_weight, forward_reqs, false).OK());
    sampler->Sampling(sample_reqs, context_->GetComputeStreams()[device_id]);
    // Only test result is in range [0, vocab_size)
    EXPECT_LE(0, sampling_result_tokens[0]);
    EXPECT_GT(model_config.vocab_size, sampling_result_tokens[0]);
    (*forward_reqs[0].forwarding_tokens).push_back(sampling_result_tokens[0]);
    sampling_result_tokens.clear();
#endif

    EventRecord(start, context_->GetComputeStreams()[device_id]);
    for (auto &forward_req : multi_forward_reqs) {
      forward_req.infer_stage = InferStage::STATE_DECODE;
      forward_req.kv_cached_token_num = forward_req.forwarding_tokens->size() - 1;
    }
    for (int i = 0; i < rounds; ++i) {
      llama->Forward(llama_weight, multi_forward_reqs, false);
    }
    EventRecord(stop, context_->GetComputeStreams()[device_id]);
    EventSynchronize(stop);
    EventElapsedTime(&milliseconds, start, stop);
    std::cout << "Decode milliseconds / " << rounds << " is: " << milliseconds / rounds << std::endl;

#ifdef ENABLE_CUDA
    // This maybe cost more than 30 seconds.
    EXPECT_TRUE((milliseconds / rounds) < 60);

    // Test logits_custom_length
    std::vector<int> prompt_probs_input_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    forward.forwarding_tokens = &prompt_probs_input_tokens;
    forward.logits_custom_length = 5;
    forward.sampling_token_num = forward.logits_custom_length;
    std::map<std::string, ksana_llm::TargetDescribe> request_target;
    ksana_llm::TargetDescribe target_describe;
    target_describe.slice_pos.push_back({0, 4});
    request_target["logits"] = target_describe;
    forward.request_target = &request_target;
    std::vector<ForwardRequest> prompt_probs_forward_reqs = {forward, forward};
    ModelInput model_input(model_config, 0, context_);
    model_input.ParseFromRequests(prompt_probs_forward_reqs);
    EXPECT_TRUE(model_input.use_logits_custom_length);
    std::vector<uint64_t> result(model_input.logits_idx_uint64_tensor.GetElementNumber());
    std::vector<uint64_t> dst = {0, 1, 2, 3, 4, 9, 10, 11, 12, 13};
    Memcpy(result.data(), model_input.logits_idx_uint64_tensor.GetPtr<void>(), result.size() * sizeof(uint64_t),
           MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(dst.size(), result.size());
    for (size_t i = 0; i < result.size(); i++) {
      EXPECT_EQ(result[i], dst[i]);
    }
    EXPECT_TRUE(model_input.use_logits_custom_length);
    EXPECT_TRUE(llama->Forward(llama_weight, prompt_probs_forward_reqs, false).OK());
#else
    // NOTE(karlluo): ACL inference is slower than CUDA
    EXPECT_TRUE((milliseconds / rounds) < 300) << "milliseconds / " << rounds << " is: " << milliseconds / rounds;
#endif

    llama.reset();
    llama_weight.reset();

    StreamSynchronize(context_->GetMemoryManageStreams()[device_id]);
    EventDestroy(stop);
    EventDestroy(start);
    DeviceSynchronize();
  }
};

TEST_F(FakeLlamaWeightTest, ForwardTest) {
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
  // fp16 forward
  model_config.is_quant = false;
  model_config.weight_data_type = TYPE_FP16;
  model_config.quant_config.method = QUANT_NONE;
  KLLM_LOG_INFO << "Test TYPE_FP16 weight_data_type forward.";
  TestNewLlamaForward<float16>();
#ifdef ENABLE_FP8
  // fp8 forward
  model_config.is_quant = true;
  model_config.quant_config.method = QUANT_FP8_E4M3;
  model_config.quant_config.is_checkpoint_fp8_serialized = false;
  KLLM_LOG_INFO << "Test TYPE_FP16 weight_data_type with QUANT_FP8_E4M3 forward";
  TestNewLlamaForward<float16>();
#endif

#ifdef ENABLE_CUDA
#  ifdef ENABLE_BFLOAT16
  model_config.is_quant = false;
  model_config.weight_data_type = TYPE_BF16;
  model_config.quant_config.method = QUANT_NONE;
  KLLM_LOG_INFO << "Test TYPE_BF16 weight_data_type forward.";
  TestNewLlamaForward<bfloat16>();
#    ifdef ENABLE_FP8
  // fp8 forward
  model_config.is_quant = true;
  model_config.quant_config.method = QUANT_FP8_E4M3;
  model_config.quant_config.is_checkpoint_fp8_serialized = false;
  KLLM_LOG_INFO << "Test TYPE_BF16 weight_data_type with QUANT_FP8_E4M3 forward";
  TestNewLlamaForward<bfloat16>();
#    endif
#  endif
#endif
}
