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
#include "ksana_llm/models_new/common/model_test_helper.h"

using namespace ksana_llm;

class FakeLlamaWeightTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    context_ = std::make_shared<Context>(1, 1);
    // 解析 config.json,初始化 ModelConfig 以及 BlockManager
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../../examples/llama7b/ksana_llm.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();

    std::filesystem::path model_config_path_relate = parent_path / "../../../../tests/tiny_model_configs";
    std::string model_config_path = std::filesystem::absolute(model_config_path_relate).string();

    const auto &env = Singleton<Environment>::GetInstance();
    env->ParseConfig(config_path, model_config_path);
    STATUS_CHECK_FAILURE(env->GetModelConfig("", model_config));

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

    // Pipeline config is set by InitializeBlockManagerConfig()
    env->GetPipelineConfig(pipeline_config_);
  }

  void TearDown() override { delete block_manager; }

 protected:
  ModelConfig model_config;
  PipelineConfig pipeline_config_;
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
    int rounds = 1;
    EventCreate(&start);
    EventCreate(&stop);

    std::shared_ptr<BaseWeight> llama_weight = std::make_shared<FakeLlamaWeight>(model_config, context_, device_id);

    std::shared_ptr<ModelInterface<weight_data_type>> llama = std::make_shared<Llama<weight_data_type>>();

    bool reuse_prefix_config = false;
    std::shared_ptr<FakeModel<weight_data_type>> fake_model = std::make_shared<FakeModel<weight_data_type>>(
        llama, context_, device_id, model_config, pipeline_config_, llama_weight, reuse_prefix_config);

    // ContextDecode
    int hidden_state_len = model_config.head_num * model_config.size_per_head;
    ForwardRequest forward;
    std::vector<int> input_ids = {233, 1681};
    ForwardRequestBuilderForTest request_builder(model_config);
    request_builder.CreateForwardRequest(1, forward, input_ids);

    std::vector<ForwardRequest> forward_reqs = {forward};
    EXPECT_TRUE(fake_model->Forward(forward_reqs).OK());
    std::vector<float> prefill_output_data;
    fake_model->GetOutputToCPU(prefill_output_data);
    EXPECT_EQ(prefill_output_data.size(), input_ids.size() * hidden_state_len);
    KLLM_LOG_DEBUG << "prefill_out_data.size=" << prefill_output_data.size() << ", data= " << prefill_output_data;

    std::vector<ForwardRequest> multi_forward_reqs = {forward, forward};
    EventRecord(start, context_->GetComputeStreams()[device_id]);
    for (int i = 0; i < rounds; ++i) {
      fake_model->Forward(multi_forward_reqs);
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

    // Only test result is in range [0, vocab_size)
    std::vector<int> sampling_result_tokens = {1};
    EXPECT_LE(0, sampling_result_tokens[0]);
    EXPECT_GT(model_config.vocab_size, sampling_result_tokens[0]);
    (*forward_reqs[0].forwarding_tokens).push_back(sampling_result_tokens[0]);
    sampling_result_tokens.clear();
    for (auto &forward_req : forward_reqs) {
      forward_req.infer_stage = InferStage::STATE_DECODE;
      forward_req.kv_cached_token_num = forward_req.forwarding_tokens->size() - 1;
    }
    size_t forwarding_token_num = forward_reqs.size();
    // Decode
    EXPECT_TRUE(fake_model->Forward(forward_reqs).OK());
    std::vector<float> decode_output_data;
    fake_model->GetOutputToCPU(decode_output_data);
    EXPECT_EQ(decode_output_data.size(), forwarding_token_num * hidden_state_len);
    KLLM_LOG_DEBUG << "decode_out_data.size=" << decode_output_data.size() << ", data= " << decode_output_data;

    EventRecord(start, context_->GetComputeStreams()[device_id]);
    for (int i = 0; i < rounds; ++i) {
      fake_model->Forward(multi_forward_reqs);
    }
    EventRecord(stop, context_->GetComputeStreams()[device_id]);
    EventSynchronize(stop);
    EventElapsedTime(&milliseconds, start, stop);
    std::cout << "Decode milliseconds / " << rounds << " is: " << milliseconds / rounds << std::endl;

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
