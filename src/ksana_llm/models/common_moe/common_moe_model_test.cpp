/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <stdlib.h>
#include <filesystem>

#include "ksana_llm/block_manager/block_manager.h"
#include "ksana_llm/data_hub/data_hub.h"
#include "ksana_llm/models/common_moe/common_moe_model.h"
#include "ksana_llm/models/common_moe/common_moe_weight.h"
#include "ksana_llm/samplers/sampler.h"
#include "ksana_llm/utils/calc_intvec_hash.h"
#include "ksana_llm/utils/get_custom_weight_name.h"
#include "ksana_llm/utils/search_path.h"
#include "ksana_llm/utils/singleton.h"
#include "tests/test.h"

using namespace ksana_llm;

template <typename T>
class __attribute__((visibility("hidden"))) CommonMoeTestModel : public CommonMoeModel<T> {
 public:
  using CommonModel<T>::context_;
  using CommonModel<T>::rank_;

  using CommonModel<T>::model_config_;
  using CommonModel<T>::silu_mul_layer_;
  using CommonModel<T>::model_output_;
  using CommonModel<T>::model_communicator_;

  using CommonModel<T>::matmul_layer_factory_;

  using CommonModel<T>::hidden_buffer_0_;
  using CommonModel<T>::hidden_buffer_1_;
  using CommonModel<T>::gated_buffer_;
  using CommonModel<T>::reduce_buffer_;
  using CommonModel<T>::pipeline_config_;

  using CommonModel<T>::model_input_;
  using CommonModel<T>::forward_shape_;

  using CommonMoeModel<T>::moe_buffer_;
  using CommonModel<T>::add_layer_;
  using CommonModel<T>::cast_layer_;
  using CommonMoeModel<T>::moe_layer_;
  using CommonMoeModel<T>::expert_gating_layer_;

  CommonMoeTestModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                     std::shared_ptr<BaseWeight> base_weight)
      : CommonModel<T>(model_config, rank, context), CommonMoeModel<T>(model_config, rank, context) {
    ModelRunConfig model_run_config;
    model_run_config.position_encoding = PositionEncoding::ROPE;
    if (model_config_.mla_config.q_lora_rank != 0) {
      model_run_config.moe_scale_norm_mode = MoeScaleNormMode::RE_NORM;
    } else {
      model_run_config.moe_scale_norm_mode = MoeScaleNormMode::NO_NORM;
    }
    model_run_config.qkv_add_bias = true;
    ModelRunConfig deep_seek_v3_model_run_config = model_run_config;
    deep_seek_v3_model_run_config.is_neox = false;
    GetBlockManager()->SetDeviceId(0);

    CommonModel<T>::InitRunConfig(model_run_config, base_weight);
    CommonMoeModel<T>::InitRunConfig(model_run_config, base_weight);
    CommonMoeModel<T>::CreateShareProjLayer(base_weight);
  }

  void CommonMlp(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                 const bool is_multi_token_forward, const std::vector<ForwardRequest>& forward_reqs) {
    model_input_->ParseFromRequests(forward_reqs);
    auto& mlp_input = hidden_buffer_0_;
    hidden_buffer_0_[0].shape = {model_input_->input_ids.shape[0], 2048};
    std::vector<float> input_data(hidden_buffer_0_[0].GetElementNumber());
    for (int i = 0; i < input_data.size(); i++) {
      input_data[i] = 1.0f / (i % 97 * 0.1f + 1.0f) * pow(-1, (i % 7));
    }
    hidden_buffer_0_[0].AssignFromVector(input_data);

    if (layer_idx < model_config_.moe_config.first_k_dense_replace) {
      CommonModel<T>::CommonMlp(layer_idx, base_weight, mlp_input, is_multi_token_forward);
    } else {
      Tensor expert_gating_weight =
          base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.gate.weight", layer_idx));
      expert_gating_layer_->Forward({mlp_input[0], expert_gating_weight}, gated_buffer_);
      Tensor expert_up_gate_weight =
          base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.experts.up_gate_proj.weight", layer_idx));
      Tensor expert_down_weight =
          base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.experts.down_proj.weight", layer_idx));
      Tensor e_score_correction_bias_weight;
      if (model_config_.moe_config.use_e_score_correction_bias) {
        e_score_correction_bias_weight =
            base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.gate.e_score_correction_bias", layer_idx));
      }
      moe_layer_->Forward(
          {mlp_input[0], gated_buffer_[0], expert_up_gate_weight, expert_down_weight, e_score_correction_bias_weight},
          moe_buffer_);

      CommonMoeModel<T>::CommonShareMlp(layer_idx, base_weight, mlp_input);

      if (model_communicator_) {
        add_layer_->Forward({reduce_buffer_[0], moe_buffer_[0]}, reduce_buffer_);
      } else {
        add_layer_->Forward({hidden_buffer_0_[0], moe_buffer_[0]}, hidden_buffer_0_);
      }

      CommonModel<T>::CommonAllReduce(is_multi_token_forward);
    }

    forward_shape_.shape = {0, 1, 1};
    hidden_buffer_1_[0].Fill(0);
    std::vector<float> output(hidden_buffer_0_[0].shape[0] * hidden_buffer_0_[0].shape[1]);
    cast_layer_->Forward({hidden_buffer_0_[0], forward_shape_}, hidden_buffer_1_);
    Memcpy(output.data(), hidden_buffer_1_[0].template GetPtr<void>(), sizeof(float) * output.size(),
           MEMCPY_DEVICE_TO_HOST);

    std::vector<float> expected_output;
    if (output.size() == 64) {
      // Common Mlp
      expected_output = {34.0625,  -33.25,    181.625,   -84.625,   -274.75,   254.625,   -71.1875, 66.9375,
                         -64.3125, 61.53125,  -59.03125, -185.375,  176.25,    -52.21875, 49.84375, -48.46875,
                         46.90625, -45.40625, -142.625,  137.125,   -41.40625, 39.75,     -38.9375, 37.9375,
                         -37,      -117.125,  113.1875,  -34.28125, 33.09375,  -32.53125, 31.85938, -31.1875,
                         -232.625, 263.5,     -127.4375, 120.5,     -119.25,   113.5,     -108.875, -185.625,
                         177,      -93.5,     89.5625,   -89.875,   87.4375,   -85,       -142.125, 137.375,
                         -75.5,    73.0625,   -73.75,    72.3125,   -70.75,    -116.75,   113.5625, -64,
                         62.34375, -63.09375, 62.1875,   -61.09375, -99.75,    97.4375,   -55.9375, 54.65625};
    } else {
      expected_output = {-19.5625,  16.8125,   24.98438, 30.40625,  -111.25,  9.359375,  -22.8125, 10.91406,
                         -10.15625, 20.8125,   36.8125,  -84.375,   3.92578,  -14.53125, 6.17969,  3.89063,
                         29.46875,  -79.1875,  -94.875,  67.375,    -59.6875, 40.4375,   -37.625,  53.1875,
                         -46.5,     -63.46875, 42.4375,  -52.59375, 22.8125,  -28,       37.4375,  -34.8125};
    }
    EXPECT_TRUE(output.size() == 32 || output.size() == 64);
    for (int i = 0; i < output.size(); i++) {
      float diff = std::fabs((output[i] - expected_output[i]) / expected_output[i]);
      EXPECT_TRUE(diff < 0.05);
    }
  }
};

template <typename T>
class __attribute__((visibility("hidden"))) CommonMoeTestWeight : public CommonMoeWeight<T> {
 public:
  using CommonWeight<T>::weights_map_;
  using CommonWeight<T>::tensor_manager_;

  CommonMoeTestWeight(const ModelConfig& model_config, int rank, std::shared_ptr<Context> context)
      : CommonWeight<T>(model_config, rank, context), CommonMoeWeight<T>(model_config, rank, context) {}

  void AddWeight(int device_id = 0) {
    std::unordered_map<std::string, std::vector<size_t>> add_tensor_map;
    const int layer_num = 4;
    const int upper_layer_idx = 26;
    // const int upper_layer_idx = 31;
    int inter_size = 16;
    int hidden_size = 32;
    int vocab_size = 30;
    int num_experts = 8;
    for (int i = 0; i <= upper_layer_idx; i++) {
      add_tensor_map[fmt::format("model.layers.{}.self_attn.o_proj.weight", i)] = {hidden_size, hidden_size};
      add_tensor_map[fmt::format("model.layers.{}.mlp.gate_proj.weight", i)] = {hidden_size, inter_size};
      add_tensor_map[fmt::format("model.layers.{}.mlp.down_proj.weight", i)] = {inter_size, hidden_size};
      add_tensor_map[fmt::format("model.layers.{}.mlp.up_proj.weight", i)] = {hidden_size, inter_size};
      add_tensor_map[fmt::format("model.layers.{}.mlp.gate.weight", i)] = {num_experts, hidden_size};

      add_tensor_map[fmt::format("model.layers.{}.mlp.shared_expert.down_proj.weight", i)] = {hidden_size, inter_size};
      add_tensor_map[fmt::format("model.layers.{}.mlp.shared_expert.up_proj.weight", i)] = {inter_size, hidden_size};
      add_tensor_map[fmt::format("model.layers.{}.mlp.shared_expert.gate_proj.weight", i)] = {hidden_size, inter_size};

      add_tensor_map[fmt::format("model.layers.{}.mlp.experts.up_gate_proj.weight", i)] = {num_experts, inter_size * 2,
                                                                                           hidden_size};
      add_tensor_map[fmt::format("model.layers.{}.mlp.experts.down_proj.weight", i)] = {num_experts, hidden_size,
                                                                                        inter_size};
      if (i == layer_num - 1) {
        i = upper_layer_idx - 1;
      }
    }
    add_tensor_map[fmt::format("lm_head.weight")] = {vocab_size, hidden_size};
    DataType weight_type = TYPE_FP16;
    for (auto& [tensor_name, shape] : add_tensor_map) {
      tensor_manager_->AddWeightTensor(tensor_name, shape, weight_type);
      Tensor& tensor = weights_map_[tensor_name];
      std::vector<float> input_data(tensor.GetElementNumber());
      for (int i = 0; i < input_data.size(); i++) {
        input_data[i] = 1.0f / (i % 97 * 0.1f + 1.0f) * pow(-1, (i % 7));
      }
      tensor.AssignFromVector(input_data);
    }
  }
};
// 定义一个 MoeTest 类,继承自 testing::Test
class MoeTest : public testing::Test {
 protected:
  void SetUp() override {
    origin_stderr_verbosity = loguru::g_stderr_verbosity;
    loguru::g_stderr_verbosity = loguru::Verbosity_MAX;
    context_ = std::make_shared<Context>(1, 1);

    // 解析 config.json,初始化 ModelConfig 以及 BlockManager
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../../examples/ksana_llm_deepseekv2.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();

    const auto& env = Singleton<Environment>::GetInstance();
    env->ParseConfig(config_path,
                     std::filesystem::absolute(
                         parent_path / "../../../../examples/deepseekv2/")
                         .string());

    std::filesystem::current_path(parent_path / "../../../../build/");
    env->GetModelConfig("", model_config);
    model_config.max_batch_size = 5;
    model_config.max_token_num = 20;
    model_config.max_scheduler_token_num = 40;

    BlockManagerConfig block_manager_config;
    env->InitializeBlockManagerConfig();
    env->GetBlockManagerConfig(block_manager_config);
    block_manager_config.block_host_memory_factor = 0;
    block_manager_config.reserved_device_memory_ratio = 0.98;
    block_manager_config.host_allocator_config.blocks_num = 0;
    block_manager_config.device_allocator_config.blocks_num = 10;
    KLLM_LOG_DEBUG << fmt::format("block_size {}", block_manager_config.device_allocator_config.block_size);

    block_manager = new BlockManager(block_manager_config, context_);
    block_manager->PreAllocateBlocks();
    SetBlockManager(block_manager);
  }

  void TearDown() override {
    delete block_manager;
    loguru::g_stderr_verbosity = origin_stderr_verbosity;
  }

 protected:
  int origin_stderr_verbosity = loguru::Verbosity_MAX;
  ModelConfig model_config;
  BlockManager* block_manager = nullptr;
  std::shared_ptr<Context> context_{nullptr};

  template <typename weight_data_type>
  void TestMoeForward(int device_id = 0) {
    SetDevice(device_id);
    std::shared_ptr<CommonMoeTestWeight<weight_data_type>> base_weight =
        std::make_shared<CommonMoeTestWeight<weight_data_type>>(model_config, 0, context_);
    base_weight->AddWeight();
    std::shared_ptr<ksana_llm::BaseWeight> bs1 = base_weight;
    std::shared_ptr<CommonMoeTestModel<weight_data_type>> test_moe_model =
        std::make_shared<CommonMoeTestModel<weight_data_type>>(model_config, 0, context_, bs1);

    // ContextDecode
    SamplingConfig sampling_config;
    ForwardRequest forward;
    std::vector<int> input_ids = {233, 1681};
    forward.forwarding_tokens = &input_ids;
    forward.sampling_config = &sampling_config;
    std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks;
    forward.flexible_cached_copy_tasks = &flexible_cached_copy_tasks;
    forward.logits_buf.resize(1);
    forward.logits_buf[0] = test_moe_model->GetLogitsPtr();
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
    test_moe_model->CommonMlp(0, bs1, true, {forward});
    // forward.output_tokens->push_back(321);
    // forward.kv_cached_token_num = 2;
    test_moe_model->CommonMlp(3, bs1, false, {forward});
  }
};

TEST_F(MoeTest, ForwardTest) {
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
// TODO(zezhao): 支持更多类型
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  // fp16 forward
  model_config.is_quant = false;
  model_config.weight_data_type = TYPE_FP16;
  model_config.quant_config.method = QUANT_NONE;
  std::cout << "Test TYPE_FP16 weight_data_type forward." << std::endl;
  TestMoeForward<float16>();
#endif
  return;
}
