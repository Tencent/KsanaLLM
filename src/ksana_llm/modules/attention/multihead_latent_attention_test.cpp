/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <stdlib.h>
#include <filesystem>

#include "ksana_llm/block_manager/block_manager.h"
#include "ksana_llm/data_hub/data_hub.h"
#include "ksana_llm/models/common_mla/common_mla_weight.h"
#include "ksana_llm/modules/attention/multihead_latent_attention.h"
#include "ksana_llm/samplers/sampler.h"
#include "ksana_llm/utils/calc_intvec_hash.h"
#include "ksana_llm/utils/get_custom_weight_name.h"
#include "ksana_llm/utils/search_path.h"
#include "ksana_llm/utils/singleton.h"
#include "tests/test.h"

using namespace ksana_llm;

template <typename T>
DataType GetKsanaDataType();
#define GET_KSANA_DATA_TYPE(T, KSANA_TYPE) \
  template <>                              \
  DataType GetKsanaDataType<T>() {         \
    return KSANA_TYPE;                     \
  }
GET_KSANA_DATA_TYPE(int32_t, TYPE_INT32);
GET_KSANA_DATA_TYPE(float, TYPE_FP32);
GET_KSANA_DATA_TYPE(half, TYPE_FP16);
#ifdef ENABLE_BFLOAT16
GET_KSANA_DATA_TYPE(__nv_bfloat16, TYPE_BF16);
#endif
#undef GET_KSANA_DATA_TYPE

template <typename T>
class __attribute__((visibility("hidden"))) MultiHeadLatentAttentionTestModel : public NewCommonModel<T> {
 public:
  using NewCommonModel<T>::model_config_;

  using NewCommonModel<T>::forwarding_context_;

  using NewCommonModel<T>::cast_layer_;

  std::shared_ptr<MultiHeadLatentAttention<T>> mla_;
  MlaBuffers mla_buffers_;

  MultiHeadLatentAttentionTestModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                                    std::shared_ptr<BaseWeight> base_weight)
      : NewCommonModel<T>(model_config, rank, context) {
    NewModelRunConfig model_run_config;
    model_run_config.position_encoding = PositionEncoding::ROPE;
    NewCommonModel<T>::InitRunConfig(model_run_config, base_weight);
  }

  Status CreateLayers(LayerCreationContext<T>& creation_context, ModelCreationConfig& model_creation_config) override {
    MultiHeadLatentAttention<T>::CreateBuffers(NewCommonModel<T>::GetBufferManager(), model_creation_config.attn_config,
                                               mla_buffers_);
    bool is_neox = true;
    int layer_idx = 0;
    mla_ = std::make_shared<MultiHeadLatentAttention<T>>(layer_idx, is_neox, creation_context, model_creation_config,
                                                         mla_buffers_);
    return Status();
  }

  Status LayerForward(ForwardingContext<T>& forwarding_context_, const RunMode run_mode = RunMode::kMain) override {
    return Status();
  }

  Status CommonAttention(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                         const bool is_multi_token_forward, const std::vector<ForwardRequest>& forward_reqs) {
    forwarding_context_.model_input_->ParseFromRequests(forward_reqs);

    // Set shape and type of hidden unit.
    SetHiddenUnitMeta({forwarding_context_.model_input_->input_ids.shape[0], model_config_.hidden_units},
                      model_config_.weight_data_type);

    // create forward shape tensor
    forwarding_context_.attn_ctx_.forward_shape.shape = {
        forwarding_context_.model_input_->multi_token_request_num,
        forwarding_context_.model_input_->multi_token_request_max_tokens,
        forwarding_context_.model_input_->multi_token_request_total_block_num,
        forwarding_context_.model_input_->single_token_request_num,
        forwarding_context_.model_input_->single_token_request_max_tokens,
        forwarding_context_.model_input_->single_token_request_total_block_num
#ifdef ENABLE_FLASH_ATTN_WITH_CACHE
        ,
        forwarding_context_.model_input_->max_forwarding_tokens
#endif
    };
    forwarding_context_.attn_ctx_.flag_tensor.template GetPtr<bool>()[0] = forwarding_context_.model_input_->use_cache;
    auto& attention_input = forwarding_context_.f_buffers_.hidden_buffer_0_;
    forwarding_context_.f_buffers_.hidden_buffer_0_[0].shape = {forwarding_context_.model_input_->input_ids.shape[0],
                                                                2048};
    std::vector<float> input_data(forwarding_context_.f_buffers_.hidden_buffer_0_[0].GetElementNumber());
    for (int i = 0; i < input_data.size(); i++) {
      input_data[i] = 1.0f / (i % 97 * 0.1f + 1.0f) * pow(-1, (i % 7));
    }
    forwarding_context_.f_buffers_.hidden_buffer_0_[0].AssignFromVector(input_data);
    Status status = mla_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_, forwarding_context_);
    forwarding_context_.attn_ctx_.forward_shape.shape = {0, 1, 1};
    forwarding_context_.f_buffers_.hidden_buffer_1_[0].Fill(0);
    STATUS_CHECK_RETURN(cast_layer_->Forward(
        {forwarding_context_.f_buffers_.hidden_buffer_0_[0], forwarding_context_.attn_ctx_.forward_shape},
        forwarding_context_.f_buffers_.hidden_buffer_1_));
    Memcpy(input_data.data(), forwarding_context_.f_buffers_.hidden_buffer_1_[0].template GetPtr<void>(),
           sizeof(float) * forwarding_context_.f_buffers_.hidden_buffer_0_[0].GetElementNumber(),
           MEMCPY_DEVICE_TO_HOST);
    std::vector<float> output;
    if (is_multi_token_forward) {
      output = {-1977, 2088, -3386, 772.5, 125.68, -575.5};
    } else {
      output = {-133.75, 824, -1569, 678.5, -360.25, 518.5};
    }

    for (int i = 0; i < output.size(); i++) {
      float diff = std::fabs((input_data[i] - output[i]) / output[i]);
      EXPECT_TRUE(diff < 0.05);
    }
    return status;
  }
};

template <typename T>
class __attribute__((visibility("hidden"))) MultiHeadLatentAttentionTestWeight : public CommonMlaWeight<T> {
 public:
  using CommonWeight<T>::weights_map_;
  using CommonWeight<T>::tensor_manager_;

  MultiHeadLatentAttentionTestWeight(const ModelConfig& model_config, int rank, std::shared_ptr<Context> context)
      : CommonWeight<T>(model_config, rank, context), CommonMlaWeight<T>(model_config, rank, context) {}

  void AddWeight(int device_id = 0) {
    std::unordered_map<std::string, std::vector<size_t>> add_tensor_map;
    const int layer_num = 4;
    for (int i = 0; i < layer_num; i++) {
      add_tensor_map[fmt::format("model.layers.{}.self_attn.kv_a_layernorm.weight", i)] = {512};
      add_tensor_map[fmt::format("model.layers.{}.self_attn.o_proj.weight", i)] = {2048, 2048};
      add_tensor_map[fmt::format("model.layers.{}.post_attention_layernorm.weight", i)] = {2048};
      add_tensor_map[fmt::format("model.layers.{}.input_layernorm.weight", i)] = {2048};
      add_tensor_map[fmt::format("model.layers.{}.self_attn.kv_a_rope_proj.weight", i)] = {2048, 64};
      add_tensor_map[fmt::format("model.layers.{}.self_attn.q_b_nope_proj.weight", i)] = {2048, 2048};
      add_tensor_map[fmt::format("model.layers.{}.self_attn.v_head_proj.weight", i)] = {512, 2048};
      add_tensor_map[fmt::format("model.layers.{}.self_attn.kv_a_lora_proj.weight", i)] = {2048, 512};
      add_tensor_map[fmt::format("model.layers.{}.self_attn.kv_b_nope_proj.weight", i)] = {512, 2048};
      add_tensor_map[fmt::format("model.layers.{}.self_attn.q_b_rope_proj.weight", i)] = {2048, 1024};
      add_tensor_map[fmt::format("model.layers.{}.self_attn.q_b_rope_proj.weight", i)] = {2048, 1024};
    }
    DataType weight_type = GetKsanaDataType<T>();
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
// 定义一个 MlaTest 类,继承自 testing::Test
class MlaTest : public testing::Test {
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
    env->ParseConfig(config_path, std::filesystem::absolute(parent_path / "../../../../examples/deepseekv2/").string());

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
  void TestMlaForward(int device_id = 0) {
    SetDevice(device_id);
    std::shared_ptr<MultiHeadLatentAttentionTestWeight<weight_data_type>> base_weight =
        std::make_shared<MultiHeadLatentAttentionTestWeight<weight_data_type>>(model_config, 0, context_);
    base_weight->AddWeight();
    std::shared_ptr<ksana_llm::BaseWeight> bs1 = base_weight;
    std::shared_ptr<MultiHeadLatentAttentionTestModel<weight_data_type>> test_mla_model =
        std::make_shared<MultiHeadLatentAttentionTestModel<weight_data_type>>(model_config, 0, context_, bs1);

    // ContextDecode
    SamplingConfig sampling_config;
    ForwardRequest forward;
    std::vector<int> input_ids = {233, 1681};
    forward.forwarding_tokens = &input_ids;
    forward.sampling_config = &sampling_config;
    std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks;
    forward.flexible_cached_copy_tasks = &flexible_cached_copy_tasks;
    forward.logits_buf.resize(1);
    forward.logits_buf[0] = test_mla_model->GetLogitsPtr();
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
    test_mla_model->CommonAttention(0, bs1, true, {forward});
    forward.forwarding_tokens->push_back(321);
    forward.kv_cached_token_num = 2;
    test_mla_model->CommonAttention(0, bs1, false, {forward});
  }
};

TEST_F(MlaTest, ForwardTest) {
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
// TODO(zakwang): 支持更多类型
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  // fp16 forward
  model_config.is_quant = false;
  model_config.weight_data_type = TYPE_FP16;
  model_config.quant_config.method = QUANT_NONE;
  std::cout << "Test TYPE_FP16 weight_data_type forward." << std::endl;
  TestMlaForward<float16>();
#endif
  return;
  // #ifdef ENABLE_FP8
  //   // fp8 forward
  //   model_config.is_quant = true;
  //   model_config.quant_config.method = QUANT_FP8_E4M3;
  //   model_config.quant_config.is_checkpoint_fp8_serialized = false;
  //   std::cout << "Test TYPE_FP16 weight_data_type with QUANT_FP8_E4M3 forward" << std::endl;
  //   TestMlaForward<float16>();
  // #endif

  // #ifdef ENABLE_CUDA
  // #  ifdef ENABLE_BFLOAT16
  //   model_config.is_quant = false;
  //   model_config.weight_data_type = TYPE_BF16;
  //   model_config.quant_config.method = QUANT_NONE;
  //   std::cout << "Test TYPE_BF16 weight_data_type forward." << std::endl;
  //   TestMlaForward<bfloat16>();
  // #    ifdef ENABLE_FP8
  //   // fp8 forward
  //   model_config.is_quant = true;
  //   model_config.quant_config.method = QUANT_FP8_E4M3;
  //   model_config.quant_config.is_checkpoint_fp8_serialized = false;
  //   std::cout << "Test TYPE_BF16 weight_data_type with QUANT_FP8_E4M3 forward" << std::endl;
  //   TestMlaForward<bfloat16>();
  // #    endif
  // #  endif
  // #endif
}
