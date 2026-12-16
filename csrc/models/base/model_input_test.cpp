/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <pybind11/pybind11.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/torch.h>

#include <unistd.h>  // getpid
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/flash_mla/flash_mla.h"
#  include "device/nvidia/nccl_utils.h"
#  include "models/deepseek_v4/deepseek_v4_model.h"
#  include "models/deepseek_v41/deepseek_v41_model.h"
#endif
#include "configure/global_context.h"
#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"
#include "models/base/attention_meta/flash_attention_meta_builder.h"
#include "models/base/attention_meta/mla_attention_meta_builder.h"
#include "models/base/attention_meta/paged_attention_meta_builder.h"
#include "models/base/forwarding_context.h"
#include "models/base/model_input.h"
#include "models/deepseek_v3/attention_meta/deepseek_v3_attention_meta.h"
#include "models/deepseek_v3/attention_meta/deepseek_v3_attention_meta_creator.h"
#include "models/deepseek_v3/deepseek_v3_config.h"
#include "runtime/speculative/mtp/mtp_gather_index_builder.h"
#include "tests/test.h"
#include "utils/singleton.h"

namespace py = pybind11;

namespace ksana_llm {

namespace {

// Copy the shared (non-sub-config-pointer) base fields from src to dst. Used to
// build a DeepSeekV3Config from a parsed config without copying the raw
// sub-config pointers, which must be rebound to dst's own value members.
void CopyBaseModelConfigFields(BaseModelConfig& dst, const BaseModelConfig& src) {
  dst.model_arch = src.model_arch;
  dst.model_dir = src.model_dir;
  dst.model_format = src.model_format;
  dst.is_embedding_model = src.is_embedding_model;
  dst.type = src.type;
  dst.path = src.path;
  dst.tokenizer_path = src.tokenizer_path;
  dst.model_file_format = src.model_file_format;
  dst.weight_data_type = src.weight_data_type;
  dst.head_num = src.head_num;
  dst.num_key_value_heads = src.num_key_value_heads;
  dst.size_per_head = src.size_per_head;
  dst.inter_size = src.inter_size;
  dst.hidden_units = src.hidden_units;
  dst.num_layer = src.num_layer;
  dst.num_nextn_predict_layers = src.num_nextn_predict_layers;
  dst.use_linear_attn = src.use_linear_attn;
  dst.enable_add_qkv_bias = src.enable_add_qkv_bias;
  dst.enable_qk_pre_norm_before_rotary_pos = src.enable_qk_pre_norm_before_rotary_pos;
  dst.use_qk_norm = src.use_qk_norm;
  dst.cla_share_factor = src.cla_share_factor;
  dst.num_deepstack_layers = src.num_deepstack_layers;
  dst.pooling_type = src.pooling_type;
  dst.normalize_embedding = src.normalize_embedding;
  dst.vocab_size = src.vocab_size;
  dst.start_id = src.start_id;
  dst.end_ids = src.end_ids;
  dst.pad_id = src.pad_id;
  dst.max_position_embeddings = src.max_position_embeddings;
  dst.max_training_seq_len = src.max_training_seq_len;
  dst.ptp_step_num = src.ptp_step_num;
  dst.ptp_token_id = src.ptp_token_id;
  dst.rotary_embedding = src.rotary_embedding;
  dst.rope_theta = src.rope_theta;
  dst.rope_scaling_factor_config = src.rope_scaling_factor_config;
  dst.layernorm_eps = src.layernorm_eps;
  dst.activation_function = src.activation_function;
  dst.tie_word_embeddings = src.tie_word_embeddings;
  dst.exist_tie_embeddings_param = src.exist_tie_embeddings_param;
  dst.k_scales = src.k_scales;
  dst.v_scales = src.v_scales;
  dst.sub_quant_configs = src.sub_quant_configs;
  dst.swiglu_limit = src.swiglu_limit;
  dst.num_hash_layers = src.num_hash_layers;
  dst.is_visual = src.is_visual;
}

}  // namespace

class ModelInputTest : public testing::Test {
 protected:
  void SetUp() override {
    int rank = 0;

    // ModelInput only needs model metadata. Keep the Llama7B dimensions without
    // requiring an external checkpoint at the example YAML's absolute path.
    std::string temp_pattern = (std::filesystem::temp_directory_path() / "ksana_model_input_XXXXXX").string();
    std::vector<char> temp_path(temp_pattern.begin(), temp_pattern.end());
    temp_path.push_back('\0');
    char* created_path = ::mkdtemp(temp_path.data());
    ASSERT_NE(created_path, nullptr);
    temp_model_dir_ = created_path;
    {
      std::ofstream config_json(temp_model_dir_ / "config.json");
      ASSERT_TRUE(config_json.is_open());
      config_json << R"({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "torch_dtype": "float16",
        "vocab_size": 32000,
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "num_hidden_layers": 32,
        "max_position_embeddings": 4096,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-6
      })";
      ASSERT_TRUE(config_json.good());
    }

    // Parse the example scheduler config with the isolated metadata directory.
    const auto& env = Singleton<Environment>::GetInstance();
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../examples/llama7b/ksana_llm.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();
    ASSERT_TRUE(env->ParseConfig(config_path, temp_model_dir_.string()).OK());

    // Initialize the context with global and device contexts
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env));
    context_->global->InitDistributedConfig();

#ifdef ENABLE_CUDA
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->device->ext->InitNcclParam(nccl_uid);
#else
    context_->device = std::make_shared<DeviceContext>(1);
#endif

    // Initialize the model config and force MLA by injecting a DeepSeekV3Config
    // (which binds the mla pointer). The yaml's default model has no MLA.
    auto parsed_config = env->GetBaseModelConfig();
    auto mla_config = std::make_shared<DeepSeekV3Config>();
    CopyBaseModelConfigFields(*mla_config, *parsed_config);
    mla_config->moe = &mla_config->moe_config;
    mla_config->mla = &mla_config->mla_config;
    mla_config->model_arch = ModelArchitecture::ARCH_DEEPSEEK;
    mla_config->mla_config.kv_lora_rank = 512;
    env->SetBaseModelConfig(mla_config);
    model_config_ = env->GetBaseModelConfig();

    InitPipelineConfigForTest(env, *model_config_);

    // Initialize the block manager.
    auto block_cache_layout = GetTestModelCacheLayout(env);
    env->InitializeBlockManagerConfig(block_cache_layout);
    BlockManagerConfig block_manager_config;
    env->GetBlockManagerConfig(block_manager_config);
    block_manager_config.block_host_memory_factor = 0.0;
    block_manager_config.device_allocator_config.blocks_num = 10;  // This test just need a few blocks;
    block_manager_config.host_allocator_config.blocks_num = block_manager_config.device_allocator_config.blocks_num;
    env->SetBlockManagerConfig(block_manager_config);

    RuntimeConfig runtime_config;
    env->GetRuntimeConfig(runtime_config);
    const auto* test_info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string test_name = test_info->name();
    if (test_name.find("PrepareFlashRotaryMlaFlexibleCacheTest") != std::string::npos) {
      runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
      runtime_config.enable_flexible_caching = true;
    } else if (test_name.find("PrepareInputLengthTest") != std::string::npos) {
      mla_config->dsa = &mla_config->dsa_config;
      runtime_config.attn_backend_config.kv_cache_dtype = TYPE_FP8_DS_MLA;
    }
    if (test_name.find("PrepareBatchSharedTest") != std::string::npos) {
      runtime_config.enable_batch_shared = true;
    }
    env->schedule_config_parser_.runtime_config_ = runtime_config;

    // Initialize the model input object.
    model_input = std::make_unique<ModelInput>(runtime_config, rank, context_, block_cache_layout);

    // When the model uses MLA / DSA, inject the DeepSeekV3-specific creator so that the
    // corresponding shared attention tensors (tile_scheduler_metadatas, num_splits, etc.)
    // are properly allocated for the tests.
    if (model_config_->mla != nullptr || model_config_->dsa != nullptr) {
      model_input->ReplaceAttentionMetaCreator(
          std::make_unique<DeepSeekV3AttentionMetaCreator>(model_input->GetCreatorConfig()));
    }

    // Initialize the random seed with 0.
    std::srand(0);
  }

  void TearDown() override {
    model_input.reset();
    context_.reset();
    if (!temp_model_dir_.empty()) {
      std::filesystem::remove_all(temp_model_dir_);
    }
  }

  AttentionBuilderConfig MakeAttentionBuilderConfig() {
    return {*model_config_,
            model_input->runtime_config_,
            model_input->enable_blocked_multi_token_forwarding_kv_,
            model_input->use_flashinfer_for_decode_,
            model_input->rank_,
            model_input->layer_num_on_node_,
            model_input->block_size_,
            model_input->kv_cache_types_,
            model_input->kv_cache_layer_offsets_,
            model_input->attn_dp_group_id_,
            model_input->attn_dp_rank_id_,
            model_input->context_,
            model_input->kvcache_offset_event,
            model_input->rotary_embedding_event};
  }

 protected:
  std::filesystem::path temp_model_dir_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<BaseModelConfig> model_config_;
  std::unique_ptr<ModelInput> model_input;
#ifdef ENABLE_CUDA
  void CheckRotaryEventOrdersMetadataUpload(BaseModelConfig& config,
                                            const std::function<void(Stream&, ForwardingContext&)>& wait_for_metadata);
#endif
};

#ifdef ENABLE_CUDA
namespace {

class TailUploadMetaCreator final : public AttentionMetaCreator {
 public:
  TailUploadMetaCreator(const Config& config, std::function<void()> upload)
      : AttentionMetaCreator(config), upload_(std::move(upload)) {}

  void PrepareLateLayerTailMetadata(const FlashAttentionMeta&, SharedAttentionMeta&, const AttentionBuilderConfig&,
                                    const std::vector<std::unique_ptr<PagedAttentionMeta>>&,
                                    const std::vector<ForwardRequest>&) override {
    upload_();
  }

 protected:
  bool ShouldFlashUseCache(const FlashAttentionMeta&) const override { return false; }

 private:
  std::function<void()> upload_;
};

}  // namespace

TEST_F(ModelInputTest, DeepSeekV41RotaryEventOrdersLateMetadataUpload) {
  DeepSeekV41Config config;
  CopyBaseModelConfigFields(config, *model_config_);
  config.dsv4_attn = &config.dsv4_attn_config;
  config.dsv41_attn = &config.dsv41_attn_config;
  CheckRotaryEventOrdersMetadataUpload(config, DeepSeekV41Model::WaitForAttentionMetadata);
}

TEST_F(ModelInputTest, DeepSeekV4RotaryEventOrdersMetadataUpload) {
  DeepSeekV4Config config;
  CopyBaseModelConfigFields(config, *model_config_);
  config.dsv4_attn = &config.dsv4_attn_config;
  CheckRotaryEventOrdersMetadataUpload(config, DeepSeekV4Model::WaitForAttentionMetadata);
}

void ModelInputTest::CheckRotaryEventOrdersMetadataUpload(
    BaseModelConfig& config, const std::function<void(Stream&, ForwardingContext&)>& wait_for_metadata) {
  auto runtime = model_input->runtime_config_;
  runtime.enable_decoder_swa_bounded_replay = true;
  PipelineConfig pipeline;
  ASSERT_TRUE(Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline).OK());
  auto input = std::make_shared<ModelInput>(runtime, 0, context_, model_input->block_cache_layout_, config, pipeline);
  ForwardingContext forwarding_context;
  forwarding_context.GetModelInput(ForwardingContext::kMainModelInputSlot) = input;
  forwarding_context.SetActiveModelInputSlot(ForwardingContext::kMainModelInputSlot);

  auto& h2d_stream = context_->device->GetH2DStream();
  auto& compute_stream = context_->device->GetPrimaryComputeStream();
  ASSERT_NE(h2d_stream.Get(), compute_stream.Get());
  Tensor host_position(LOCATION_HOST, TYPE_INT64, {1});
  *host_position.GetPtr<int64_t>() = 17;
  Tensor device_position(LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor readback_position(LOCATION_HOST, TYPE_INT64, {1});
  *readback_position.GetPtr<int64_t>() = 0;
  bool uploaded = false;

  input->ReplaceAttentionMetaCreator(std::make_unique<TailUploadMetaCreator>(input->GetCreatorConfig(), [&] {
    MemcpyAsync(device_position.GetPtr<void>(), host_position.GetPtr<void>(), sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                h2d_stream);
    uploaded = true;
  }));

  EmbeddingSlice embedding_slice;
  ForwardRequest request{};
  request.forwarding_tokens = std::make_shared<std::vector<int>>(3, 1);
  request.input_refit_embedding = &embedding_slice;
  request.force_flash_attention = true;
  const std::vector<ForwardRequest> requests{request};
  ASSERT_NO_THROW(input->ParseFromRequests(requests, RunMode::kMain));
  ASSERT_TRUE(uploaded);
  ASSERT_FALSE(HasFatalFailure());

  // Read back on the consumer stream after its metadata wait, without synchronizing the upload stream.
  wait_for_metadata(compute_stream, forwarding_context);
  MemcpyAsync(readback_position.GetPtr<void>(), device_position.GetPtr<void>(), sizeof(int64_t), MEMCPY_DEVICE_TO_HOST,
              compute_stream);
  StreamSynchronize(compute_stream);
  EXPECT_EQ(*readback_position.GetPtr<int64_t>(), 17);
}
#endif

#ifdef ENABLE_KUNLUN
TEST_F(ModelInputTest, PcpV41MultiRowLogitsPreserveGlobalAndDsparkOrder) {
  // Logits registration consumes the replicated trunk, not the CP-local rows.
  // Exercise all logical ranks without creating a multi-device communicator.
  model_config_->model_arch = ModelArchitecture::ARCH_DEEPSEEK_V41;
  for (size_t cp_size : {1u, 4u}) {
    model_input->cp_size_ = cp_size;
    for (size_t cp_rank = 0; cp_rank < cp_size; ++cp_rank) {
      model_input->cp_rank_ = cp_rank;
      for (size_t cached : {0u, 9u}) {
        for (size_t rows : {1u, 2u, 5u, 6u}) {
          std::vector<ForwardRequest> reqs(2);
          for (size_t i = 0; i < reqs.size(); ++i) {
            auto& req = reqs[i];
            req.req_id = i + 1;
            req.attn_dp_group_id = model_input->attn_dp_group_id_;
            req.forwarding_tokens = std::make_shared<std::vector<int>>(cached + 8, i + 1);
            req.kv_cached_token_num = req.prefix_cache_len = cached;
            req.sampling_token_num = req.own_logits_row_num = rows;
            ASSERT_EQ(req.GetType(), ForwardRequestType::kFlash);
          }
          model_input->batch_size = reqs.size();
          model_input->multi_token_request_num = reqs.size();
          model_input->single_token_request_num = 0;
          model_input->total_sampling_token_num_ = rows * reqs.size();
          for (auto mode : {RunMode::kMain, RunMode::kDSpark}) {
            SCOPED_TRACE(testing::Message()
                         << "cp=" << cp_size << " rank=" << cp_rank << " cached=" << cached << " rows=" << rows);
            ASSERT_NO_THROW(model_input->PrepareInputIds(reqs, mode));
            StreamSynchronize(context_->device->GetH2DStream());
            EXPECT_EQ(model_input->input_ids_cpu.size(), 16u);
            std::vector<size_t> actual(rows * reqs.size());
            MemcpyAsync(actual.data(), model_input->logits_idx_uint64_tensor.GetPtr<void>(),
                        actual.size() * sizeof(size_t), MEMCPY_DEVICE_TO_HOST, context_->device->GetD2HStream());
            StreamSynchronize(context_->device->GetD2HStream());
            std::vector<size_t> expected;
            if (mode == RunMode::kDSpark && rows > 1) {
              for (size_t row = 0; row < rows; ++row) {
                expected.push_back(8 - rows + row);
                expected.push_back(16 - rows + row);
              }
            } else {
              for (size_t i = 0; i < reqs.size(); ++i) {
                for (size_t row = 0; row < rows; ++row) expected.push_back(8 * (i + 1) - rows + row);
              }
            }
            EXPECT_EQ(actual, expected);
          }
        }
      }
    }
  }
}
#endif

TEST_F(ModelInputTest, CreatesCustomAttentionMetadataDuringConstruction) {
  size_t factory_calls = 0;
  std::vector<std::unique_ptr<ModelInput>> inputs;
  for (bool is_draft : {false, true}) {
    ModelInput::AttentionMetaCreatorFactory factory = [&](const AttentionMetaCreator::Config& config) {
      ++factory_calls;
      EXPECT_EQ(config.is_speculative_draft, is_draft);
      return std::make_unique<DeepSeekV3AttentionMetaCreator>(config);
    };
    inputs.push_back(std::make_unique<ModelInput>(model_input->runtime_config_, 0, context_,
                                                  model_input->block_cache_layout_, factory, is_draft));
    const auto& input = inputs.back();
    EXPECT_EQ(input->GetCreatorConfig().is_speculative_draft, is_draft);
    EXPECT_NE(dynamic_cast<DeepSeekV3SharedAttentionMeta*>(&input->GetSharedAttentionMeta()), nullptr);
    EXPECT_NE(dynamic_cast<DeepSeekV3FlashAttentionMeta*>(&input->GetFlashMeta()), nullptr);
  }
  EXPECT_EQ(factory_calls, inputs.size());
  EXPECT_NE(&inputs[0]->GetSharedAttentionMeta(), &inputs[1]->GetSharedAttentionMeta());
  EXPECT_NE(inputs[0]->GetSharedAttentionMeta().GetStandard()->rotary_embedding_pos.GetPtr<void>(false),
            inputs[1]->GetSharedAttentionMeta().GetStandard()->rotary_embedding_pos.GetPtr<void>(false));
}

TEST_F(ModelInputTest, PassesCreatorFactoryToMainAndDraftSlots) {
  RuntimeConfig runtime = model_input->runtime_config_;
  runtime.max_batch_size = 2;
  runtime.max_step_token_num = 16;
  runtime.max_seq_len = 32;
  std::vector<bool> draft_flags;
  ModelInput::AttentionMetaCreatorFactory factory = [&](const AttentionMetaCreator::Config& config) {
    draft_flags.push_back(config.is_speculative_draft);
    return std::make_unique<DeepSeekV3AttentionMetaCreator>(config);
  };
  PipelineConfig pipeline;
  ASSERT_TRUE(Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline).OK());
  ForwardingBuffers buffers;
  BufferManager buffer_manager;
  ForwardingContext forwarding;
  const auto& env = Singleton<Environment>::GetInstance();
  BatchSchedulerConfig original_config;
  ASSERT_TRUE(env->GetBatchSchedulerConfig(original_config).OK());
  auto draft_config = original_config;
  draft_config.mtp_step_num = 1;
  env->SetBatchSchedulerConfig(draft_config);
  forwarding.Init(context_, 0, runtime, pipeline, &buffers, &buffer_manager, model_input->block_cache_layout_, factory);
  env->SetBatchSchedulerConfig(original_config);
  ASSERT_EQ(draft_flags, (std::vector<bool>{false, true}));
  const auto& main = forwarding.GetModelInput(ForwardingContext::kMainModelInputSlot);
  const auto& draft = forwarding.GetModelInput(ForwardingContext::kDraftModelInputSlot);
  ASSERT_NE(main, nullptr);
  ASSERT_NE(draft, nullptr);
  EXPECT_FALSE(main->GetCreatorConfig().is_speculative_draft);
  EXPECT_TRUE(draft->GetCreatorConfig().is_speculative_draft);
  EXPECT_NE(&main->GetSharedAttentionMeta(), &draft->GetSharedAttentionMeta());
}

TEST_F(ModelInputTest, PrepareInputRefitTest) {
  std::vector<float*> input_refit_emb_ptr;
  std::vector<int64_t> input_refit_pos_list;

  auto VerifyPrepareInputRefit = [&]() {
    const size_t input_refit_size = input_refit_emb_ptr.size();
    EXPECT_EQ(model_input->cpu_input_refit_tensor.emb_tensors.size(), input_refit_size);
    EXPECT_EQ(model_input->cpu_input_refit_tensor.pos_tensor.shape.size(), 1);
    EXPECT_EQ(model_input->cpu_input_refit_tensor.pos_tensor.shape[0], input_refit_size);
    int64_t* cpu_input_refit_pos =
        reinterpret_cast<int64_t*>(model_input->cpu_input_refit_tensor.pos_tensor.GetPtr<void>());
    for (size_t i = 0; i < input_refit_size; i++) {
      EXPECT_EQ(model_input->cpu_input_refit_tensor.emb_tensors[i].GetPtr<float>(), input_refit_emb_ptr[i]);
      EXPECT_EQ(cpu_input_refit_pos[i], input_refit_pos_list[i]);
    }
  };

  // Test for each selected batch size.
  for (const int batch_size : {1, 3, 4}) {
    input_refit_emb_ptr.clear();
    input_refit_pos_list.clear();

    std::vector<ForwardRequest> forward_reqs;

    // Reserve memory to avoid memory address being moved.
    std::vector<std::vector<int>> output_tokens;
    std::vector<EmbeddingSlice> embedding_slices;
    // Store torch tensors to keep them alive during the test
    std::vector<torch::Tensor> torch_tensors;
    forward_reqs.reserve(batch_size);
    output_tokens.reserve(batch_size);
    embedding_slices.reserve(batch_size);

    size_t pos_offset = 0;

    // Construct input refit embedding tensors (new format only).
    for (int i = 0; i < batch_size; i++) {
      ForwardRequest forward_req;
      const size_t output_tokens_size = std::rand() % 4096 + 10;
      output_tokens.emplace_back(output_tokens_size);
      forward_req.forwarding_tokens = std::make_shared<std::vector<int>>(output_tokens.back());
      EmbeddingSlice embedding_slice;
      const int input_refit_size = std::rand() % 3 + 1;
      for (int j = 0; j < input_refit_size; j++) {
        const size_t embedding_size = std::rand() % output_tokens_size + 1;
        const size_t embedding_start_pos = std::rand() % embedding_size;
        embedding_slice.pos.push_back(embedding_start_pos);
        // Create embedding tensor using libtorch
        torch::Tensor embedding_tensor = torch::randn(static_cast<int64_t>(embedding_size), torch::kFloat32);
        torch_tensors.push_back(embedding_tensor);  // Keep tensor alive
        input_refit_emb_ptr.emplace_back(reinterpret_cast<float*>(embedding_tensor.data_ptr()));
        input_refit_pos_list.emplace_back(pos_offset + embedding_start_pos);
        // Convert torch::Tensor to ksana_llm::Tensor
        Tensor ksana_tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, {embedding_size},
                            embedding_tensor.data_ptr(), "embedding_tensor");
        embedding_slice.embedding_tensors.push_back(ksana_tensor);
      }
      embedding_slices.push_back(std::move(embedding_slice));
      forward_req.input_refit_embedding = &embedding_slices.back();
      forward_reqs.push_back(std::move(forward_req));
      pos_offset += output_tokens_size;
    }

    // Parse and load the input refit embeddings.
    model_input->PrepareInputRefit(forward_reqs);

    // Check the result of PrepareInputRefit.
    VerifyPrepareInputRefit();

    // Construct bad input.
    forward_reqs[0].input_refit_embedding->embedding_tensors.clear();
    EXPECT_THROW(
        try { model_input->PrepareInputRefit(forward_reqs); } catch (const std::runtime_error& e) {
          EXPECT_NE(
              strstr(e.what(), "`input_refit_pos.size()` should be equal to `input_refit_embedding_tensors.size()`."),
              nullptr);
          throw;
        },
        std::runtime_error);
  }
}

TEST_F(ModelInputTest, PrepareCutoffLayerTest) {
  model_config_->type = "minicpm";

  // Test case 1: When all request_target are nullptr, cutoff_layer should remain unchanged
  int original_cutoff_layer = model_input->cutoff_layer;
  std::vector<ForwardRequest> forward_reqs_null(1);
  forward_reqs_null[0].request_target = nullptr;
  model_input->PrepareCutoffLayer(forward_reqs_null);
  EXPECT_EQ(model_input->cutoff_layer, original_cutoff_layer);

  // Test case 2: When request_target has empty cutoff_layer, use num_layer
  model_input->cutoff_layer = 0;
  ksana_llm::TargetDescribe target_desc_empty;
  target_desc_empty.cutoff_layer.clear();
  std::unordered_map<std::string, ksana_llm::TargetDescribe> targets_empty = {{"lm_head", target_desc_empty}};
  auto req_targets_empty = std::make_shared<decltype(targets_empty)>(targets_empty);
  ForwardRequest req_empty;
  req_empty.request_target = std::make_shared<const decltype(targets_empty)>(*req_targets_empty.get());
  std::vector<ForwardRequest> forward_reqs_empty = {req_empty};
  model_config_->num_layer = 42;
  model_input->PrepareCutoffLayer(forward_reqs_empty);
  EXPECT_EQ(model_input->cutoff_layer, 42);

  model_input->cutoff_layer = 0;
  ksana_llm::TargetDescribe target_desc;
  target_desc.cutoff_layer = {3, 7, 5};
  std::unordered_map<std::string, ksana_llm::TargetDescribe> targets = {{"lm_head", target_desc}};
  auto req_targets = std::make_shared<decltype(targets)>(targets);
  ForwardRequest req;
  req.request_target = std::make_shared<const decltype(targets)>(*req_targets.get());
  std::vector<ForwardRequest> forward_reqs = {req};
  model_input->PrepareCutoffLayer(forward_reqs);
  EXPECT_EQ(model_input->cutoff_layer, 7);
}

#ifdef ENABLE_CUDA
// Test PrepareFlashRotary with flexible caching
TEST_F(ModelInputTest, PrepareFlashRotaryMlaFlexibleCacheTest) {
  // Dummy input req
  const int block_token_num = 2;
  const int batch_size = 2;
  int dummy_block_memory_id = 0;
  std::vector<int> forwarding_tokens_1 = {0, 1, 2, 4, 5, 6, 7};     // hit {0, 1, 2, 3, 4, 5}
  std::vector<int> forwarding_tokens_2 = {10, 11, 14, 15, 16, 17};  // hit {10, 11, 12, 13, 14, 15}
  std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks_1(3);
  std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks_2(2);
  flexible_cached_copy_tasks_1[0].Update(2, 2, dummy_block_memory_id, dummy_block_memory_id);
  flexible_cached_copy_tasks_1[1].Update(3, 4, dummy_block_memory_id, dummy_block_memory_id);
  flexible_cached_copy_tasks_1[2].Update(4, 5, dummy_block_memory_id, dummy_block_memory_id);
  flexible_cached_copy_tasks_2[0].Update(2, 4, dummy_block_memory_id, dummy_block_memory_id);
  flexible_cached_copy_tasks_2[1].Update(3, 5, dummy_block_memory_id, dummy_block_memory_id);
  // Construct forward requests as test input.
  std::vector<ForwardRequest> forward_reqs(batch_size);
  forward_reqs[0].forwarding_tokens = std::make_shared<std::vector<int>>(forwarding_tokens_1);
  forward_reqs[1].forwarding_tokens = std::make_shared<std::vector<int>>(forwarding_tokens_2);
  forward_reqs[0].kv_cached_token_num = 2;
  forward_reqs[1].kv_cached_token_num = 2;
  // flexible_cache_len 是 flexible_cached_copy_tasks 的大小
  forward_reqs[0].flexible_cache_len = flexible_cached_copy_tasks_1.size();
  forward_reqs[1].flexible_cache_len = flexible_cached_copy_tasks_2.size();
  // prefix_cache_len = kv_cached_token_num + flexible_cache_len
  forward_reqs[0].prefix_cache_len = forward_reqs[0].kv_cached_token_num + forward_reqs[0].flexible_cache_len;
  forward_reqs[1].prefix_cache_len = forward_reqs[1].kv_cached_token_num + forward_reqs[1].flexible_cache_len;
  forward_reqs[0].flexible_cached_copy_tasks = &flexible_cached_copy_tasks_1;
  forward_reqs[1].flexible_cached_copy_tasks = &flexible_cached_copy_tasks_2;

  const size_t total_tokens = forwarding_tokens_1.size() + forwarding_tokens_2.size();
  const size_t total_prefix_len = forward_reqs[0].prefix_cache_len + forward_reqs[1].prefix_cache_len;
  const size_t total_flexible_len = flexible_cached_copy_tasks_1.size() + flexible_cached_copy_tasks_2.size();

  const auto& env = Singleton<Environment>::GetInstance();
  CacheManagerConfig cache_manager_config;
  env->GetCacheManagerConfig(cache_manager_config);
  cache_manager_config.enable_prefix_caching = true;
  cache_manager_config.min_flexible_cache_num = block_token_num;
  env->SetCacheManagerConfig(cache_manager_config);
  env->UpdateModelConfig();

  RuntimeConfig runtime_config;
  env->GetRuntimeConfig(runtime_config);
  EXPECT_TRUE(runtime_config.enable_prefix_caching);
  EXPECT_TRUE(runtime_config.enable_flexible_caching);

  EXPECT_TRUE(model_config_->mla != nullptr);
  EXPECT_TRUE(model_input->enable_blocked_multi_token_forwarding_kv_);
  model_input->dp_total_prefix_len = total_prefix_len;

  // 确保所有 flexible caching 相关的 tensor 都有正确分配的内存
  // 这些 tensor 在 ModelInput 构造函数中只有当 runtime_config_.enable_flexible_caching 为 true 时才会被创建
  // 但由于构造函数从环境中重新获取配置，可能导致这些 tensor 没有被正确初始化
  auto& test_shared = *model_input->shared_attention_meta->GetStandard();
  if (test_shared.dp_dst_flexible_kv_cache_tensor.GetPtr<void>(false) == nullptr && total_flexible_len > 0) {
    test_shared.dp_dst_flexible_kv_cache_tensor.ReallocateMemory(MemoryLocation::LOCATION_DEVICE, TYPE_POINTER,
                                                                 {total_flexible_len});
  }
  // 设置 shape 以触发 PrepareFlashRotary 中的 flexible cache 处理逻辑
  test_shared.dp_dst_flexible_kv_cache_tensor.shape = {total_flexible_len};

  // 确保 dp_flexible_rotary_embedding_mask 有正确分配的内存
  if (test_shared.dp_flexible_rotary_embedding_mask.GetPtr<void>(false) == nullptr && total_tokens > 0) {
    test_shared.dp_flexible_rotary_embedding_mask.ReallocateMemory(MemoryLocation::LOCATION_DEVICE, TYPE_INT64,
                                                                   {total_tokens});
  }

  // 确保 dp_src_flexible_rotary_embedding_pos 有正确分配的内存
  if (test_shared.dp_src_flexible_rotary_embedding_pos.GetPtr<void>(false) == nullptr && total_tokens > 0) {
    test_shared.dp_src_flexible_rotary_embedding_pos.ReallocateMemory(MemoryLocation::LOCATION_DEVICE, TYPE_INT64,
                                                                      {total_tokens});
  }

  // 确保 dp_dst_flexible_rotary_embedding_pos 有正确分配的内存 (仅当 use_mla 为 true 时需要)
  if (model_config_->mla != nullptr &&
      test_shared.dp_dst_flexible_rotary_embedding_pos.GetPtr<void>(false) == nullptr && total_tokens > 0) {
    test_shared.dp_dst_flexible_rotary_embedding_pos.ReallocateMemory(MemoryLocation::LOCATION_DEVICE, TYPE_INT64,
                                                                      {total_tokens});
  }

  model_input->runtime_config_ = runtime_config;
  model_input->PrepareInputInfo(forward_reqs);
  EXPECT_EQ(model_input->flash_meta->dp_reqs.size(), forward_reqs.size());
  auto* flash_builder = static_cast<StandardFlashAttentionMetaBuilder*>(model_input->flash_builder_.get());
  auto& shared_meta = *model_input->shared_attention_meta;
  flash_builder->PrepareFlashRotary(*model_input->flash_meta, shared_meta, model_input->dp_total_prefix_len);

  // verify rotary_embedding_pos and rotary_embedding_mask
  std::vector<int64_t> host_rotary_embedding_pos(total_tokens - total_prefix_len);
  std::vector<int64_t> host_rotary_embedding_mask(total_tokens - total_prefix_len);
  std::vector<int64_t> host_src_flexible_rotary_embedding_pos(total_tokens);
  std::vector<int64_t> host_dst_flexible_rotary_embedding_pos(total_tokens);
  std::vector<int64_t> host_flexible_rotary_embedding_mask(total_tokens);

  Memcpy(host_rotary_embedding_pos.data(), model_input->flash_meta->rotary_embedding_pos.GetPtr<void>(),
         (total_tokens - total_prefix_len) * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(host_rotary_embedding_mask.data(), model_input->flash_meta->rotary_embedding_mask.GetPtr<void>(),
         (total_tokens - total_prefix_len) * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(host_src_flexible_rotary_embedding_pos.data(), test_shared.dp_src_flexible_rotary_embedding_pos.GetPtr<void>(),
         total_tokens * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(host_dst_flexible_rotary_embedding_pos.data(), test_shared.dp_dst_flexible_rotary_embedding_pos.GetPtr<void>(),
         total_tokens * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(host_flexible_rotary_embedding_mask.data(), test_shared.dp_flexible_rotary_embedding_mask.GetPtr<void>(),
         total_tokens * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST);

  int rope_idx = 0;
  int flexible_rope_idx = 0;
  for (int i = 0; i < batch_size; ++i) {
    int context_forwarding_token_num = forward_reqs[i].forwarding_tokens->size() - forward_reqs[i].prefix_cache_len;
    for (int idx = 0; idx < context_forwarding_token_num; ++idx) {
      EXPECT_EQ(host_rotary_embedding_pos[rope_idx], idx + forward_reqs[i].prefix_cache_len);
      EXPECT_EQ(host_rotary_embedding_mask[rope_idx], 1);
      rope_idx++;
    }

    for (size_t idx = 0; idx < forward_reqs[i].flexible_cached_copy_tasks->size(); ++idx) {
      auto& task = forward_reqs[i].flexible_cached_copy_tasks->at(idx);
      EXPECT_EQ(host_src_flexible_rotary_embedding_pos[flexible_rope_idx + task.dst_token_idx_], task.src_token_idx_);
      EXPECT_EQ(host_dst_flexible_rotary_embedding_pos[flexible_rope_idx + task.dst_token_idx_], task.dst_token_idx_);
    }

    for (size_t idx = 0; idx < forward_reqs[i].forwarding_tokens->size(); ++idx) {
      if (static_cast<int>(idx) >= forward_reqs[i].kv_cached_token_num &&
          static_cast<int>(idx) < forward_reqs[i].prefix_cache_len) {
        EXPECT_EQ(host_flexible_rotary_embedding_mask[flexible_rope_idx], 1);
      } else {
        EXPECT_EQ(host_flexible_rotary_embedding_mask[flexible_rope_idx], 0);
      }
      flexible_rope_idx++;
    }
  }
}
#endif

#ifdef ENABLE_CUDA
TEST_F(ModelInputTest, PrepareFlashMlaTest) {
  model_input->page_metas.clear();
  model_input->page_metas.emplace_back(model_input->attention_meta_creator_->CreatePagedAttentionMeta());
  // Creator is DeepSeekV3AttentionMetaCreator (injected in SetUp when use_mla=true),
  // so page_meta is actually a DeepSeekV3PagedAttentionMeta.
  auto& page_meta = static_cast<DeepSeekV3PagedAttentionMeta&>(*model_input->page_metas.back());
  page_meta.q_seq_len = 1;

  auto& shared_meta = *model_input->shared_attention_meta;
  auto& standard_shared = *shared_meta.GetStandard();
  auto& mla_shared = *shared_meta.GetMLA();
  auto& dsa_shared = *shared_meta.GetDSA();
  page_meta.input_length = standard_shared.input_length;
  mla_shared.num_splits.shape = {0};

  auto builder_config = MakeAttentionBuilderConfig();

  // 测试用例1: 当 dp_reqs 为空时，PrepareFlashMla 应该直接返回（空指针保护）
  ASSERT_TRUE(page_meta.dp_reqs.empty());
  PrepareFlashMla(page_meta.mla, page_meta.dsa, mla_shared, dsa_shared, static_cast<StandardAttentionMeta&>(page_meta),
                  builder_config);
  // 确保不崩溃，num_splits 未被修改
  EXPECT_EQ(mla_shared.num_splits.shape[0], 0u);

  // 测试用例2: 当所有条件满足时，PrepareFlashMla 应该填充 mla_meta
  model_config_->head_num = 16;
  model_input->runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
  page_meta.dp_reqs.resize(4);

  std::vector<int> input_lengths = {0, 20, 30, 40, 50};
  MemcpyAsync(page_meta.input_length.GetPtr<void>(), input_lengths.data(), input_lengths.size() * sizeof(int),
              MEMCPY_HOST_TO_DEVICE, model_input->context_->device->GetH2DStream());

  PrepareFlashMla(page_meta.mla, page_meta.dsa, mla_shared, dsa_shared, static_cast<StandardAttentionMeta&>(page_meta),
                  builder_config);

  llm_kernels::nvidia::FlashMlaWorkspaceMap flash_mla_workspace_map;
  llm_kernels::nvidia::GetNumSmParts(flash_mla_workspace_map, 16, 1, 0);
  if (flash_mla_workspace_map.num_sm_parts > 1) {
    int num_splits_cpu;
    MemcpyAsync(&num_splits_cpu, page_meta.mla.num_splits.GetPtr<void>(), sizeof(int), MEMCPY_DEVICE_TO_HOST,
                model_input->context_->device->GetH2DStream());
    StreamSynchronize(model_input->context_->device->GetH2DStream());
    EXPECT_EQ(num_splits_cpu, 0);
  }
}
#endif

#ifdef ENABLE_CUDA
TEST_F(ModelInputTest, PrepareNextNGatherIdxTest) {
  auto RandomNum = [](const size_t min, const size_t max) {
    static std::default_random_engine random_engine;
    return std::uniform_int_distribution<size_t>(min, max)(random_engine);
  };

  constexpr size_t kReqNum = 10;
  constexpr size_t kMaxReqLen = 1024;

  std::vector<ForwardRequest> forward_reqs(kReqNum);
  std::vector<std::vector<int>> req_tokens(kReqNum);
  for (size_t i = 0; i < kReqNum; ++i) {
    req_tokens[i].resize(RandomNum(0, kMaxReqLen));
    forward_reqs[i].forwarding_tokens = std::make_shared<std::vector<int>>(req_tokens[i]);
    forward_reqs[i].kv_cached_token_num = RandomNum(0, req_tokens[i].size());
    forward_reqs[i].req_id = i;
  }

  model_input->runtime_config_.mtp_step_num = 1;

  // Use MtpGatherIndexBuilder to exercise the current gather index pipeline.
  // The builder is the replacement for the old PrepareNextNGatherIdx logic:
  // - UpdateMainForward records each request's start position
  // - BuildGatherIndices generates the gather tensor from those positions
  const size_t max_token_num = kReqNum * kMaxReqLen;
  MtpGatherIndexBuilder builder(max_token_num, context_, /*rank=*/0);
  model_input->SetExternalGatherIdxBuilder(&builder);

  model_input->builder_config_->run_mode = RunMode::kMain;
  builder.UpdateMainForward(forward_reqs);

  size_t total_len = 0;
  for (size_t i = 0; i < forward_reqs.size(); ++i) {
    total_len += forward_reqs[i].forwarding_tokens->size() - forward_reqs[i].kv_cached_token_num;
  }

  model_input->builder_config_->run_mode = RunMode::kNextN;
  builder.BuildGatherIndices(forward_reqs);
  EXPECT_EQ(builder.GetGatherTensor()->shape.size(), 1);
  EXPECT_EQ(builder.GetGatherTensor()->shape[0], total_len);

  std::vector<size_t> host_idx_result(total_len);
  Memcpy(host_idx_result.data(), builder.GetGatherTensor()->GetPtr<void>(), total_len * sizeof(size_t),
         MEMCPY_DEVICE_TO_HOST);
  size_t result_i = 0, counter_i = 0;
  for (size_t i = 0; i < forward_reqs.size(); ++i) {
    const auto& req = forward_reqs[i];
    for (size_t token_i = 0; token_i < req.forwarding_tokens->size(); ++token_i) {
      if (token_i < static_cast<size_t>(req.kv_cached_token_num)) {
        continue;
      }
      EXPECT_EQ(host_idx_result[result_i++], counter_i++);
    }
  }
  EXPECT_EQ(host_idx_result.size(), result_i);
}
#endif

TEST_F(ModelInputTest, PrepareMRopePosTest) {
  // Set the model type to qwen2_vl to enable MRoPE tensor creation
  model_config_->type = "qwen2_vl";
  model_config_->rope_scaling_factor_config.mrope_section = std::vector<int>{16, 24, 24};
  model_input->CreateVLTensors();

  auto VerifyPrepareMRopePos = [&](const std::vector<ForwardRequest>& forward_reqs,
                                   const std::vector<int64_t>& expected_mrotary_embedding_pos,
                                   const std::vector<int64_t>& expected_offsets) {
    EXPECT_EQ(model_input->dp_mrotary_embedding_pos.shape.size(), 2);
    EXPECT_GE(model_input->dp_mrotary_embedding_pos.shape[1], expected_mrotary_embedding_pos.size());

    // Verify the offsets.
    EXPECT_EQ(expected_offsets.size(), forward_reqs.size());
    for (size_t i = 0; i < forward_reqs.size(); i++) {
      EXPECT_EQ(*forward_reqs[i].mrotary_embedding_pos_offset, expected_offsets[i]);
    }

    // Verify the mrotary_embedding_pos tensor.
    const size_t total_pos_count = expected_mrotary_embedding_pos.size();
    std::vector<int64_t> actual_mrotary_embedding_pos(total_pos_count);
    Memcpy(actual_mrotary_embedding_pos.data(), model_input->dp_mrotary_embedding_pos.GetPtr<void>(),
           total_pos_count * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST);
    for (size_t i = 0; i < total_pos_count; i++) {
      EXPECT_EQ(actual_mrotary_embedding_pos[i], expected_mrotary_embedding_pos[i]);
    }
  };

  // Test for each selected batch size.
  for (const int batch_size : {1, 3, 4}) {
    std::vector<ForwardRequest> forward_reqs;
    std::vector<std::vector<int>> output_tokens;
    std::vector<EmbeddingSlice> embedding_slices;
    std::vector<int64_t> mrotary_offsets;
    // Store torch tensors to keep them alive during the test
    std::vector<torch::Tensor> pos_tensors_storage;
    std::vector<torch::Tensor> offset_tensors_storage;

    // Reserve memory to avoid memory address being moved.
    forward_reqs.reserve(batch_size);
    output_tokens.reserve(batch_size);
    embedding_slices.reserve(batch_size);
    mrotary_offsets.reserve(batch_size);
    pos_tensors_storage.reserve(batch_size);
    offset_tensors_storage.reserve(batch_size);

    std::vector<int64_t> expected_mrotary_embedding_pos;
    std::vector<int64_t> expected_offsets;

    // Create a mix of plain text and visual inputs
    for (int i = 0; i < batch_size; i++) {
      ForwardRequest forward_req;
      const size_t token_size = 10 + i * 5;
      output_tokens.emplace_back(token_size);
      forward_req.forwarding_tokens = std::make_shared<std::vector<int>>(output_tokens.back());
      EmbeddingSlice embedding_slice;
      embedding_slices.push_back(std::move(embedding_slice));
      forward_req.input_refit_embedding = &embedding_slices.back();
      mrotary_offsets.push_back(0);
      forward_req.mrotary_embedding_pos_offset = &mrotary_offsets.back();

      // Alternate between plain text and visual input
      if (i % 2 == 0) {
        // Plain text input (empty additional_tensors)
        // For plain text, the function creates positions where each triplet is [i, i, i]
        int64_t num_tokens = forward_req.forwarding_tokens->size();
        for (int64_t j = 0; j < num_tokens; ++j) {
          expected_mrotary_embedding_pos.push_back(j);
          expected_mrotary_embedding_pos.push_back(j);
          expected_mrotary_embedding_pos.push_back(j);
        }
        expected_offsets.push_back(0);
      } else {
        // Visual input (non-empty additional_tensors)
        // Create position tensor with deterministic values for testing
        torch::Tensor pos_tensor = torch::randint(0, 100, {static_cast<int64_t>(token_size * 3)}, torch::kInt64);
        int64_t offset_value = i * 10;
        torch::Tensor offset_tensor = torch::tensor(offset_value, torch::kInt64);
        // Store tensors to keep them alive
        pos_tensors_storage.push_back(pos_tensor);
        offset_tensors_storage.push_back(offset_tensor);
        auto pos_accessor = pos_tensor.data_ptr<int64_t>();
        for (int64_t j = 0; j < pos_tensor.numel(); j++) {
          expected_mrotary_embedding_pos.push_back(pos_accessor[j]);
        }
        expected_offsets.push_back(offset_value);
        // Add tensors to additional_tensors (convert torch::Tensor to ksana_llm::Tensor)
        Tensor ksana_pos_tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_INT64,
                                {static_cast<size_t>(token_size * 3)}, pos_tensors_storage.back().data_ptr(),
                                "pos_tensor");
        Tensor ksana_offset_tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_INT64, {1},
                                   offset_tensors_storage.back().data_ptr(), "offset_tensor");
        forward_req.input_refit_embedding->additional_tensors.push_back(ksana_pos_tensor);
        forward_req.input_refit_embedding->additional_tensors.push_back(ksana_offset_tensor);
      }
      forward_reqs.push_back(std::move(forward_req));
    }

    // Parse MRopePos.
    model_input->PrepareMRopePos(forward_reqs);

    // Check the result of VerifyPrepareMRopePos.
    VerifyPrepareMRopePos(forward_reqs, expected_mrotary_embedding_pos, expected_offsets);
  }

  // 续传场景（kv_cached > 0）：非 blocked 补 0 占位行，blocked 只生成有效行。
  {
    ForwardRequest forward_req;
    forward_req.forwarding_tokens = std::make_shared<std::vector<int>>(5);
    forward_req.kv_cached_token_num = 3;
    forward_req.prefix_cache_len = 3;
    EmbeddingSlice embedding_slice;
    forward_req.input_refit_embedding = &embedding_slice;
    int64_t mrotary_offset = 0;
    forward_req.mrotary_embedding_pos_offset = &mrotary_offset;
    ASSERT_EQ(forward_req.GetType(), ForwardRequestType::kFlash);
    std::vector<ForwardRequest> forward_reqs{forward_req};

    // 非 blocked：3 行零占位，然后位置 3、4。
    model_input->PrepareMRopePos(forward_reqs);
    VerifyPrepareMRopePos(forward_reqs, {0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 4, 4, 4}, {0});

    // blocked：不补 0 行，只有位置 3、4。
    model_input->enable_blocked_multi_token_forwarding_kv_ = true;
    model_input->PrepareMRopePos(forward_reqs);
    VerifyPrepareMRopePos(forward_reqs, {3, 3, 3, 4, 4, 4}, {0});
    model_input->enable_blocked_multi_token_forwarding_kv_ = false;
  }

  // Construct bad input.
  {
    std::vector<ForwardRequest> forward_reqs(1);
    std::vector<std::vector<int>> output_tokens(1, std::vector<int>(10));
    std::vector<EmbeddingSlice> embedding_slices(1);
    std::vector<int64_t> mrotary_offsets(1, 0);

    forward_reqs[0].forwarding_tokens = std::make_shared<std::vector<int>>(output_tokens[0]);
    forward_reqs[0].input_refit_embedding = &embedding_slices[0];
    forward_reqs[0].mrotary_embedding_pos_offset = &mrotary_offsets[0];

    {
      torch::Tensor pos_tensor = torch::randint(0, 100, {30}, torch::kInt64);
      forward_reqs[0].input_refit_embedding->additional_tensors.clear();
      // Convert torch::Tensor to ksana_llm::Tensor
      Tensor ksana_pos_tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_INT64, {30}, pos_tensor.data_ptr(),
                              "pos_tensor");
      forward_reqs[0].input_refit_embedding->additional_tensors.push_back(ksana_pos_tensor);

      EXPECT_THROW(
          try { model_input->PrepareMRopePos(forward_reqs); } catch (const std::runtime_error& e) {
            EXPECT_NE(strstr(e.what(), "additional_tensors must contain at least 2 tensors"), nullptr);
            throw;
          },
          std::runtime_error);
    }
  }
}

TEST_F(ModelInputTest, PrepareXDRopePosTest) {
  // Set the model type to arc_hunyuan_video to enable XDRoPE tensor creation
  model_config_->type = "arc_hunyuan_video";
  model_input->CreateVLTensors();

  auto VerifyPrepareXDRopePos = [&](const std::vector<ForwardRequest>& forward_reqs,
                                    const std::vector<int64_t>& expected_xdrotary_embedding_pos,
                                    const std::vector<int64_t>& expected_offsets) {
    EXPECT_EQ(model_input->dp_xdrotary_embedding_pos.shape.size(), 2);
    EXPECT_GE(model_input->dp_xdrotary_embedding_pos.shape[1], expected_xdrotary_embedding_pos.size());

    // Verify the offsets.
    EXPECT_EQ(expected_offsets.size(), forward_reqs.size());
    for (size_t i = 0; i < forward_reqs.size(); i++) {
      EXPECT_EQ(*forward_reqs[i].xdrotary_embedding_pos_offset, expected_offsets[i]);
    }

    // Verify the xdrotary_embedding_pos tensor.
    const size_t total_pos_count = expected_xdrotary_embedding_pos.size();
    std::vector<int64_t> actual_xdrotary_embedding_pos(total_pos_count);
    Memcpy(actual_xdrotary_embedding_pos.data(), model_input->dp_xdrotary_embedding_pos.GetPtr<void>(),
           total_pos_count * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST);
    for (size_t i = 0; i < total_pos_count; i++) {
      EXPECT_EQ(actual_xdrotary_embedding_pos[i], expected_xdrotary_embedding_pos[i]);
    }
  };

  // Test for each selected batch size.
  for (const int batch_size : {1, 3, 4}) {
    std::vector<ForwardRequest> forward_reqs;
    std::vector<std::vector<int>> output_tokens;
    std::vector<EmbeddingSlice> embedding_slices;
    std::vector<int64_t> xdrotary_offsets;
    // Store torch tensors to keep them alive during the test
    std::vector<torch::Tensor> pos_tensors_storage;
    std::vector<torch::Tensor> offset_tensors_storage;

    // Reserve memory to avoid memory address being moved.
    forward_reqs.reserve(batch_size);
    output_tokens.reserve(batch_size);
    embedding_slices.reserve(batch_size);
    xdrotary_offsets.reserve(batch_size);
    pos_tensors_storage.reserve(batch_size);
    offset_tensors_storage.reserve(batch_size);

    std::vector<int64_t> expected_xdrotary_embedding_pos;
    std::vector<int64_t> expected_offsets;

    // XDRoPE uses factor of 4 (compared to MRoPE's factor of 3)
    constexpr int kXDRotaryEmbeddingPosFactor = 4;

    // Create a mix of plain text and visual inputs
    for (int i = 0; i < batch_size; i++) {
      ForwardRequest forward_req;
      const size_t token_size = 10 + i * 5;
      output_tokens.emplace_back(token_size);
      forward_req.forwarding_tokens = std::make_shared<std::vector<int>>(output_tokens.back());
      EmbeddingSlice embedding_slice;
      embedding_slices.push_back(std::move(embedding_slice));
      forward_req.input_refit_embedding = &embedding_slices.back();
      xdrotary_offsets.push_back(0);
      forward_req.xdrotary_embedding_pos_offset = &xdrotary_offsets.back();

      // Alternate between plain text and visual input
      if (i % 2 == 0) {
        // Plain text input (empty additional_tensors)
        // For plain text, the function creates positions where each quadruplet is [i, i, i, i]
        int64_t list_size = forward_req.forwarding_tokens->size() * kXDRotaryEmbeddingPosFactor;
        for (int64_t j = 0; j < list_size; j += kXDRotaryEmbeddingPosFactor) {
          for (int t = 0; t < kXDRotaryEmbeddingPosFactor; ++t) {
            expected_xdrotary_embedding_pos.push_back(j);
          }
        }
        expected_offsets.push_back(0);
      } else {
        // Visual input (non-empty additional_tensors)
        // Create position tensor with deterministic values for testing
        torch::Tensor pos_tensor =
            torch::randint(0, 100, {static_cast<int64_t>(token_size * kXDRotaryEmbeddingPosFactor)}, torch::kInt64);
        int64_t offset_value = i * 10;
        torch::Tensor offset_tensor = torch::tensor(offset_value, torch::kInt64);
        // Store tensors to keep them alive
        pos_tensors_storage.push_back(pos_tensor);
        offset_tensors_storage.push_back(offset_tensor);
        auto pos_accessor = pos_tensor.data_ptr<int64_t>();
        for (int64_t j = 0; j < pos_tensor.numel(); j++) {
          expected_xdrotary_embedding_pos.push_back(pos_accessor[j]);
        }
        expected_offsets.push_back(offset_value);
        // Add tensors to additional_tensors (convert torch::Tensor to ksana_llm::Tensor)
        Tensor ksana_pos_tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_INT64,
                                {static_cast<size_t>(token_size * kXDRotaryEmbeddingPosFactor)},
                                pos_tensors_storage.back().data_ptr(), "pos_tensor");
        Tensor ksana_offset_tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_INT64, {1},
                                   offset_tensors_storage.back().data_ptr(), "offset_tensor");
        forward_req.input_refit_embedding->additional_tensors.push_back(ksana_pos_tensor);
        forward_req.input_refit_embedding->additional_tensors.push_back(ksana_offset_tensor);
      }
      forward_reqs.push_back(std::move(forward_req));
    }

    // Parse XDRopePos.
    model_input->PrepareXDRopePos(forward_reqs);

    // Check the result of VerifyPrepareXDRopePos.
    VerifyPrepareXDRopePos(forward_reqs, expected_xdrotary_embedding_pos, expected_offsets);
  }

  // Construct bad input.
  {
    std::vector<ForwardRequest> forward_reqs(1);
    std::vector<std::vector<int>> output_tokens(1, std::vector<int>(10));
    std::vector<EmbeddingSlice> embedding_slices(1);
    std::vector<int64_t> xdrotary_offsets(1, 0);

    forward_reqs[0].forwarding_tokens = std::make_shared<std::vector<int>>(output_tokens[0]);
    forward_reqs[0].input_refit_embedding = &embedding_slices[0];
    forward_reqs[0].xdrotary_embedding_pos_offset = &xdrotary_offsets[0];

    {
      torch::Tensor pos_tensor = torch::randint(0, 100, {40}, torch::kInt64);
      forward_reqs[0].input_refit_embedding->additional_tensors.clear();
      // Convert torch::Tensor to ksana_llm::Tensor
      Tensor ksana_pos_tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_INT64, {40}, pos_tensor.data_ptr(),
                              "pos_tensor");
      forward_reqs[0].input_refit_embedding->additional_tensors.push_back(ksana_pos_tensor);

      EXPECT_THROW(
          try { model_input->PrepareXDRopePos(forward_reqs); } catch (const std::runtime_error& e) {
            EXPECT_NE(strstr(e.what(), "additional_tensors must contain 2 tensors"), nullptr);
            throw;
          },
          std::runtime_error);
    }
  }
}

TEST_F(ModelInputTest, PrepareDeepstackTest) {
  // Configure model as qwen3_vl with DeepStack.
  constexpr int kNumDeepstackLayers = 2;
  constexpr int kHiddenSize = 16;
  model_config_->type = "qwen3_vl";
  model_config_->is_visual = true;
  model_config_->num_deepstack_layers = kNumDeepstackLayers;
  model_config_->hidden_units = kHiddenSize;
  model_config_->weight_data_type = TYPE_FP32;
  model_input->CreateVLTensors();

  // Verify pre-allocation in CreateVLTensors.
  EXPECT_EQ(model_input->deepstack_data.num_layers, kNumDeepstackLayers);
  EXPECT_EQ(model_input->deepstack_data.layer_embeds.size(), static_cast<size_t>(kNumDeepstackLayers));
  for (int i = 0; i < kNumDeepstackLayers; ++i) {
    EXPECT_EQ(model_input->deepstack_data.layer_embeds[i].shape.size(), 2u);
    EXPECT_EQ(model_input->deepstack_data.layer_embeds[i].shape[1], static_cast<size_t>(kHiddenSize));
  }

  // ---- Test case 1: No visual requests → deepstack_data should be inactive ----
  {
    std::vector<ForwardRequest> forward_reqs(1);
    std::vector<int> tokens(20);
    EmbeddingSlice embedding_slice;
    forward_reqs[0].forwarding_tokens = std::make_shared<std::vector<int>>(tokens);
    forward_reqs[0].input_refit_embedding = &embedding_slice;
    // kv_cached_token_num = 0, so GetType() returns kFlash but additional_tensors is empty (size < 5).

    model_input->PrepareDeepstack(forward_reqs);
    EXPECT_FALSE(model_input->deepstack_data.active);
    EXPECT_TRUE(model_input->deepstack_data.segments.empty());
    EXPECT_TRUE(model_input->deepstack_data.layer_to_deepstack_idx.empty());
  }

  // ---- Test case 2: Decode requests (kPage) → deepstack_data should be inactive ----
  {
    std::vector<ForwardRequest> forward_reqs(1);
    std::vector<int> tokens(5);
    EmbeddingSlice embedding_slice;
    forward_reqs[0].forwarding_tokens = std::make_shared<std::vector<int>>(tokens);
    forward_reqs[0].input_refit_embedding = &embedding_slice;
    forward_reqs[0].kv_cached_token_num = 4;  // GetInputIdsLength() = 1, kv_cached > 0 → kPage

    model_input->PrepareDeepstack(forward_reqs);
    EXPECT_FALSE(model_input->deepstack_data.active);
  }

  // ---- Test case 3: Single visual request → verify segments and layer mapping ----
  {
    constexpr int kTotalVisualTokens = 4;
    constexpr int kNumSegments = 2;
    const int32_t layer_ids[kNumDeepstackLayers] = {0, 3};
    const int32_t seg_starts[kNumSegments] = {2, 8};
    const int32_t seg_lengths[kNumSegments] = {2, 2};

    std::vector<ForwardRequest> forward_reqs(1);
    std::vector<int> tokens(20);
    EmbeddingSlice embedding_slice;
    forward_reqs[0].forwarding_tokens = std::make_shared<std::vector<int>>(tokens);
    forward_reqs[0].input_refit_embedding = &embedding_slice;

    // Build additional_tensors: [0]=mrope_pos, [1]=mrope_delta, [2]=seg_starts, [3]=seg_lengths,
    //                           [4]=layer_ids, [5]=embed_layer_0, [6]=embed_layer_1
    // Slots [0] and [1] are MRoPE-related, kept as placeholders.
    torch::Tensor dummy_pos = torch::zeros({static_cast<int64_t>(tokens.size() * 3)}, torch::kInt64);
    torch::Tensor dummy_delta = torch::zeros({1}, torch::kInt64);
    torch::Tensor seg_starts_t =
        torch::from_blob(const_cast<int32_t*>(seg_starts), {kNumSegments}, torch::kInt32).clone();
    torch::Tensor seg_lengths_t =
        torch::from_blob(const_cast<int32_t*>(seg_lengths), {kNumSegments}, torch::kInt32).clone();
    torch::Tensor layer_ids_t =
        torch::from_blob(const_cast<int32_t*>(layer_ids), {kNumDeepstackLayers}, torch::kInt32).clone();

    // Create per-layer embed tensors [total_visual_tokens, hidden_size] with known values.
    torch::Tensor embed_layer0 = torch::ones({kTotalVisualTokens, kHiddenSize}, torch::kFloat32) * 1.0f;
    torch::Tensor embed_layer1 = torch::ones({kTotalVisualTokens, kHiddenSize}, torch::kFloat32) * 2.0f;

    auto make_tensor = [](torch::Tensor& t, DataType dtype) {
      std::vector<size_t> shape;
      for (int64_t i = 0; i < t.dim(); ++i) shape.push_back(static_cast<size_t>(t.size(i)));
      return Tensor(MemoryLocation::LOCATION_HOST, dtype, shape, t.data_ptr(), "test");
    };

    embedding_slice.additional_tensors.push_back(make_tensor(dummy_pos, TYPE_INT64));
    embedding_slice.additional_tensors.push_back(make_tensor(dummy_delta, TYPE_INT64));
    embedding_slice.additional_tensors.push_back(make_tensor(seg_starts_t, TYPE_INT32));
    embedding_slice.additional_tensors.push_back(make_tensor(seg_lengths_t, TYPE_INT32));
    embedding_slice.additional_tensors.push_back(make_tensor(layer_ids_t, TYPE_INT32));
    embedding_slice.additional_tensors.push_back(make_tensor(embed_layer0, TYPE_FP32));
    embedding_slice.additional_tensors.push_back(make_tensor(embed_layer1, TYPE_FP32));

    model_input->PrepareDeepstack(forward_reqs);

    // Verify active state.
    EXPECT_TRUE(model_input->deepstack_data.active);

    // Verify layer mapping.
    EXPECT_EQ(model_input->deepstack_data.layer_to_deepstack_idx.size(), static_cast<size_t>(kNumDeepstackLayers));
    EXPECT_EQ(model_input->deepstack_data.layer_to_deepstack_idx[0], 0);
    EXPECT_EQ(model_input->deepstack_data.layer_to_deepstack_idx[3], 1);

    // Verify segments.
    EXPECT_EQ(model_input->deepstack_data.segments.size(), static_cast<size_t>(kNumSegments));
    // Segment 0: batch_pos = 0 + 2, embed_offset = 0 + 0, length = 2
    EXPECT_EQ(model_input->deepstack_data.segments[0].batch_pos, 2);
    EXPECT_EQ(model_input->deepstack_data.segments[0].embed_offset, 0);
    EXPECT_EQ(model_input->deepstack_data.segments[0].length, 2);
    // Segment 1: batch_pos = 0 + 8, embed_offset = 0 + 2, length = 2
    EXPECT_EQ(model_input->deepstack_data.segments[1].batch_pos, 8);
    EXPECT_EQ(model_input->deepstack_data.segments[1].embed_offset, 2);
    EXPECT_EQ(model_input->deepstack_data.segments[1].length, 2);
  }

  // ---- Test case 4: Multiple visual requests → verify batch_offset accumulation ----
  {
    constexpr int kTokens0 = 10;
    constexpr int kTokens1 = 15;
    constexpr int kVisual0 = 3;
    constexpr int kVisual1 = 2;

    const int32_t layer_ids[kNumDeepstackLayers] = {1, 5};
    const int32_t seg_starts0[1] = {4};
    const int32_t seg_lengths0[1] = {kVisual0};
    const int32_t seg_starts1[1] = {6};
    const int32_t seg_lengths1[1] = {kVisual1};

    std::vector<ForwardRequest> forward_reqs(2);
    std::vector<int> tokens0(kTokens0);
    std::vector<int> tokens1(kTokens1);
    EmbeddingSlice slice0, slice1;
    forward_reqs[0].forwarding_tokens = std::make_shared<std::vector<int>>(tokens0);
    forward_reqs[0].input_refit_embedding = &slice0;
    forward_reqs[1].forwarding_tokens = std::make_shared<std::vector<int>>(tokens1);
    forward_reqs[1].input_refit_embedding = &slice1;

    auto make_tensor = [](torch::Tensor& t, DataType dtype) {
      std::vector<size_t> shape;
      for (int64_t i = 0; i < t.dim(); ++i) shape.push_back(static_cast<size_t>(t.size(i)));
      return Tensor(MemoryLocation::LOCATION_HOST, dtype, shape, t.data_ptr(), "test");
    };

    // Keep tensors alive.
    std::vector<torch::Tensor> storage;

    auto build_additional_tensors = [&](EmbeddingSlice& slice, int token_count, const int32_t* starts,
                                        const int32_t* lengths, int num_segs, int num_visual) {
      storage.push_back(torch::zeros({static_cast<int64_t>(token_count * 3)}, torch::kInt64));
      storage.push_back(torch::zeros({1}, torch::kInt64));
      storage.push_back(torch::from_blob(const_cast<int32_t*>(starts), {num_segs}, torch::kInt32).clone());
      storage.push_back(torch::from_blob(const_cast<int32_t*>(lengths), {num_segs}, torch::kInt32).clone());
      storage.push_back(
          torch::from_blob(const_cast<int32_t*>(layer_ids), {kNumDeepstackLayers}, torch::kInt32).clone());
      for (int l = 0; l < kNumDeepstackLayers; ++l) {
        storage.push_back(torch::ones({num_visual, kHiddenSize}, torch::kFloat32) * static_cast<float>(l + 1));
      }
      size_t base = storage.size() - (5 + kNumDeepstackLayers);
      for (size_t i = base; i < storage.size(); ++i) {
        slice.additional_tensors.push_back(make_tensor(storage[i], i - base < 2 ? TYPE_INT64 : TYPE_INT32));
      }
      // Fix dtypes for embed tensors (last kNumDeepstackLayers).
      for (int l = 0; l < kNumDeepstackLayers; ++l) {
        slice.additional_tensors[5 + l].dtype = TYPE_FP32;
      }
    };

    build_additional_tensors(slice0, kTokens0, seg_starts0, seg_lengths0, 1, kVisual0);
    build_additional_tensors(slice1, kTokens1, seg_starts1, seg_lengths1, 1, kVisual1);

    model_input->PrepareDeepstack(forward_reqs);

    EXPECT_TRUE(model_input->deepstack_data.active);
    EXPECT_EQ(model_input->deepstack_data.segments.size(), 2u);

    // Request 0: batch_offset=0, seg batch_pos = 0 + 4 = 4
    EXPECT_EQ(model_input->deepstack_data.segments[0].batch_pos, 4);
    EXPECT_EQ(model_input->deepstack_data.segments[0].embed_offset, 0);
    EXPECT_EQ(model_input->deepstack_data.segments[0].length, kVisual0);

    // Request 1: batch_offset=10, seg batch_pos = 10 + 6 = 16
    EXPECT_EQ(model_input->deepstack_data.segments[1].batch_pos, kTokens0 + 6);
    EXPECT_EQ(model_input->deepstack_data.segments[1].embed_offset, kVisual0);
    EXPECT_EQ(model_input->deepstack_data.segments[1].length, kVisual1);

    // Verify layer mapping.
    EXPECT_EQ(model_input->deepstack_data.layer_to_deepstack_idx.at(1), 0);
    EXPECT_EQ(model_input->deepstack_data.layer_to_deepstack_idx.at(5), 1);
  }

  // ---- Test case 5: Bad input — insufficient additional_tensors → should throw ----
  {
    const int32_t layer_ids[kNumDeepstackLayers] = {0, 1};
    const int32_t seg_starts[1] = {0};
    const int32_t seg_lengths[1] = {2};

    std::vector<ForwardRequest> forward_reqs(1);
    std::vector<int> tokens(10);
    EmbeddingSlice embedding_slice;
    forward_reqs[0].forwarding_tokens = std::make_shared<std::vector<int>>(tokens);
    forward_reqs[0].input_refit_embedding = &embedding_slice;

    auto make_tensor = [](torch::Tensor& t, DataType dtype) {
      std::vector<size_t> shape;
      for (int64_t i = 0; i < t.dim(); ++i) shape.push_back(static_cast<size_t>(t.size(i)));
      return Tensor(MemoryLocation::LOCATION_HOST, dtype, shape, t.data_ptr(), "test");
    };

    torch::Tensor dummy_pos = torch::zeros({30}, torch::kInt64);
    torch::Tensor dummy_delta = torch::zeros({1}, torch::kInt64);
    torch::Tensor seg_starts_t = torch::from_blob(const_cast<int32_t*>(seg_starts), {1}, torch::kInt32).clone();
    torch::Tensor seg_lengths_t = torch::from_blob(const_cast<int32_t*>(seg_lengths), {1}, torch::kInt32).clone();
    torch::Tensor layer_ids_t =
        torch::from_blob(const_cast<int32_t*>(layer_ids), {kNumDeepstackLayers}, torch::kInt32).clone();
    // Only provide 5 tensors (missing per-layer embeds for 2 deepstack layers).
    embedding_slice.additional_tensors.push_back(make_tensor(dummy_pos, TYPE_INT64));
    embedding_slice.additional_tensors.push_back(make_tensor(dummy_delta, TYPE_INT64));
    embedding_slice.additional_tensors.push_back(make_tensor(seg_starts_t, TYPE_INT32));
    embedding_slice.additional_tensors.push_back(make_tensor(seg_lengths_t, TYPE_INT32));
    embedding_slice.additional_tensors.push_back(make_tensor(layer_ids_t, TYPE_INT32));
    // Missing embed tensors for 2 layers → should throw.

    EXPECT_THROW(
        try { model_input->PrepareDeepstack(forward_reqs); } catch (const std::runtime_error& e) {
          EXPECT_NE(strstr(e.what(), "additional_tensors must have at least 5 + num_deepstack_layers elements"),
                    nullptr);
          throw;
        },
        std::runtime_error);
  }
}

#if defined(ENABLE_ACL) || defined(ENABLE_KUNLUN)

class MockBlockAllocatorForATB : public BlockAllocatorInterface {
 public:
  explicit MockBlockAllocatorForATB(void* base_ptr) : base_ptr_(base_ptr) {}
  void PreAllocateBlocks() override {}
  void Clear() override {}
  Status AllocateBlocks(size_t block_num, std::vector<int>& blocks) override { return Status(); }
  Status FreeBlocks(const std::vector<int>& blocks) override { return Status(); }
  Status GetBlockPtrs(const std::vector<int>& blocks, std::vector<void*>& addrs) override { return Status(); }
  Status AppendBlockPtrs(const std::vector<int>& blocks, std::vector<void*>& addrs) override { return Status(); }
  void* GetBlocksBasePtr() override { return base_ptr_; }
  int GetBlocksBaseId() override { return 0; }
  size_t GetFreeBlockNumber() override { return 0; }
  size_t GetUsedBlockNumber() override { return 0; }

 private:
  void* base_ptr_;
};

class MockBlockAllocatorGroupForATB : public BlockAllocatorGroupInterface {
 public:
  MockBlockAllocatorGroupForATB(size_t device_block_num, void* base_ptr)
      : config_({/*.devices=*/{0}, /*.device_block_num=*/device_block_num, /*.host_block_num=*/0, /*.block_size=*/0}),
        allocator_(std::make_shared<MockBlockAllocatorForATB>(base_ptr)) {}

  std::vector<int> GetBlockAllocatorDevices() const override { return config_.devices; }
  std::shared_ptr<BlockAllocatorInterface> GetHostBlockAllocator() const override { return nullptr; }
  std::shared_ptr<BlockAllocatorInterface> GetDeviceBlockAllocator(int index = 0) const override { return allocator_; }
  const BlockAllocatorGroupConfig& GetBlockAllocatorGroupConfig() const override { return config_; }

 private:
  BlockAllocatorGroupConfig config_;
  std::shared_ptr<BlockAllocatorInterface> allocator_;
};

class MockBlockAllocatorManagerForATB : public BlockAllocatorManagerInterface {
 public:
  MockBlockAllocatorManagerForATB(size_t device_block_num, void* base_ptr)
      : group_(std::make_shared<MockBlockAllocatorGroupForATB>(device_block_num, base_ptr)) {}

  void Initialize(const BlockAllocatorManagerConfig& config) override {}
  std::shared_ptr<BlockAllocatorGroupInterface> GetBlockAllocatorGroup(int group_id) override { return group_; }

 private:
  std::shared_ptr<BlockAllocatorGroupInterface> group_;
};

// Test fixture for PrepareATBKVCache.
//
// Builds a throwaway yaml + config.json under the temp dir at SetUp (and removes them at TearDown),
// modeled on examples/ksana_llm_kimi_k26_kunlun.yaml but trimmed to a single-device DeepSeek-V3 MLA
// setup. This keeps the important knobs (tensor_para_size, block_token_num, DeepSeek-V3 model_type,
// num_attention_heads, kv_lora_rank, ...) visible in the test itself instead of depending on a real
// absolute model dir (e.g. /data1/klx/Kimi-K2.6-klx-w4a8-gptq) or an 8-device environment.
// See environment_test.cpp's ConnectorConfigInitialization for the same temp-yaml pattern.
class ATBKVCacheTestBase : public testing::Test {
 protected:
  void SetUp() override {
    int rank = 0;

    // 1) 在临时目录下生成一个最小化的 DeepSeek-V3 config.json 和一个单卡 yaml。
    // 路径中嵌入 PID 做隔离，避免同机并发 CI 进程互相覆盖/删除临时文件。
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    const std::string pid_suffix = std::to_string(getpid());
    temp_yaml_path_ = (temp_dir / ("ksana_atb_kvcache_test_" + pid_suffix + ".yaml")).string();
    temp_model_dir_ = (temp_dir / ("ksana_atb_kvcache_test_model_" + pid_suffix)).string();

    if (std::filesystem::exists(temp_model_dir_)) {
      std::filesystem::remove_all(temp_model_dir_);
    }
    std::filesystem::create_directory(temp_model_dir_);

    // 最小化 config.json：只保留解析必需字段（architectures / model_type / torch_dtype）
    // 以及单测断言用到的字段（num_attention_heads=64、kv_lora_rank=512）。use_mla 由
    // deepseek_v3 分支恒置为 true。
    {
      std::ofstream config_json(std::filesystem::path(temp_model_dir_) / "config.json");
      config_json << "{\n";
      if (use_qwen_mha_config_) {
        config_json << "  \"architectures\": [\"Qwen3ForCausalLM\"],\n";
        config_json << "  \"model_type\": \"qwen3\",\n";
        config_json << "  \"torch_dtype\": \"bfloat16\",\n";
        config_json << "  \"hidden_size\": 512,\n";
        config_json << "  \"intermediate_size\": 1024,\n";
        config_json << "  \"num_attention_heads\": 4,\n";
        config_json << "  \"num_key_value_heads\": 2,\n";
        config_json << "  \"head_dim\": 128,\n";
        config_json << "  \"vocab_size\": 1024,\n";
        config_json << "  \"rms_norm_eps\": 0.000001,\n";
        config_json << "  \"num_hidden_layers\": 4,\n";
        config_json << "  \"max_position_embeddings\": 4096\n";
      } else {
        config_json << "  \"architectures\": [\"DeepseekV3ForCausalLM\"],\n";
        config_json << "  \"model_type\": \"deepseek_v3\",\n";
        config_json << "  \"torch_dtype\": \"bfloat16\",\n";
        config_json << "  \"hidden_size\": 7168,\n";
        config_json << "  \"num_attention_heads\": 64,\n";  // -> model_config.head_num == 64
        config_json << "  \"num_hidden_layers\": 4,\n";     // 少量层即可，单测按 layer_num_on_node_ 动态取值
        config_json << "  \"kv_lora_rank\": 512,\n";        // -> mla_config.kv_lora_rank == 512
        config_json << "  \"max_position_embeddings\": 4096\n";
      }
      config_json << "}\n";
    }

    // 最小化 yaml：源自 ksana_llm_kimi_k26_kunlun.yaml，但改为单卡、关键参数直接可见。
    {
      std::ofstream yaml(temp_yaml_path_);
      yaml << "setting:\n";
      yaml << "  global:\n";
      yaml << "    tensor_para_size: 1\n";
      yaml << "    pipeline_para_size: 1\n";
      yaml << "    attn_data_para_size: 1\n";
      yaml << "    expert_para_size: 1\n";
      if (enable_graph_mode_) {
        // graph 相关用例：保持 XPU graph 开启。enable_cuda_graph 与 enable_kunlun_mixed_forward
        // 在 ParseRuntimeConfig 中互斥（KLLM_CHECK_WITH_INFO fail-fast），须显式关闭后者。
        yaml << "    enable_cuda_graph: true\n";
        yaml << "    enable_kunlun_mixed_forward: false\n";
      } else {
        // 其它用例：关闭 XPU graph，走常规路径（断言均为模式无关或已覆盖非 graph 分支）。
        yaml << "    enable_cuda_graph: false\n";
      }
      yaml << "  batch_scheduler:\n";
      if (use_qwen_mha_config_) {
        yaml << "    enable_auto_prefix_cache: true\n";
      }
      yaml << "    max_step_tokens: 4096\n";
      yaml << "    max_batch_size: 32\n";
      yaml << "    max_token_len: 4096\n";
      yaml << "  block_manager:\n";
      yaml << "    block_token_num: 64\n";
      yaml << "    reserved_device_memory_ratio: 0.05\n";
      yaml << "    block_host_memory_factor: 0.0\n";
      yaml << "  attn_backend:\n";
      yaml << "    enable_blocked_multi_token_forwarding_kv: false\n";
      yaml << "model_spec:\n";
      yaml << "  base_model:\n";
      yaml << "    model_dir: \"" << temp_model_dir_ << "\"\n";
    }

    // 2) 解析临时 yaml 并按单卡初始化。
    const auto& env = Singleton<Environment>::GetInstance();
    env->ParseConfig(temp_yaml_path_);

    auto context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(1, 1, 1, env));
    context->global->InitDistributedConfig();
    context->device = std::make_shared<DeviceContext>(1);

    auto model_config = env->GetBaseModelConfig();

    InitPipelineConfigForTest(env, *model_config);
    auto block_cache_layout = GetTestModelCacheLayout(env);
    env->InitializeBlockManagerConfig(block_cache_layout);
    BlockManagerConfig block_manager_config;
    env->GetBlockManagerConfig(block_manager_config);
    block_manager_config.block_host_memory_factor = 0.0;
    block_manager_config.device_allocator_config.blocks_num = 10;
    block_manager_config.host_allocator_config.blocks_num = block_manager_config.device_allocator_config.blocks_num;
    env->SetBlockManagerConfig(block_manager_config);

    RuntimeConfig runtime_config;
    env->GetRuntimeConfig(runtime_config);

    // Override tensor_para_size to 1 for single-device test
    runtime_config.parallel_basic_config.attn_tensor_parallel_size = 1;
    runtime_config.parallel_basic_config.tensor_parallel_size = 1;
    env->schedule_config_parser_.runtime_config_ = runtime_config;

    model_input = std::make_unique<ModelInput>(runtime_config, rank, context, block_cache_layout);
  }

  void TearDown() override {
    try {
      if (!temp_yaml_path_.empty() && std::filesystem::exists(temp_yaml_path_)) {
        std::filesystem::remove(temp_yaml_path_);
      }
      if (!temp_model_dir_.empty() && std::filesystem::exists(temp_model_dir_)) {
        std::filesystem::remove_all(temp_model_dir_);
      }
    } catch (const std::exception&) {
      // best-effort cleanup
    }
  }

  // Kimi-K2.6 config is parsed as DeepSeekV3Config; ModelInput reads the mla pointer from the
  // Environment-held BaseModelConfig, so tests switch MHA/MLA by mutating that pointer in place.
  std::shared_ptr<DeepSeekV3Config> GetKimiConfig() {
    return std::static_pointer_cast<DeepSeekV3Config>(Singleton<Environment>::GetInstance()->GetBaseModelConfig());
  }

  // Wire up the EAGLE3 draft-pool geometry + ATB tensors that the ModelInput ctor only allocates when a
  // "draft-kv-cache" block layout exists. The test's minimal DeepSeek-V3 layout has none, so we set the
  // private draft fields directly (-fno-access-control makes this legal in the test TU) to exercise
  // PrepareATBDraftKVCache in isolation. Placeholder k/v base shape[0]=1 forces the first-call rebuild.
  void SetupDraftPool(size_t kv_head_num, size_t size_per_head, size_t draft_block_size) {
    const size_t block_token_num =
        static_cast<size_t>(model_input->runtime_config_.attn_backend_config.block_token_num);
    model_input->draft_kv_head_num_ = kv_head_num;
    model_input->draft_size_per_head_ = size_per_head;
    model_input->draft_block_size_ = draft_block_size;
    constexpr size_t kDraftCap = 4096;
    model_input->draft_layers_slot_mapping = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kDraftCap});
    model_input->draft_layers_block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kDraftCap});
    model_input->draft_k_cache_blocks_base =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {1, block_token_num, kv_head_num, size_per_head});
    model_input->draft_v_cache_blocks_base =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {1, block_token_num, kv_head_num, size_per_head});
  }

 protected:
  // graph 相关用例在派生类构造函数中置 true（先于 SetUp 执行），SetUp 生成 yaml 时据此开启 XPU graph。
  bool enable_graph_mode_ = false;
  bool use_qwen_mha_config_ = false;
  std::unique_ptr<ModelInput> model_input;
  std::string temp_yaml_path_;
  std::string temp_model_dir_;
};

// 非 graph 路径用例：enable_cuda_graph=false（基类默认）。
class ATBKVCacheTest : public ATBKVCacheTestBase {};

// graph 相关用例：XPU graph 开启，同时显式关闭 enable_kunlun_mixed_forward 以通过互斥校验。
class ATBKVCacheGraphTest : public ATBKVCacheTestBase {
 public:
  ATBKVCacheGraphTest() { enable_graph_mode_ = true; }
};

// Test PrepareATBKVCache for MHA model (use_mla = false) in single-token (decode) mode
// Uses Kimi-K2.6 config but overrides use_mla to false to simulate MHA
TEST_F(ATBKVCacheTest, PrepareATBKVCacheMHADecodeTest) {
  GetKimiConfig()->mla = nullptr;

  const int layer_num = model_input->layer_num_on_node_;
  const int block_token_num = model_input->runtime_config_.attn_backend_config.block_token_num;
  const size_t device_block_num = 10;

  char fake_base[1024];
  void* base_ptr = static_cast<void*>(fake_base);
  auto mock_manager = std::make_shared<MockBlockAllocatorManagerForATB>(device_block_num, base_ptr);

  const int batch_size = 3;
  std::vector<ForwardRequest> forward_reqs(batch_size);
  std::vector<std::shared_ptr<std::vector<int>>> tokens_storage(batch_size);

  // seq_lens: request 0 has 5 tokens, request 1 has 10, request 2 has 3
  std::vector<int> seq_lens = {5, 10, 3};
  // For MHA: kv_multiplier=2, block IDs are multiples of layer_num*2
  std::vector<std::vector<int32_t>> block_ids = {
      {0, static_cast<int32_t>(layer_num * 2)},
      {0, static_cast<int32_t>(layer_num * 2), static_cast<int32_t>(layer_num * 2 * 2)},
      {static_cast<int32_t>(layer_num * 2)}};

  for (int i = 0; i < batch_size; ++i) {
    tokens_storage[i] = std::make_shared<std::vector<int>>(seq_lens[i], 0);
    forward_reqs[i].forwarding_tokens = tokens_storage[i];
    forward_reqs[i].kv_cached_token_num = seq_lens[i] - 1;
    forward_reqs[i].prefix_cache_len = 0;
    forward_reqs[i].attn_dp_group_id = 0;
    forward_reqs[i].block_allocator_manager =
        std::reinterpret_pointer_cast<BlockAllocatorManager>(std::shared_ptr<BlockAllocatorManagerInterface>(
            mock_manager, static_cast<BlockAllocatorManagerInterface*>(mock_manager.get())));
    forward_reqs[i].atb_kv_cache_base_blk_ids = block_ids[i];
    forward_reqs[i].kv_cache_ptrs.resize(block_ids[i].size(), nullptr);
  }

  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/false);

  // Verify context_len_host
  for (int i = 0; i < batch_size; ++i) {
    EXPECT_EQ(model_input->context_len_host.GetPtr<int32_t>()[i], seq_lens[i]);
  }

  // Verify atb_attention_attr
  size_t slot_mapping_dim_1 = model_input->atb_attention_attr.GetPtr<uint64_t>()[0];
  size_t max_num_blocks_per_query = model_input->atb_attention_attr.GetPtr<uint64_t>()[1];
  EXPECT_EQ(slot_mapping_dim_1, static_cast<size_t>(batch_size));
  // In XPU graph mode (enable_cuda_graph=true) decode pins max_num_blocks_per_query to
  // graph_fixed_max_blocks_per_query_ (= ceil(max_seq_len / block_token_num)) so graph replay reads a fixed
  // stride; otherwise it is the block count of the longest request in the batch (max of {2, 3, 1} = 3).
  size_t expected_max_blocks =
      model_input->xpu_graph_mode_ ? model_input->graph_fixed_max_blocks_per_query_ : static_cast<size_t>(3);
  EXPECT_EQ(max_num_blocks_per_query, expected_max_blocks);

  // Verify layers_slot_mapping_host for single-token (decode) mode
  // For MHA: adjusted_blk = base_blk (no division)
  for (int layer_idx = 0; layer_idx < layer_num; ++layer_idx) {
    for (int req_idx = 0; req_idx < batch_size; ++req_idx) {
      int seq_len = seq_lens[req_idx];
      int last_token_block_idx = (seq_len - 1) / block_token_num;
      int32_t base_blk = block_ids[req_idx][last_token_block_idx];
      int32_t adjusted_blk = base_blk;  // MHA: no adjustment
      int32_t expected_slot = (adjusted_blk + layer_idx) * block_token_num + ((seq_len - 1) % block_token_num);
      EXPECT_EQ(model_input->layers_slot_mapping_host[layer_idx * slot_mapping_dim_1 + req_idx], expected_slot)
          << "Mismatch at layer=" << layer_idx << " req=" << req_idx;
    }
  }

  // Verify layers_block_table_host for single-token (decode) mode
  for (int layer_idx = 0; layer_idx < layer_num; ++layer_idx) {
    for (int req_idx = 0; req_idx < batch_size; ++req_idx) {
      for (size_t blk_idx = 0; blk_idx < block_ids[req_idx].size(); ++blk_idx) {
        int32_t adjusted_blk = block_ids[req_idx][blk_idx];  // MHA: no adjustment
        int32_t expected = adjusted_blk + layer_idx;
        size_t idx = layer_idx * batch_size * max_num_blocks_per_query + req_idx * max_num_blocks_per_query + blk_idx;
        EXPECT_EQ(model_input->layers_block_table_host[idx], expected)
            << "Mismatch at layer=" << layer_idx << " req=" << req_idx << " blk=" << blk_idx;
      }
      // 空列 pad 跟 block_table_unused_id_（昇腾 -1，昆仑 0）。
      for (size_t blk_idx = block_ids[req_idx].size(); blk_idx < max_num_blocks_per_query; ++blk_idx) {
        size_t idx = layer_idx * batch_size * max_num_blocks_per_query + req_idx * max_num_blocks_per_query + blk_idx;
        EXPECT_EQ(model_input->layers_block_table_host[idx], model_input->block_table_unused_id_)
            << "Padding mismatch at layer=" << layer_idx << " req=" << req_idx << " blk=" << blk_idx;
      }
    }
  }
}

// Test PrepareATBKVCache for MLA model (use_mla = true, native Kimi-K2.6 config) in single-token (decode) mode
TEST_F(ATBKVCacheTest, PrepareATBKVCacheMLADecodeTest) {
  // Kimi-K2.6 is DeepSeek-V3 architecture with MLA, verify config loaded correctly
  ASSERT_NE(GetKimiConfig()->mla, nullptr);
  EXPECT_EQ(GetKimiConfig()->head_num, 64);  // num_attention_heads from config.json
  EXPECT_EQ(GetKimiConfig()->mla_config.kv_lora_rank, 512);

  const int layer_num = model_input->layer_num_on_node_;
  const int block_token_num = model_input->runtime_config_.attn_backend_config.block_token_num;
  const size_t device_block_num = 10;

  char fake_base[1024];
  void* base_ptr = static_cast<void*>(fake_base);
  auto mock_manager = std::make_shared<MockBlockAllocatorManagerForATB>(device_block_num, base_ptr);

  const int batch_size = 2;
  std::vector<ForwardRequest> forward_reqs(batch_size);
  std::vector<std::shared_ptr<std::vector<int>>> tokens_storage(batch_size);

  std::vector<int> seq_lens = {7, 4};
  // For MLA: BuildFlatKVCacheBlkIds bakes the ×1 K/V factor into the block id (original_id * layer_num),
  // so the consumer uses the id directly (adjusted_blk = base_blk, no /2).
  std::vector<std::vector<int32_t>> block_ids = {
      {static_cast<int32_t>(layer_num * 0), static_cast<int32_t>(layer_num * 1)},
      {static_cast<int32_t>(layer_num * 2)}};

  for (int i = 0; i < batch_size; ++i) {
    tokens_storage[i] = std::make_shared<std::vector<int>>(seq_lens[i], 0);
    forward_reqs[i].forwarding_tokens = tokens_storage[i];
    forward_reqs[i].kv_cached_token_num = seq_lens[i] - 1;
    forward_reqs[i].prefix_cache_len = 0;
    forward_reqs[i].attn_dp_group_id = 0;
    forward_reqs[i].block_allocator_manager =
        std::reinterpret_pointer_cast<BlockAllocatorManager>(std::shared_ptr<BlockAllocatorManagerInterface>(
            mock_manager, static_cast<BlockAllocatorManagerInterface*>(mock_manager.get())));
    forward_reqs[i].atb_kv_cache_base_blk_ids = block_ids[i];
    forward_reqs[i].kv_cache_ptrs.resize(block_ids[i].size(), nullptr);
  }

  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/false);

  // Verify atb_attention_attr
  size_t slot_mapping_dim_1 = model_input->atb_attention_attr.GetPtr<uint64_t>()[0];
  size_t max_num_blocks_per_query = model_input->atb_attention_attr.GetPtr<uint64_t>()[1];
  EXPECT_EQ(slot_mapping_dim_1, static_cast<size_t>(batch_size));
  // In XPU graph mode (enable_cuda_graph=true) decode pins max_num_blocks_per_query to
  // graph_fixed_max_blocks_per_query_ (= ceil(max_seq_len / block_token_num)) so graph replay reads a fixed
  // stride; otherwise it is the block count of the longest request in the batch (max of {2, 1} = 2).
  size_t expected_max_blocks =
      model_input->xpu_graph_mode_ ? model_input->graph_fixed_max_blocks_per_query_ : static_cast<size_t>(2);
  EXPECT_EQ(max_num_blocks_per_query, expected_max_blocks);

  // Verify layers_slot_mapping_host for MLA decode
  // For MLA: K/V factor already baked into the block id by the producer, so adjusted_blk = base_blk
  for (int layer_idx = 0; layer_idx < layer_num; ++layer_idx) {
    for (int req_idx = 0; req_idx < batch_size; ++req_idx) {
      int seq_len = seq_lens[req_idx];
      int last_token_block_idx = (seq_len - 1) / block_token_num;
      int32_t base_blk = block_ids[req_idx][last_token_block_idx];
      int32_t adjusted_blk = base_blk;  // MLA: factor baked in by producer, no adjustment
      int32_t expected_slot = (adjusted_blk + layer_idx) * block_token_num + ((seq_len - 1) % block_token_num);
      EXPECT_EQ(model_input->layers_slot_mapping_host[layer_idx * slot_mapping_dim_1 + req_idx], expected_slot)
          << "Mismatch at layer=" << layer_idx << " req=" << req_idx;
    }
  }

  // Verify layers_block_table_host for MLA decode
  for (int layer_idx = 0; layer_idx < layer_num; ++layer_idx) {
    for (int req_idx = 0; req_idx < batch_size; ++req_idx) {
      for (size_t blk_idx = 0; blk_idx < block_ids[req_idx].size(); ++blk_idx) {
        int32_t adjusted_blk = block_ids[req_idx][blk_idx];  // MLA: factor baked in by producer
        int32_t expected = adjusted_blk + layer_idx;
        size_t idx = layer_idx * batch_size * max_num_blocks_per_query + req_idx * max_num_blocks_per_query + blk_idx;
        EXPECT_EQ(model_input->layers_block_table_host[idx], expected)
            << "Mismatch at layer=" << layer_idx << " req=" << req_idx << " blk=" << blk_idx;
      }
      for (size_t blk_idx = block_ids[req_idx].size(); blk_idx < max_num_blocks_per_query; ++blk_idx) {
        size_t idx = layer_idx * batch_size * max_num_blocks_per_query + req_idx * max_num_blocks_per_query + blk_idx;
        EXPECT_EQ(model_input->layers_block_table_host[idx], model_input->block_table_unused_id_)
            << "MLA dummy pad mismatch at layer=" << layer_idx << " req=" << req_idx << " blk=" << blk_idx;
      }
    }
  }
}

// Test PrepareATBKVCache for MHA model in multi-token (prefill) mode
TEST_F(ATBKVCacheTest, PrepareATBKVCacheMHAPrefillTest) {
  GetKimiConfig()->mla = nullptr;

  const int layer_num = model_input->layer_num_on_node_;
  const int block_token_num = model_input->runtime_config_.attn_backend_config.block_token_num;
  const size_t device_block_num = 10;

  char fake_base[1024];
  void* base_ptr = static_cast<void*>(fake_base);
  auto mock_manager = std::make_shared<MockBlockAllocatorManagerForATB>(device_block_num, base_ptr);

  const int batch_size = 2;
  std::vector<ForwardRequest> forward_reqs(batch_size);
  std::vector<std::shared_ptr<std::vector<int>>> tokens_storage(batch_size);

  // Request 0: 6 total tokens, 2 already cached → 4 new tokens
  // Request 1: 4 total tokens, 0 cached → 4 new tokens
  std::vector<int> total_tokens = {6, 4};
  std::vector<int> kv_cached = {2, 0};
  std::vector<int> prefix_cache = {2, 0};

  std::vector<std::vector<int32_t>> block_ids = {
      {0, static_cast<int32_t>(layer_num * 2), static_cast<int32_t>(layer_num * 2 * 2)},
      {0, static_cast<int32_t>(layer_num * 2)}};

  for (int i = 0; i < batch_size; ++i) {
    tokens_storage[i] = std::make_shared<std::vector<int>>(total_tokens[i], 0);
    forward_reqs[i].forwarding_tokens = tokens_storage[i];
    forward_reqs[i].kv_cached_token_num = kv_cached[i];
    forward_reqs[i].prefix_cache_len = prefix_cache[i];
    forward_reqs[i].attn_dp_group_id = 0;
    forward_reqs[i].block_allocator_manager =
        std::reinterpret_pointer_cast<BlockAllocatorManager>(std::shared_ptr<BlockAllocatorManagerInterface>(
            mock_manager, static_cast<BlockAllocatorManagerInterface*>(mock_manager.get())));
    forward_reqs[i].atb_kv_cache_base_blk_ids = block_ids[i];
    forward_reqs[i].kv_cache_ptrs.resize(block_ids[i].size(), nullptr);
  }

  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/true);

  // In multi-token mode, slot_mapping_dim_1 = sum of (total_tokens - skip_tokens) for all reqs
  size_t slot_mapping_dim_1 = model_input->atb_attention_attr.GetPtr<uint64_t>()[0];
  size_t expected_dim_1 = 0;
  for (int i = 0; i < batch_size; ++i) {
    size_t skip = std::max(kv_cached[i], prefix_cache[i]);
    expected_dim_1 += total_tokens[i] - skip;
  }
  EXPECT_EQ(slot_mapping_dim_1, expected_dim_1);

  // Verify layers_slot_mapping_host for multi-token (prefill) mode
  size_t offset = 0;
  for (int req_idx = 0; req_idx < batch_size; ++req_idx) {
    size_t skip = std::max(kv_cached[req_idx], prefix_cache[req_idx]);
    size_t new_tokens = total_tokens[req_idx] - skip;
    for (int layer_idx = 0; layer_idx < layer_num; ++layer_idx) {
      for (size_t t = 0; t < new_tokens; ++t) {
        size_t token_idx = skip + t;
        int32_t inner_block_offset = token_idx % block_token_num;
        int32_t base_blk = block_ids[req_idx][token_idx / block_token_num];
        int32_t adjusted_blk = base_blk;  // MHA: no adjustment
        int32_t expected_slot = (adjusted_blk + layer_idx) * block_token_num + inner_block_offset;
        EXPECT_EQ(model_input->layers_slot_mapping_host[layer_idx * slot_mapping_dim_1 + offset + t], expected_slot)
            << "Mismatch at layer=" << layer_idx << " req=" << req_idx << " token=" << t;
      }
    }
    offset += new_tokens;
  }

  // Verify layers_block_table_host is empty for multi-token mode
  EXPECT_TRUE(model_input->layers_block_table_host.empty());
#  ifdef ENABLE_KUNLUN
  EXPECT_TRUE(model_input->h2d_atb_wait_h2d_stream_)
      << "prefill pack is on the H2D stream; attention must wait that event";
#  endif
}

// Test PrepareATBKVCache for MLA model (native Kimi-K2.6) in multi-token (prefill) mode
TEST_F(ATBKVCacheTest, PrepareATBKVCacheMLAPrefillTest) {
  ASSERT_NE(GetKimiConfig()->mla, nullptr);

  const int layer_num = model_input->layer_num_on_node_;
  const int block_token_num = model_input->runtime_config_.attn_backend_config.block_token_num;
  const size_t device_block_num = 10;

  char fake_base[1024];
  void* base_ptr = static_cast<void*>(fake_base);
  auto mock_manager = std::make_shared<MockBlockAllocatorManagerForATB>(device_block_num, base_ptr);

  const int batch_size = 2;
  std::vector<ForwardRequest> forward_reqs(batch_size);
  std::vector<std::shared_ptr<std::vector<int>>> tokens_storage(batch_size);

  std::vector<int> total_tokens = {5, 3};
  std::vector<int> kv_cached = {1, 0};
  std::vector<int> prefix_cache = {1, 0};

  // For MLA: BuildFlatKVCacheBlkIds bakes the ×1 K/V factor into the block id (original_id * layer_num),
  // so the consumer uses the id directly (adjusted_blk = base_blk, no /2).
  std::vector<std::vector<int32_t>> block_ids = {
      {static_cast<int32_t>(layer_num * 0), static_cast<int32_t>(layer_num * 1), static_cast<int32_t>(layer_num * 2)},
      {static_cast<int32_t>(layer_num * 0), static_cast<int32_t>(layer_num * 1)}};

  for (int i = 0; i < batch_size; ++i) {
    tokens_storage[i] = std::make_shared<std::vector<int>>(total_tokens[i], 0);
    forward_reqs[i].forwarding_tokens = tokens_storage[i];
    forward_reqs[i].kv_cached_token_num = kv_cached[i];
    forward_reqs[i].prefix_cache_len = prefix_cache[i];
    forward_reqs[i].attn_dp_group_id = 0;
    forward_reqs[i].block_allocator_manager =
        std::reinterpret_pointer_cast<BlockAllocatorManager>(std::shared_ptr<BlockAllocatorManagerInterface>(
            mock_manager, static_cast<BlockAllocatorManagerInterface*>(mock_manager.get())));
    forward_reqs[i].atb_kv_cache_base_blk_ids = block_ids[i];
    forward_reqs[i].kv_cache_ptrs.resize(block_ids[i].size(), nullptr);
  }

  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/true);

  size_t slot_mapping_dim_1 = model_input->atb_attention_attr.GetPtr<uint64_t>()[0];
  size_t expected_dim_1 = 0;
  for (int i = 0; i < batch_size; ++i) {
    size_t skip = std::max(kv_cached[i], prefix_cache[i]);
    expected_dim_1 += total_tokens[i] - skip;
  }
  EXPECT_EQ(slot_mapping_dim_1, expected_dim_1);

  // Verify layers_slot_mapping_host for MLA prefill
  size_t offset = 0;
  for (int req_idx = 0; req_idx < batch_size; ++req_idx) {
    size_t skip = std::max(kv_cached[req_idx], prefix_cache[req_idx]);
    size_t new_tokens = total_tokens[req_idx] - skip;
    for (int layer_idx = 0; layer_idx < layer_num; ++layer_idx) {
      for (size_t t = 0; t < new_tokens; ++t) {
        size_t token_idx = skip + t;
        int32_t inner_block_offset = token_idx % block_token_num;
        int32_t base_blk = block_ids[req_idx][token_idx / block_token_num];
        int32_t adjusted_blk = base_blk;  // MLA: factor baked in by producer, no adjustment
        int32_t expected_slot = (adjusted_blk + layer_idx) * block_token_num + inner_block_offset;
        EXPECT_EQ(model_input->layers_slot_mapping_host[layer_idx * slot_mapping_dim_1 + offset + t], expected_slot)
            << "Mismatch at layer=" << layer_idx << " req=" << req_idx << " token=" << t;
      }
    }
    offset += new_tokens;
  }
}

// Write path puts layer in slot_mapping; read path puts it on kv_cache_layer_ptr.
// Same element when t == inner. See flash_mla_attention_layer.cpp.
TEST(MlaCacheLayoutTest, WriteSlotAndReadPtrLandOnSameElement) {
  constexpr int layer_num = 4;
  constexpr int block_token_num = 64;
  constexpr int kv_cache_dim = 576;
  for (int orig_blk : {0, 1, 3}) {
    for (int layer_idx = 0; layer_idx < layer_num; ++layer_idx) {
      for (int inner : {0, 1, block_token_num - 1}) {
        const int64_t adjusted_blk = static_cast<int64_t>(orig_blk) * layer_num;
        const int64_t write_elem = ((adjusted_blk + layer_idx) * block_token_num + inner) * kv_cache_dim;
        const int64_t layer_ptr_elem = static_cast<int64_t>(layer_idx) * block_token_num * kv_cache_dim;
        const int64_t read_elem = layer_ptr_elem + (adjusted_blk * block_token_num + inner) * kv_cache_dim;
        EXPECT_EQ(write_elem, read_elem) << "orig_blk=" << orig_blk << " layer=" << layer_idx << " inner=" << inner;
      }
    }
  }
}

// Test PrepareATBKVCache k_cache_blocks_base shape update for both MHA and MLA
TEST_F(ATBKVCacheTest, PrepareATBKVCacheBlocksBaseShapeTest) {
  const int layer_num = model_input->layer_num_on_node_;
  const int block_token_num = model_input->runtime_config_.attn_backend_config.block_token_num;
  const size_t device_block_num = 8;

  char fake_base[1024];
  void* base_ptr = static_cast<void*>(fake_base);
  auto mock_manager = std::make_shared<MockBlockAllocatorManagerForATB>(device_block_num, base_ptr);

  ForwardRequest forward_req;
  std::vector<int32_t> blk_ids = {0};
  auto tokens = std::make_shared<std::vector<int>>(std::vector<int>{1, 2, 3});
  forward_req.forwarding_tokens = tokens;
  forward_req.kv_cached_token_num = 2;
  forward_req.prefix_cache_len = 0;
  forward_req.attn_dp_group_id = 0;
  forward_req.block_allocator_manager =
      std::reinterpret_pointer_cast<BlockAllocatorManager>(std::shared_ptr<BlockAllocatorManagerInterface>(
          mock_manager, static_cast<BlockAllocatorManagerInterface*>(mock_manager.get())));
  forward_req.atb_kv_cache_base_blk_ids = blk_ids;
  forward_req.kv_cache_ptrs.resize(1, nullptr);

  std::vector<ForwardRequest> forward_reqs = {forward_req};

  auto config = GetKimiConfig();

  // Test MHA: kv_multiplier = 2
  config->mla = nullptr;
  model_input->k_cache_blocks_base.shape[0] = 0;  // force re-computation
  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/false);

  size_t expected_total_blocks_mha = device_block_num * 2 * layer_num;
  EXPECT_EQ(model_input->k_cache_blocks_base.shape[0], expected_total_blocks_mha);
  EXPECT_EQ(model_input->k_cache_blocks_base.shape[1], static_cast<size_t>(block_token_num));
  EXPECT_EQ(model_input->k_cache_blocks_base.shape[2], static_cast<size_t>(config->head_num));
  EXPECT_EQ(model_input->k_cache_blocks_base.shape[3], static_cast<size_t>(config->size_per_head));
  EXPECT_EQ(model_input->v_cache_blocks_base.shape[0], expected_total_blocks_mha);

  // Test MLA: kv_multiplier = 1
  config->mla = &config->mla_config;
  model_input->k_cache_blocks_base.shape[0] = 0;  // force re-computation
  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/false);

  size_t expected_total_blocks_mla = device_block_num * 1 * layer_num;
  EXPECT_EQ(model_input->k_cache_blocks_base.shape[0], expected_total_blocks_mla);
  EXPECT_EQ(model_input->v_cache_blocks_base.shape[0], expected_total_blocks_mla);
}

// Graph capture/replay holds device pointers, not table contents. Unchanged blk_ids
// must skip rebuilding layers_block_table_host even when xpu_graph_mode_ is on.
TEST_F(ATBKVCacheGraphTest, PrepareATBKVCacheGraphSkipUnchangedBlockTable) {
  ASSERT_TRUE(model_input->xpu_graph_mode_);

  const int layer_num = model_input->layer_num_on_node_;
  const size_t device_block_num = 10;
  char fake_base[1024];
  void* base_ptr = static_cast<void*>(fake_base);
  auto mock_manager = std::make_shared<MockBlockAllocatorManagerForATB>(device_block_num, base_ptr);

  const int batch_size = 2;
  std::vector<ForwardRequest> forward_reqs(batch_size);
  std::vector<std::shared_ptr<std::vector<int>>> tokens_storage(batch_size);
  std::vector<int> seq_lens = {5, 10};
  std::vector<std::vector<int32_t>> block_ids = {
      {0, static_cast<int32_t>(layer_num * 2)},
      {0, static_cast<int32_t>(layer_num * 2), static_cast<int32_t>(layer_num * 2 * 2)}};

  for (int i = 0; i < batch_size; ++i) {
    tokens_storage[i] = std::make_shared<std::vector<int>>(seq_lens[i], 0);
    forward_reqs[i].forwarding_tokens = tokens_storage[i];
    forward_reqs[i].kv_cached_token_num = seq_lens[i] - 1;
    forward_reqs[i].prefix_cache_len = 0;
    forward_reqs[i].attn_dp_group_id = 0;
    forward_reqs[i].block_allocator_manager =
        std::reinterpret_pointer_cast<BlockAllocatorManager>(std::shared_ptr<BlockAllocatorManagerInterface>(
            mock_manager, static_cast<BlockAllocatorManagerInterface*>(mock_manager.get())));
    forward_reqs[i].atb_kv_cache_base_blk_ids = block_ids[i];
    forward_reqs[i].kv_cache_ptrs.resize(block_ids[i].size(), nullptr);
  }

  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/false);
  ASSERT_FALSE(model_input->layers_block_table_host.empty());
  ASSERT_FALSE(model_input->block_table_cache_sig_.empty());
  const std::vector<int32_t> first_table = model_input->layers_block_table_host;

  // Same blk_ids, seq_len grows inside the current page: skip host rebuild.
  tokens_storage[0]->push_back(0);
  model_input->layers_block_table_host.assign(model_input->layers_block_table_host.size(), 0x7fffffff);
  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/false);
  EXPECT_EQ(model_input->layers_block_table_host, std::vector<int32_t>(first_table.size(), 0x7fffffff))
      << "unchanged blk_ids under xpu graph must skip rebuilding layers_block_table_host";

  // New page / extra block id: signature changes, table is rebuilt.
  forward_reqs[0].atb_kv_cache_base_blk_ids.push_back(static_cast<int32_t>(layer_num * 2 * 3));
  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/false);
  EXPECT_EQ(model_input->layers_block_table_host.size(), first_table.size());
  EXPECT_NE(model_input->layers_block_table_host[0], 0x7fffffff);
}

TEST_F(ATBKVCacheGraphTest, PrepareATBKVCacheInPageSlotDeviceIncSkipsHostRebuild) {
  ASSERT_TRUE(model_input->xpu_graph_mode_);

  const int layer_num = model_input->layer_num_on_node_;
  const size_t device_block_num = 10;
  char fake_base[1024];
  void* base_ptr = static_cast<void*>(fake_base);
  auto mock_manager = std::make_shared<MockBlockAllocatorManagerForATB>(device_block_num, base_ptr);

  const int batch_size = 2;
  std::vector<ForwardRequest> forward_reqs(batch_size);
  std::vector<std::shared_ptr<std::vector<int>>> tokens_storage(batch_size);
  std::vector<int> seq_lens = {5, 10};
  std::vector<std::vector<int32_t>> block_ids = {
      {0, static_cast<int32_t>(layer_num * 2)},
      {0, static_cast<int32_t>(layer_num * 2), static_cast<int32_t>(layer_num * 2 * 2)}};

  for (int i = 0; i < batch_size; ++i) {
    tokens_storage[i] = std::make_shared<std::vector<int>>(seq_lens[i], 0);
    forward_reqs[i].forwarding_tokens = tokens_storage[i];
    forward_reqs[i].kv_cached_token_num = seq_lens[i] - 1;
    forward_reqs[i].prefix_cache_len = 0;
    forward_reqs[i].attn_dp_group_id = 0;
    forward_reqs[i].block_allocator_manager =
        std::reinterpret_pointer_cast<BlockAllocatorManager>(std::shared_ptr<BlockAllocatorManagerInterface>(
            mock_manager, static_cast<BlockAllocatorManagerInterface*>(mock_manager.get())));
    forward_reqs[i].atb_kv_cache_base_blk_ids = block_ids[i];
    forward_reqs[i].kv_cache_ptrs.resize(block_ids[i].size(), nullptr);
  }

  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/false);
  ASSERT_FALSE(model_input->layers_slot_mapping_host.empty());
#  ifdef ENABLE_KUNLUN
  EXPECT_TRUE(model_input->h2d_atb_wait_h2d_stream_) << "first decode copies block_table on the H2D stream";
#  endif
  const auto first_slots = model_input->layers_slot_mapping_host;

  tokens_storage[0]->push_back(0);
  tokens_storage[1]->push_back(0);
  // A real decode step advances forwarding_tokens AND kv_cached_token_num together, keeping
  // GetInputIdsLength()==1 (single new token). Bumping only forwarding_tokens would make the request
  // look like a 2-new-token verify batch (GetInputIdsLength()==2), which forces the per-token slot
  // rebuild and defeats the in-page device-+1 fast path this test exercises.
  forward_reqs[0].kv_cached_token_num += 1;
  forward_reqs[1].kv_cached_token_num += 1;
  using SlotT = ModelInput::AtbSlotId;
  const SlotT poison = static_cast<SlotT>(0x7fffffff);
  model_input->layers_slot_mapping_host.assign(model_input->layers_slot_mapping_host.size(), poison);
  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/false);
  EXPECT_EQ(model_input->context_len_host.GetPtr<int32_t>()[0], 6);
  EXPECT_EQ(model_input->context_len_host.GetPtr<int32_t>()[1], 11);
  EXPECT_EQ(model_input->layers_slot_mapping_host, std::vector<SlotT>(first_slots.size(), poison))
      << "in-page seq_len+1 must skip rebuilding layers_slot_mapping_host";
#  ifdef ENABLE_KUNLUN
  EXPECT_TRUE(model_input->h2d_atb_wait_h2d_stream_) << "in-page AddOne still waits for valid_batch on H2D";
#  endif

#  ifdef ENABLE_KUNLUN
  StreamSynchronize(model_input->context_->device->GetPrimaryComputeStream());
  std::vector<int32_t> dev_seq(batch_size);
  Memcpy(dev_seq.data(), model_input->context_len_device.GetPtr<void>(), batch_size * sizeof(int32_t),
         MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(dev_seq[0], 6);
  EXPECT_EQ(dev_seq[1], 11);
  std::vector<SlotT> expected_slots(first_slots.begin(), first_slots.end());
  for (auto& s : expected_slots) {
    s += 1;
  }
  std::vector<SlotT> dev_slots(first_slots.size());
  Memcpy(dev_slots.data(), model_input->layers_slot_mapping.GetPtr<void>(), first_slots.size() * sizeof(SlotT),
         MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(dev_slots, expected_slots);
#  endif
}

TEST_F(ATBKVCacheGraphTest, PrepareATBKVCachePageBoundaryRebuildsSlots) {
  ASSERT_TRUE(model_input->xpu_graph_mode_);
  const int layer_num = model_input->layer_num_on_node_;
  const int block_token_num = model_input->runtime_config_.attn_backend_config.block_token_num;
  ASSERT_GT(block_token_num, 1);
  const size_t device_block_num = 10;
  char fake_base[1024];
  void* base_ptr = static_cast<void*>(fake_base);
  auto mock_manager = std::make_shared<MockBlockAllocatorManagerForATB>(device_block_num, base_ptr);

  std::vector<ForwardRequest> forward_reqs(1);
  auto tokens = std::make_shared<std::vector<int>>(block_token_num, 0);
  forward_reqs[0].forwarding_tokens = tokens;
  forward_reqs[0].kv_cached_token_num = block_token_num - 1;
  forward_reqs[0].prefix_cache_len = 0;
  forward_reqs[0].attn_dp_group_id = 0;
  forward_reqs[0].block_allocator_manager =
      std::reinterpret_pointer_cast<BlockAllocatorManager>(std::shared_ptr<BlockAllocatorManagerInterface>(
          mock_manager, static_cast<BlockAllocatorManagerInterface*>(mock_manager.get())));
  forward_reqs[0].atb_kv_cache_base_blk_ids = {0, static_cast<int32_t>(layer_num * 2)};
  forward_reqs[0].kv_cache_ptrs.resize(2, nullptr);

  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/false);
  ASSERT_FALSE(model_input->layers_slot_mapping_host.empty());
  using SlotT = ModelInput::AtbSlotId;
  const SlotT poison = static_cast<SlotT>(0x7fffffff);
  const auto first_slots = model_input->layers_slot_mapping_host;

  // Crossing a page: seq_len page_size -> page_size+1. Must rebuild slots, not device +1.
  tokens->push_back(0);
  model_input->layers_slot_mapping_host.assign(model_input->layers_slot_mapping_host.size(), poison);
  model_input->PrepareATBKVCache(forward_reqs, /*is_multi_token_forward=*/false);
  EXPECT_EQ(model_input->context_len_host.GetPtr<int32_t>()[0], block_token_num + 1);
  EXPECT_NE(model_input->layers_slot_mapping_host, std::vector<SlotT>(first_slots.size(), poison))
      << "page-boundary decode must rebuild layers_slot_mapping_host instead of in-place +1";
}

// ── PrepareATBDraftKVCache (EAGLE3 draft MHA pool) ────────────────────────────
// The draft path is deliberately simpler than PrepareATBKVCache: one-layer pool,
// slot = page * block_token_num + inner (page taken straight from
// eagle3_draft_kv_page_ids, no layer offset), block table is a straight copy of
// the page ids. These tests wire the draft geometry via SetupDraftPool since the
// minimal test layout carries no "draft-kv-cache" block type.

// Decode (single-token): each request contributes exactly one slot for its last token.
TEST_F(ATBKVCacheTest, PrepareATBDraftKVCacheDecodeTest) {
  const size_t kv_head_num = 2;
  const size_t size_per_head = 8;
  const size_t draft_block_size = 4096;
  SetupDraftPool(kv_head_num, size_per_head, draft_block_size);

  const size_t block_token_num = static_cast<size_t>(model_input->runtime_config_.attn_backend_config.block_token_num);
  ASSERT_EQ(block_token_num, 64u);

  // Fake device base for the draft pool; PrepareATBDraftKVCache only wraps the pointer in a Tensor
  // (v base at +draft_block_size/2) and never dereferences it.
  char fake_base[8192];
  void* base_ptr = static_cast<void*>(fake_base);
  const int64_t draft_pool_block_num = 4;  // -> draft_total_block_num = 8

  const int batch_size = 2;
  std::vector<ForwardRequest> forward_reqs(batch_size);
  std::vector<std::shared_ptr<std::vector<int>>> tokens_storage(batch_size);
  const std::vector<int> seq_lens = {5, 70};
  const std::vector<std::vector<int32_t>> page_ids = {{0, 2}, {4, 6, 8}};

  for (int i = 0; i < batch_size; ++i) {
    tokens_storage[i] = std::make_shared<std::vector<int>>(seq_lens[i], 0);
    forward_reqs[i].forwarding_tokens = tokens_storage[i];
    forward_reqs[i].kv_cached_token_num = seq_lens[i] - 1;
    forward_reqs[i].prefix_cache_len = 0;
    forward_reqs[i].attn_dp_group_id = 0;
    forward_reqs[i].draft_block_base_addr = base_ptr;
    forward_reqs[i].draft_pool_block_num = draft_pool_block_num;
    forward_reqs[i].eagle3_draft_kv_page_ids = page_ids[i];
  }

  model_input->PrepareATBDraftKVCache(forward_reqs, /*is_multi_token_forward=*/false);
  StreamSynchronize(model_input->context_->device->GetH2DStream());

  // k/v base rebuilt from placeholder shape[0]=1 to draft_total_block_num = draft_pool_block_num * 2.
  const size_t draft_total_block_num = static_cast<size_t>(draft_pool_block_num) * 2;
  ASSERT_EQ(model_input->draft_k_cache_blocks_base.shape.size(), 4u);
  EXPECT_EQ(model_input->draft_k_cache_blocks_base.shape[0], draft_total_block_num);
  EXPECT_EQ(model_input->draft_k_cache_blocks_base.shape[1], block_token_num);
  EXPECT_EQ(model_input->draft_k_cache_blocks_base.shape[2], kv_head_num);
  EXPECT_EQ(model_input->draft_k_cache_blocks_base.shape[3], size_per_head);
  EXPECT_EQ(model_input->draft_v_cache_blocks_base.shape[0], draft_total_block_num);
  // v base is offset from the pool base by draft_block_size/2.
  EXPECT_EQ(model_input->draft_v_cache_blocks_base.GetPtr<void>(),
            static_cast<void*>(fake_base + draft_block_size / 2));

  // context_len_host mirrors the token counts.
  for (int i = 0; i < batch_size; ++i) {
    EXPECT_EQ(model_input->context_len_host.GetPtr<int32_t>()[i], seq_lens[i]);
  }

  // atb_attention_attr: [0] = slot_mapping_dim_1 (= batch_size in decode), [1] = max_num_blocks_per_query.
  const size_t slot_mapping_dim_1 = model_input->atb_attention_attr.GetPtr<uint64_t>()[0];
  const size_t max_num_blocks_per_query = model_input->atb_attention_attr.GetPtr<uint64_t>()[1];
  EXPECT_EQ(slot_mapping_dim_1, static_cast<size_t>(batch_size));
  EXPECT_EQ(max_num_blocks_per_query, 3u);  // max page_ids size across the batch

  // Slot mapping (decode): slot = page[(seq_len-1)/block_token_num] * block_token_num + (seq_len-1)%block_token_num.
  ASSERT_EQ(model_input->draft_layers_slot_mapping_host.size(), slot_mapping_dim_1);
  std::vector<int32_t> expected_slots(batch_size);
  for (int i = 0; i < batch_size; ++i) {
    const int seq_len = seq_lens[i];
    const int32_t page = page_ids[i][(seq_len - 1) / static_cast<int>(block_token_num)];
    expected_slots[i] =
        page * static_cast<int32_t>(block_token_num) + ((seq_len - 1) % static_cast<int>(block_token_num));
    EXPECT_EQ(model_input->draft_layers_slot_mapping_host[i], expected_slots[i]) << "slot mismatch req=" << i;
  }

  // Block table: batch_size * max_num_blocks_per_query, padded with block_table_unused_id_, page ids copied per req.
  ASSERT_EQ(model_input->draft_layers_block_table_host.size(), batch_size * max_num_blocks_per_query);
  for (int i = 0; i < batch_size; ++i) {
    for (size_t c = 0; c < max_num_blocks_per_query; ++c) {
      const size_t idx = i * max_num_blocks_per_query + c;
      const int32_t expected = c < page_ids[i].size() ? page_ids[i][c] : model_input->block_table_unused_id_;
      EXPECT_EQ(model_input->draft_layers_block_table_host[idx], expected)
          << "block table mismatch req=" << i << " col=" << c;
    }
  }

  // seq_len broadcast tensor resized to the batch.
  ASSERT_EQ(model_input->context_len_device.shape.size(), 1u);
  EXPECT_EQ(model_input->context_len_device.shape[0], static_cast<size_t>(batch_size));

  // Device mirrors match the host staging (validates the H2D copies).
  std::vector<int32_t> dev_slots(slot_mapping_dim_1);
  Memcpy(dev_slots.data(), model_input->draft_layers_slot_mapping.GetPtr<void>(), dev_slots.size() * sizeof(int32_t),
         MEMCPY_DEVICE_TO_HOST);
  for (int i = 0; i < batch_size; ++i) EXPECT_EQ(dev_slots[i], expected_slots[i]);

  std::vector<int32_t> dev_seq(batch_size);
  Memcpy(dev_seq.data(), model_input->context_len_device.GetPtr<void>(), dev_seq.size() * sizeof(int32_t),
         MEMCPY_DEVICE_TO_HOST);
  for (int i = 0; i < batch_size; ++i) EXPECT_EQ(dev_seq[i], seq_lens[i]);
}

// Multi-token (prefill): slot mapping covers every new token (skipping cached/prefix tokens),
// with page selected per intra-request page index (token_idx / block_token_num).
TEST_F(ATBKVCacheTest, PrepareATBDraftKVCachePrefillTest) {
  const size_t kv_head_num = 2;
  const size_t size_per_head = 8;
  SetupDraftPool(kv_head_num, size_per_head, /*draft_block_size=*/4096);

  const int block_token_num = static_cast<int>(model_input->runtime_config_.attn_backend_config.block_token_num);
  ASSERT_EQ(block_token_num, 64);

  char fake_base[8192];
  void* base_ptr = static_cast<void*>(fake_base);
  const int64_t draft_pool_block_num = 4;

  const int batch_size = 2;
  std::vector<ForwardRequest> forward_reqs(batch_size);
  std::vector<std::shared_ptr<std::vector<int>>> tokens_storage(batch_size);
  // req0 spans two pages (70 tokens) to exercise the token_idx / block_token_num page indexing.
  const std::vector<int> seq_lens = {70, 3};
  const std::vector<std::vector<int32_t>> page_ids = {{0, 2}, {5}};

  for (int i = 0; i < batch_size; ++i) {
    tokens_storage[i] = std::make_shared<std::vector<int>>(seq_lens[i], 0);
    forward_reqs[i].forwarding_tokens = tokens_storage[i];
    forward_reqs[i].kv_cached_token_num = 0;  // fresh prefill: skip = 0, cover all tokens
    forward_reqs[i].prefix_cache_len = 0;
    forward_reqs[i].attn_dp_group_id = 0;
    forward_reqs[i].draft_block_base_addr = base_ptr;
    forward_reqs[i].draft_pool_block_num = draft_pool_block_num;
    forward_reqs[i].eagle3_draft_kv_page_ids = page_ids[i];
  }

  model_input->PrepareATBDraftKVCache(forward_reqs, /*is_multi_token_forward=*/true);
  StreamSynchronize(model_input->context_->device->GetH2DStream());

  // slot_mapping_dim_1 = sum of new tokens across the batch.
  const size_t expected_dim_1 = seq_lens[0] + seq_lens[1];
  const size_t slot_mapping_dim_1 = model_input->atb_attention_attr.GetPtr<uint64_t>()[0];
  const size_t max_num_blocks_per_query = model_input->atb_attention_attr.GetPtr<uint64_t>()[1];
  EXPECT_EQ(slot_mapping_dim_1, expected_dim_1);
  EXPECT_EQ(max_num_blocks_per_query, 2u);  // max page_ids size = req0's {0,2}

  // Compute the expected packed slot mapping.
  ASSERT_EQ(model_input->draft_layers_slot_mapping_host.size(), expected_dim_1);
  std::vector<int32_t> expected_slots;
  expected_slots.reserve(expected_dim_1);
  for (int i = 0; i < batch_size; ++i) {
    for (int t = 0; t < seq_lens[i]; ++t) {
      const int32_t page = page_ids[i][t / block_token_num];
      expected_slots.push_back(page * block_token_num + (t % block_token_num));
    }
  }
  for (size_t k = 0; k < expected_dim_1; ++k) {
    EXPECT_EQ(model_input->draft_layers_slot_mapping_host[k], expected_slots[k]) << "slot mismatch at " << k;
  }

  // Block table straight-copies page ids per request, padded to max_num_blocks_per_query.
  ASSERT_EQ(model_input->draft_layers_block_table_host.size(), batch_size * max_num_blocks_per_query);
  for (int i = 0; i < batch_size; ++i) {
    for (size_t c = 0; c < max_num_blocks_per_query; ++c) {
      const size_t idx = i * max_num_blocks_per_query + c;
      const int32_t expected = c < page_ids[i].size() ? page_ids[i][c] : model_input->block_table_unused_id_;
      EXPECT_EQ(model_input->draft_layers_block_table_host[idx], expected)
          << "block table mismatch req=" << i << " col=" << c;
    }
  }

  // Device slot mapping mirror matches host staging.
  std::vector<int32_t> dev_slots(expected_dim_1);
  Memcpy(dev_slots.data(), model_input->draft_layers_slot_mapping.GetPtr<void>(), dev_slots.size() * sizeof(int32_t),
         MEMCPY_DEVICE_TO_HOST);
  for (size_t k = 0; k < expected_dim_1; ++k) EXPECT_EQ(dev_slots[k], expected_slots[k]);
}

// A null draft_block_base_addr (draft pool inactive) must early-return without touching any state.
TEST_F(ATBKVCacheTest, PrepareATBDraftKVCacheNullBaseAddrEarlyReturn) {
  SetupDraftPool(/*kv_head_num=*/2, /*size_per_head=*/8, /*draft_block_size=*/4096);

  // Poison the outputs so we can detect any write.
  model_input->atb_attention_attr.GetPtr<uint64_t>()[0] = 0xdead;
  model_input->atb_attention_attr.GetPtr<uint64_t>()[1] = 0xbeef;
  model_input->draft_layers_slot_mapping_host.clear();
  model_input->draft_layers_block_table_host.clear();
  const auto k_shape_before = model_input->draft_k_cache_blocks_base.shape;

  const int batch_size = 2;
  std::vector<ForwardRequest> forward_reqs(batch_size);
  std::vector<std::shared_ptr<std::vector<int>>> tokens_storage(batch_size);
  for (int i = 0; i < batch_size; ++i) {
    tokens_storage[i] = std::make_shared<std::vector<int>>(5, 0);
    forward_reqs[i].forwarding_tokens = tokens_storage[i];
    forward_reqs[i].attn_dp_group_id = 0;
    forward_reqs[i].draft_block_base_addr = nullptr;  // inactive draft pool
    forward_reqs[i].draft_pool_block_num = 0;
  }

  model_input->PrepareATBDraftKVCache(forward_reqs, /*is_multi_token_forward=*/false);

  // Nothing should have changed.
  EXPECT_EQ(model_input->atb_attention_attr.GetPtr<uint64_t>()[0], 0xdeadu);
  EXPECT_EQ(model_input->atb_attention_attr.GetPtr<uint64_t>()[1], 0xbeefu);
  EXPECT_TRUE(model_input->draft_layers_slot_mapping_host.empty());
  EXPECT_TRUE(model_input->draft_layers_block_table_host.empty());
  EXPECT_EQ(model_input->draft_k_cache_blocks_base.shape, k_shape_before);
}

#endif  // defined(ENABLE_ACL) || defined(ENABLE_KUNLUN)

TEST_F(ModelInputTest, PrepareBatchSharedTest) {
  auto PrepareBasicForwardRequests = [](size_t req_count, const std::vector<std::vector<int>>& token_lists,
                                        const std::vector<std::vector<int64_t>>& shared_req_ids_lists = {}) {
    static std::vector<ForwardRequest> forward_reqs_storage;
    forward_reqs_storage.clear();
    forward_reqs_storage.reserve(req_count);

    static std::vector<std::vector<int64_t>> shared_req_ids_lists_storage;
    shared_req_ids_lists_storage = shared_req_ids_lists;

    for (size_t i = 0; i < req_count; ++i) {
      auto& req = forward_reqs_storage.emplace_back();
      req.forwarding_tokens = std::make_shared<std::vector<int>>(token_lists[i]);
      req.req_id = i;
      req.prefix_cache_len = 0;

      if (i < shared_req_ids_lists.size()) {
        req.shared_req_ids = &shared_req_ids_lists_storage[i];
      }
    }
    return forward_reqs_storage;
  };

  auto SetupModelInputState = [&](size_t multi_token_num, size_t single_token_num,
                                  const std::vector<size_t>& offset_list, const std::vector<size_t>& prefix_list,
                                  const std::vector<ForwardRequest>& forward_reqs) {
    model_input->multi_token_request_num = multi_token_num;
    model_input->single_token_request_num = single_token_num;
    model_input->input_offset_list_uint64 = offset_list;
    model_input->input_prefix_list_uint64 = prefix_list;
    std::vector<int> input_ids_cpu;
    for (const auto& req : forward_reqs) {
      input_ids_cpu.insert(input_ids_cpu.end(), req.forwarding_tokens->begin(), req.forwarding_tokens->end());
    }
    model_input->input_ids_cpu = std::move(input_ids_cpu);
  };

  auto ResetModelInputState = [&]() {
    model_input->cpu_input_refit_tensor.emb_tensors.clear();
    model_input->runtime_config_.enable_flexible_caching = false;
  };

  // 当cpu_input_refit_tensor.emb_tensors非空时，方法应该提前返回
  {
    model_input->cpu_input_refit_tensor.emb_tensors.resize(1);

    auto forward_reqs = PrepareBasicForwardRequests(2, {{10}, {20}});
    model_input->shared_idx_from_full = {1, 2};
    model_input->full_idx_from_shared = {3};

    model_input->PrepareBatchShared(forward_reqs);

    EXPECT_TRUE(model_input->shared_idx_from_full.empty());
    EXPECT_TRUE(model_input->full_idx_from_shared.empty());

    ResetModelInputState();
  }

  // 当开启flexible caching时，方法应该提前返回
  {
    model_input->cpu_input_refit_tensor.emb_tensors.clear();
    model_input->runtime_config_.enable_flexible_caching = true;

    auto forward_reqs = PrepareBasicForwardRequests(1, {{10, 20, 30}});
    model_input->shared_idx_from_full = {1, 2};
    model_input->full_idx_from_shared = {3};

    model_input->PrepareBatchShared(forward_reqs);

    EXPECT_TRUE(model_input->shared_idx_from_full.empty());
    EXPECT_TRUE(model_input->full_idx_from_shared.empty());

    ResetModelInputState();
  }

  // 当有shared_req_ids时，正常处理batch shared逻辑
  {
    auto forward_reqs = PrepareBasicForwardRequests(2, {{10, 20, 30}, {10, 20, 30}}, {{}, {0, 0}});
    SetupModelInputState(2, 0, {0, 3, 6}, {0, 0, 0}, forward_reqs);

    model_input->PrepareBatchShared(forward_reqs);

    EXPECT_EQ(model_input->shared_idx_from_full.size(), 4);
    EXPECT_EQ(model_input->shared_idx_from_full[0], 0);
    EXPECT_EQ(model_input->shared_idx_from_full[1], 1);
    EXPECT_EQ(model_input->shared_idx_from_full[2], 2);
    EXPECT_EQ(model_input->shared_idx_from_full[3], 5);
    EXPECT_EQ(model_input->full_idx_from_shared.size(), 6);
    EXPECT_EQ(model_input->full_idx_from_shared[0], 0);
    EXPECT_EQ(model_input->full_idx_from_shared[1], 1);
    EXPECT_EQ(model_input->full_idx_from_shared[2], 2);
    EXPECT_EQ(model_input->full_idx_from_shared[3], 0);
    EXPECT_EQ(model_input->full_idx_from_shared[4], 1);
    EXPECT_EQ(model_input->full_idx_from_shared[5], 3);
    EXPECT_EQ(model_input->shared_idx_from_full_tensor.shape[0], model_input->shared_idx_from_full.size());
    EXPECT_EQ(model_input->full_idx_from_shared_tensor.shape[0], model_input->full_idx_from_shared.size());

    ResetModelInputState();
  }

  // 当有shared_req_ids，但乱序时，仍正常处理batch shared逻辑
  {
    auto forward_reqs = PrepareBasicForwardRequests(2, {{10, 20, 30}, {10, 20, 30}}, {{1, 1}, {}});
    SetupModelInputState(2, 0, {0, 3, 6}, {0, 0, 0}, forward_reqs);

    model_input->PrepareBatchShared(forward_reqs);

    EXPECT_EQ(model_input->shared_idx_from_full.size(), 4);
    EXPECT_EQ(model_input->shared_idx_from_full[0], 2);
    EXPECT_EQ(model_input->shared_idx_from_full[1], 3);
    EXPECT_EQ(model_input->shared_idx_from_full[2], 4);
    EXPECT_EQ(model_input->shared_idx_from_full[3], 5);
    EXPECT_EQ(model_input->full_idx_from_shared.size(), 6);
    EXPECT_EQ(model_input->full_idx_from_shared[0], 1);
    EXPECT_EQ(model_input->full_idx_from_shared[1], 2);
    EXPECT_EQ(model_input->full_idx_from_shared[2], 0);
    EXPECT_EQ(model_input->full_idx_from_shared[3], 1);
    EXPECT_EQ(model_input->full_idx_from_shared[4], 2);
    EXPECT_EQ(model_input->full_idx_from_shared[5], 3);
    EXPECT_EQ(model_input->shared_idx_from_full_tensor.shape[0], model_input->shared_idx_from_full.size());
    EXPECT_EQ(model_input->full_idx_from_shared_tensor.shape[0], model_input->full_idx_from_shared.size());

    ResetModelInputState();
  }

  // consumer_gathers 路径：消费端 logits_custom_length>0 + request_target 含 logits slice，
  // 源请求有从 0 起的连续 slice → 校验通过，正常构建映射。
  {
    // req0: source，slice [0,2]，4 token，无共享前缀
    // req1: consumer，slice [0,3]，5 token，前 3 个共享自 req0
    static std::vector<std::vector<int64_t>> shared_storage = {{}, {0, 0, 0}};

    auto forward_reqs = PrepareBasicForwardRequests(2, {{10, 20, 30, 40}, {10, 20, 30, 40, 50}}, shared_storage);

    // 设置 source 的 request_target（从 0 起的连续 slice）
    auto src_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe src_desc;
    src_desc.slice_pos = {{0, 2}};
    src_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*src_target)["logits"] = src_desc;
    forward_reqs[0].request_target = src_target;
    forward_reqs[0].logits_custom_length = 3;

    // 设置 consumer 的 request_target
    auto con_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe con_desc;
    con_desc.slice_pos = {{0, 3}};
    con_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*con_target)["logits"] = con_desc;
    forward_reqs[1].request_target = con_target;
    forward_reqs[1].logits_custom_length = 4;

    SetupModelInputState(2, 0, {0, 4, 9}, {0, 0, 0}, forward_reqs);

    model_input->PrepareBatchShared(forward_reqs);

    // req0: 4 tokens 全为 own → shared_idx_from_full 应包含 4 个索引
    // req1: 3 shared + 2 own → shared_idx_from_full 应再包含 2 个索引
    // 合计 shared_idx_from_full.size() == 6, full_idx_from_shared.size() == 9
    EXPECT_EQ(model_input->shared_idx_from_full.size(), 6u);
    EXPECT_EQ(model_input->full_idx_from_shared.size(), 9u);
    EXPECT_TRUE(model_input->IsBatchSharedActive());

    ResetModelInputState();
  }

  // consumer_gathers 路径：源请求 slice 不从 0 开始 → 校验失败抛出异常
  {
    static std::vector<std::vector<int64_t>> shared_storage = {{}, {0, 0}};

    auto forward_reqs = PrepareBasicForwardRequests(2, {{10, 20, 30}, {10, 20, 30, 40}}, shared_storage);

    // source 的 slice 从 1 开始（不合法：不是从 0 起的连续区间）
    auto src_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe src_desc;
    src_desc.slice_pos = {{1, 2}};
    src_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*src_target)["logits"] = src_desc;
    forward_reqs[0].request_target = src_target;
    forward_reqs[0].logits_custom_length = 2;

    // consumer 有 custom logits + slice → consumer_gathers 为 true，触发 is_valid_source 校验
    auto con_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe con_desc;
    con_desc.slice_pos = {{0, 2}};
    con_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*con_target)["logits"] = con_desc;
    forward_reqs[1].request_target = con_target;
    forward_reqs[1].logits_custom_length = 3;

    SetupModelInputState(2, 0, {0, 3, 7}, {0, 0, 0}, forward_reqs);

    EXPECT_THROW(model_input->PrepareBatchShared(forward_reqs), std::runtime_error);

    ResetModelInputState();
  }

  // consumer 无 logits_custom_length（普通生成请求）即使带 shared_req_ids 也不触发源校验
  {
    static std::vector<std::vector<int64_t>> shared_storage = {{}, {0, 0}};

    auto forward_reqs = PrepareBasicForwardRequests(2, {{10, 20, 30}, {10, 20, 30}}, shared_storage);

    // source 无 request_target（普通生成），consumer 也无 custom logits
    // consumer_gathers 为 false → 不检查 is_valid_source
    forward_reqs[1].logits_custom_length = 0;

    SetupModelInputState(2, 0, {0, 3, 6}, {0, 0, 0}, forward_reqs);

    // 不应抛异常
    EXPECT_NO_THROW(model_input->PrepareBatchShared(forward_reqs));
    EXPECT_TRUE(model_input->IsBatchSharedActive());

    ResetModelInputState();
  }

  // [-2,-2] 不与共享区重叠（共享前缀 0..1，消费端 slice 起点 2 在共享区之后）→ 不做跨请求校验，不抛异常
  {
    static std::vector<std::vector<int64_t>> shared_storage = {{}, {0, 0}};

    auto forward_reqs = PrepareBasicForwardRequests(2, {{10, 20, 30, 40}, {10, 20, 30, 50}}, shared_storage);

    auto con_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe con_desc;
    con_desc.slice_pos = {{2, 2}};
    con_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*con_target)["logits"] = con_desc;
    forward_reqs[1].request_target = con_target;
    forward_reqs[1].logits_custom_length = 1;

    SetupModelInputState(2, 0, {0, 4, 8}, {0, 0, 0}, forward_reqs);

    EXPECT_NO_THROW(model_input->PrepareBatchShared(forward_reqs));
    EXPECT_TRUE(model_input->IsBatchSharedActive());

    ResetModelInputState();
  }

  // [-2,-2] 与共享区重叠（共享前缀 0..2 覆盖起点 2）→ 只支持 [(0, R)]（从 0 起），起点非 0，抛异常
  {
    static std::vector<std::vector<int64_t>> shared_storage = {{}, {0, 0, 0}};

    auto forward_reqs = PrepareBasicForwardRequests(2, {{10, 20, 30, 40}, {10, 20, 30, 50}}, shared_storage);

    auto src_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe src_desc;
    src_desc.slice_pos = {{0, 2}};
    src_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*src_target)["logits"] = src_desc;
    forward_reqs[0].request_target = src_target;
    forward_reqs[0].logits_custom_length = 3;

    auto con_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe con_desc;
    con_desc.slice_pos = {{2, 2}};
    con_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*con_target)["logits"] = con_desc;
    forward_reqs[1].request_target = con_target;
    forward_reqs[1].logits_custom_length = 1;

    SetupModelInputState(2, 0, {0, 4, 8}, {0, 0, 0}, forward_reqs);

    EXPECT_THROW(model_input->PrepareBatchShared(forward_reqs), std::runtime_error);

    ResetModelInputState();
  }

  // 重叠时消费端为 [0,2] 但源为 [-2,-2]（起点非 0）→ 源非法，抛异常
  {
    static std::vector<std::vector<int64_t>> shared_storage = {{}, {0, 0, 0}};

    auto forward_reqs = PrepareBasicForwardRequests(2, {{10, 20, 30, 40}, {10, 20, 30, 50}}, shared_storage);

    auto src_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe src_desc;
    src_desc.slice_pos = {{2, 2}};
    src_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*src_target)["logits"] = src_desc;
    forward_reqs[0].request_target = src_target;
    forward_reqs[0].logits_custom_length = 1;

    auto con_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe con_desc;
    con_desc.slice_pos = {{0, 2}};
    con_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*con_target)["logits"] = con_desc;
    forward_reqs[1].request_target = con_target;
    forward_reqs[1].logits_custom_length = 3;

    SetupModelInputState(2, 0, {0, 4, 8}, {0, 0, 0}, forward_reqs);

    EXPECT_THROW(model_input->PrepareBatchShared(forward_reqs), std::runtime_error);

    ResetModelInputState();
  }

  // 重叠时消费端 slice 为 [0,1]（R < n-2 的 [(0,R)] 区间）→ 合法，不抛异常
  {
    static std::vector<std::vector<int64_t>> shared_storage = {{}, {0, 0, 0}};

    auto forward_reqs = PrepareBasicForwardRequests(2, {{10, 20, 30, 40}, {10, 20, 30, 50}}, shared_storage);

    auto src_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe src_desc;
    src_desc.slice_pos = {{0, 2}};
    src_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*src_target)["logits"] = src_desc;
    forward_reqs[0].request_target = src_target;
    forward_reqs[0].logits_custom_length = 3;

    auto con_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe con_desc;
    con_desc.slice_pos = {{0, 1}};
    con_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*con_target)["logits"] = con_desc;
    forward_reqs[1].request_target = con_target;
    forward_reqs[1].logits_custom_length = 2;

    SetupModelInputState(2, 0, {0, 4, 8}, {0, 0, 0}, forward_reqs);

    EXPECT_NO_THROW(model_input->PrepareBatchShared(forward_reqs));
    EXPECT_TRUE(model_input->IsBatchSharedActive());

    ResetModelInputState();
  }

  // 重叠且双方均为 [(0, R)] → 不抛异常
  {
    static std::vector<std::vector<int64_t>> shared_storage = {{}, {0, 0, 0}};

    auto forward_reqs = PrepareBasicForwardRequests(2, {{10, 20, 30, 40}, {10, 20, 30, 50}}, shared_storage);

    auto src_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe src_desc;
    src_desc.slice_pos = {{0, 2}};
    src_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*src_target)["logits"] = src_desc;
    forward_reqs[0].request_target = src_target;
    forward_reqs[0].logits_custom_length = 3;

    auto con_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    TargetDescribe con_desc;
    con_desc.slice_pos = {{0, 2}};
    con_desc.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    (*con_target)["logits"] = con_desc;
    forward_reqs[1].request_target = con_target;
    forward_reqs[1].logits_custom_length = 3;

    SetupModelInputState(2, 0, {0, 4, 8}, {0, 0, 0}, forward_reqs);

    EXPECT_NO_THROW(model_input->PrepareBatchShared(forward_reqs));
    EXPECT_TRUE(model_input->IsBatchSharedActive());

    ResetModelInputState();
  }
}

TEST_F(ModelInputTest, CpFlashAdmitsMultiRowOnlyForTheDsparkDraftForward) {
  // Reproduces the 1P(PCP4) + DSpark failure: the pd_v2 Prefill role forwards 1 real token +
  // block_size draft rows as one short flash "prefill" and samples all of them, so own_logits_row_num
  // is 1 + block_size instead of 1. CP must admit that step (every cp_rank holds the identical
  // full-sequence trunk after each layer's attention all-gather), while still refusing any other
  // multi-row flash step.
  constexpr size_t kPrefixTokens = 17;
  constexpr size_t kDraftRows = 5;  // DSpark block_size
  std::vector<int> tokens(kPrefixTokens + kDraftRows, 1);
  std::vector<FlexibleCachedCopyTask> empty_tasks;

  auto make_draft_req = [&](size_t own_rows) {
    ForwardRequest req{};
    req.req_id = 7;
    req.infer_stage = InferStage::kContext;
    req.forwarding_tokens = std::make_shared<std::vector<int>>(tokens);
    req.kv_cached_token_num = kPrefixTokens;
    req.prefix_cache_len = kPrefixTokens;
    req.flexible_cached_copy_tasks = &empty_tasks;
    req.sampling_token_num = own_rows;
    req.own_logits_row_num = own_rows;
    return req;
  };

  model_input->cp_size_ = 4;
  model_input->cp_rank_ = 0;
  model_input->dp_total_prefix_len = kPrefixTokens;
  ASSERT_EQ(make_draft_req(kDraftRows).GetType(), ForwardRequestType::kFlash);

  // DSpark draft forward: admitted, and its logits rows are the last kDraftRows of the new span.
  {
    std::vector<ForwardRequest> reqs = {make_draft_req(kDraftRows)};
    model_input->PrepareInputInfo(reqs);
    model_input->total_sampling_token_num_ = kDraftRows;
    ASSERT_NO_THROW(model_input->PrepareInputIds(reqs, RunMode::kDSpark));
    EXPECT_EQ(model_input->input_ids_cpu.size(), kDraftRows);
    EXPECT_EQ(model_input->dp_multi_token_request_max_new_tokens, kDraftRows);
    std::vector<uint64_t> rows(kDraftRows);
    Memcpy(rows.data(), model_input->logits_idx_uint64_tensor.GetPtr<void>(), rows.size() * sizeof(uint64_t),
           MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(rows, (std::vector<uint64_t>{0, 1, 2, 3, 4}))
        << "the draft forward must sample all kDraftRows rows of its own token span";
  }

  // The same shape on a main forward stays rejected -- this is the guard the CP draft pass needed relaxed.
  {
    std::vector<ForwardRequest> reqs = {make_draft_req(kDraftRows)};
    model_input->PrepareInputInfo(reqs);
    model_input->total_sampling_token_num_ = kDraftRows;
    EXPECT_THROW(model_input->PrepareInputIds(reqs, RunMode::kMain), std::runtime_error);
  }

  // Regression: the ordinary one-row prefill under CP is still accepted.
  {
    std::vector<ForwardRequest> reqs = {make_draft_req(1)};
    model_input->PrepareInputInfo(reqs);
    model_input->total_sampling_token_num_ = 1;
    ASSERT_NO_THROW(model_input->PrepareInputIds(reqs, RunMode::kMain));
    std::vector<uint64_t> row(1);
    Memcpy(row.data(), model_input->logits_idx_uint64_tensor.GetPtr<void>(), sizeof(uint64_t), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(row[0], static_cast<uint64_t>(kDraftRows - 1));
  }

  // One-row DSpark forward under CP is also admitted.
  {
    std::vector<ForwardRequest> reqs = {make_draft_req(1)};
    model_input->PrepareInputInfo(reqs);
    model_input->total_sampling_token_num_ = 1;
    ASSERT_NO_THROW(model_input->PrepareInputIds(reqs, RunMode::kDSpark));
  }
}

TEST_F(ModelInputTest, CpFullRotaryPosMatchesPrefillAndDecode) {
  // Mixed batch under cp_size=4: one prefill request with prefix cache hit (skip=10, new=16)
  // and one verify-style paged decode request (cached=20, new=1).
  std::vector<int> prefill_tokens(26, 1);
  std::vector<int> decode_tokens(21, 2);
  std::vector<FlexibleCachedCopyTask> empty_tasks;
  std::vector<ForwardRequest> forward_reqs(2);
  forward_reqs[0].req_id = 1;
  forward_reqs[0].infer_stage = InferStage::kContext;
  forward_reqs[0].forwarding_tokens = std::make_shared<std::vector<int>>(prefill_tokens);
  forward_reqs[0].kv_cached_token_num = 10;
  forward_reqs[0].prefix_cache_len = 10;
  forward_reqs[0].flexible_cached_copy_tasks = &empty_tasks;
  forward_reqs[0].sampling_token_num = 1;
  forward_reqs[0].own_logits_row_num = 1;

  forward_reqs[1].req_id = 2;
  forward_reqs[1].infer_stage = InferStage::kDecode;
  forward_reqs[1].forwarding_tokens = std::make_shared<std::vector<int>>(decode_tokens);
  forward_reqs[1].kv_cached_token_num = 20;
  forward_reqs[1].prefix_cache_len = 20;
  forward_reqs[1].flexible_cached_copy_tasks = &empty_tasks;
  forward_reqs[1].sampling_token_num = 5;
  forward_reqs[1].own_logits_row_num = 5;

  model_input->cp_size_ = 4;
  model_input->cp_rank_ = 1;
  model_input->dp_total_prefix_len = 10;
  model_input->PrepareInputInfo(forward_reqs);

  auto builder_cfg = MakeAttentionBuilderConfig();
  builder_cfg.enable_blocked_multi_token_forwarding_kv = true;
  builder_cfg.cp_size = 4;
  builder_cfg.cp_rank = 1;
  StandardFlashAttentionMetaBuilder flash_builder(builder_cfg);
  StandardPagedAttentionMetaBuilder paged_builder(builder_cfg);
  auto& shared_meta = *model_input->shared_attention_meta;
  auto& standard_shared = *shared_meta.GetStandard();
  standard_shared.dp_dst_flexible_kv_cache_tensor.shape = {0};

  flash_builder.PrepareFlashRotary(*model_input->flash_meta, shared_meta, model_input->dp_total_prefix_len);
  ASSERT_EQ(model_input->page_metas.size(), 1u);
  paged_builder.PrepareDecodeRotary(*model_input->page_metas[0], shared_meta);
  StreamSynchronize(model_input->context_->device->GetH2DStream());

  // Local rotary_embedding_pos only holds cp_rank=1's zigzag slice (4 prefill) + 1 decode = 5.
  EXPECT_EQ(standard_shared.rotary_embedding_pos.shape[0], 5u);
  // cp_full_rotary_embedding_pos holds full 16 prefill + 1 decode = 17 positions.
  ASSERT_EQ(standard_shared.cp_full_rotary_embedding_pos.shape[0], 17u);
  std::vector<int64_t> actual(17);
  Memcpy(actual.data(), standard_shared.cp_full_rotary_embedding_pos.GetPtr<void>(), actual.size() * sizeof(int64_t),
         MEMCPY_DEVICE_TO_HOST);
  for (int i = 0; i < 16; ++i) {
    EXPECT_EQ(actual[i], 10 + i);
  }
  EXPECT_EQ(actual[16], 20);
}

#ifdef ENABLE_KUNLUN
class QwenMhaPrefixTest : public ATBKVCacheTest {
 protected:
  void SetUp() override {
    use_qwen_mha_config_ = true;
    ATBKVCacheTest::SetUp();
    auto group = std::make_shared<MockBlockAllocatorGroupForATB>(10, reinterpret_cast<void*>(0x1000000));
    BlockAllocatorGroupCreationFunc create_group =
        [group](const BlockAllocatorGroupConfig&, std::shared_ptr<MemoryAllocatorInterface>, std::shared_ptr<Context>,
                BlockAllocatorCreationFunc) { return group; };
    block_manager_ = std::make_shared<BlockAllocatorManager>(
        false, BlockAllocatorManagerConfig{{0, group->GetBlockAllocatorGroupConfig()}}, nullptr, model_input->context_,
        nullptr, create_group);
  }

  ForwardRequest MakeRequest(int64_t req_id, std::vector<int>& tokens, size_t cached, std::vector<int32_t> blocks) {
    ForwardRequest req{};
    req.req_id = req_id;
    req.infer_stage = InferStage::kContext;
    req.forwarding_tokens = std::make_shared<std::vector<int>>(tokens);
    req.block_allocator_manager = block_manager_;
    req.flexible_cached_copy_tasks = &empty_flexible_tasks_;
    req.kv_cached_token_num = cached;
    req.prefix_cache_len = cached;
    req.sampling_token_num = 1;
    req.own_logits_row_num = 1;
    req.atb_kv_cache_base_blk_ids = std::move(blocks);
    return req;
  }

  std::shared_ptr<BlockAllocatorManager> block_manager_;
  std::vector<FlexibleCachedCopyTask> empty_flexible_tasks_;
};

TEST_F(QwenMhaPrefixTest, SuffixOneUsesPagedAttention) {
  ASSERT_EQ(model_input->base_cfg_->mla, nullptr);
  ASSERT_FALSE(model_input->builder_config_->enable_blocked_multi_token_forwarding_kv);
  std::vector<int> tokens(65, 1);
  auto req = MakeRequest(101, tokens, 64, {0, 4});
  ASSERT_EQ(req.GetType(), ForwardRequestType::kPage);
  model_input->PrepareATBKVCache({req}, false);
  StreamSynchronize(model_input->context_->device->GetH2DStream());
  EXPECT_EQ(model_input->flash_max_blocks_per_seq_, 0u);
  const uint64_t* attr = model_input->atb_attention_attr.GetPtr<uint64_t>();
  EXPECT_EQ(attr[0], 1);
  EXPECT_EQ(attr[1], 2);
  for (size_t layer_idx = 0; layer_idx < model_input->layer_num_on_node_; ++layer_idx) {
    EXPECT_EQ(model_input->layers_slot_mapping_host[layer_idx], (4 + layer_idx) * 64);
  }
  EXPECT_EQ(model_input->context_len_host.GetPtr<int32_t>()[0], 65);
}

TEST_F(QwenMhaPrefixTest, CachedFlashAndPageTablesHaveIndependentRowsAndStrides) {
  std::vector<int> cached_tokens(80, 1);
  std::vector<int> plain_tokens(8, 2);
  std::vector<int> page_tokens(129, 3);
  std::vector<ForwardRequest> reqs = {MakeRequest(101, cached_tokens, 64, {0, 4}),
                                      MakeRequest(102, plain_tokens, 0, {8}),
                                      MakeRequest(103, page_tokens, 128, {12, 16, 20})};
  model_input->PrepareATBKVCache(reqs, true);
  StreamSynchronize(model_input->context_->device->GetH2DStream());
  ASSERT_EQ(model_input->flash_max_blocks_per_seq_, 2u);
  ASSERT_EQ(model_input->layers_flash_block_table_host.size(), model_input->layer_num_on_node_ * 4);
  const uint64_t* attr = model_input->atb_attention_attr.GetPtr<uint64_t>();
  EXPECT_EQ(attr[0], 25);
  EXPECT_EQ(attr[1], 3);
  EXPECT_EQ(model_input->context_len_host.GetPtr<int32_t>()[0], 129);
  std::vector<int32_t> flash_table(model_input->layers_flash_block_table_host.size());
  std::vector<int32_t> page_table(model_input->layer_num_on_node_ * 3);
  MemcpyAsync(flash_table.data(), model_input->layers_flash_block_table.GetPtr<void>(),
              flash_table.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST,
              model_input->context_->device->GetD2HStream());
  MemcpyAsync(page_table.data(), model_input->layers_block_table.GetPtr<void>(), page_table.size() * sizeof(int32_t),
              MEMCPY_DEVICE_TO_HOST, model_input->context_->device->GetD2HStream());
  StreamSynchronize(model_input->context_->device->GetD2HStream());
  for (size_t layer_idx = 0; layer_idx < model_input->layer_num_on_node_; ++layer_idx) {
    EXPECT_EQ(flash_table[layer_idx * 4], layer_idx);
    EXPECT_EQ(flash_table[layer_idx * 4 + 1], 4 + layer_idx);
    EXPECT_EQ(flash_table[layer_idx * 4 + 2], 8 + layer_idx);
    EXPECT_EQ(flash_table[layer_idx * 4 + 3], static_cast<int32_t>(layer_idx))
        << "flash empty columns must stay 'layer L's dummy page', not layer 0's";
    EXPECT_EQ(page_table[layer_idx * 3], 12 + layer_idx);
    EXPECT_EQ(page_table[layer_idx * 3 + 1], 16 + layer_idx);
    EXPECT_EQ(page_table[layer_idx * 3 + 2], 20 + layer_idx);
  }
  model_input->total_sampling_token_num_ = reqs.size();
  model_input->multi_token_request_num = 2;
  model_input->single_token_request_num = 1;
  model_input->PrepareInputIds(reqs);
  StreamSynchronize(model_input->context_->device->GetH2DStream());
  const auto* qlod = model_input->dp_prefill_q_offset_uint64_host.GetPtr<uint64_t>();
  const auto* kvlod = model_input->dp_input_offset_uint64_host.GetPtr<uint64_t>();
  EXPECT_EQ(qlod[1], 16u);
  EXPECT_EQ(qlod[2], 24u);
  EXPECT_EQ(kvlod[1], 80u);
  EXPECT_EQ(kvlod[2], 88u);
  EXPECT_EQ(model_input->input_ids_cpu.size(), 25u);
  EXPECT_EQ(model_input->dp_multi_token_request_max_tokens, 80u);
  EXPECT_EQ(model_input->dp_multi_token_request_max_prefix_tokens, 64u);
  EXPECT_EQ(model_input->dp_multi_token_request_max_new_tokens, 16u);
}

TEST_F(QwenMhaPrefixTest, FlashLengthMaximaAreIndependentAndResetBetweenBatches) {
  std::vector<int> plain_tokens(100, 1);
  std::vector<int> cached_tokens(144, 2);
  std::vector<int> page_tokens(257, 3);
  std::vector<ForwardRequest> reqs = {MakeRequest(101, plain_tokens, 0, {0, 4}),
                                      MakeRequest(102, cached_tokens, 128, {8, 12, 16}),
                                      MakeRequest(103, page_tokens, 256, {20, 24, 28, 32, 36})};
  model_input->PrepareInputInfo(reqs);
  model_input->total_sampling_token_num_ = reqs.size();
  model_input->PrepareInputIds(reqs);
  StreamSynchronize(model_input->context_->device->GetH2DStream());
  EXPECT_EQ(model_input->flash_meta->total_dp_input_ids_len, 116u);
  EXPECT_EQ(model_input->dp_multi_token_request_max_tokens, 144u);
  EXPECT_EQ(model_input->dp_multi_token_request_max_prefix_tokens, 128u);
  EXPECT_EQ(model_input->dp_multi_token_request_max_new_tokens, 100u);
  EXPECT_EQ(model_input->dp_single_token_request_max_tokens, 257u);
  const auto* qlod = model_input->dp_prefill_q_offset_uint64_host.GetPtr<uint64_t>();
  const auto* kvlod = model_input->dp_input_offset_uint64_host.GetPtr<uint64_t>();
  EXPECT_EQ(qlod[1], 100u);
  EXPECT_EQ(qlod[2], 116u);
  EXPECT_EQ(kvlod[1], 100u);
  EXPECT_EQ(kvlod[2], 244u);

  std::vector<int> next_tokens(8, 4);
  reqs = {MakeRequest(104, next_tokens, 0, {0})};
  model_input->PrepareInputInfo(reqs);
  model_input->total_sampling_token_num_ = reqs.size();
  model_input->PrepareInputIds(reqs);
  StreamSynchronize(model_input->context_->device->GetH2DStream());
  EXPECT_EQ(model_input->flash_meta->total_dp_input_ids_len, 8u);
  EXPECT_EQ(model_input->dp_multi_token_request_max_tokens, 8u);
  EXPECT_EQ(model_input->dp_multi_token_request_max_prefix_tokens, 0u);
  EXPECT_EQ(model_input->dp_multi_token_request_max_new_tokens, 8u);
  EXPECT_EQ(model_input->dp_single_token_request_max_tokens, 0u);
}

TEST_F(QwenMhaPrefixTest, CachedExtendRotaryWithoutBlockedKv) {
  std::vector<int> tokens(80, 1);
  std::vector<ForwardRequest> reqs{MakeRequest(101, tokens, 64, {0, 4})};
  model_input->PrepareInputInfo(reqs);
  auto& meta = *model_input->flash_meta;
  model_input->flash_builder_->Build(meta, *model_input->shared_attention_meta, 64);
  StreamSynchronize(model_input->context_->device->GetH2DStream());
  std::vector<int64_t> positions(16);
  std::vector<int64_t> masks(16);
  MemcpyAsync(positions.data(), meta.rotary_embedding_pos.GetPtr<void>(), 16 * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST,
              model_input->context_->device->GetD2HStream());
  MemcpyAsync(masks.data(), meta.rotary_embedding_mask.GetPtr<void>(), 16 * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST,
              model_input->context_->device->GetD2HStream());
  StreamSynchronize(model_input->context_->device->GetD2HStream());
  for (size_t idx = 0; idx < positions.size(); ++idx) {
    EXPECT_EQ(positions[idx], 64 + idx);
    EXPECT_EQ(masks[idx], 1);
  }
}

TEST_F(QwenMhaPrefixTest, FlashTableClearedForPlainPrefillAndPageOnlyBatch) {
  std::vector<int> tokens(80, 1);
  auto req = MakeRequest(101, tokens, 64, {0, 4});
  model_input->PrepareATBKVCache({req}, true);
  StreamSynchronize(model_input->context_->device->GetH2DStream());
  EXPECT_EQ(model_input->flash_max_blocks_per_seq_, 2u);
  req.kv_cached_token_num = 0;
  req.prefix_cache_len = 0;
  model_input->PrepareATBKVCache({req}, true);
  StreamSynchronize(model_input->context_->device->GetH2DStream());
  EXPECT_EQ(model_input->flash_max_blocks_per_seq_, 0u);
  req.kv_cached_token_num = 79;
  req.prefix_cache_len = 79;
  model_input->PrepareATBKVCache({req}, false);
  StreamSynchronize(model_input->context_->device->GetH2DStream());
  EXPECT_EQ(model_input->flash_max_blocks_per_seq_, 0u);
}

#endif

namespace {

ForwardRequest MakeRotaryRequest(size_t token_len, int kv_cached_token_num, int prefix_cache_len) {
  ForwardRequest req;
  req.req_id = 0;
  req.forwarding_tokens = std::make_shared<std::vector<int>>(token_len, 0);
  req.kv_cached_token_num = kv_cached_token_num;
  req.prefix_cache_len = prefix_cache_len;
  return req;
}

}  // namespace

// The step-level CP rotary upload is shared by every CP attention layer, so its host source must be
// exactly what the previous per-layer build produced: for each request in dispatch order, the rope
// positions of that request's EXTEND tokens (skip..seq_len), where skip = max(kv_cached, prefix).
TEST(CpFullRotaryPosTest, BuildsExtendPositionsPerRequestInDispatchOrder) {
  ForwardRequest prefixed = MakeRotaryRequest(/*token_len=*/5, /*kv_cached=*/2, /*prefix_cache=*/0);
  ForwardRequest fresh = MakeRotaryRequest(3, 0, 0);
  ForwardRequest flexible = MakeRotaryRequest(4, 0, /*prefix_cache=*/1);
  std::vector<ForwardRequest*> dp_reqs{&prefixed, &fresh, &flexible};

  std::vector<int64_t> host(9, -1);
  EXPECT_EQ(ModelInput::BuildCpFullRotaryPosHost(dp_reqs, host), 9u);
  EXPECT_EQ(host, (std::vector<int64_t>{2, 3, 4, 0, 1, 2, 1, 2, 3}));

  // A row space narrower than the extend rows truncates instead of overflowing it.
  std::vector<int64_t> narrow(5, -1);
  EXPECT_EQ(ModelInput::BuildCpFullRotaryPosHost(dp_reqs, narrow), 5u);
  EXPECT_EQ(narrow, (std::vector<int64_t>{2, 3, 4, 0, 1}));

  // An empty batch keeps the buffer untouched and reports nothing written.
  std::vector<ForwardRequest*> none;
  std::vector<int64_t> untouched(3, -1);
  EXPECT_EQ(ModelInput::BuildCpFullRotaryPosHost(none, untouched), 0u);
  EXPECT_EQ(untouched, (std::vector<int64_t>{-1, -1, -1}));
}

// One Prepare per step must publish exactly one shared tensor holding this step's positions, and
// Clear must retire it so the next step cannot read stale positions.
TEST_F(ModelInputTest, PrepareCpFullRotaryPosUploadsOncePerStep) {
  ASSERT_NE(model_input, nullptr);
  EXPECT_EQ(model_input->GetCpFullRotaryPos(), nullptr);

  auto flash = std::make_unique<FlashAttentionMeta>();
  // Rows are the CP group's full-sequence prefill rows; 4 = one request with 2 cached + 4 extend.
  flash->token_reverse_index = Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_INT32, {4});
  ForwardRequest req = MakeRotaryRequest(/*token_len=*/6, /*kv_cached=*/2, /*prefix_cache=*/0);
  flash->dp_reqs = {&req};
  model_input->flash_meta = std::move(flash);

  Tensor scratch(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT64, {4});
  ASSERT_TRUE(model_input->PrepareCpFullRotaryPos(scratch).OK());
  const Tensor* published = model_input->GetCpFullRotaryPos();
  ASSERT_NE(published, nullptr);
  EXPECT_EQ(published->shape, std::vector<size_t>({4}));
  EXPECT_EQ(published->GetPtr<void>(), scratch.GetPtr<void>());

  std::vector<int64_t> readback(4, -1);
  Memcpy(readback.data(), published->GetPtr<void>(), sizeof(int64_t) * readback.size(), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(readback, (std::vector<int64_t>{2, 3, 4, 5}));

  model_input->ClearCpFullRotaryPos();
  EXPECT_EQ(model_input->GetCpFullRotaryPos(), nullptr);
}

TEST_F(ModelInputTest, PrepareCpFullRotaryPosRejectsTruncatedRows) {
  ASSERT_NE(model_input, nullptr);
  auto flash = std::make_unique<FlashAttentionMeta>();
  // token_reverse_index claims 6 rows while dp_reqs only provides 4 extend tokens.
  flash->token_reverse_index = Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_INT32, {6});
  ForwardRequest req = MakeRotaryRequest(/*token_len=*/6, /*kv_cached=*/2, /*prefix_cache=*/0);
  flash->dp_reqs = {&req};
  model_input->flash_meta = std::move(flash);

  Tensor scratch(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT64, {6});
  EXPECT_THROW(model_input->PrepareCpFullRotaryPos(scratch), std::runtime_error);
}

}  // namespace ksana_llm
