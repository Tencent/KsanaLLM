/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "cache_manager/prefix_cache_manager.h"
#include "executor/inflight_resource.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "configure/schedule_config_parser.h"
#include "model_loader/weight_loader/model_weight_loader.h"
#include "runtime/hidden_unit_buffer.h"
#include "samplers/sampler.h"
#include "test.h"
#include "utils/attention_backend/attention_backend_manager.h"
#include "utils/memory_allocator.h"
#include "utils/singleton.h"

#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"

namespace ksana_llm {

// Shared fixture for Qwen3.5 dense / MoE forward tests. Owns the device context,
// block allocators and cache layout, and drives a prefill + decode forward pass
// followed by greedy sampling. Dense and MoE tests only differ in which model
// type and weights they feed into RunForward().
class Qwen3_5TestBase : public testing::Test {
 protected:
  void SetUp() override { InitLoguru(); }

  void TearDown() override {}

  // Resolve a path given relative to this source file's directory.
  std::filesystem::path ResolveConfigPath(const std::string& relative_path) {
    const std::filesystem::path current_path = std::filesystem::absolute(std::filesystem::path(__FILE__));
    return (current_path.parent_path() / relative_path).lexically_normal();
  }

  // 测试运行时配置（原 examples/ksana_llm_qwen3_5_4b.yaml 内联：无 qwen3_5 专属
  // 新增配置，按 review 意见不落独立 example，model_dir 由参数注入）。
  std::string WriteTestYaml(const std::string& model_dir) {
    const std::string yaml =
        R"YAML(setting:
  global:
    tensor_para_size: 1
    pipeline_para_size: 1
    attn_data_para_size: 1
    expert_world_size: 1
    expert_para_size: 1
    enable_lora_adapter: false
    device: gpu
  batch_scheduler:
    waiting_timeout_in_ms: 600000
    # MTP（checkpoint 含 mtp.layers.0 权重）：覆盖 nextn 层构建与 spec 元数据路径。
    mtp_step_num: 1
    max_waiting_queue_len: 100
    max_step_tokens: 4096
    max_batch_size: 16
    max_token_len: 8192
    enable_auto_prefix_cache: false
  block_manager:
    block_token_num: 16
    reserved_device_memory_ratio: 0.05
    lora_deivce_memory_ratio: 0.0
    lora_host_memory_factor: 10.0
    block_device_memory_ratio: 0.7
    block_host_memory_factor: 0.0
    prefix_cache_len: 0
  profiler:
    stat_interval_second: 5
    stat_buffer_size: 1024
    report_threadpool_size: 4
  tokenization:
    add_special_tokens: true
    skip_special_tokens: true
model_spec:
  base_model:
    model_dir: )YAML" + model_dir + "\n";
    const auto yaml_path = std::filesystem::temp_directory_path() /
                           ("ksana_qwen3_5_test_" + std::to_string(::getpid()) + ".yaml");
    std::ofstream out(yaml_path);
    out << yaml;
    return yaml_path.string();
  }

  // 写临时 config.json（FakeWeight 测试用），返回目录路径。
  std::string WriteVirtualModelConfig(const std::string& config_json_content) {
    const auto model_dir =
        std::filesystem::temp_directory_path() / ("ksana_qwen3_5_fake_" + std::to_string(::getpid()));
    std::filesystem::create_directories(model_dir);
    std::ofstream out(model_dir / "config.json");
    out << config_json_content;
    return model_dir.string();
  }

  // 生成 GDN cubin 并注入 KSANA_GDN_CUBIN_GENERATOR（wrapper 惰性 ensure 需要）。
  // 失败返回 false（调用方决定 skip）。
  bool EnsureGdnCubinsForTest(int H_key, int HV, int D) {
    std::filesystem::path repo_root = ResolveConfigPath("../../..");
    const std::string script =
        (repo_root / "3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/tools/gen_gdn_cubins.py")
            .string();
    if (std::filesystem::exists(script)) {
      setenv("KSANA_GDN_CUBIN_GENERATOR", script.c_str(), 1);
    }
    const std::string cmd =
        "python3 " + script + " ensure --H_key " + std::to_string(H_key) + " --HV " + std::to_string(HV) +
        " --D " + std::to_string(D);
    const int rc = std::system(cmd.c_str());
    return rc == 0;
  }

  // Parse configs, build the device context, block allocators and cache layout.
  void InitializeTestEnvironment(const std::string& model_path, const std::string& config_path,
                                 const std::string& model_config_filename = "config.json") {
    AttentionBackendManager::GetInstance()->Initialize();
    const auto& env = Singleton<Environment>::GetInstance();

    env->ParseConfig(config_path, model_path, model_config_filename);
    env->UpdateModelConfig();
    model_config = env->GetBaseModelConfig();
    env->GetRuntimeConfig(runtime_config);

    const size_t tensor_para_size = runtime_config.parallel_basic_config.tensor_parallel_size;
    const size_t attn_data_para_size = runtime_config.parallel_basic_config.attn_data_parallel_size;

    context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(tensor_para_size, attn_data_para_size, 1, env));
    context->global->InitDistributedConfig();

    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context->device = std::make_shared<DeviceContext>(static_cast<int>(tensor_para_size));
    context->device->ext->InitNcclParam(nccl_uid);

    InitPipelineConfigForTest(env, *model_config);

    block_cache_layout_ = GetTestModelCacheLayout(env);
    env->InitializeBlockManagerConfig(block_cache_layout_);

    BlockManagerConfig block_manager_config;
    env->GetBlockManagerConfig(block_manager_config);
    block_manager_config.device_allocator_config.blocks_num = 10;
    block_manager_config.host_allocator_config.blocks_num = block_manager_config.device_allocator_config.blocks_num;
    env->SetBlockManagerConfig(block_manager_config);

    env->GetPipelineConfig(pipeline_config);

    BlockAllocatorGroupConfig group_0_config;
    for (size_t rank = 0; rank < tensor_para_size; ++rank) {
      group_0_config.devices.push_back(static_cast<int>(rank));
    }
    group_0_config.device_block_num = block_manager_config.device_allocator_config.blocks_num;
    group_0_config.host_block_num = block_manager_config.host_allocator_config.blocks_num;
    group_0_config.block_size = block_manager_config.device_allocator_config.block_size;

    BlockAllocatorManagerConfig block_allocator_manager_config;
    block_allocator_manager_config[0] = group_0_config;

    std::shared_ptr<MemoryAllocatorInterface> memory_allocator = std::make_shared<MemoryAllocator>();
    engine_block_manager =
        std::make_shared<BlockAllocatorManager>(true, block_allocator_manager_config, memory_allocator, context);
    engine_block_group = engine_block_manager->GetBlockAllocatorGroup(0);
    executor_block_manager =
        std::make_shared<BlockAllocatorManager>(false, block_allocator_manager_config, memory_allocator, context);
    executor_block_group = executor_block_manager->GetBlockAllocatorGroup(0);

    cache_manager_config.block_token_num = block_manager_config.device_allocator_config.block_token_num;
    cache_manager_config.tensor_para_size = tensor_para_size;
    cache_manager_config.enable_prefix_caching = false;
    cache_manager = std::make_shared<PrefixCacheManager>(cache_manager_config, engine_block_group);

    hidden_unit_buffer_helper = std::make_shared<HiddenUnitBufferHelper>(env);
    hidden_unit = hidden_unit_buffer_helper->CreateDeviceBuffer();
  }

  // Allocate KV blocks for one request and zero them.
  void PrepareKvCache(ForwardRequest& forward, const std::vector<int>& input_ids) {
    const int block_token_num = runtime_config.attn_backend_config.block_token_num;
    const int use_block_num = (input_ids.size() + block_token_num - 1) / block_token_num;

    std::vector<int> block_ids;
    engine_block_group->GetDeviceBlockAllocator(0)->AllocateBlocks(use_block_num, block_ids);
    executor_block_group->GetDeviceBlockAllocator(0)->GetBlockPtrs(block_ids, forward.kv_cache_ptrs);

    forward.atb_kv_cache_base_blk_ids.assign(1, {});
    BuildFlatKVCacheBlockIds(GetTotalLayerNum(*model_config, pipeline_config), block_ids,
                             forward.atb_kv_cache_base_blk_ids, executor_block_group->GetDeviceBlockAllocator(0));
    for (int block_idx = 0; block_idx < use_block_num; block_idx++) {
      Memset(forward.kv_cache_ptrs[block_idx], 0, runtime_config.attn_backend_config.block_size);
    }
  }

  // Greedy-sample a single token from the given request's logits.
  int SampleOneToken(const std::shared_ptr<Sampler>& sampler, void* logits_buf, size_t logits_offset,
                     const std::vector<int>& input_ids) {
    std::vector<int> generated_tokens;
    NgramDict ngram_dict;
    auto logprobs = std::make_shared<std::vector<std::vector<std::pair<int, float>>>>();
    auto request_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();

    SamplingConfig sample_config;
    sample_config.num_beams = 1;
    sample_config.topk = 1;
    sample_config.topp = 0;
    sample_config.temperature = 0;
    sample_config.repetition_penalty = 1;
    sample_config.no_repeat_ngram_size = 0;
    sample_config.encoder_no_repeat_ngram_size = 0;

    SamplingRequest sample_req;
    sample_req.input_tokens = std::make_shared<std::vector<int>>(input_ids);
    sample_req.sampling_token_num = 1;
    sample_req.own_logits_row_num = 1;
    sample_req.logits_offset = logits_offset;
    sample_req.sampling_result_tokens = &generated_tokens;
    sample_req.logprobs = logprobs;
    sample_req.ngram_dict = &ngram_dict;
    sample_req.logits_buf = static_cast<float*>(logits_buf);
    sample_req.sampling_config = &sample_config;
    sample_req.request_target = request_target;

    std::vector<SamplingRequest> sample_reqs = {sample_req};
    sampler->Sampling(sample_reqs, context->device->GetPrimaryComputeStream());
    return generated_tokens.empty() ? -1 : generated_tokens[0];
  }

  // Run one prefill forward and one decode forward through the model, asserting
  // both succeed and produce a sampled token. Exercises the full attention +
  // GDN linear-attention path shared by dense and MoE backbones.
  template <typename ModelT>
  void RunForward(std::shared_ptr<BaseWeight> weight, bool assert_mtp = false) {
    const int device_id = 0;
    SetDevice(device_id);

    auto model = std::make_shared<ModelT>(runtime_config, device_id, context, weight, block_cache_layout_);

    // GDN state slot 池装配（生产由 ModelInstance::Load 驱动）：注册资源 →
    // 注入 creator（WireInflightResources）。slot 由 req_id 在下方 Alloc。
    InflightResourceManager inflight_resource_mgr;
    model->RegisterInflightResources(inflight_resource_mgr);
    model->SetInflightResourceManager(&inflight_resource_mgr);

    // Prefill request.
    const std::vector<int> input_ids = {233, 1203};
    std::vector<FlexibleCachedCopyTask> flexible_cached_copy_tasks;
    EmbeddingSlice embedding_slice;

    auto forward = std::make_unique<ForwardRequest>();
    forward->block_allocator_manager = executor_block_manager;
    forward->forwarding_tokens = std::make_shared<std::vector<int>>(input_ids);
    forward->flexible_cached_copy_tasks = &flexible_cached_copy_tasks;
    forward->input_refit_embedding = &embedding_slice;
    // Qwen3.5-VL checkpoints enable MRoPE (rope_parameters.mrope_section), so
    // ModelInput::PrepareMRopePos dereferences mrotary_embedding_pos_offset even
    // for pure-text input (additional_tensors empty -> writes offset=0). Production
    // points it at the InferRequest's field; here point at a stack slot that
    // outlives both the prefill and decode Forward() calls in RunForward.
    mrotary_embedding_pos_offset_storage_ = 0;
    forward->mrotary_embedding_pos_offset = &mrotary_embedding_pos_offset_storage_;
    PrepareKvCache(*forward, input_ids);

    // MTP 启用时（assert_mtp）验证 nextn 层与 draft model 已构建。
    if (assert_mtp) {
      EXPECT_NE(model->GetDraftModel(), nullptr)
          << "MTP draft model should be created when mtp_step_num > 0";
    }

    // slot 生命周期：生产由 InflightResourceManager::ProcessScheduleOutput
    // 按 running/finish 请求集驱动；测试直接按 req_id 分配。
    forward->req_id = 1;
    inflight_resource_mgr.GetTypedResource<CompressorSlotResource>("mamba_slot")->Alloc(forward->req_id);

    std::vector<ForwardRequest> forward_reqs = {*forward};
    EXPECT_TRUE(model->Forward(weight, forward_reqs, hidden_unit, RunMode::kMain).OK());
    StreamSynchronize(context->device->GetPrimaryComputeStream());

    // Greedy sample the first generated token.
    BatchSchedulerConfig batch_scheduler_config;
    Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config);
    auto sampler = std::make_shared<Sampler>(batch_scheduler_config, device_id, context);
    const int first_token =
        SampleOneToken(sampler, model->GetLogitsPtr(), forward_reqs[0].logits_offset, input_ids);
    EXPECT_GE(first_token, 0);

    // Decode step: append the sampled token and run one more forward.
    forward_reqs[0].forwarding_tokens->emplace_back(first_token);
    forward_reqs[0].infer_stage = InferStage::kDecode;
    forward_reqs[0].kv_cached_token_num = forward_reqs[0].forwarding_tokens->size() - 1;
    EXPECT_TRUE(model->Forward(weight, forward_reqs, hidden_unit, RunMode::kMain).OK());
    StreamSynchronize(context->device->GetPrimaryComputeStream());

    model.reset();
    weight.reset();
    StreamSynchronize(context->device->GetMemoryManageStream());
    DeviceSynchronize();
  }

  // Load real weights from disk and run a forward. Skips (not fails) when the
  // model or config is absent, so the test is a no-op on machines without the
  // checkpoint.
  template <typename ModelT>
  void RunRealForward(const std::string& model_path, const std::string& yaml_relative_path,
                      bool assert_mtp = false) {
    if (!std::filesystem::exists(model_path)) {
      GTEST_SKIP() << "Model path " << model_path << " not found, skipping test.";
    }
    const std::filesystem::path config_path = ResolveConfigPath(yaml_relative_path);
    if (!std::filesystem::exists(config_path)) {
      GTEST_SKIP() << "Config path " << config_path.string() << " not found, skipping test.";
    }
    InitializeTestEnvironment(model_path, config_path.string());

    // WeightInstance 已随 ModelConfig 移除而删除；真实权重走 ModelWeightLoader
    // 生产路径（ModelInstance::Load 同款）。
    const auto& env = Singleton<Environment>::GetInstance();
    auto dev_weight = std::make_shared<ModelWeight>();
    ModelWeightLoader weight_loader(env, context);
    ASSERT_TRUE(weight_loader.LoadWeight(model_config, dev_weight).OK());
    RunForward<ModelT>(dev_weight, assert_mtp);
  }

 protected:
  std::shared_ptr<BaseModelConfig> model_config;
  RuntimeConfig runtime_config;
  PipelineConfig pipeline_config;

  std::shared_ptr<Context> context{nullptr};
  std::shared_ptr<BlockAllocatorManager> engine_block_manager;
  std::shared_ptr<BlockAllocatorManager> executor_block_manager;
  std::shared_ptr<BlockAllocatorGroupInterface> engine_block_group;
  std::shared_ptr<BlockAllocatorGroupInterface> executor_block_group;

  // Mamba state pool (independent contiguous block pool, see InitializeTestEnvironment).

  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_ = nullptr;

  CacheManagerConfig cache_manager_config;
  std::shared_ptr<CacheManagerInterface> cache_manager = nullptr;

  std::shared_ptr<HiddenUnitBufferHelper> hidden_unit_buffer_helper = nullptr;
  HiddenUnitDeviceBuffer* hidden_unit = nullptr;

  // Backing storage for ForwardRequest::mrotary_embedding_pos_offset (see RunForward).
  int64_t mrotary_embedding_pos_offset_storage_ = 0;
};

}  // namespace ksana_llm
