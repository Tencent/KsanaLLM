/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#ifdef ENABLE_KUNLUN

#  include <gtest/gtest.h>

#  include <pybind11/embed.h>

#  include <unistd.h>  // getpid
#  include <algorithm>
#  include <cstdlib>  // setenv
#  include <filesystem>
#  include <fstream>
#  include <memory>
#  include <optional>
#  include <set>
#  include <string>
#  include <unordered_map>
#  include <utility>
#  include <vector>

#  include "fmt/core.h"
#  include "model_loader/config_parser/model_config_parser.h"
#  include "model_loader/file_loader/model_file_loader.h"
#  include "model_loader/model_loader_utils.h"
#  include "model_loader/weight_loader/model_weight_loader_factory.h"
#  include "nlohmann/json.hpp"

#  include "models/deepseek_v41/deepseek_v41_config.h"

#  include "configure/environment.h"
#  include "configure/global_context.h"
#  include "device/common_device.h"
#  include "device/device_context.h"
#  include "device/device_types.h"
#  include "include/gtest/gtest.h"
#  include "test.h"
#  include "utils/logger.h"
#  include "utils/singleton.h"

#  include "helpers/environment_test_helper.h"

using namespace ksana_llm;

static const char* kDs41ModelDir = "/data1/models/DeepSeek-V4.1-Flash-KLX-INT4-31025";

// TP/EP shard this test materializes. The process stays pinned to one physical XPU (whatever the
// context's DeviceContext binds), while this test passes rank 3 directly to ProcessModelWeights
// and PostProcessModelWeights. Rank 3 (the last TP rank) is deliberately not rank 0: rank 0's slice
// starts at offset 0 and would hide any bug in the per-rank offset arithmetic.
static constexpr int kShardRank = 3;

// Backbone layer range to load: [0, 24]. DeepSeek-V4.1-Flash has no dense/MoE boundary to pivot
// around (every backbone layer is MoE), so instead of a 2-layer window we load a contiguous span
// wide enough to cover the production dump's target layers (see kTargetBackboneLayers) — in
// particular the Engram layers (1, 14) and the KV-compressor layers (2, 8, 14, 20). The three DSpark
// (MTP) stages at absolute indices [num_layer, num_layer+2] are loaded on top via the nextn range.
static constexpr int16_t kLowerLayerIdx = 0;
static constexpr int16_t kUpperLayerIdx = 24;

// The subset of loaded layers actually dumped and verified. This mirrors the production dump set in
// DumpDeepSeekV41LayerWeights (model_weight_loader.cpp): a spread of backbone layers plus the three
// DSpark stages, which land at absolute indices num_layer + {0,1,2}. Loading [0,24] brings in more
// than this, but dumping only these keeps the npy output (and the alignment run) small and focused.
static const std::set<int> kTargetBackboneLayers = {0, 1, 2, 14, 20, 24};
static constexpr int kNumDsparkStages = 3;

// Keep single-card shard selection local to this test. The production LoadWeight entry point
// always loads the current device's rank; the lower-level loader already accepts a shard rank.
static Status LoadShardWeightsForTest(const std::shared_ptr<BaseModelConfig>& model_config,
                                      const std::shared_ptr<Environment>& env, const std::shared_ptr<Context>& context,
                                      int shard_rank, std::unordered_map<std::string, Tensor>& device_weights) {
  std::shared_ptr<BaseModelWeightLoader> weight_loader;
  STATUS_CHECK_RETURN(ModelWeightLoaderFactory::CreateModelWeightLoader(model_config->model_arch, model_config, env,
                                                                        context, weight_loader));

  std::string model_type;
  STATUS_CHECK_RETURN(GetModelTypeFromArchitecture(model_config->model_arch, model_type));
  STATUS_CHECK_RETURN(
      weight_loader->InitRegexPatterns(model_config->model_dir, model_type, model_config->model_format));

  std::vector<std::string> model_files;
  STATUS_CHECK_RETURN(GetModelFileList(model_config->model_dir, model_files));
  STATUS_CHECK_RETURN(FilterModelFormatFiles(model_config->model_format, model_files));
  STATUS_CHECK_RETURN(weight_loader->FilterModelFiles(model_files));

  // Safetensor tensors may reference mmap storage, including weights carried across files.
  // Keep every file loader alive through postprocessing.
  std::vector<FileLoader> file_loaders;
  file_loaders.reserve(model_files.size());
  std::unordered_map<std::string, Tensor> left_host_weights;
  auto& stream = context->device->GetMemoryManageStream();
  for (const auto& model_file : model_files) {
    auto& file_loader = file_loaders.emplace_back(model_file);
    std::vector<std::string> weight_names;
    STATUS_CHECK_RETURN(file_loader.LoadWeightNames(model_config->model_format, weight_names));
    STATUS_CHECK_RETURN(weight_loader->FilterWeightNames(weight_names));

    std::unordered_map<std::string, Tensor> model_weights;
    STATUS_CHECK_RETURN(file_loader.LoadModelWeights(model_config->model_format, weight_names, model_weights));
    STATUS_CHECK_RETURN(weight_loader->PreProcessModelWeights(model_weights));

    // Match production ordering: strip the VLM prefix before regex-based name mapping.
    const std::string vlm_prefix = "language_model.";
    std::vector<std::string> keys_to_rename;
    for (const auto& [key, tensor] : model_weights) {
      if (key.compare(0, vlm_prefix.size(), vlm_prefix) == 0) {
        keys_to_rename.push_back(key);
      }
    }
    for (const auto& old_key : keys_to_rename) {
      auto node = model_weights.extract(old_key);
      node.key() = old_key.substr(vlm_prefix.size());
      model_weights.insert(std::move(node));
    }
    STATUS_CHECK_RETURN(weight_loader->GetCustomWeightMap(model_config->model_dir, model_type, model_weights,
                                                          model_config->model_format));

    model_weights.insert(left_host_weights.begin(), left_host_weights.end());
    left_host_weights.clear();
    Status status = weight_loader->ProcessModelWeights(model_weights, shard_rank, device_weights, left_host_weights);
    StreamSynchronize(stream);
    STATUS_CHECK_RETURN(status);
  }

  Status status = weight_loader->PostProcessModelWeights(device_weights, shard_rank);
  StreamSynchronize(stream);
  STATUS_CHECK_RETURN(status);
  return Status();
}

// Absolute directory containing the running test binary, e.g.
// .../builds/<COMMIT_ID>/build_kunlun/bin. Used as the tensor-dump root instead
// of the current working directory: the pipeline runs from a shared cwd
// (/workspace/KsanaLLM), so a cwd-anchored dump lets concurrent MRs overwrite
// each other. The binary path embeds the per-commit build dir, so anchoring here
// isolates every build and guarantees a writable location (we just linked into it).
//
// /proc/self/exe 是符号链接，用 read_symlink 而非 canonical：read_symlink 不做
// stat 确认存在、不逐段解析，语义更贴合且在 /proc 受限的加固容器中更不易失败。
// 若仍失败（/proc 未挂载或非 Linux），回退到 __FILE__ 的父目录作为兜底——
// 后者是编译期绝对路径，运行时一定可解析。
static std::filesystem::path GetExecutableDir() {
  try {
    return std::filesystem::read_symlink("/proc/self/exe").parent_path();
  } catch (const std::filesystem::filesystem_error& e) {
    KLLM_LOG_WARNING << "read_symlink(\"/proc/self/exe\") failed: " << e.what()
                     << ", falling back to __FILE__ parent dir" << std::endl;
    return std::filesystem::path(__FILE__).parent_path();
  }
}

// Resolve the expected on-device DataType for a loaded weight. The npy dump + Python checker
// normalize everything to fp32, so a dtype regression is invisible there; this mirrors the loader's
// intended output dtype so it can be asserted in C++ where the Tensor still carries its DataType.
// Returns std::nullopt for names we deliberately do not pin (e.g. attn_sink, which is the one weight
// not yet aligned with xsglang): the loop then skips the dtype assertion for that name rather than
// guessing. Backbone and DSpark stages use the same attention layout. The categories mirror the Python checker:
//   - expert_map (EP routing table, not a model weight)                   : INT32
//   - *.weight_scale_inv / e_score_correction_bias / hc_* tables          : FP32 (cast in loader)
//   - norm / layernorm / router gate / compressor wkv_gate / engram q&k   : BF16 (kept 16-bit)
//   - indexer wk / weights_proj / embed_tokens / lm_head / markov / confidence head : BF16
//   - every other quantized *.weight (wqkv_a/wq_b/wo_a/wo_b/experts/...)   : INT8 (W4A8 packed)
static std::optional<DataType> GetExpectedWeightDtype(const std::string& name) {
  auto contains = [&](const char* s) { return name.find(s) != std::string::npos; };
  auto ends_with = [&](const std::string& suffix) {
    return name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
  };

  // EP routing map; auxiliary tensor, always INT32 (see DeepSeekV4WeightLoader::InitExpertMap).
  if (name == "expert_map") {
    return DataType::TYPE_INT32;
  }

  // attn_sink is the open-question weight (semantic-only check in the Python script, see
  // ds41_attn_sink_open_question.md); do not pin its dtype here.
  if (contains("attn_sink")) {
    return std::nullopt;
  }

  // FP32: dequantized per-row scales (W4A8_KLX names them *.weight_scale_inv) and the
  // Hyper-Connection / MoE-gate bias tables.
  if (ends_with(".weight_scale_inv") || contains("e_score_correction_bias") || contains("hc_attn_") ||
      contains("hc_ffn_") || contains("hc_head")) {
    return DataType::TYPE_FP32;
  }

  // Backbone and DSpark wo_a both stay INT8.
  if (contains("self_attn.wo_a.weight")) {
    return DataType::TYPE_INT8;
  }

  // BF16 group. "norm" covers input_layernorm / post_attention_layernorm / q_norm / kv_norm /
  // compressor.norm / indexer.k_norm / model.norm / DSpark main_norm / shared_head.norm.
  if (contains("norm")) {
    return DataType::TYPE_BF16;
  }
  if (ends_with("mlp.gate.weight")) {  // MoE router gate (not the fused gate_up_proj).
    return DataType::TYPE_BF16;
  }
  if (contains("embed_tokens") || contains("lm_head") || contains("markov") ||
      ends_with("confidence_head.proj.weight")) {
    return DataType::TYPE_BF16;
  }
  // Both the fused wkv_gate and the ratio-1 wkv stay bf16 on KUNLUN, as do the replicated
  // Engram q/k and indexer projections.
  if (contains("compressor.wkv") || contains("engram.q_weight") || contains("engram.k_weight") ||
      contains("indexer.wk.weight") || contains("indexer.weights_proj")) {
    return DataType::TYPE_BF16;
  }

  return DataType::TYPE_INT8;
}

class KunlunDs41LoaderTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    pybind11::initialize_interpreter();

    // 生成一个临时 yaml：关键并行参数（TP/EP 等）直接内联可见，model_dir 指向真实的
    // DeepSeek-V4.1-Flash 模型目录，由后续流程去读该目录下真实的 config.json。
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path();
    // 路径中嵌入 PID 做隔离，避免同机并发 CI 进程互相覆盖/删除临时 yaml。
    const std::string pid_suffix = std::to_string(getpid());
    temp_yaml_path_ = (temp_dir / ("ksana_kunlun_ds41_loader_test_" + pid_suffix + ".yaml")).string();
    {
      std::ofstream yaml(temp_yaml_path_);
      yaml << "setting:\n";
      yaml << "  global:\n";
      yaml << "    tensor_para_size: 1\n";
      yaml << "    pipeline_para_size: 1\n";
      yaml << "    attn_data_para_size: 1\n";
      yaml << "    expert_world_size: 1\n";
      yaml << "    expert_para_size: 1\n";
      yaml << "    enable_cuda_graph: false\n";
      yaml << "    enable_fast_xbfp16_attn: true\n";
      yaml << "  batch_scheduler:\n";
      // mtp_step_num>0 makes the loader build the DSpark (MTP) stages; the test loads and dumps all
      // three stages (num_layer + {0,1,2}). The actual draft-step count is irrelevant to weight
      // loading, so 1 is enough to flip the stages on.
      yaml << "    mtp_step_num: 1\n";
      yaml << "  block_manager:\n";
      yaml << "    block_token_num: 64\n";
      yaml << "    reserved_device_memory_ratio: 0.05\n";
      yaml << "    block_host_memory_factor: 0.0\n";
      yaml << "  attn_backend:\n";
      yaml << "    enable_blocked_multi_token_forwarding_kv: false\n";
      yaml << "model_spec:\n";
      yaml << "  base_model:\n";
      yaml << "    model_dir: \"" << kDs41ModelDir << "\"\n";
    }

    Singleton<Environment>::GetInstance()->ParseConfig(temp_yaml_path_);

    // ParseConfig 里的 device_num >= tensor_parallel_size 校验已用 tp=1 通过；此处把单例配置
    // 改回生产形态 tp=4/ep=4。
    // 注意顺序：必须在 GetRuntimeConfig 之前完成，且 SetExpertParallelSize 只改 ep 字段，
    // 需再调 InitializeExpertParallelConfig() 从 runtime_config 重算 expert_para_size /
    // expert_tensor_para_size / global_expert_para_size，否则 expert_map 会按 ep=1 切分。
    auto env = Singleton<Environment>::GetInstance();
    env->SetTensorParallelSize(4);
    env->SetExpertParallelSize(4);
    env->InitializeExpertParallelConfig();

    RuntimeConfig runtime_config;
    Singleton<Environment>::GetInstance()->GetRuntimeConfig(runtime_config);
    parallel_basic_config_ = runtime_config.parallel_basic_config;

    // Bind streams to the current physical XPU; shard selection happens in LoadShardWeightsForTest.
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(parallel_basic_config_.tensor_parallel_size,
                                             parallel_basic_config_.attn_data_parallel_size, 1, env));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    KLLM_LOG_INFO << "Initialize Kunlun DS4.1 context success, TP=" << parallel_basic_config_.tensor_parallel_size
                  << " EP=" << parallel_basic_config_.expert_parallel_size << std::endl;

    // Snapshot the global PipelineConfig so TearDown can restore it. The weight-load
    // test narrows lower/upper_layer_idx on the process-wide Singleton<Environment>;
    // without this, that mutation would leak into any later test that reads the
    // singleton, making them order-dependent.
    Singleton<Environment>::GetInstance()->GetPipelineConfig(saved_pipeline_config_);
  }

  void TearDown() override {
    // Restore the PipelineConfig mutated by the test bodies before tearing down.
    Singleton<Environment>::GetInstance()->SetPipelineConfig(saved_pipeline_config_);
    pybind11::finalize_interpreter();

    // 清理临时 yaml（best-effort）。
    try {
      if (!temp_yaml_path_.empty() && std::filesystem::exists(temp_yaml_path_)) {
        std::filesystem::remove(temp_yaml_path_);
      }
    } catch (const std::exception&) {
      // best-effort cleanup
    }
  }

 protected:
  std::shared_ptr<Context> context_ = nullptr;
  ParallelismBasicConfig parallel_basic_config_;
  PipelineConfig saved_pipeline_config_;
  std::string temp_yaml_path_;
};

TEST_F(KunlunDs41LoaderTest, TestDs41ConfigParser) {
  const std::string& model_dir = kDs41ModelDir;
  if (!std::filesystem::is_directory(model_dir)) {
    KLLM_LOG_WARNING << "Model dir " << model_dir << " not exist, skip." << std::endl;
    GTEST_SKIP() << "Model directory not found: " << model_dir;
  }

  ModelConfigParser model_config_parser;
  std::shared_ptr<BaseModelConfig> model_config;
  Status status = model_config_parser.ParseModelConfig(model_dir, parallel_basic_config_, model_config);
  EXPECT_TRUE(status.OK());
  EXPECT_TRUE(model_config);

  // Check real type.
  EXPECT_TRUE(typeid(DeepSeekV41Config) == typeid(*model_config));

  std::shared_ptr<DeepSeekV41Config> deepseek_v41_config = std::dynamic_pointer_cast<DeepSeekV41Config>(model_config);
  ASSERT_TRUE(deepseek_v41_config);

  // Verify key config fields.
  EXPECT_EQ(deepseek_v41_config->model_dir, model_dir);
  EXPECT_GT(deepseek_v41_config->num_layer, 0);
  EXPECT_GT(deepseek_v41_config->hidden_units, 0);
  EXPECT_GT(deepseek_v41_config->vocab_size, 0);
  EXPECT_GT(deepseek_v41_config->num_key_value_heads, 0);
  EXPECT_GT(deepseek_v41_config->mla_config.q_lora_rank, 0);

  KLLM_LOG_INFO << "DeepSeek-V4.1 config: num_layer=" << deepseek_v41_config->num_layer
                << " hidden_units=" << deepseek_v41_config->hidden_units
                << " vocab_size=" << deepseek_v41_config->vocab_size
                << " q_lora_rank=" << deepseek_v41_config->mla_config.q_lora_rank
                << " n_routed_experts=" << deepseek_v41_config->moe_config.num_experts;
}

TEST_F(KunlunDs41LoaderTest, TestDs41WeightLoaderAndVerify) {
  const std::string& model_dir = kDs41ModelDir;
  if (!std::filesystem::is_directory(model_dir)) {
    KLLM_LOG_WARNING << "Model dir " << model_dir << " not exist, skip." << std::endl;
    GTEST_SKIP() << "Model directory not found: " << model_dir;
  }

  ModelConfigParser model_config_parser;
  std::shared_ptr<BaseModelConfig> model_config;
  Status status = model_config_parser.ParseModelConfig(model_dir, parallel_basic_config_, model_config);
  EXPECT_TRUE(status.OK());
  EXPECT_TRUE(model_config);

  // The backbone span [kLowerLayerIdx, kUpperLayerIdx] must fit inside the model; the DSpark stages
  // sit just above num_layer and are brought in through the nextn range below.
  ASSERT_LT(static_cast<int>(kUpperLayerIdx), static_cast<int>(model_config->num_layer))
      << "layer range [" << kLowerLayerIdx << ", " << kUpperLayerIdx
      << "] must fall within the backbone (num_layer=" << model_config->num_layer << ").";
  ASSERT_GT(model_config->num_nextn_predict_layers, 0u)
      << "DeepSeek-V4.1 must declare DSpark/MTP stages (num_nextn_predict_layers>0) for this test.";

  const int num_layer = static_cast<int>(model_config->num_layer);
  const int num_stages = std::min(static_cast<int>(model_config->num_nextn_predict_layers), kNumDsparkStages);

  auto env = Singleton<Environment>::GetInstance();
  PipelineConfig pipeline_config;
  env->GetPipelineConfig(pipeline_config);
  pipeline_config.lower_layer_idx = kLowerLayerIdx;
  pipeline_config.upper_layer_idx = kUpperLayerIdx;
  // Keep the DSpark stages in range. The loader renames mtp.<k> -> layers.<num_layer + k> and only
  // retains stages whose effective index lands in [lower_nextn, upper_nextn].
  pipeline_config.lower_nextn_layer_idx = static_cast<int16_t>(num_layer);
  pipeline_config.upper_nextn_layer_idx = static_cast<int16_t>(num_layer + num_stages - 1);
  env->SetPipelineConfig(pipeline_config);
  KLLM_LOG_INFO << "DeepSeek-V4.1 partial load: backbone range [" << kLowerLayerIdx << ", " << kUpperLayerIdx << "] + "
                << num_stages << " DSpark stage(s) at [" << num_layer << ", " << (num_layer + num_stages - 1)
                << "], materializing shard rank " << kShardRank << "." << std::endl;

  // The production loader has a built-in debug dump to a fixed /data1 path (DumpDeepSeekV41LayerWeights
  // in model_weight_loader.cpp). Disable it: this test writes its own dump, to the test binary's
  // directory, isolated per build. Restored in the lambda's absence by process exit.
  ::setenv("KLLM_DISABLE_DS41_WEIGHT_DUMP", "1", /*overwrite=*/1);

  ASSERT_LT(static_cast<size_t>(kShardRank), parallel_basic_config_.tensor_parallel_size);
  std::unordered_map<std::string, Tensor> device_weights;
  status = LoadShardWeightsForTest(model_config, env, context_, kShardRank, device_weights);
  ASSERT_TRUE(status.OK()) << status.GetMessage();
  ASSERT_FALSE(device_weights.empty());

  // Build the set of absolute layer indices we dump: the target backbone layers that fell inside the
  // loaded range, plus the DSpark stages (num_layer + {0..num_stages-1}).
  std::set<int> target_layers;
  for (int layer : kTargetBackboneLayers) {
    if (layer >= kLowerLayerIdx && layer <= kUpperLayerIdx) {
      target_layers.insert(layer);
    }
  }
  for (int k = 0; k < num_stages; ++k) {
    target_layers.insert(num_layer + k);
  }

  // Verify on-device dtype of every loaded weight that belongs to a dumped layer. The npy dump
  // collapses bf16 to uint16 and the Python checker re-expands both sides to fp32, so it is
  // dtype-blind by construction; the Tensor here still carries its real DataType, so assert it.
  // (Shape/value are validated by check_kunlun_ds41_w4a8_weight_tensor.py.) Global tensors
  // (layer_idx < 0: embed/lm_head/norm) are always checked.
  for (const auto& [weight_name, weight_tensor] : device_weights) {
    const int layer_idx = GetLayerIdxFromName(weight_name);
    if (layer_idx >= 0 && target_layers.count(layer_idx) == 0) {
      continue;
    }
    std::optional<DataType> expected_dtype = GetExpectedWeightDtype(weight_name);
    if (!expected_dtype.has_value()) {
      continue;  // intentionally un-pinned (e.g. attn_sink)
    }
    EXPECT_EQ(weight_tensor.dtype, expected_dtype.value())
        << "Weight " << weight_name << " has dtype " << GetTypeString(weight_tensor.dtype) << ", expected "
        << GetTypeString(expected_dtype.value());
  }

  // Dump the target-layer tensors to npy files, under the test binary's own directory so concurrent
  // pipeline builds (unique per COMMIT_ID) never collide. The checker expects per-rank subdirectories
  // named by rank id, so write under <dump_path>/<kShardRank>/.
  std::filesystem::path dump_path = GetExecutableDir();
  dump_path /= std::filesystem::path(Str2Vector(model_dir, "/").back()).filename();

  // Remove dump path and create it fresh.
  std::filesystem::remove_all(dump_path);
  std::filesystem::create_directories(dump_path);

  {
    std::filesystem::path rank_dump_path = dump_path;
    rank_dump_path /= std::to_string(kShardRank);
    std::filesystem::create_directories(rank_dump_path);

    size_t dumped = 0;
    for (const auto& [weight_name, loaded_tensor] : device_weights) {
      const int layer_idx = GetLayerIdxFromName(weight_name);
      // Dump per-layer tensors only for target layers; always dump global tensors (layer_idx < 0).
      if (layer_idx >= 0 && target_layers.count(layer_idx) == 0) {
        continue;
      }
      Tensor weight_tensor = loaded_tensor;

      std::filesystem::path tensor_data_file = rank_dump_path;
      tensor_data_file /= weight_name + ".npy";
      weight_tensor.SaveToNpyFile(tensor_data_file);
      ++dumped;
    }
    KLLM_LOG_INFO << "DeepSeek-V4.1 dump: wrote " << dumped << " tensors to " << rank_dump_path.string() << std::endl;
  }

  // Locate the checker script relative to THIS source file, not the current
  // working directory. The pipeline runs the test binary from an unrelated cwd
  // (e.g. the container's default /workspace/KsanaLLM), so a cwd-relative path
  // resolves to a non-existent tree. __FILE__ is the compile-time absolute path
  // of this .cpp, and the checker lives in the same directory as it.
  std::filesystem::path checker_script =
      std::filesystem::path(__FILE__).parent_path() / "check_kunlun_ds41_w4a8_weight_tensor.py";
  // Argument order mirrors the Kimi checker exactly: <model_dir> <tp_size> <ep_size> [dump_path].
  // The checker only inspects the rank subdirectories that exist (here just kShardRank), writes a
  // SUCCESS marker on full success, and exits 0/1.
  //
  // 路径用单引号包裹：std::system 经 /bin/sh -c 执行，未加引号的路径若含空格或
  // shell 元字符会被错误分词。单引号在 shell 中禁用所有特殊字符的解释，最安全。
  std::string command = fmt::format("python '{}' '{}' {} {} '{}'", checker_script.string(), model_dir,
                                    parallel_basic_config_.tensor_parallel_size,
                                    parallel_basic_config_.expert_parallel_size, dump_path.string());
  int ret_code = std::system(command.c_str());
  // std::system 返回 -1 表示 fork/exec 失败，此时 ret_code 不是 wait 状态值，
  // 对其取 WEXITSTATUS 是未定义行为。先断言非 -1，再解析退出码。
  ASSERT_NE(ret_code, -1) << "failed to launch checker script: " << command;
  EXPECT_EQ(WEXITSTATUS(ret_code), 0);

  // Check success file (mirrors the Kimi test): the checker writes it only when every tensor matched.
  std::filesystem::path succ_file_path = dump_path;
  succ_file_path /= "SUCCESS";
  EXPECT_TRUE(std::filesystem::is_regular_file(succ_file_path));
}

#else  // !ENABLE_KUNLUN

// Non-Kunlun build: provide a placeholder to keep the test target well-formed.
#  include <gtest/gtest.h>
class KunlunDs41LoaderTest : public ::testing::Test {};
TEST_F(KunlunDs41LoaderTest, Placeholder) { GTEST_SKIP() << "Kunlun DS4.1 loader test requires ENABLE_KUNLUN"; }

#endif  // ENABLE_KUNLUN
