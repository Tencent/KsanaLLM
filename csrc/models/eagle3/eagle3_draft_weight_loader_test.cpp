/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/eagle3/eagle3_draft_weight_loader.h"
#include "models/eagle3/eagle3_draft_config.h"

#include <pybind11/embed.h>
#include <unistd.h>

#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/global_context.h"
#include "device/common_device.h"
#include "test.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#endif
#ifdef ENABLE_KUNLUN
#  include "device/kunlun/bkcl_utils.h"
#endif

namespace ksana_llm {
namespace {

namespace py = pybind11;

class Eagle3DraftWeightLoaderTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    SetDevice(0);
    py::module_::import("sys").attr("path").attr("insert")(0, EAGLE3_TEST_TORCH_SITE_PACKAGES);
    const auto* test_info = testing::UnitTest::GetInstance()->current_test_info();
    draft_dir_ = std::filesystem::temp_directory_path() /
                 ("ksana_eagle3_weight_" + std::to_string(getpid()) + "_" + test_info->name());
    std::filesystem::remove_all(draft_dir_);
    std::filesystem::create_directories(draft_dir_);

    env_ = Singleton<Environment>::GetInstance();
    PipelineConfig pipeline_config;
    pipeline_config.world_size = 1;
    pipeline_config.node_rank = 0;
    env_->SetPipelineConfig(pipeline_config);

    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, env_);
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_CUDA
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
#elif defined(ENABLE_KUNLUN)
    // Single-card test: InitBkcl no-ops the real bkcl_init_rank when world_size <= 1.
    context_->device->ext->InitBkcl(context_->device->GetDeviceId(), /*world_size=*/1);
#endif

    model_config_ = std::make_shared<BaseModelConfig>();
    model_config_->model_dir = draft_dir_.string();
    model_config_->weight_data_type = TYPE_FP32;

    eagle3_config_.draft_model_path = draft_dir_.string();
    eagle3_config_.draft_layer_idx = 7;
    eagle3_config_.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;
    eagle3_config_.hidden_size = kHiddenSize;
    eagle3_config_.intermediate_size = kIntermediateSize;
    eagle3_config_.head_num = kHeadNum;
    eagle3_config_.kv_head_num = kKvHeadNum;
    eagle3_config_.size_per_head = kHeadDim;
    eagle3_config_.vocab_size = kVocabSize;
    eagle3_config_.draft_vocab_size = kVocabSize;
  }

  void TearDown() override {
    device_weights_.clear();
    DeviceSynchronize();
    context_.reset();
    std::filesystem::remove_all(draft_dir_);
  }

  py::object Full(const std::vector<py::ssize_t>& shape, float value) {
    py::module_ torch = py::module_::import("torch");
    py::tuple py_shape(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
      py_shape[i] = shape[i];
    }
    return torch.attr("full")(py_shape, value, py::arg("dtype") = torch.attr("float32"));
  }

  void SaveCheckpoint(bool include_unknown = true) {
    py::gil_scoped_acquire acquire;
    py::dict state;
    state["midlayer.self_attn.q_proj.weight"] = Full({kHiddenSize, 2 * kHiddenSize}, 1.0f);
    state["midlayer.self_attn.k_proj.weight"] = Full({kKvHeadNum * kHeadDim, 2 * kHiddenSize}, 2.0f);
    state["midlayer.self_attn.v_proj.weight"] = Full({kKvHeadNum * kHeadDim, 2 * kHiddenSize}, 3.0f);
    state["midlayer.self_attn.o_proj.weight"] = Full({kHiddenSize, kHiddenSize}, 4.0f);
    state["midlayer.input_layernorm.weight"] = Full({kHiddenSize}, 5.0f);
    state["midlayer.hidden_norm.weight"] = Full({kHiddenSize}, 6.0f);
    state["midlayer.post_attention_layernorm.weight"] = Full({kHiddenSize}, 7.0f);
    state["midlayer.mlp.gate_proj.weight"] = Full({kIntermediateSize, kHiddenSize}, 8.0f);
    state["midlayer.mlp.up_proj.weight"] = Full({kIntermediateSize, kHiddenSize}, 9.0f);
    state["midlayer.mlp.down_proj.weight"] = Full({kHiddenSize, kIntermediateSize}, 10.0f);
    state["fc.weight"] = Full({kHiddenSize, 3 * kHiddenSize}, 11.0f);
    state["norm.weight"] = Full({kHiddenSize}, 12.0f);
    state["lm_head.weight"] = Full({kVocabSize, kHiddenSize}, 13.0f);
    state["embed_tokens.weight"] = Full({kVocabSize, kHiddenSize}, 14.0f);
    if (include_unknown) {
      state["unused.weight"] = Full({1}, 15.0f);
      state["midlayer.unused.weight"] = Full({1}, 16.0f);
    }
    py::module_::import("torch").attr("save")(state, (draft_dir_ / "pytorch_model.bin").string());
  }

  void SaveRemapCheckpoint(const std::string& remap_name) {
    py::gil_scoped_acquire acquire;
    py::dict state;
    state[py::str(remap_name)] = Full({kVocabSize}, 1.0f);
    py::module_::import("torch").attr("save")(state, (draft_dir_ / "pytorch_model.bin").string());
  }

  py::object Int64Tensor(const std::vector<int64_t>& values) {
    py::module_ torch = py::module_::import("torch");
    py::list py_values;
    for (int64_t value : values) {
      py_values.append(value);
    }
    return torch.attr("tensor")(py_values, py::arg("dtype") = torch.attr("int64"));
  }

  py::object BoolZeros(py::ssize_t length) {
    py::module_ torch = py::module_::import("torch");
    return torch.attr("zeros")(py::make_tuple(length), py::arg("dtype") = torch.attr("bool"));
  }

  // Full, valid pruned-draft state: complete draft geometry with a kDraftVocabSize-row lm_head plus
  // the d2t (int64 diffs) / t2d (bool mask over the target vocab) pair. embed_tokens ships the TARGET
  // embedding geometry (the reuse contract). Callers may override a single entry to isolate one
  // invariant failure. The caller must already hold the GIL.
  py::dict MakePrunedState(const std::vector<int64_t>& d2t_values, bool include_t2d = true) {
    py::dict state;
    state["midlayer.self_attn.q_proj.weight"] = Full({kHiddenSize, 2 * kHiddenSize}, 1.0f);
    state["midlayer.self_attn.k_proj.weight"] = Full({kKvHeadNum * kHeadDim, 2 * kHiddenSize}, 2.0f);
    state["midlayer.self_attn.v_proj.weight"] = Full({kKvHeadNum * kHeadDim, 2 * kHiddenSize}, 3.0f);
    state["midlayer.self_attn.o_proj.weight"] = Full({kHiddenSize, kHiddenSize}, 4.0f);
    state["midlayer.input_layernorm.weight"] = Full({kHiddenSize}, 5.0f);
    state["midlayer.hidden_norm.weight"] = Full({kHiddenSize}, 6.0f);
    state["midlayer.post_attention_layernorm.weight"] = Full({kHiddenSize}, 7.0f);
    state["midlayer.mlp.gate_proj.weight"] = Full({kIntermediateSize, kHiddenSize}, 8.0f);
    state["midlayer.mlp.up_proj.weight"] = Full({kIntermediateSize, kHiddenSize}, 9.0f);
    state["midlayer.mlp.down_proj.weight"] = Full({kHiddenSize, kIntermediateSize}, 10.0f);
    state["fc.weight"] = Full({kHiddenSize, 3 * kHiddenSize}, 11.0f);
    state["norm.weight"] = Full({kHiddenSize}, 12.0f);
    state["lm_head.weight"] = Full({kDraftVocabSize, kHiddenSize}, 13.0f);
    state["embed_tokens.weight"] = Full({kVocabSize, kHiddenSize}, 14.0f);
    state["d2t"] = Int64Tensor(d2t_values);
    if (include_t2d) {
      state["t2d"] = BoolZeros(static_cast<py::ssize_t>(kVocabSize));
    }
    return state;
  }

  // Saves a (possibly caller-modified) state dict to the checkpoint file. The caller must hold the GIL.
  void SaveState(const py::dict& state) {
    py::module_::import("torch").attr("save")(state, (draft_dir_ / "pytorch_model.bin").string());
  }

  void SavePrunedCheckpoint(const std::vector<int64_t>& d2t_values, bool include_t2d = true) {
    py::gil_scoped_acquire acquire;
    SaveState(MakePrunedState(d2t_values, include_t2d));
  }

  int32_t ReadInt32(const Tensor& tensor, size_t index) {
    int32_t value = 0;
    Memcpy(&value, tensor.GetPtr<int32_t>() + index, sizeof(value), MEMCPY_DEVICE_TO_HOST);
    return value;
  }

  float ReadFloat(const Tensor& tensor, size_t row, size_t column) {
    float value = 0.0f;
    const size_t offset = row * tensor.shape[1] + column;
    Memcpy(&value, tensor.GetPtr<float>() + offset, sizeof(value), MEMCPY_DEVICE_TO_HOST);
    return value;
  }

  std::unique_ptr<Eagle3DraftWeightLoader> MakeLoader(DataType dtype = TYPE_FP32) {
    return std::make_unique<Eagle3DraftWeightLoader>(eagle3_config_, ModelFormat::PYTORCH_BIN, dtype, model_config_,
                                                     env_, context_);
  }

  // Published lm_head layout: Kunlun keeps the HF [N, K] rows (trans_b=true); CUDA publishes the
  // transposed [K, N]. Mirrors the loader's fc_use_transb_layout_ backend selection.
  std::vector<size_t> PublishedLmHeadShape(size_t vocab_rows) const {
#ifdef ENABLE_KUNLUN
    return {vocab_rows, kHiddenSize};
#else
    return {kHiddenSize, vocab_rows};
#endif
  }

  static constexpr size_t kHiddenSize = 8;
  static constexpr size_t kIntermediateSize = 16;
  static constexpr size_t kHeadNum = 2;
  static constexpr size_t kKvHeadNum = 1;
  static constexpr size_t kHeadDim = 4;
  static constexpr size_t kVocabSize = 16;
  static constexpr size_t kDraftVocabSize = 6;

  std::filesystem::path draft_dir_;
  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<BaseModelConfig> model_config_;
  Eagle3DraftConfig eagle3_config_;
  std::unordered_map<std::string, Tensor> device_weights_;
};

// The layout-dependent tests below assert the CUDA runtime layout (fc/qkv/gate_up/lm_head are
// transposed on device). Kunlun keeps the HF [N, K] layout (trans_b=true), so they are CUDA-only.
#ifdef ENABLE_CUDA
TEST_F(Eagle3DraftWeightLoaderTest, LoadsSyntheticCheckpointAndPublishesRuntimeLayout) {
  SaveCheckpoint();
  auto loader = MakeLoader();

  ASSERT_TRUE(loader->Load(device_weights_, /*dev_rank=*/0).OK());
  ASSERT_EQ(device_weights_.size(), 10u);
  const std::string prefix = "eagle3.model.layers.0.";
  const std::string qkv_name = prefix + "self_attn.query_key_value.weight";
  const std::string gate_up_name = prefix + "mlp.gate_up_proj.weight";

  ASSERT_EQ(device_weights_.at(qkv_name).shape, (std::vector<size_t>{2 * kHiddenSize, 2 * kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "self_attn.o_proj.weight").shape,
            (std::vector<size_t>{kHiddenSize, kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "input_layernorm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "hidden_norm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "post_attention_layernorm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "mlp.down_proj.weight").shape,
            (std::vector<size_t>{kIntermediateSize, kHiddenSize}));
  ASSERT_EQ(device_weights_.at(gate_up_name).shape, (std::vector<size_t>{kHiddenSize, 2 * kIntermediateSize}));
  EXPECT_EQ(device_weights_.at("eagle3.fc.weight").shape, (std::vector<size_t>{3 * kHiddenSize, kHiddenSize}));
  EXPECT_EQ(device_weights_.at("eagle3.norm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  EXPECT_EQ(device_weights_.at("eagle3.lm_head.weight").shape, (std::vector<size_t>{kHiddenSize, kVocabSize}));

  const Tensor& qkv = device_weights_.at(qkv_name);
  EXPECT_FLOAT_EQ(ReadFloat(qkv, 0, 0), 1.0f);
  EXPECT_FLOAT_EQ(ReadFloat(qkv, 0, kHiddenSize), 2.0f);
  EXPECT_FLOAT_EQ(ReadFloat(qkv, 0, kHiddenSize + kKvHeadNum * kHeadDim), 3.0f);
  const Tensor& gate_up = device_weights_.at(gate_up_name);
  EXPECT_FLOAT_EQ(ReadFloat(gate_up, 0, 0), 8.0f);
  EXPECT_FLOAT_EQ(ReadFloat(gate_up, 0, kIntermediateSize), 9.0f);

  EXPECT_EQ(device_weights_.count(prefix + "mlp.gate_proj.weight"), 0u);
  EXPECT_EQ(device_weights_.count(prefix + "mlp.up_proj.weight"), 0u);
  EXPECT_EQ(device_weights_.count("embed_tokens.weight"), 0u);
  EXPECT_EQ(device_weights_.count("unused.weight"), 0u);
  EXPECT_EQ(device_weights_.count(prefix + "unused.weight"), 0u);
}

TEST_F(Eagle3DraftWeightLoaderTest, PreservesTargetWeightsInSharedMap) {
  SaveCheckpoint(/*include_unknown=*/false);
  const std::vector<std::string> target_names = {"model.layers.0.self_attn.query_key_value.weight",
                                                 "model.layers.0.self_attn.o_proj.weight",
                                                 "model.layers.0.input_layernorm.weight",
                                                 "model.layers.0.hidden_norm.weight",
                                                 "model.layers.0.post_attention_layernorm.weight",
                                                 "model.layers.0.mlp.gate_proj.weight",
                                                 "model.layers.0.mlp.up_proj.weight",
                                                 "model.layers.0.mlp.gate_up_proj.weight",
                                                 "model.layers.0.mlp.down_proj.weight",
                                                 "model.embed_tokens.weight",
                                                 "model.norm.weight",
                                                 "lm_head.weight"};
  Tensor target_weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, 1});
  const float sentinel = 42.0f;
  Memcpy(target_weight.GetPtr<void>(), &sentinel, sizeof(sentinel), MEMCPY_HOST_TO_DEVICE);
  for (const auto& name : target_names) {
    device_weights_.emplace(name, target_weight);
  }

  auto loader = MakeLoader();
  ASSERT_TRUE(loader->Load(device_weights_, /*dev_rank=*/0).OK());
  EXPECT_EQ(device_weights_.size(), target_names.size() + 10u);
  for (const auto& name : target_names) {
    ASSERT_EQ(device_weights_.count(name), 1u) << name;
    const Tensor& weight = device_weights_.at(name);
    EXPECT_EQ(weight.GetPtr<void>(), target_weight.GetPtr<void>()) << name;
    EXPECT_EQ(weight.shape, target_weight.shape) << name;
    EXPECT_FLOAT_EQ(ReadFloat(weight, 0, 0), sentinel) << name;
  }
}

TEST_F(Eagle3DraftWeightLoaderTest, CastsAllPublishedWeightsToRequestedType) {
  SaveCheckpoint(/*include_unknown=*/false);
  auto loader = MakeLoader(TYPE_BF16);

  ASSERT_TRUE(loader->Load(device_weights_, /*dev_rank=*/0).OK());
  ASSERT_EQ(device_weights_.size(), 10u);
  for (const auto& [name, tensor] : device_weights_) {
    EXPECT_EQ(tensor.dtype, TYPE_BF16) << name;
  }
}

#endif  // ENABLE_CUDA

// Full-vocab draft (draft_vocab_size == vocab_size) must reject the remapping tensors on every
// backend: the check fires in Load() before any layout-specific code path.
TEST_F(Eagle3DraftWeightLoaderTest, RejectsVocabularyRemappingTensors) {
  for (const char* remap_name : {"d2t", "t2d"}) {
    SaveRemapCheckpoint(remap_name);
    auto loader = MakeLoader();
    device_weights_.clear();
    EXPECT_THROW(loader->Load(device_weights_, /*dev_rank=*/0), std::runtime_error) << remap_name;
  }
}

// Pruned-draft tests (draft_vocab_size != vocab_size) run on BOTH CUDA and Kunlun: the d2t/t2d
// presence checks, the hot-token map build (hot_token_id[i] = d2t[i] + i) and every rejection
// path are backend-independent. The only layout-dependent assertion is the published lm_head
// shape, handled by PublishedLmHeadShape above.
// Pruned draft: d2t diffs build the resident hot-token map; t2d is validated and skipped; the
// target-shaped embed is accepted (reuse contract) and not published; the draft lm_head keeps
// its pruned row count.
TEST_F(Eagle3DraftWeightLoaderTest, LoadsD2tHotTokenMapForPrunedDraft) {
  eagle3_config_.draft_vocab_size = kDraftVocabSize;
  // d2t diffs [0,0,1,1,2,2] -> hot ids [0,1,3,4,6,7] (strictly increasing, all < kVocabSize).
  SavePrunedCheckpoint({0, 0, 1, 1, 2, 2});
  auto loader = MakeLoader();

  ASSERT_TRUE(loader->Load(device_weights_, /*dev_rank=*/0).OK());

  ASSERT_EQ(device_weights_.count("eagle3.d2t.hot_token_id"), 1u);
  const Tensor& hot_token_id = device_weights_.at("eagle3.d2t.hot_token_id");
  EXPECT_EQ(hot_token_id.shape, (std::vector<size_t>{kDraftVocabSize}));
  EXPECT_EQ(hot_token_id.dtype, TYPE_INT32);
  const int32_t expected_hot_ids[] = {0, 1, 3, 4, 6, 7};
  for (size_t i = 0; i < kDraftVocabSize; ++i) {
    EXPECT_EQ(ReadInt32(hot_token_id, i), expected_hot_ids[i]) << "hot id " << i;
  }
  // t2d is skipped, the reused embedding is not published, and the pruned lm_head keeps its rows.
  EXPECT_EQ(device_weights_.count("t2d"), 0u);
  EXPECT_EQ(device_weights_.count("embed_tokens.weight"), 0u);
  ASSERT_EQ(device_weights_.count("eagle3.lm_head.weight"), 1u);
  EXPECT_EQ(device_weights_.at("eagle3.lm_head.weight").shape, PublishedLmHeadShape(kDraftVocabSize));
}

// draft_vocab_size != vocab_size without the mapping tensors is an invalid checkpoint.
TEST_F(Eagle3DraftWeightLoaderTest, RejectsPrunedDraftMissingMappingTensors) {
  eagle3_config_.draft_vocab_size = kDraftVocabSize;

  // No d2t/t2d at all.
  SaveCheckpoint();
  auto loader = MakeLoader();
  device_weights_.clear();
  EXPECT_THROW(loader->Load(device_weights_, /*dev_rank=*/0), std::runtime_error);

  // d2t present but t2d missing.
  SavePrunedCheckpoint({0, 0, 1, 1, 2, 2}, /*include_t2d=*/false);
  loader = MakeLoader();
  device_weights_.clear();
  EXPECT_THROW(loader->Load(device_weights_, /*dev_rank=*/0), std::runtime_error);
}

// Head-width invariant: a pruned draft needs a draft_vocab_size-row lm_head and a target-matching
// embedding; the d2t/t2d pair is valid here, and d2t VALUES are trusted (only a short table is rejected).
TEST_F(Eagle3DraftWeightLoaderTest, RejectsPrunedDraftWithInconsistentHeadOrEmbedding) {
  eagle3_config_.draft_vocab_size = kDraftVocabSize;

  {
    // Full-vocab lm_head (16 rows) against draft_vocab_size=6. The rest of the checkpoint is valid so
    // the failure is attributable to the head-width invariant, not to missing weights.
    py::gil_scoped_acquire acquire;
    py::dict state = MakePrunedState({0, 0, 1, 1, 2, 2});
    state["lm_head.weight"] = Full({kVocabSize, kHiddenSize}, 13.0f);
    SaveState(state);
  }
  auto loader = MakeLoader();
  device_weights_.clear();
  EXPECT_THROW(loader->Load(device_weights_, /*dev_rank=*/0), std::runtime_error);

  {
    // Correct pruned lm_head, but a mismatched (draft-sized) embedding geometry breaks the reuse contract.
    py::gil_scoped_acquire acquire;
    py::dict state = MakePrunedState({0, 0, 1, 1, 2, 2});
    state["embed_tokens.weight"] = Full({kDraftVocabSize, kHiddenSize}, 14.0f);
    SaveState(state);
  }
  loader = MakeLoader();
  device_weights_.clear();
  EXPECT_THROW(loader->Load(device_weights_, /*dev_rank=*/0), std::runtime_error);
}

// The sampler maps every draft-vocab id through hot_token_id, so a d2t shorter than draft_vocab_size
// would leave tail ids unmapped (out-of-bounds) and must fail at load; a longer table is harmless.
TEST_F(Eagle3DraftWeightLoaderTest, RejectsPrunedDraftWithD2tShorterThanDraftVocab) {
  eagle3_config_.draft_vocab_size = kDraftVocabSize;
  SavePrunedCheckpoint({0, 0, 1, 1, 2});  // 5 rows for 6 draft-vocab ids.
  auto loader = MakeLoader();
  device_weights_.clear();
  EXPECT_THROW(loader->Load(device_weights_, /*dev_rank=*/0), std::runtime_error);
}

// KUNLUN mirror of the CUDA LoadsSyntheticCheckpointAndPublishesRuntimeLayout test. KUNLUN keeps the HF
// [N, K] layout for every matmul weight (trans_b=true), so each fused/split matmul weight here is the
// transpose of the CUDA runtime layout; 1-D layernorms are identical across backends. Weight names also
// carry the eagle3. prefix (eagle3.model.layers.0.* for the decoder layer; eagle3.fc/norm/lm_head).
#ifdef ENABLE_KUNLUN
TEST_F(Eagle3DraftWeightLoaderTest, LoadsSyntheticCheckpointAndPublishesKunlunTransbLayout) {
  eagle3_config_.draft_vocab_size = kVocabSize;  // Full-vocab (non-pruned) draft: no d2t/t2d shipped.
  SaveCheckpoint();
  auto loader = MakeLoader();

  ASSERT_TRUE(loader->Load(device_weights_, /*dev_rank=*/0).OK());
  ASSERT_EQ(device_weights_.size(), 10u);
  const std::string prefix = "eagle3.model.layers.0.";
  const std::string qkv_name = prefix + "self_attn.query_key_value.weight";
  const std::string gate_up_name = prefix + "mlp.gate_up_proj.weight";

  // Fused QKV is stacked q|k|v along dim0 (out features); KUNLUN keeps it as HF [3N, K] (no transpose).
  ASSERT_EQ(device_weights_.at(qkv_name).shape, (std::vector<size_t>{2 * kHiddenSize, 2 * kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "self_attn.o_proj.weight").shape,
            (std::vector<size_t>{kHiddenSize, kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "input_layernorm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "hidden_norm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  EXPECT_EQ(device_weights_.at(prefix + "post_attention_layernorm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  // CUDA publishes down_proj transposed to [K, N] = {intermediate, hidden}; KUNLUN keeps HF [N, K].
  EXPECT_EQ(device_weights_.at(prefix + "mlp.down_proj.weight").shape,
            (std::vector<size_t>{kHiddenSize, kIntermediateSize}));
  // CUDA fuses gate/up into [K, 2N] = {hidden, 2*intermediate}; KUNLUN stacks along dim0 -> [2N, K].
  ASSERT_EQ(device_weights_.at(gate_up_name).shape, (std::vector<size_t>{2 * kIntermediateSize, kHiddenSize}));
  // CUDA fc is transposed to [K, N] = {3*hidden, hidden}; KUNLUN keeps HF [N, K].
  EXPECT_EQ(device_weights_.at("eagle3.fc.weight").shape, (std::vector<size_t>{kHiddenSize, 3 * kHiddenSize}));
  EXPECT_EQ(device_weights_.at("eagle3.norm.weight").shape, (std::vector<size_t>{kHiddenSize}));
  // CUDA lm_head is transposed to [K, N] = {hidden, vocab}; KUNLUN keeps HF [N, K] = {vocab, hidden}.
  EXPECT_EQ(device_weights_.at("eagle3.lm_head.weight").shape, (std::vector<size_t>{kVocabSize, kHiddenSize}));

  // QKV rows are stacked q|k|v along dim0, so the per-projection values read down a single column.
  const Tensor& qkv = device_weights_.at(qkv_name);
  EXPECT_FLOAT_EQ(ReadFloat(qkv, 0, 0), 1.0f);                                    // q rows
  EXPECT_FLOAT_EQ(ReadFloat(qkv, kHiddenSize, 0), 2.0f);                          // k rows begin after q
  EXPECT_FLOAT_EQ(ReadFloat(qkv, kHiddenSize + kKvHeadNum * kHeadDim, 0), 3.0f);  // v rows begin after q+k
  // gate/up stacked along dim0: gate rows first, then up rows.
  const Tensor& gate_up = device_weights_.at(gate_up_name);
  EXPECT_FLOAT_EQ(ReadFloat(gate_up, 0, 0), 8.0f);                 // gate rows
  EXPECT_FLOAT_EQ(ReadFloat(gate_up, kIntermediateSize, 0), 9.0f);  // up rows begin after gate

  EXPECT_EQ(device_weights_.count(prefix + "mlp.gate_proj.weight"), 0u);
  EXPECT_EQ(device_weights_.count(prefix + "mlp.up_proj.weight"), 0u);
  EXPECT_EQ(device_weights_.count("embed_tokens.weight"), 0u);
  EXPECT_EQ(device_weights_.count("unused.weight"), 0u);
  EXPECT_EQ(device_weights_.count(prefix + "unused.weight"), 0u);
}
#endif  // ENABLE_KUNLUN

}  // namespace
}  // namespace ksana_llm
